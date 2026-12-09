//! The GPU compositor (feature `gpu`, docs/gpu-backend.md): the frame job
//! drawn with Vulkan compute.
//!
//! Per frame: the host sources the job shows (inputs' grains, stills,
//! players, clip frames) are uploaded; each drawing gets the same plan and
//! filter tables as on the CPU ([`Mixer10::plan`], [`Prepared10`]), and is
//! drawn by the kernels of `compose.wgsl` into v210 frames in device memory
//! (scenes and MEs keep theirs, sources of what follows); the outputs are
//! read back and written through the sink. The arithmetic is the CPU's
//! (integer Q15 blends, the same tables, premultiplied as 2.2 does it), so
//! both backends draw the same frames (tests: within 1–2 codes).

mod flows;
mod vk;

pub use flows::Waits;

#[cfg(test)]
mod tests;

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::compositor::config::PixelRect;
use crate::compositor::job::{
    Compositor, FlowReport, FrameJob, JobSrc, OutputDrawn, OutputSink, Sources, SrcRef, Target,
};
use crate::compositor::kernels10::{argb_to_ycbcr10, KeyShape, ONE};
use crate::compositor::layout::{crop_rect, Item};
use crate::compositor::mixer10::{Layer, Mixer10};
use crate::compositor::pool::StripPool;
use crate::compositor::render10::{
    decimate, identity_shape, Keying, LayerKey10, Prepared10, WipePattern,
};
use crate::compositor::scale10::{hbox_mul, HTab};
use crate::compositor::v210;
use vk::{Buf, Kind, Vk, Q};

/// Parameter indices of a dispatch (compose.wgsl).
mod p {
    pub const CANVAS_STRIDE: usize = 0;
    pub const Y0: usize = 1;
    pub const ROWS: usize = 2;
    pub const W0: usize = 3;
    pub const WORDS: usize = 4;
    pub const S0: usize = 5;
    pub const S1: usize = 6;
    pub const COLOR_Y: usize = 7;
    pub const COLOR_CB: usize = 8;
    pub const COLOR_CR: usize = 9;
    pub const COLOR_A: usize = 10;
    pub const PIC_X: usize = 7;
    pub const PIC_Y: usize = 8;
    pub const SRC_STRIDE: usize = 9;
    pub const KEY_OFF: usize = 10;
    pub const KEY_STRIDE: usize = 11;
    pub const SRC_W: usize = 12;
    pub const SRC_H: usize = 13;
    pub const CROP_X0: usize = 14;
    pub const CROP_Y0: usize = 15;
    pub const FLAGS: usize = 16;
    pub const OPACITY: usize = 17;
    pub const LUT: usize = 18;
    pub const MASK_PATTERN: usize = 19;
    pub const MASK_PROGRESS: usize = 20;
    pub const MASK_SOFT: usize = 21;
    pub const CANVAS_W: usize = 22;
    pub const CANVAS_H: usize = 23;
    pub const J0: usize = 24;
    pub const BASE_L: usize = 25;
    pub const WL: usize = 26;
    pub const BASE_C: usize = 27;
    pub const WC: usize = 28;
    pub const PLANE_Y: usize = 29;
    pub const PLANE_K: usize = 30;
    pub const PLANE_CB: usize = 31;
    pub const PLANE_CR: usize = 32;
    pub const LT_START: usize = 33;
    pub const LT_W: usize = 34;
    pub const LT_TAPS: usize = 35;
    pub const CT_START: usize = 36;
    pub const CT_W: usize = 37;
    pub const CT_TAPS: usize = 38;
    pub const HBOX_K: usize = 39;
    pub const HBOX_M: usize = 40;
    pub const H_INV: usize = 41;
    pub const Y_START: usize = 42;
    pub const Y_W: usize = 43;
    pub const Y_TAPS: usize = 44;
    pub const V_SCALE: usize = 45;
    pub const VSTEP: usize = 46;
    pub const PHASE: usize = 47;
    pub const HBOX_DIV: usize = 48;
    pub const H_INV_C: usize = 49;
    pub const LEN: usize = 50;

    pub const F_SCALED: u32 = 1;
    pub const F_PLAIN: u32 = 2;
    pub const F_MASK: u32 = 64;
    pub const F_REVERSE: u32 = 128;
    pub const F_PREMULTIPLY: u32 = 256;
    pub const F_KEY_PLANE: u32 = 512;
    pub const F_BOXED: u32 = 1024;
}

const GROUP: u32 = 64;

/// Where a dispatch reads its source.
#[derive(Clone, Copy)]
enum From {
    /// The frame's `n`-th host source
    Slot(usize),
    /// A source kept on the GPU
    Resident(ResidentKey),
    Target(Target),
}

/// A resident source: its owner's address and, for a clip, the frame + 1.
type ResidentKey = (usize, usize);

/// A source kept on the GPU while its owner is held (its bytes don't change).
struct Resident {
    buf: Buf,
    _owner: Arc<dyn Any + Send + Sync>,
    /// The frame it was last shown in
    used: u64,
}

/// Host memory imported (an input's grain), while its mapping lives.
struct Imported {
    buf: Buf,
    mapped: std::sync::Weak<dyn Any + Send + Sync>,
    used: u64,
}

/// Frames an imported grain is kept unused (a ring's grains come round
/// again within its history).
const KEEP_IMPORT: u64 = 100;

/// Frames a still stays on the GPU after it was last shown; a clip's frame
/// goes once the next one is shown.
const KEEP_STILL: u64 = 250;
const KEEP_CLIP_FRAME: u64 = 1;

/// Copies between host memory regions on the pool's threads.
struct Copies(Vec<(*const u8, *mut u8, usize)>);

// SAFETY: the regions are valid and disjoint for the duration of `run`.
unsafe impl Sync for Copies {}

impl Copies {
    /// In pieces of at most 1 MB, on `pool`.
    fn run(&self, pool: &StripPool) {
        const PIECE: usize = 1 << 20;
        let mut pieces: Vec<(*const u8, *mut u8, usize)> = Vec::new();
        for &(s, d, n) in &self.0 {
            let mut o = 0;
            while o < n {
                let m = PIECE.min(n - o);
                // SAFETY: inside the region.
                pieces.push(unsafe { (s.add(o), d.add(o), m) });
                o += m;
            }
        }
        let pieces = Copies(pieces);
        let pieces = &pieces;
        let f = move |i: usize| pieces.copy(i);
        pool.run(pieces.0.len(), &f);
    }

    fn copy(&self, i: usize) {
        let (s, d, n) = self.0[i];
        // SAFETY: see `Copies`.
        unsafe { std::ptr::copy_nonoverlapping(s, d, n) };
    }
}

enum Op {
    /// Regions (staging offset, frame offset, length) into a slot
    Upload {
        slot: usize,
        regions: Vec<(u64, u64, u64)>,
    },
    /// Regions (frame offset in the grain, in the slot, length) of an
    /// imported grain into its slot (DMA, no CPU copy)
    Import {
        key: (usize, usize),
        slot: usize,
        regions: Vec<(u64, u64, u64)>,
    },
    UploadResident {
        key: ResidentKey,
        at: u64,
        size: u64,
    },
    Zero(Target),
    Copy {
        from: Target,
        to: Target,
    },
    Fill {
        target: Target,
        off: u32,
        groups: (u32, u32),
    },
    VPass {
        target: Target,
        src: From,
        off: u32,
        groups: (u32, u32),
    },
    Layer {
        target: Target,
        src: From,
        off: u32,
        groups: (u32, u32),
    },
    Readback {
        target: Target,
        at: u64,
        drawing: usize,
    },
    /// Into an output's grain (imported)
    ReadbackTo {
        target: Target,
        key: (usize, usize),
        size: u64,
        drawing: usize,
    },
    /// Into the slot at `offset` of an output's GPU copy
    ToRing {
        target: Target,
        flow: uuid::Uuid,
        offset: u64,
        size: u64,
        drawing: usize,
    },
    /// The ops of drawing `n` follow
    Drawing(usize),
}

/// How an output's frame reaches its grain.
enum Out {
    /// The GPU wrote it into the grain: commit
    Direct,
    /// From the read-back buffer at `at` into the open grain, then commit
    Fill { at: u64, ptr: *mut u8, len: usize },
    /// From the read-back buffer through the sink's `write`
    Write { at: u64 },
    /// Not at all: its GPU copy has it, the host grain is committed flagged
    /// invalid (no core reader reads the flow)
    Skip,
}

pub struct GpuCompositor {
    vk: Vk,
    /// Frames of scenes, MEs and outputs
    targets: HashMap<Target, Buf>,
    /// The host sources of a frame, in the order of [`FrameJob::host_sources`]
    slots: Vec<Buf>,
    /// Stills, players' stills and clip frames kept on the GPU
    resident: HashMap<ResidentKey, Resident>,
    /// Input grains imported, by address and length
    imports: HashMap<(usize, usize), Imported>,
    /// Importing works (false after it failed once: copied instead)
    import: bool,
    /// Outputs opened at the sink this frame (cancelled if it fails)
    opened: Vec<usize>,
    /// Frames drawn
    frame: u64,
    /// Threads for the copies in and out of host memory
    pool: StripPool,
    staging: Option<Buf>,
    readback: Option<Buf>,
    params: Option<Buf>,
    scratch: Option<Buf>,
    /// Tables per drawing's layer
    prepared: HashMap<(Target, usize), Box<Prepared10>>,
    errors: u64,
    /// Where the last frame's time went
    pub times: Times,
    /// GPU copies of flows (docs/gpu-backend.md §13), when enabled
    flows: Option<flows::Flows>,
    /// Where the last frame's inputs came from, what it published
    report: FlowReport,
    /// Inputs are drawn straight from the slots of their GPU copies
    /// (`MIXER_GPU_FLOWS_DIRECT`, default on; off: copied into a buffer of
    /// their own first, as 2.6)
    direct: bool,
}

/// Where a frame's time went (ms).
#[derive(Debug, Clone, Copy, Default)]
pub struct Times {
    /// The host sources copied into the staging buffer (CPU)
    pub stage_in: f64,
    /// Planning and recording the commands (CPU)
    pub record: f64,
    /// On the GPU, after the frame's start: the uploads, the drawing and the
    /// downloads done (they overlap: a drawing starts when its inputs are
    /// there, an output goes down when it is drawn)
    pub upload: f64,
    pub draw: f64,
    pub download: f64,
    /// Submit to fence (wall)
    pub wait: f64,
    /// The outputs copied into their grains (CPU)
    pub stage_out: f64,
    /// Bytes uploaded (inputs' rows that are read, new stills)
    pub uploaded: u64,
}

// SAFETY: the mapped pointers are only used by the thread that owns the
// compositor (the engine's); Vulkan handles may move between threads.
unsafe impl Send for GpuCompositor {}

impl GpuCompositor {
    /// The GPU `pick` (`MIXER_GPU`: an index or part of a name; else the
    /// first hardware one). A software device (lavapipe) only with
    /// `allow_software` (tests).
    pub fn new(
        pick: Option<&str>,
        allow_software: bool,
        threads: usize,
    ) -> Result<GpuCompositor, String> {
        let vk = Vk::new(pick, allow_software)?;
        tracing::info!(
            "GPU {}: {}",
            vk.name,
            if vk.overlap {
                "uploads and downloads on copy queues, overlapping the drawing"
            } else {
                "one queue"
            }
        );
        Ok(GpuCompositor {
            vk,
            targets: HashMap::new(),
            slots: Vec::new(),
            resident: HashMap::new(),
            imports: HashMap::new(),
            // Grains are imported from writable views only (NVIDIA's driver
            // refuses read-only pages; Sources::importable, the sink's open
            // grains). MIXER_GPU_IMPORT=0: copied instead.
            import: std::env::var("MIXER_GPU_IMPORT").as_deref() != Ok("0"),
            opened: Vec::new(),
            frame: 0,
            pool: StripPool::new(threads.max(1)),
            staging: None,
            readback: None,
            params: None,
            scratch: None,
            prepared: HashMap::new(),
            errors: 0,
            times: Times::default(),
            flows: None,
            report: FlowReport::default(),
            direct: std::env::var("MIXER_GPU_FLOWS_DIRECT").as_deref() != Ok("0"),
        })
    }

    /// Take inputs from GPU copies of their flows where there are, and
    /// publish every output as a GPU copy too (mxl-gpu, docs/gpu-backend.md
    /// §13). `Err`: why not (libmxl-gpu missing, no fd import).
    pub fn enable_flows(
        &mut self,
        host: crate::config::GpuFlowsHost,
        waits: Waits,
        agent_drop: crate::config::AgentDrop,
    ) -> Result<(), String> {
        self.flows = Some(flows::Flows::new(&self.vk, host, waits, agent_drop)?);
        Ok(())
    }

    /// The adapter and its driver.
    pub fn adapter(&self) -> &str {
        &self.vk.name
    }

    /// The GPU's UUID (CUDA's equals it on NVIDIA).
    pub fn device_uuid(&self) -> [u8; 16] {
        self.vk.uuid
    }

    /// Whether it is a software device (lavapipe).
    pub fn software(&self) -> bool {
        self.vk.software
    }

    /// Draw a test frame of `width × height` here and on the CPU and
    /// compare them (docs/gpu-backend.md §5): a scaled, cropped PiP with a
    /// border, a straight v210a key, a luma key under a soft iris wipe, a
    /// scene shown in an output. `Err` when a sample differs by more than
    /// one code.
    pub fn self_test(&mut self, width: usize, height: usize) -> Result<(), String> {
        use crate::compositor::config::{
            BorderPosition, CompositionLayer, LayerBorder, LayerCrop, LayerFit,
        };
        use crate::compositor::cpu::CpuCompositor;
        use crate::compositor::job::Drawing;
        use crate::compositor::kernels10::BLACK10;
        use crate::compositor::render10::{Source10, WipeMask};

        let frames: Vec<Vec<u8>> = (0..3)
            .map(|i| test_frame(width, height, i, i == 2))
            .collect();
        struct Owned<'a>(&'a [Vec<u8>], usize, usize);
        impl Sources for Owned<'_> {
            fn source(&self, at: SrcRef) -> Option<Source10<'_>> {
                match at {
                    SrcRef::Input(i) => Source10::new(self.0.get(i)?, self.1, self.2, i == 2),
                    _ => None,
                }
            }
        }
        struct Grab(usize, HashMap<usize, Vec<u8>>);
        impl OutputSink for Grab {
            fn write(&mut self, o: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String> {
                let mut g = vec![0u8; self.0];
                f(&mut g);
                self.1.insert(o, g);
                Ok(())
            }
        }
        let sources = Owned(&frames, width, height);
        let src = |i: usize| {
            JobSrc::of(
                SrcRef::Input(i),
                &sources.source(SrcRef::Input(i)).expect("test frame"),
            )
        };
        let mut pip = Layer::full(src(1));
        pip.layer = CompositionLayer {
            x: 0.61,
            y: 0.07,
            w: 0.31,
            h: 0.29,
            fit: LayerFit::Stretch,
            crop: LayerCrop {
                left: 0.05,
                right: 0.1,
                top: 0.0,
                bottom: 0.07,
            },
            border: LayerBorder {
                width: 4,
                color: "#ffffff".into(),
                position: BorderPosition::Outside,
            },
            ..Default::default()
        };
        let mut key = Layer::full(src(2));
        key.keying = Keying::Linear(identity_shape());
        let mut luma = Layer::full(src(1)).opacity(0.7);
        luma.keying = Keying::Luma(KeyShape::luma(0.4, 0.2, false));
        luma.mask = Some(WipeMask {
            pattern: WipePattern::Iris,
            progress: 0.4,
            soft: 0.15,
            reverse: false,
        });
        let mut scene = Layer::full(JobSrc::drawn(SrcRef::Scene(0), width, height));
        scene.layer.x = 0.05;
        scene.layer.y = 0.55;
        scene.layer.w = 0.4;
        scene.layer.h = 0.4;
        scene.keying = Keying::Linear(identity_shape());
        let mut boxed_key = Layer::full(src(2));
        boxed_key.layer = pip.layer.clone();
        boxed_key.layer.x = 0.1;
        boxed_key.keying = Keying::Linear(identity_shape());
        let job = FrameJob {
            index: 0,
            width,
            height,
            interval: 0.02,
            parallel: false,
            drawings: vec![
                Drawing {
                    target: Target::Scene(0),
                    output: Some(1),
                    background: Some(BLACK10),
                    layers: vec![Layer::full(src(0)), boxed_key],
                    over: None,
                },
                Drawing {
                    target: Target::Output(0),
                    output: None,
                    background: Some(BLACK10),
                    layers: vec![Layer::full(src(0)), pip, luma, scene, key],
                    over: None,
                },
            ],
        };
        let n = v210::frame_bytes(width, height, false);
        let mut want = Grab(n, HashMap::new());
        CpuCompositor::new(1).render(&job, &sources, &mut want);
        let mut got = Grab(n, HashMap::new());
        let drawn = self.render(&job, &sources, &mut got);
        if drawn.iter().any(|d| !d.ok) {
            return Err("the test frame was not drawn".into());
        }
        let stride = v210::line_bytes(width);
        for (o, w) in &want.1 {
            let g = got
                .1
                .get(o)
                .ok_or("an output of the test frame is missing")?;
            for y in 0..height {
                for s in 0..2 * width {
                    let (a, b) = (
                        v210::sample(&w[y * stride..], s),
                        v210::sample(&g[y * stride..], s),
                    );
                    if (a as i32 - b as i32).abs() > 1 {
                        return Err(format!("the test frame differs from the CPU's: output {o}, row {y}, sample {s}: {b} instead of {a}"));
                    }
                }
            }
        }
        self.errors = 0;
        Ok(())
    }

    /// `len` bytes at `ptr` imported (kept while `mapped` lives and they
    /// are used): their key, or `None` when importing doesn't work here.
    fn import_cached(
        &mut self,
        ptr: *const u8,
        len: usize,
        mapped: Arc<dyn Any + Send + Sync>,
    ) -> Option<(usize, usize)> {
        if !self.import || !self.vk.can_import() {
            return None;
        }
        let key = (ptr as usize, len);
        let live = self.imports.get(&key).is_some_and(|im| {
            im.mapped
                .upgrade()
                .is_some_and(|m| Arc::ptr_eq(&m, &mapped))
        });
        if !live {
            if let Some(old) = self.imports.remove(&key) {
                self.vk.free(old.buf);
            }
            match self.vk.import(ptr, len) {
                Ok(buf) => {
                    self.imports.insert(
                        key,
                        Imported {
                            buf,
                            mapped: Arc::downgrade(&mapped),
                            used: self.frame,
                        },
                    );
                }
                Err(e) => {
                    self.import = false;
                    tracing::warn!("GPU: grains can't be imported ({e}): they are copied");
                    return None;
                }
            }
        }
        let im = self.imports.get_mut(&key)?;
        im.used = self.frame;
        Some(key)
    }

    /// Slot `i` with at least `size` bytes.
    fn slot(&mut self, i: usize, size: u64) -> Result<(), String> {
        while self.slots.len() <= i {
            self.slots.push(self.vk.buffer(size, Kind::Device)?);
        }
        if self.slots[i].size < size {
            let old = std::mem::replace(&mut self.slots[i], self.vk.buffer(size, Kind::Device)?);
            self.vk.free(old);
        }
        Ok(())
    }

    /// `buf` with at least `size` bytes.
    fn ensure(vk: &Vk, buf: &mut Option<Buf>, size: u64, kind: Kind) -> Result<(), String> {
        if buf.as_ref().is_none_or(|b| b.size < size) {
            if let Some(b) = buf.take() {
                vk.free(b);
            }
            // Room to grow without a new buffer every frame.
            *buf = Some(vk.buffer(size + size / 4, kind)?);
        }
        Ok(())
    }

    /// Draw `job`; the outputs' bytes are in the read-back buffer at the
    /// offsets returned.
    fn draw(
        &mut self,
        job: &FrameJob,
        sources: &dyn Sources,
        sink: &mut dyn OutputSink,
    ) -> Result<Vec<(usize, Out)>, String> {
        let (width, height) = (job.width, job.height);
        let frame_bytes = v210::frame_bytes(width, height, false) as u64;
        let mut ops: Vec<Op> = Vec::new();
        let mut params: Vec<u32> = Vec::new();

        // Host sources: stills kept on the GPU as they are (new ones go up
        // whole, once); inputs are uploaded after planning, only the rows
        // the drawings read (`need`).
        self.frame += 1;
        self.report = FlowReport::default();
        if let Some(f) = &mut self.flows {
            f.collect(&self.vk, self.frame);
        }
        let host = job.host_sources();
        let frames: Vec<Option<crate::compositor::render10::Source10>> =
            host.iter().map(|&at| sources.source(at)).collect();
        let mut from_of: HashMap<SrcRef, From> = HashMap::new();
        // Inputs by slot: where their bytes are, imported or not
        let mut inputs: Vec<(usize, *const u8, Option<(usize, usize)>)> = Vec::new();
        let mut keep: Vec<(ResidentKey, Arc<dyn Any + Send + Sync>, *const u8, usize)> = Vec::new();
        for (i, (&at, f)) in host.iter().zip(&frames).enumerate() {
            let Some(src) = f else { continue };
            let n = v210::frame_bytes(src.width, src.height, src.key.is_some());
            if let Some(owner) = sources.owner(at) {
                let base = Arc::as_ptr(&owner) as *const () as usize;
                let key = (
                    base,
                    if let SrcRef::Clip { frame, .. } = at {
                        frame + 1
                    } else {
                        0
                    },
                );
                if let Some(r) = self.resident.get_mut(&key) {
                    r.used = self.frame;
                } else {
                    keep.push((key, owner, src.data.as_ptr(), n));
                }
                from_of.insert(at, From::Resident(key));
                continue;
            }
            let import = match sources.importable(at) {
                Some((ptr, mapped)) => self.import_cached(ptr, n, mapped),
                None => None,
            };
            self.slot(i, n as u64)?;
            inputs.push((i, src.data.as_ptr(), import));
            from_of.insert(at, From::Slot(i));
        }
        // Per slot: the source rows read, and whether its key plane is
        let mut need: HashMap<usize, (Vec<bool>, bool)> = HashMap::new();
        // Stills not shown for a while, clip frames shown before, go.
        let now = self.frame;
        let gone: Vec<ResidentKey> = self
            .resident
            .iter()
            .filter(|(k, r)| now - r.used > if k.1 > 0 { KEEP_CLIP_FRAME } else { KEEP_STILL })
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            if let Some(r) = self.resident.remove(&k) {
                self.vk.free(r.buf);
            }
        }
        // Imports of closed readers, or not used for a while, go.
        let gone: Vec<(usize, usize)> = self
            .imports
            .iter()
            .filter(|(_, im)| im.mapped.strong_count() == 0 || now - im.used > KEEP_IMPORT)
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            if let Some(im) = self.imports.remove(&k) {
                self.vk.free(im.buf);
            }
        }
        let t0 = Instant::now();
        // Every frame a drawing makes or reads.
        let mut wanted: Vec<Target> = Vec::new();
        for d in &job.drawings {
            wanted.push(d.target);
            for l in d
                .layers
                .iter()
                .chain(d.over.iter().flat_map(|(_, t)| t.iter()))
            {
                match l.source.map(|s| s.at) {
                    Some(SrcRef::Scene(k)) => wanted.push(Target::Scene(k)),
                    Some(SrcRef::Me(m)) => wanted.push(Target::Me(m)),
                    _ => {}
                }
            }
        }
        for t in wanted {
            // New, or of another size (the house format is fixed in the
            // engine; tests change it): a zeroed frame.
            if self
                .targets
                .get(&t)
                .is_none_or(|b| b.size != frame_bytes.max(16))
            {
                let b = self.vk.buffer(frame_bytes, Kind::Device)?;
                if let Some(old) = self.targets.insert(t, b) {
                    self.vk.free(old);
                }
                if !ops.iter().any(|o| matches!(o, Op::Zero(z) if *z == t)) {
                    ops.push(Op::Zero(t));
                }
            }
        }

        let canvas_stride = (v210::line_bytes(width) / 4) as u32;
        let mut scratch_words = 0u64;
        let mut luts: Vec<(KeyShape, u32)> = Vec::new();
        let mut drawn: Vec<Target> = Vec::new();
        let mut outputs: Vec<(usize, Target, usize)> = Vec::new();
        for (di, d) in job.drawings.iter().enumerate() {
            let target = d.target;
            ops.push(Op::Drawing(di));
            let (layers, background) = match &d.over {
                Some((base, top)) if drawn.contains(base) => {
                    ops.push(Op::Copy {
                        from: *base,
                        to: target,
                    });
                    (top, None)
                }
                _ => (&d.layers, d.background),
            };
            // A host source that isn't there (any more) shows nothing.
            let layers: Vec<Layer<JobSrc>> = layers
                .iter()
                .map(|l| {
                    l.map_source(|s| (!s.at.is_host() || from_of.contains_key(&s.at)).then_some(*s))
                })
                .collect();
            let plan = Mixer10::plan(&layers, width, height);
            if let Some(bg) = background {
                for r in &plan.background {
                    if let Some(off) =
                        fill_params(&mut params, r, canvas_stride, width, height, bg, ONE)
                    {
                        ops.push(Op::Fill {
                            target,
                            off: off.0,
                            groups: off.1,
                        });
                    }
                }
            }
            for item in &plan.items {
                match item {
                    Item::Fill { rect, argb, alpha } => {
                        let a = (*alpha as u32 * ONE + 127) / 255;
                        if a == 0 {
                            continue;
                        }
                        if let Some(off) = fill_params(
                            &mut params,
                            rect,
                            canvas_stride,
                            width,
                            height,
                            argb_to_ycbcr10(*argb),
                            a,
                        ) {
                            ops.push(Op::Fill {
                                target,
                                off: off.0,
                                groups: off.1,
                            });
                        }
                    }
                    Item::Layer {
                        index,
                        picture,
                        visible,
                        opacity,
                    } => {
                        let l = &layers[*index];
                        let Some(src) = l.source else { continue };
                        let crop = crop_rect(&l.layer.crop, src.width as u32, src.height as u32);
                        let key = LayerKey10 {
                            width: src.width,
                            height: src.height,
                            crop,
                            size: (picture.width, picture.height),
                        };
                        let prep = self.prepared.entry((target, *index)).or_insert_with(|| {
                            Box::new(Prepared10::with_options(key.clone(), decimate()))
                        });
                        if prep.key != key {
                            **prep = Prepared10::with_options(key, decimate());
                        }
                        let from = match src.at {
                            SrcRef::Scene(k) => From::Target(Target::Scene(k)),
                            SrcRef::Me(m) => From::Target(Target::Me(m)),
                            at => from_of[&at],
                        };
                        let opacity = (*opacity as u32 * ONE + 127) / 255;
                        let mut lp = LayerParams::new(
                            l,
                            &src,
                            prep,
                            opacity,
                            width,
                            height,
                            canvas_stride,
                            &mut luts,
                            &mut params,
                        );
                        for r in visible {
                            let Some(rect) = lp.rect(r, picture, prep, width, height, &mut params)
                            else {
                                continue;
                            };
                            if let From::Slot(k) = from {
                                let (rows, key) = need
                                    .entry(k)
                                    .or_insert_with(|| (vec![false; src.height], false));
                                *key |= matches!(l.keying, Keying::Linear(_)) && src.has_key;
                                if let Some((y0, y1)) = span_y(r, height) {
                                    mark_rows(rows, prep, picture, y0, y1);
                                }
                            }
                            scratch_words = scratch_words.max(rect.scratch);
                            if let Some(groups) = rect.vgroups {
                                ops.push(Op::VPass {
                                    target,
                                    src: from,
                                    off: rect.off,
                                    groups,
                                });
                            }
                            ops.push(Op::Layer {
                                target,
                                src: from,
                                off: rect.off,
                                groups: rect.groups,
                            });
                        }
                        lp.done();
                    }
                }
            }
            drawn.push(target);
            match (target, d.output) {
                (Target::Output(o), _) | (_, Some(o)) => outputs.push((o, target, di)),
                _ => {}
            }
        }
        // Uploads: new stills whole; each input's rows that are read (and its
        // key plane's, if keyed), as runs of rows, imported or through the
        // staging buffer. An input no drawing reads is not uploaded.
        let mut staged: Vec<(*const u8, u64, u64)> = Vec::new();
        let mut total = 0u64;
        for (key, owner, ptr, n) in keep {
            let buf = self.vk.buffer(n as u64, Kind::Device)?;
            self.resident.insert(
                key,
                Resident {
                    buf,
                    _owner: owner,
                    used: self.frame,
                },
            );
            ops.push(Op::UploadResident {
                key,
                at: total,
                size: n as u64,
            });
            staged.push((ptr, total, n as u64));
            total += n as u64;
        }
        let mut uploaded = total;
        // Inputs whose flow's GPU copy holds their grain: drawn straight from
        // its slot (or, MIXER_GPU_FLOWS_DIRECT=0, their rows copied from it
        // into their slot buffer first), checked once the GPU is done; the
        // host upload kept ready in case the check fails (its staging copy
        // only then).
        let start = Instant::now();
        let direct = self.direct;
        let mut device: Vec<(usize, flows::InGrain, Vec<(u64, u64, u64)>, u64)> = Vec::new();
        let mut fallback: HashMap<usize, (Op, Vec<(*const u8, u64, u64)>)> = HashMap::new();
        let mut device_copied = 0u64;
        let input_of = |slot: usize| match host[slot] {
            SrcRef::Input(i) => i,
            _ => usize::MAX,
        };
        for (slot, ptr, import) in inputs {
            let (Some((rows, key)), Some(src)) = (need.get(&slot), frames[slot].as_ref()) else {
                continue;
            };
            let runs = row_runs(rows, src.width, src.height, src.key.is_some() && *key);
            if runs.is_empty() {
                continue;
            }
            let bytes = runs.iter().map(|r| r.1).sum::<u64>();
            let flow_grain = self
                .flows
                .as_ref()
                .and_then(|_| sources.flow_grain(host[slot]));
            let frame_len = v210::frame_bytes(src.width, src.height, src.key.is_some()) as u64;
            let found = match (&mut self.flows, &flow_grain) {
                (Some(f), Some(g)) => f.input(&self.vk, self.frame, g, frame_len, start),
                _ => flows::Lookup::default(),
            };
            match found.native {
                Some(true) => self.report.inputs_native.push(input_of(slot)),
                Some(false) => self.report.inputs_agent.push(input_of(slot)),
                None => {}
            }
            if found.unwaited {
                self.report.inputs_unwaited.push(input_of(slot));
            }
            if found.dropped {
                self.report.inputs_dropped.push(input_of(slot));
            }
            let mut deferred = Vec::new();
            let upload = match import {
                Some(k) => Op::Import {
                    key: k,
                    slot,
                    regions: runs.iter().map(|&(off, len)| (off, off, len)).collect(),
                },
                None => {
                    let mut regions = Vec::with_capacity(runs.len());
                    for &(off, len) in &runs {
                        // SAFETY: inside the source frame.
                        deferred.push((unsafe { ptr.add(off as usize) }, total, len));
                        regions.push((total, off, len));
                        total += len;
                    }
                    Op::Upload { slot, regions }
                }
            };
            match found.grain {
                Some(g) => {
                    let regions = runs
                        .iter()
                        .map(|&(off, len)| (g.offset + off, off, len))
                        .collect();
                    device.push((slot, g, regions, bytes));
                    fallback.insert(slot, (upload, deferred));
                    device_copied += bytes;
                }
                None => {
                    if flow_grain.is_some() && !found.dropped {
                        self.report.inputs_fallback.push(input_of(slot));
                    }
                    self.report.inputs_host.push(input_of(slot));
                    staged.extend(deferred);
                    ops.push(upload);
                    uploaded += bytes;
                }
            }
        }
        // A slot found for an input whose copy another input of the same flow
        // imported again since (a new filler) is of memory that is gone: from
        // host memory.
        if let Some(f) = &self.flows {
            device.retain(|(slot, g, _, bytes)| {
                if f.current(g) {
                    return true;
                }
                let (op, deferred) = fallback.remove(slot).expect("a fallback");
                staged.extend(deferred);
                ops.push(op);
                let i = input_of(*slot);
                self.report.inputs_host.push(i);
                self.report.inputs_fallback.push(i);
                uploaded += bytes;
                device_copied -= bytes;
                false
            });
        }
        // Drawn from the slots: where each input's frame is (its ring, the
        // slot's offset).
        let mut rings: HashMap<usize, ((std::path::PathBuf, uuid::Uuid), u64)> = HashMap::new();
        if direct {
            for (slot, g, _, _) in &device {
                rings.insert(*slot, (g.key.clone(), g.offset));
            }
        }
        let t1 = Instant::now();
        Self::ensure(&self.vk, &mut self.staging, total, Kind::Upload)?;
        let staging_ptr = self.staging.as_ref().unwrap().ptr;
        // SAFETY: the staging buffer has `total` bytes, mapped.
        Copies(
            staged
                .iter()
                .map(|&(p, at, n)| (p, unsafe { staging_ptr.add(at as usize) }, n as usize))
                .collect(),
        )
        .run(&self.pool);
        self.times.stage_in = t1.elapsed().as_secs_f64() * 1e3;

        // Outputs: straight into their grains where the sink opens them and
        // they can be imported; else through the read-back buffer.
        let mut result = Vec::new();
        let mut at = 0u64;
        self.opened.clear();
        let mut published: Vec<(usize, flows::OutGrain)> = Vec::new();
        for &(ref o, ref t, drawing) in &outputs {
            // Its GPU copy too; its host grain unless that is wanted by no
            // one (MIXER_GPU_FLOWS_HOST=on-demand).
            let mut host_wanted = true;
            if let (Some(f), Some(of)) = (&mut self.flows, sink.flow(*o)) {
                let size = frame_bytes.min(of.grain_size as u64);
                if let Some(g) = f.output(&self.vk, self.frame, &of, job.index, size) {
                    host_wanted = f.host_wanted(&of.flow) || sink.host_needed(*o);
                    ops.push(Op::ToRing {
                        target: *t,
                        flow: g.flow,
                        offset: g.offset,
                        size,
                        drawing,
                    });
                    published.push((*o, g));
                }
            }
            if !host_wanted {
                result.push((*o, Out::Skip));
                continue;
            }
            let how = match sink.open(*o) {
                Ok(g) => {
                    self.opened.push(*o);
                    let n = g.len.min(frame_bytes as usize);
                    match self.import_cached(g.ptr, n, g.mapped) {
                        Some(key) => {
                            ops.push(Op::ReadbackTo {
                                target: *t,
                                key,
                                size: n as u64,
                                drawing,
                            });
                            Out::Direct
                        }
                        None => {
                            ops.push(Op::Readback {
                                target: *t,
                                at,
                                drawing,
                            });
                            at += frame_bytes;
                            Out::Fill {
                                at: at - frame_bytes,
                                ptr: g.ptr,
                                len: n,
                            }
                        }
                    }
                }
                Err(_) => {
                    ops.push(Op::Readback {
                        target: *t,
                        at,
                        drawing,
                    });
                    at += frame_bytes;
                    Out::Write {
                        at: at - frame_bytes,
                    }
                }
            };
            result.push((*o, how));
        }

        // Buffers, parameters, commands.
        Self::ensure(&self.vk, &mut self.readback, at.max(16), Kind::Readback)?;
        Self::ensure(
            &self.vk,
            &mut self.params,
            params.len() as u64 * 4,
            Kind::Upload,
        )?;
        Self::ensure(&self.vk, &mut self.scratch, scratch_words * 4, Kind::Device)?;
        let (staging, readback, pbuf, scratch) = (
            self.staging.as_ref().unwrap(),
            self.readback.as_ref().unwrap(),
            self.params.as_ref().unwrap(),
            self.scratch.as_ref().unwrap(),
        );
        // SAFETY: the parameters buffer has room for them, mapped.
        unsafe {
            std::ptr::copy_nonoverlapping(params.as_ptr() as *const u8, pbuf.ptr, params.len() * 4)
        };
        let GpuCompositor {
            vk,
            slots,
            resident,
            imports,
            targets,
            times,
            flows,
            report,
            pool,
            ..
        } = self;
        vk.frame()?;

        // Each drawing's ops, its downloads, and the inputs it reads.
        let n_drawings = job.drawings.len();
        let mut per: Vec<Vec<&Op>> = vec![Vec::new(); n_drawings];
        let mut downs: Vec<Vec<&Op>> = vec![Vec::new(); n_drawings];
        let mut first_use: HashMap<usize, usize> = HashMap::new();
        let mut current = None;
        for op in &ops {
            match op {
                Op::Drawing(i) => current = Some(*i),
                Op::Readback { drawing, .. }
                | Op::ReadbackTo { drawing, .. }
                | Op::ToRing { drawing, .. } => downs[*drawing].push(op),
                Op::Copy { .. } | Op::Fill { .. } | Op::VPass { .. } | Op::Layer { .. } => {
                    let i = current.expect("an op of a drawing");
                    if let Op::VPass {
                        src: From::Slot(k), ..
                    }
                    | Op::Layer {
                        src: From::Slot(k), ..
                    } = op
                    {
                        first_use.entry(*k).or_insert(i);
                    }
                    per[i].push(op);
                }
                _ => {}
            }
        }

        // Uploads: frames made new and stills first, then each input in the
        // order the drawings need them, each signalling the upload queue.
        vk.open(Q::Up)?;
        vk.stamp(0);
        for op in &ops {
            match op {
                Op::Zero(t) => vk.zero(&targets[t]),
                Op::UploadResident { key, at, size } => {
                    vk.copy(staging, *at, &resident[key].buf, 0, *size)
                }
                _ => {}
            }
        }
        let base = vk.submit(&[])?;
        // Copied into the inputs' slots first (MIXER_GPU_FLOWS_DIRECT=0;
        // device to device, quick).
        let copied = if device.is_empty() || direct {
            None
        } else {
            let f = flows.as_ref().expect("GPU copies");
            vk.open(Q::Up)?;
            for (slot, g, regions, _) in &device {
                if let Some(ring) = f.ring(&g.key) {
                    vk.copy_regions(ring, &slots[*slot], regions);
                }
            }
            Some(vk.submit(&[])?)
        };
        let mut inputs: Vec<&Op> = ops
            .iter()
            .filter(|o| matches!(o, Op::Upload { .. } | Op::Import { .. }))
            .collect();
        let slot_of = |o: &Op| match o {
            Op::Upload { slot, .. } | Op::Import { slot, .. } => *slot,
            _ => usize::MAX,
        };
        inputs.sort_by_key(|o| first_use.get(&slot_of(o)).copied().unwrap_or(usize::MAX));
        let mut ready: HashMap<usize, u64> = HashMap::new();
        let upload = |vk: &mut Vk, op: &Op| -> Result<u64, String> {
            vk.open(Q::Up)?;
            match op {
                Op::Upload { slot, regions } => vk.copy_regions(staging, &slots[*slot], regions),
                Op::Import { key, slot, regions } => {
                    vk.copy_regions(&imports[key].buf, &slots[*slot], regions)
                }
                _ => {}
            }
            vk.submit(&[])
        };
        for op in &inputs {
            ready.insert(slot_of(op), upload(vk, op)?);
        }
        // Copied: nothing is drawn from a copy that was not checked. Once the
        // copies are done, each slot must still hold its grain (else the
        // filler overwrote or left it meanwhile, and the input goes up from
        // host memory as without a copy).
        let mut checked = Vec::new();
        if let Some(value) = copied {
            vk.wait_for(Q::Up, value, 1_000_000_000)?;
            let f = flows.as_ref().expect("GPU copies");
            for (slot, g, _, _) in &device {
                checked.push((*slot, f.check(g)));
                ready.insert(*slot, value);
            }
            for &(slot, ok) in &checked {
                if !ok {
                    let (op, deferred) = fallback.remove(&slot).expect("a fallback");
                    let sp = staging.ptr;
                    // SAFETY: regions of the staging buffer reserved for it.
                    Copies(
                        deferred
                            .iter()
                            .map(|&(p, at, n)| (p, unsafe { sp.add(at as usize) }, n as usize))
                            .collect(),
                    )
                    .run(pool);
                    ready.insert(slot, upload(vk, &op)?);
                }
            }
        }
        vk.open(Q::Up)?;
        vk.stamp(1);
        vk.submit(&[])?;

        // Drawings, each when its inputs are there; its outputs go down as
        // soon as it is drawn. Drawn from the slots of GPU copies directly,
        // they are checked after the GPU is done and drawn again (`stamps`
        // false) with the inputs whose slot changed from host memory.
        let record = |vk: &mut Vk,
                      rings: &HashMap<usize, ((std::path::PathBuf, uuid::Uuid), u64)>,
                      ready: &HashMap<usize, u64>,
                      stamps: bool|
         -> Result<(), String> {
            let buf_of = |f: From| -> (&Buf, u64) {
                match f {
                    From::Slot(i) => match rings.get(&i) {
                        Some((key, offset)) => (
                            flows
                                .as_ref()
                                .and_then(|f| f.ring(key))
                                .expect("an imported copy"),
                            *offset,
                        ),
                        None => (&slots[i], 0),
                    },
                    From::Resident(k) => (&resident[&k].buf, 0),
                    From::Target(t) => (&targets[&t], 0),
                }
            };
            let mut downloads = false;
            for i in 0..n_drawings {
                let need = per[i]
                    .iter()
                    .filter_map(|op| match op {
                        Op::VPass {
                            src: From::Slot(k), ..
                        }
                        | Op::Layer {
                            src: From::Slot(k), ..
                        } => ready.get(k).copied(),
                        _ => None,
                    })
                    .fold(base, u64::max);
                vk.open(Q::Draw)?;
                for op in &per[i] {
                    match op {
                        Op::Copy { from, to } => {
                            vk.copy(&targets[from], 0, &targets[to], 0, frame_bytes)
                        }
                        Op::Fill {
                            target,
                            off,
                            groups,
                        } => vk.dispatch(
                            vk.pipelines.fill,
                            [(&targets[target], 0), (pbuf, 0), (pbuf, 0), (scratch, 0)],
                            *off,
                            *groups,
                        ),
                        Op::VPass {
                            target,
                            src,
                            off,
                            groups,
                        } => vk.dispatch(
                            vk.pipelines.vpass,
                            [(&targets[target], 0), buf_of(*src), (pbuf, 0), (scratch, 0)],
                            *off,
                            *groups,
                        ),
                        Op::Layer {
                            target,
                            src,
                            off,
                            groups,
                        } => vk.dispatch(
                            vk.pipelines.layer,
                            [(&targets[target], 0), buf_of(*src), (pbuf, 0), (scratch, 0)],
                            *off,
                            *groups,
                        ),
                        _ => {}
                    }
                    vk.barrier();
                }
                if stamps && i + 1 == n_drawings {
                    vk.stamp(2);
                }
                let drawn = vk.submit(&[(Q::Up, need)])?;
                if !downs[i].is_empty() {
                    vk.open(Q::Down)?;
                    for op in &downs[i] {
                        match op {
                            Op::Readback { target, at, .. } => {
                                vk.copy(&targets[target], 0, readback, *at, frame_bytes)
                            }
                            Op::ReadbackTo {
                                target, key, size, ..
                            } => vk.copy(&targets[target], 0, &imports[key].buf, 0, *size),
                            Op::ToRing {
                                target,
                                flow,
                                offset,
                                size,
                                ..
                            } => vk.copy(
                                &targets[target],
                                0,
                                flows
                                    .as_ref()
                                    .and_then(|f| f.out_ring(flow))
                                    .expect("an output's copy"),
                                *offset,
                                *size,
                            ),
                            _ => {}
                        }
                    }
                    // Visible to the host (the grains, the read-back buffer).
                    vk.barrier();
                    downloads = true;
                    vk.submit(&[(Q::Draw, drawn)])?;
                }
            }
            // The last download marks the end (or the drawing, without one).
            if downloads && stamps {
                vk.open(Q::Down)?;
                vk.stamp(3);
                let last = vk.value(Q::Draw);
                vk.submit(&[(Q::Draw, last)])?;
            }
            Ok(())
        };
        record(vk, &rings, &ready, true)?;
        times.record = t0.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        vk.wait()?;
        let st = vk.stamps();
        // Drawn from the slots: each must still hold its grain now that the
        // GPU is done with it, else everything is drawn again with those
        // inputs from host memory (before anything is committed); the slots
        // drawn from again are checked again, and a third time every input
        // is from host memory.
        if direct && !device.is_empty() {
            let f = flows.as_ref().expect("GPU copies");
            for pass in 1.. {
                let gone: Vec<usize> = device
                    .iter()
                    .filter(|(slot, g, _, _)| rings.contains_key(slot) && (pass > 2 || !f.check(g)))
                    .map(|d| d.0)
                    .collect();
                if gone.is_empty() {
                    break;
                }
                for slot in gone {
                    rings.remove(&slot);
                    let (op, deferred) = fallback.remove(&slot).expect("a fallback");
                    let sp = staging.ptr;
                    // SAFETY: regions of the staging buffer reserved for it.
                    Copies(
                        deferred
                            .iter()
                            .map(|&(p, at, n)| (p, unsafe { sp.add(at as usize) }, n as usize))
                            .collect(),
                    )
                    .run(pool);
                    ready.insert(slot, upload(vk, &op)?);
                }
                report.redrawn = true;
                record(vk, &rings, &ready, false)?;
                vk.wait()?;
            }
            checked = device
                .iter()
                .map(|(slot, _, _, _)| (*slot, rings.contains_key(slot)))
                .collect();
        }
        for &(slot, ok) in &checked {
            let i = input_of(slot);
            let bytes = device.iter().find(|d| d.0 == slot).map_or(0, |d| d.3);
            if ok {
                report.inputs_gpu.push(i);
            } else {
                report.inputs_host.push(i);
                report.inputs_fallback.push(i);
                uploaded += bytes;
                device_copied -= bytes;
            }
        }
        times.wait = t2.elapsed().as_secs_f64() * 1e3;
        times.upload = st[1];
        times.draw = st[2];
        times.download = st[3];
        times.uploaded = uploaded;
        // The outputs' GPU copies are written: published.
        if let Some(f) = flows.as_mut() {
            for (o, g) in &published {
                if f.commit(g) {
                    report.outputs_gpu.push(*o);
                }
            }
        }
        report.gpu_ms = [st[1], st[2], st[3]];
        report.uploaded = uploaded;
        report.device_copied = device_copied;
        Ok(result)
    }
}

/// A test frame: gradients with noise; with a key, a soft-edged lower third.
fn test_frame(width: usize, height: usize, seed: u32, with_key: bool) -> Vec<u8> {
    let mut bytes = vec![0u8; v210::frame_bytes(width, height, with_key)];
    let stride = v210::line_bytes(width);
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
    let mut row = vec![0u16; 2 * width];
    for y in 0..height {
        for (s, v) in row.iter_mut().enumerate() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (64 + ((s / 2 * 3 + y * 5 + seed as usize * 101) % 820) as u32 + (x % 56)) as u16;
        }
        v210::pack(&mut bytes[y * stride..(y + 1) * stride], 0, &row);
    }
    if with_key {
        let ks = v210::key_line_bytes(width);
        let base = stride * height;
        for y in 0..height {
            let r = &mut bytes[base + y * ks..base + (y + 1) * ks];
            let band = (y * 8 / height.max(1)) as u16;
            for xx in 0..width {
                let edge = (xx * 876 / width.max(1)) as u16;
                v210::set_sample(
                    r,
                    xx,
                    if band >= 6 {
                        940
                    } else if band == 5 {
                        64 + edge
                    } else {
                        64
                    },
                );
            }
        }
    }
    bytes
}

/// Mark the source rows a layer reads for canvas rows `y0..y1` of its
/// picture (as the kernels read them: unscaled one row per row; scaled the
/// rows of the vertical table with a weight, every `vstep`-th when strong
/// downscales are decimated).
fn mark_rows(rows: &mut [bool], prep: &Prepared10, picture: &PixelRect, y0: usize, y1: usize) {
    let h = rows.len();
    if h == 0 {
        return;
    }
    for y in y0..y1 {
        let j = y as i64 - picture.y as i64;
        if j < 0 {
            continue;
        }
        let j = j as usize;
        if prep.unscaled {
            let sy = prep.key.crop.1 as usize + j;
            if sy < h {
                rows[sy] = true;
            }
            continue;
        }
        let t = &prep.y;
        if j >= t.len {
            continue;
        }
        let start = t.start[j] as usize;
        for (k, &w) in t.weights(j).iter().enumerate() {
            if w != 0 {
                rows[((start + k) * prep.vstep + prep.phase).min(h - 1)] = true;
            }
        }
    }
}

/// The byte ranges `(offset, length)` of a v210 frame (`width × height`)
/// holding the marked rows, runs of rows merged; with `key`, those of the
/// key plane after the fill too.
fn row_runs(rows: &[bool], width: usize, height: usize, key: bool) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let stride = v210::line_bytes(width) as u64;
    let kstride = v210::key_line_bytes(width) as u64;
    let key_base = stride * height as u64;
    let mut y = 0;
    while y < rows.len() {
        if !rows[y] {
            y += 1;
            continue;
        }
        let y0 = y;
        while y < rows.len() && rows[y] {
            y += 1;
        }
        let n = (y - y0) as u64;
        out.push((y0 as u64 * stride, n * stride));
        if key {
            out.push((key_base + y0 as u64 * kstride, n * kstride));
        }
    }
    out
}

/// A fill over `r` (all its rows): its parameters' offset and groups.
fn fill_params(
    params: &mut Vec<u32>,
    r: &PixelRect,
    canvas_stride: u32,
    width: usize,
    height: usize,
    c: [u16; 3],
    a: u32,
) -> Option<(u32, (u32, u32))> {
    let (x0, x1) = span_x(r, width)?;
    let (y0, y1) = span_y(r, height)?;
    let off = params.len() as u32;
    let mut b = [0u32; p::LEN];
    let words = words_of(x0, x1, &mut b);
    b[p::CANVAS_STRIDE] = canvas_stride;
    b[p::Y0] = y0 as u32;
    b[p::ROWS] = (y1 - y0) as u32;
    b[p::COLOR_Y] = c[0] as u32;
    b[p::COLOR_CB] = c[1] as u32;
    b[p::COLOR_CR] = c[2] as u32;
    b[p::COLOR_A] = a;
    params.extend_from_slice(&b);
    Some((off, (words.div_ceil(GROUP), (y1 - y0) as u32)))
}

/// Pixels `x0..x1` of a rectangle's rows: even, inside the canvas
/// (render10's `span`).
fn span_x(r: &PixelRect, width: usize) -> Option<(usize, usize)> {
    if r.is_empty() {
        return None;
    }
    let w = (width & !1) as i32;
    let x0 = (r.x.clamp(0, w) & !1) as usize;
    let x1 = (((r.x + r.width).clamp(0, w) + 1) & !1).min(w) as usize;
    (x0 < x1).then_some((x0, x1))
}

fn span_y(r: &PixelRect, height: usize) -> Option<(usize, usize)> {
    let y0 = r.y.max(0) as usize;
    let y1 = (r.y + r.height).clamp(0, height as i32) as usize;
    (y0 < y1).then_some((y0, y1))
}

/// The words of samples `2·x0..2·x1` into `b`; their number.
fn words_of(x0: usize, x1: usize, b: &mut [u32; p::LEN]) -> u32 {
    let (s0, s1) = (2 * x0, 2 * x1);
    let (w0, w1) = (s0 / 3, s1.div_ceil(3));
    b[p::W0] = w0 as u32;
    b[p::WORDS] = (w1 - w0) as u32;
    b[p::S0] = s0 as u32;
    b[p::S1] = s1 as u32;
    (w1 - w0) as u32
}

/// A table in the kernels' form: `start` per output, `taps` weights each.
fn put_htab(params: &mut Vec<u32>, t: &HTab) -> (u32, u32, u32) {
    let start = params.len() as u32;
    params.extend(t.start[..t.len].iter().map(|&s| s as u32));
    let w = params.len() as u32;
    let stride = t.len + 8;
    let taps = 2 * t.pairs;
    for j in 0..t.len {
        for pr in 0..t.pairs {
            let v = t.weights[pr * stride + j];
            params.push((v & 0xFFFF) as u32);
            params.push(((v >> 16) & 0xFFFF) as u32);
        }
    }
    (start, w, taps as u32)
}

/// The parameters of one layer item, shared by its rectangles.
struct LayerParams {
    base: [u32; p::LEN],
    scaled: bool,
    key_plane: bool,
}

/// One rectangle of a layer.
struct RectParams {
    off: u32,
    groups: (u32, u32),
    vgroups: Option<(u32, u32)>,
    scratch: u64,
}

impl LayerParams {
    #[allow(clippy::too_many_arguments)]
    fn new(
        l: &Layer<JobSrc>,
        src: &JobSrc,
        prep: &Prepared10,
        opacity: u32,
        width: usize,
        height: usize,
        canvas_stride: u32,
        luts: &mut Vec<(KeyShape, u32)>,
        params: &mut Vec<u32>,
    ) -> LayerParams {
        let scaled = !prep.unscaled;
        let has_key = src.has_key;
        // As render10's draw_span: a premultiplied source keyed with its
        // key, or a straight one keyed with its key as it is and scaled.
        let premultiplied = match &l.keying {
            Keying::Linear(_) if has_key && src.premultiplied => true,
            Keying::Linear(shape) if has_key && scaled => *shape == identity_shape(),
            _ => false,
        };
        let plain = matches!(l.keying, Keying::None) && l.mask.is_none();
        let (keying, shape) = match &l.keying {
            Keying::None => (0, None),
            Keying::Luma(s) => (1, Some(*s)),
            Keying::Linear(s) if has_key => {
                (2, Some(if premultiplied { identity_shape() } else { *s }))
            }
            Keying::Linear(_) => (0, None),
        };
        let mut b = [0u32; p::LEN];
        b[p::CANVAS_STRIDE] = canvas_stride;
        b[p::SRC_STRIDE] = (v210::line_bytes(src.width) / 4) as u32;
        b[p::KEY_OFF] = (v210::line_bytes(src.width) * src.height / 4) as u32;
        b[p::KEY_STRIDE] = (v210::key_line_bytes(src.width) / 4) as u32;
        b[p::SRC_W] = src.width as u32;
        b[p::SRC_H] = src.height as u32;
        b[p::CROP_X0] = prep.key.crop.0;
        b[p::CROP_Y0] = prep.key.crop.1;
        b[p::OPACITY] = opacity;
        b[p::CANVAS_W] = width as u32;
        b[p::CANVAS_H] = height as u32;
        let key_plane = scaled && matches!(l.keying, Keying::Linear(_)) && has_key;
        let mut flags = (keying << 2)
            | if premultiplied {
                if l.mask.is_some() {
                    2 << 4
                } else {
                    1 << 4
                }
            } else {
                0
            };
        if scaled {
            flags |= p::F_SCALED;
        }
        if plain {
            flags |= p::F_PLAIN;
        }
        if key_plane {
            flags |= p::F_KEY_PLANE;
            if premultiplied && !src.premultiplied {
                flags |= p::F_PREMULTIPLY;
            }
        }
        if let Some(m) = &l.mask {
            flags |= p::F_MASK;
            if m.reverse {
                flags |= p::F_REVERSE;
            }
            b[p::MASK_PATTERN] = WipePattern::ALL
                .iter()
                .position(|x| *x == m.pattern)
                .unwrap_or(0) as u32;
            b[p::MASK_PROGRESS] = m.progress.to_bits();
            b[p::MASK_SOFT] = m.soft.to_bits();
        }
        if let Some(shape) = shape {
            b[p::LUT] = match luts.iter().find(|(s, _)| *s == shape) {
                Some((_, off)) => *off,
                None => {
                    let off = params.len() as u32;
                    params.extend(shape.table().iter().map(|&v| v as u32));
                    luts.push((shape, off));
                    off
                }
            };
        }
        if scaled {
            let (s, w, taps) = put_htab(params, &prep.luma_x);
            b[p::LT_START] = s;
            b[p::LT_W] = w;
            b[p::LT_TAPS] = taps;
            let (s, w, taps) = put_htab(params, &prep.chroma_x);
            b[p::CT_START] = s;
            b[p::CT_W] = w;
            b[p::CT_TAPS] = taps;
            let y = &prep.y;
            b[p::Y_START] = params.len() as u32;
            params.extend(y.start.iter().copied());
            b[p::Y_W] = params.len() as u32;
            params.extend(y.weight.iter().map(|&v| v as u32));
            b[p::Y_TAPS] = y.taps as u32;
            b[p::V_SCALE] = (32.0 / y.total.max(1) as f32).to_bits();
            b[p::VSTEP] = prep.vstep as u32;
            b[p::PHASE] = prep.phase as u32;
            b[p::H_INV] = prep.luma_x.inv.to_bits();
            b[p::H_INV_C] = prep.chroma_x.inv.to_bits();
            if let Some((kx, ky)) = prep.boxed {
                flags |= p::F_BOXED;
                let div = (kx * ky) as u32;
                b[p::HBOX_DIV] = div;
                if matches!(kx, 1 | 2 | 4 | 8) {
                    b[p::HBOX_K] = kx as u32;
                    b[p::HBOX_M] = hbox_mul(div) as u32;
                } else {
                    let inv = (1.0 / div as f32).to_bits();
                    b[p::H_INV] = inv;
                    b[p::H_INV_C] = inv;
                }
            }
        }
        b[p::FLAGS] = flags;
        LayerParams {
            base: b,
            scaled,
            key_plane,
        }
    }

    /// The parameters of the visible rectangle `r`.
    fn rect(
        &mut self,
        r: &PixelRect,
        picture: &PixelRect,
        prep: &Prepared10,
        width: usize,
        height: usize,
        params: &mut Vec<u32>,
    ) -> Option<RectParams> {
        let (x0, x1) = span_x(r, width)?;
        let (y0, y1) = span_y(r, height)?;
        let mut b = self.base;
        let words = words_of(x0, x1, &mut b);
        let rows = (y1 - y0) as u32;
        b[p::Y0] = y0 as u32;
        b[p::ROWS] = rows;
        b[p::PIC_X] = picture.x as u32;
        b[p::PIC_Y] = picture.y as u32;
        let mut vgroups = None;
        let mut scratch = 0u64;
        if self.scaled {
            let (lt, ct) = (&prep.luma_x, &prep.chroma_x);
            let ox0 = (x0 as i64 - picture.x as i64) as usize;
            let ox1 = ox0 + (x1 - x0);
            if ox1 > lt.len {
                return None;
            }
            let j0 = (y0 as i64 - picture.y as i64) as usize;
            if j0 + rows as usize > prep.y.len {
                return None;
            }
            let base_l = lt.start[ox0] as usize;
            let wl = lt.start[ox1 - 1] as usize + 2 * lt.pairs - base_l;
            let (oc0, oc1) = (ox0 / 2, ox1.div_ceil(2).min(ct.len));
            let base_c = ct.start[oc0] as usize;
            let wc = if oc1 > oc0 {
                ct.start[oc1 - 1] as usize + 2 * ct.pairs - base_c
            } else {
                0
            };
            b[p::J0] = j0 as u32;
            b[p::BASE_L] = base_l as u32;
            b[p::WL] = wl as u32;
            b[p::BASE_C] = base_c as u32;
            b[p::WC] = wc as u32;
            let (wl, wc, rows64) = (wl as u64, wc as u64, rows as u64);
            b[p::PLANE_Y] = 0;
            let mut at = rows64 * wl;
            b[p::PLANE_K] = at as u32;
            if self.key_plane {
                at += rows64 * wl;
            }
            b[p::PLANE_CB] = at as u32;
            at += rows64 * wc;
            b[p::PLANE_CR] = at as u32;
            at += rows64 * wc;
            scratch = at;
            vgroups = Some(((wl.max(wc) as u32).div_ceil(GROUP), rows));
        }
        let off = params.len() as u32;
        params.extend_from_slice(&b);
        Some(RectParams {
            off,
            groups: (words.div_ceil(GROUP), rows),
            vgroups,
            scratch,
        })
    }

    fn done(self) {}
}

impl Compositor for GpuCompositor {
    fn name(&self) -> &'static str {
        "gpu"
    }

    fn failed(&self) -> bool {
        self.errors > 0
    }

    fn gpu_flows(&self) -> bool {
        self.flows.is_some()
    }

    fn report(&self) -> Option<FlowReport> {
        Some(self.report.clone())
    }

    fn render(
        &mut self,
        job: &FrameJob,
        sources: &dyn Sources,
        sink: &mut dyn OutputSink,
    ) -> Vec<OutputDrawn> {
        let started = Instant::now();
        let outputs: Vec<usize> = job
            .drawings
            .iter()
            .filter_map(|d| match (d.target, d.output) {
                (Target::Output(o), _) | (_, Some(o)) => Some(o),
                _ => None,
            })
            .collect();
        match self.draw(job, sources, sink) {
            Ok(list) => {
                let seconds = started.elapsed().as_secs_f64();
                let rb = self.readback.as_ref().expect("read-back buffer");
                let n = v210::frame_bytes(job.width, job.height, false);
                let t0 = Instant::now();
                let pool = &self.pool;
                let drawn = list
                    .into_iter()
                    .map(|(o, how)| {
                        // SAFETY (read-back): the buffer holds the frame at
                        // `at`; the GPU finished writing it (fence).
                        let frame = |at: u64| unsafe {
                            std::slice::from_raw_parts(rb.ptr.add(at as usize), n)
                        };
                        let ok = match how {
                            Out::Direct => sink.commit(o).is_ok(),
                            Out::Fill { at, ptr, len } => {
                                Copies(vec![(frame(at).as_ptr(), ptr, len)]).run(pool);
                                sink.commit(o).is_ok()
                            }
                            Out::Write { at } => {
                                let f = frame(at);
                                sink.write(o, &mut |p| {
                                    let m = p.len().min(f.len());
                                    Copies(vec![(f.as_ptr(), p.as_mut_ptr(), m)]).run(pool);
                                })
                                .is_ok()
                            }
                            Out::Skip => {
                                let ok = sink.skip(o).is_ok();
                                if ok {
                                    self.report.outputs_skipped.push(o);
                                }
                                ok
                            }
                        };
                        OutputDrawn {
                            output: o,
                            seconds,
                            parallel: false,
                            ok,
                        }
                    })
                    .collect();
                self.opened.clear();
                self.times.stage_out = t0.elapsed().as_secs_f64() * 1e3;
                drawn
            }
            Err(e) => {
                for o in self.opened.drain(..) {
                    sink.cancel(o);
                }
                self.errors += 1;
                if self.errors == 1 || self.errors % 250 == 0 {
                    tracing::error!("GPU frame {}: {e} ({} so far)", job.index, self.errors);
                }
                outputs
                    .into_iter()
                    .map(|o| OutputDrawn {
                        output: o,
                        seconds: 0.0,
                        parallel: false,
                        ok: false,
                    })
                    .collect()
            }
        }
    }

    fn outputs_changed(&mut self) {
        let gone: Vec<Target> = self
            .targets
            .keys()
            .filter(|t| matches!(t, Target::Output(_)))
            .copied()
            .collect();
        for t in gone {
            if let Some(b) = self.targets.remove(&t) {
                self.vk.free(b);
            }
        }
        self.prepared
            .retain(|(t, _), _| !matches!(t, Target::Output(_)));
    }
}

impl Drop for GpuCompositor {
    fn drop(&mut self) {
        let _ = self.vk.wait();
        if let Some(mut f) = self.flows.take() {
            f.close(&self.vk);
        }
        let bufs: Vec<Buf> = self
            .targets
            .drain()
            .map(|(_, b)| b)
            .chain(self.slots.drain(..))
            .chain(self.resident.drain().map(|(_, r)| r.buf))
            .chain(self.imports.drain().map(|(_, im)| im.buf))
            .chain(
                [
                    self.staging.take(),
                    self.readback.take(),
                    self.params.take(),
                    self.scratch.take(),
                ]
                .into_iter()
                .flatten(),
            )
            .collect();
        for b in bufs {
            self.vk.free(b);
        }
    }
}
