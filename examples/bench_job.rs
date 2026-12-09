//! The show of `bench_frame` as one frame job, drawn end to end by a
//! compositor backend: the CPU's on n threads, or the GPU's (feature `gpu`)
//! with its uploads and downloads. ms per frame, from the job to the
//! outputs' grains written.
//!
//! ```sh
//! cargo run --release --example bench_job -- 200 1080 cpu 4
//! cargo run --release --features gpu --example bench_job -- 200 2160 gpu
//! BENCH_INPUTS=8 GPU_FLOWS=1 cargo run --release --features gpu --example bench_job -- 200 1080 gpu
//! ```
//!
//! `BENCH_INPUTS=n` (default 16): the show's 16 input layers read `n`
//! different inputs (the last two v210a). `GPU_FLOWS=1` (GPU, needs
//! libmxl-gpu and libcuda): every input is also a GPU copy (a ring of 8
//! slots in VRAM, filled once through CUDA, one grain committed per frame),
//! and the GPU takes the inputs from there (docs/gpu-backend.md §13).

use std::time::Instant;

use lm_mxl_mixer::compositor::config::{BorderPosition, CompositionLayer, LayerBorder, LayerFit};
use lm_mxl_mixer::compositor::cpu::CpuCompositor;
use lm_mxl_mixer::compositor::job::{
    Compositor, Drawing, FrameJob, JobSrc, OutputSink, Sources, SrcRef, Target,
};
use lm_mxl_mixer::compositor::kernels10::{KeyShape, BLACK10};
use lm_mxl_mixer::compositor::mixer10::Layer;
use lm_mxl_mixer::compositor::render10::{Keying, Source10, WipeMask, WipePattern};
use lm_mxl_mixer::compositor::v210;

/// As bench_frame's: gradients with noise; with a key, a lower third (`bug`:
/// a small box top right).
fn frame(w: usize, h: usize, seed: u32, key: Option<bool>) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
    let mut bytes = vec![0u8; v210::frame_bytes(w, h, key.is_some())];
    let stride = v210::line_bytes(w);
    let mut row = vec![0u16; 2 * w];
    for y in 0..h {
        for (s, v) in row.iter_mut().enumerate() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (64 + ((s / 2 + y + seed as usize) % 800) as u32 + (x % 64)) as u16;
        }
        v210::pack(&mut bytes[y * stride..(y + 1) * stride], 0, &row);
    }
    if let Some(bug) = key {
        let ks = v210::key_line_bytes(w);
        let base = stride * h;
        let (fx, fy) = (w as f64 / 1920.0, h as f64 / 1080.0);
        let sx = |v: f64| (v * fx) as usize;
        let sy = |v: f64| (v * fy) as usize;
        for y in 0..h {
            let r = &mut bytes[base + y * ks..base + (y + 1) * ks];
            for xx in 0..w {
                let inside = if bug {
                    (sy(60.0)..sy(160.0)).contains(&y) && (sx(1640.0)..sx(1860.0)).contains(&xx)
                } else {
                    (sy(800.0)..sy(1000.0)).contains(&y) && (sx(100.0)..sx(1800.0)).contains(&xx)
                };
                v210::set_sample(r, xx, if inside { 940 } else { 64 });
            }
        }
    }
    bytes
}

/// `bytes` in a shared mapping of their own, page-aligned, as an MXL grain
/// (the engine reads inputs through a writable view of the same memory).
fn grain(bytes: &[u8]) -> &'static mut [u8] {
    let n = bytes.len().div_ceil(4096) * 4096;
    // SAFETY: a fresh anonymous mapping, filled; never unmapped.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            n,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert!(p != libc::MAP_FAILED, "mmap");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
        std::slice::from_raw_parts_mut(p as *mut u8, bytes.len())
    }
}

/// `NO_IMPORT=1`: grains copied, as before 2.4.
fn import() -> bool {
    std::env::var("NO_IMPORT").is_err()
}

struct Frames {
    w: usize,
    h: usize,
    /// Inputs (the last two v210a)
    n: usize,
    /// The inputs' GPU copies: their domain and flows, the grain shown
    flows: Option<(std::path::PathBuf, Vec<uuid::Uuid>)>,
    index: u64,
    inputs: Vec<[&'static mut [u8]; 2]>,
    /// The inputs' mappings live as long as this
    mapped: std::sync::Arc<()>,
    stills: Vec<std::sync::Arc<Vec<u8>>>,
    grain: usize,
}

impl Sources for Frames {
    fn source(&self, at: SrcRef) -> Option<Source10<'_>> {
        match at {
            SrcRef::Input(i) => Source10::new(
                &*self.inputs.get(i)?[self.grain],
                self.w,
                self.h,
                i + 2 >= self.n,
            ),
            SrcRef::Still(j) => Source10::new(self.stills.get(j)?, self.w, self.h, true),
            _ => None,
        }
    }

    fn importable(
        &self,
        at: SrcRef,
    ) -> Option<(*const u8, std::sync::Arc<dyn std::any::Any + Send + Sync>)> {
        match at {
            SrcRef::Input(i) if import() => Some((
                self.inputs.get(i)?[self.grain].as_ptr(),
                self.mapped.clone(),
            )),
            _ => None,
        }
    }

    fn flow_grain(&self, at: SrcRef) -> Option<lm_mxl_mixer::compositor::job::FlowGrain> {
        let (domain, flows) = self.flows.as_ref()?;
        let SrcRef::Input(i) = at else { return None };
        Some(lm_mxl_mixer::compositor::job::FlowGrain {
            domain: domain.clone(),
            flow: *flows.get(i)?,
            index: self.index,
        })
    }

    /// Stills don't change: a GPU keeps them.
    fn owner(&self, at: SrcRef) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        match at {
            SrcRef::Still(j) => Some(self.stills.get(j)?.clone()),
            _ => None,
        }
    }
}

/// The outputs' grains (a ring of two each).
struct Grains {
    out: Vec<[&'static mut [u8]; 2]>,
    grain: usize,
    mapped: std::sync::Arc<()>,
}

impl OutputSink for Grains {
    fn write(&mut self, o: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String> {
        f(self.out[o][self.grain]);
        Ok(())
    }

    /// As MXL's writer: the GPU fills the grain, then it is committed.
    fn open(&mut self, o: usize) -> Result<lm_mxl_mixer::compositor::job::OpenOutput, String> {
        if !import() {
            return Err("copied".into());
        }
        let g = &mut self.out[o][self.grain];
        Ok(lm_mxl_mixer::compositor::job::OpenOutput {
            ptr: g.as_mut_ptr(),
            len: g.len(),
            mapped: self.mapped.clone(),
        })
    }

    fn commit(&mut self, _o: usize) -> Result<(), String> {
        Ok(())
    }
}

/// `standby`: what a live show often has besides: scene 1 on standby (a
/// full-frame camera over its quad, the quad's inputs hidden), scene 2's
/// boxes cameras cropped top and bottom by a quarter, ME 2's preview a
/// v210a graphic shown without its key.
fn job(f: &Frames, wipe: bool, standby: bool) -> FrameJob {
    let (w, h) = (f.w, f.h);
    let src = |at: SrcRef| JobSrc::of(at, &f.source(at).unwrap());
    let inp = |n: usize| src(SrcRef::Input((n - 1) % f.n));
    let drawn = |at: SrcRef| JobSrc::drawn(at, w, h);
    let boxed = |s: JobSrc, x: f64, y: f64, bw: f64, bh: f64, border: u32| {
        let mut l = Layer::full(s);
        l.layer = CompositionLayer {
            x,
            y,
            w: bw,
            h: bh,
            fit: LayerFit::Stretch,
            border: LayerBorder {
                width: border,
                color: "#ffffff".into(),
                position: BorderPosition::Outside,
            },
            ..Default::default()
        };
        l
    };
    let linear = |s: JobSrc| {
        let mut l = Layer::full(s);
        l.keying = Keying::Linear(KeyShape::linear(0.0, 1.0, false));
        l
    };
    let mut scene1: Vec<_> = (0..4)
        .map(|i| {
            boxed(
                inp(5 + i),
                (i % 2) as f64 * 0.5,
                (i / 2) as f64 * 0.5,
                0.5,
                0.5,
                0,
            )
        })
        .collect();
    if standby {
        scene1.push(Layer::full(inp(4)));
    }
    let crop = |mut l: Layer<JobSrc>| {
        if standby {
            l.layer.crop.top = 0.25;
            l.layer.crop.bottom = 0.25;
        }
        l
    };
    let scene2 = vec![
        crop(boxed(inp(9), 0.03, 0.2, 0.6, 0.6, 4)),
        crop(boxed(inp(10), 0.62, 0.1, 0.36, 0.36, 4)),
        crop(boxed(inp(11), 0.62, 0.54, 0.36, 0.36, 4)),
        crop(boxed(inp(12), 0.05, 0.05, 0.3, 0.3, 4)),
        linear(src(SrcRef::Still(0))),
    ];
    let me2 = vec![
        Layer::full(inp(13)),
        boxed(inp(14), 0.65, 0.05, 0.3, 0.3, 4),
        linear(inp(15)),
    ];
    let pip = boxed(drawn(SrcRef::Me(1)), 0.65, 0.05, 0.3, 0.3, 4);
    let mut clean = vec![Layer::full(drawn(SrcRef::Scene(0)))];
    if wipe {
        let mut b = Layer::full(inp(2));
        b.mask = Some(WipeMask {
            pattern: WipePattern::Iris,
            progress: 0.5,
            soft: 0.1,
            reverse: false,
        });
        clean.push(b);
    } else {
        clean.push(Layer::full(inp(2)).opacity(0.5));
    }
    clean.push(pip.clone());
    let mut luma = Layer::full(inp(3));
    luma.keying = Keying::Luma(KeyShape::luma(0.5, 0.1, false));
    clean.push(luma);
    let dsks = vec![linear(inp(16)), linear(src(SrcRef::Still(1)))];
    let mut pgm = clean.clone();
    pgm.extend(dsks.iter().cloned());
    let d = |target, output, layers, over| Drawing {
        target,
        output,
        background: Some(BLACK10),
        layers,
        over,
    };
    // Outputs: 0 PGM, 1 PVW, 2 clean, 3 ME 2 PGM, 4 ME 2 PVW, 5 and 6 the scenes.
    FrameJob {
        index: 0,
        width: w,
        height: h,
        interval: 0.02,
        parallel: true,
        drawings: vec![
            d(Target::Scene(0), Some(5), scene1, None),
            d(Target::Scene(1), Some(6), scene2, None),
            d(Target::Me(1), Some(3), me2, None),
            d(
                Target::Output(4),
                None,
                vec![Layer::full(if standby { inp(15) } else { inp(1) })],
                None,
            ),
            d(Target::Output(2), None, clean, None),
            d(
                Target::Output(0),
                None,
                pgm,
                Some((Target::Output(2), dsks)),
            ),
            d(
                Target::Output(1),
                None,
                vec![Layer::full(inp(2)), pip],
                None,
            ),
        ],
    }
}

fn main() {
    tracing_subscriber::fmt().with_env_filter("info").init();
    let args: Vec<String> = std::env::args().collect();
    let frames: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(200);
    let h: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(1080);
    let backend = args.get(3).cloned().unwrap_or_else(|| "cpu".into());
    let threads: usize = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(4);
    let w = h * 16 / 9;
    let n: usize = std::env::var("BENCH_INPUTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16)
        .clamp(3, 16);
    let mut f = Frames {
        w,
        h,
        n,
        flows: None,
        index: 0,
        inputs: (1..=n as u32)
            .map(|i| {
                let key = (i as usize + 1 >= n).then_some(false);
                [
                    grain(&frame(w, h, i, key)),
                    grain(&frame(w, h, 100 + i, key)),
                ]
            })
            .collect(),
        mapped: std::sync::Arc::new(()),
        stills: vec![
            std::sync::Arc::new(frame(w, h, 200, Some(false))),
            std::sync::Arc::new(frame(w, h, 201, Some(true))),
        ],
        grain: 0,
    };
    let fb = v210::frame_bytes(w, h, false);
    let mut sink = Grains {
        out: (0..7)
            .map(|_| [grain(&vec![0u8; fb]), grain(&vec![0u8; fb])])
            .collect(),
        grain: 0,
        mapped: std::sync::Arc::new(()),
    };
    #[cfg(feature = "gpu")]
    let mut gpu = (backend == "gpu").then(|| {
        let g = lm_mxl_mixer::gpu::GpuCompositor::new(
            std::env::var("MIXER_GPU").ok().as_deref(),
            true,
            threads,
        )
        .expect("GPU");
        println!("GPU: {}", g.adapter());
        g
    });
    #[cfg(feature = "gpu")]
    let copies = match gpu
        .as_mut()
        .filter(|_| std::env::var("GPU_FLOWS").as_deref() == Ok("1"))
    {
        Some(g) => {
            g.enable_flows(
                lm_mxl_mixer::config::GpuFlowsHost::Always,
                lm_mxl_mixer::gpu::Waits::all(5_000_000),
                lm_mxl_mixer::config::AgentDrop::Never,
            )
            .expect("libmxl-gpu");
            let c = copies::Copies::new(g.device_uuid(), &f);
            f.flows = Some((c.domain.clone(), c.flows.clone()));
            Some(c)
        }
        None => None,
    };
    let mut cpu = CpuCompositor::new(threads);
    let mut what = if backend == "cpu" {
        format!("cpu, {threads} threads")
    } else {
        backend.clone()
    };
    what += &format!(", {n} inputs");
    #[cfg(feature = "gpu")]
    if copies.is_some() {
        what += ", from GPU copies";
    }
    for (wipe, standby) in [(false, false), (true, false), (false, true)] {
        let jobs = [job(&f, wipe, standby), job(&f, wipe, standby)];
        let mut mb = 0.0;
        let mut ms = Vec::with_capacity(frames);
        #[cfg(feature = "gpu")]
        let mut times = [0f64; 7];
        let mut device_mb = 0.0;
        let mut fallbacks = 0usize;
        // Readers of GPU copies connect in the background: warm up longer.
        #[cfg(feature = "gpu")]
        let warm = if copies.is_some() { 50 } else { 5 };
        #[cfg(not(feature = "gpu"))]
        let warm = 5;
        for k in 0..frames + warm {
            // Grain `index` (its GPU copy's slot holds the same grain).
            f.index += 1;
            f.grain = (f.index % 2) as usize;
            sink.grain = f.grain;
            #[cfg(feature = "gpu")]
            if let Some(c) = &copies {
                c.publish(f.index);
                if k < warm {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            let t = Instant::now();
            #[cfg(feature = "gpu")]
            let c: &mut dyn Compositor = match gpu.as_mut() {
                Some(g) => g,
                None => &mut cpu,
            };
            #[cfg(not(feature = "gpu"))]
            let c: &mut dyn Compositor = &mut cpu;
            let drawn = c.render(&jobs[k % 2], &f, &mut sink);
            assert!(drawn.iter().all(|d| d.ok), "an output was not drawn");
            if k >= warm {
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                if let Some(r) = c.report() {
                    device_mb += r.device_copied as f64 / 1e6 / frames as f64;
                    fallbacks += r.inputs_fallback.len();
                }
                #[cfg(feature = "gpu")]
                if let Some(g) = gpu.as_ref() {
                    let t = g.times;
                    for (a, b) in times.iter_mut().zip([
                        t.stage_in,
                        t.record,
                        t.upload,
                        t.draw,
                        t.download,
                        t.wait,
                        t.stage_out,
                    ]) {
                        *a += b / frames as f64;
                    }
                    mb += t.uploaded as f64 / 1e6 / frames as f64;
                }
            }
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = ms.iter().sum::<f64>() / ms.len() as f64;
        println!(
            "{h}p50, {} ({what}): avg {avg:6.2} ms  p99 {:6.2}  max {:6.2}  ({:3.0}% of 20 ms)",
            match (wipe, standby) {
                (true, _) => "soft iris wipe",
                (_, true) => "mix, standby show",
                _ => "mix",
            },
            ms[ms.len() * 99 / 100],
            ms[ms.len() - 1],
            avg / 20.0 * 100.0
        );
        #[cfg(feature = "gpu")]
        if gpu.is_some() {
            let t = times;
            println!(
                "    CPU: copy in {:.2}, record {:.2}, copy out {:.2}; GPU done at: uploads {:.2}, drawing {:.2}, downloads {:.2} (submit to the end {:.2}); uploaded {mb:.1} MB, copied on the GPU {device_mb:.1} MB ({fallbacks} inputs from host instead)",
                t[0], t[1], t[6], t[2], t[3], t[4], t[5]
            );
        }
    }
}

/// The inputs' GPU copies (`GPU_FLOWS=1`): per input a ring of 8 slots
/// allocated through libmxl-gpu's CUDA helper, its slots filled with the
/// input's two grains alternating (through libcuda), and a writer that
/// commits the frame's grain index each frame (the slot already holds it).
#[cfg(feature = "gpu")]
mod copies {
    use std::ffi::c_void;

    use mxl_gpu::{Api, CudaMemory, Writer};

    pub struct Copies {
        pub domain: std::path::PathBuf,
        pub flows: Vec<uuid::Uuid>,
        writers: Vec<Writer>,
        _mem: Vec<CudaMemory>,
        _lib: libloading::Library,
    }

    impl Copies {
        pub fn new(uuid: [u8; 16], f: &super::Frames) -> Copies {
            let api = Api::load().expect("libmxl-gpu");
            let ordinal = api.cuda_ordinal(&uuid).expect("the GPU in CUDA");
            // SAFETY: libcuda's driver API with its documented signatures.
            let lib = unsafe { libloading::Library::new("libcuda.so.1") }.expect("libcuda");
            unsafe {
                let init: libloading::Symbol<unsafe extern "C" fn(u32) -> i32> =
                    lib.get(b"cuInit\0").unwrap();
                let get: libloading::Symbol<unsafe extern "C" fn(*mut i32, i32) -> i32> =
                    lib.get(b"cuDeviceGet\0").unwrap();
                let retain: libloading::Symbol<unsafe extern "C" fn(*mut *mut c_void, i32) -> i32> =
                    lib.get(b"cuDevicePrimaryCtxRetain\0").unwrap();
                let set: libloading::Symbol<unsafe extern "C" fn(*mut c_void) -> i32> =
                    lib.get(b"cuCtxSetCurrent\0").unwrap();
                let (mut dev, mut ctx) = (0i32, std::ptr::null_mut());
                assert_eq!(init(0), 0);
                assert_eq!(get(&mut dev, ordinal), 0);
                assert_eq!(retain(&mut ctx, dev), 0);
                assert_eq!(set(ctx), 0);
            }
            let domain = std::path::PathBuf::from(format!(
                "/dev/shm/bench-job-gpu-flows-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&domain).unwrap();
            let (mut writers, mut mem, mut flows) = (Vec::new(), Vec::new(), Vec::new());
            for (i, grains) in f.inputs.iter().enumerate() {
                let len = grains[0].len() as u64;
                let (m, cfg) = CudaMemory::allocate(&api, ordinal, len, 8).expect("a ring");
                for s in 0..8u64 {
                    // SAFETY: inside the ring (slot s of 8); the source is a grain.
                    let r = unsafe {
                        let copy: libloading::Symbol<
                            unsafe extern "C" fn(u64, *const c_void, usize) -> i32,
                        > = lib.get(b"cuMemcpyHtoD_v2\0").unwrap();
                        copy(
                            m.device_ptr + s * cfg.raw.slot_stride,
                            grains[(s % 2) as usize].as_ptr() as *const c_void,
                            len as usize,
                        )
                    };
                    assert_eq!(r, 0, "cuMemcpyHtoD");
                }
                let flow =
                    uuid::Uuid::from_u128(0x6a5e_0000_0000_4000_8000_0000_0000_0000 + i as u128);
                writers.push(
                    Writer::new(
                        &api,
                        &domain.to_string_lossy(),
                        &flow.to_string(),
                        &cfg,
                        false,
                        0,
                    )
                    .expect("a writer"),
                );
                mem.push(m);
                flows.push(flow);
            }
            Copies {
                domain,
                flows,
                writers,
                _mem: mem,
                _lib: lib,
            }
        }

        /// Grain `index` (its slot holds grain `index % 2` already).
        pub fn publish(&self, index: u64) {
            for w in &self.writers {
                w.begin_grain(index).unwrap();
                w.commit_grain(index).unwrap();
            }
        }
    }

    impl Drop for Copies {
        fn drop(&mut self) {
            self.writers.clear();
            let _ = std::fs::remove_dir_all(&self.domain);
        }
    }
}
