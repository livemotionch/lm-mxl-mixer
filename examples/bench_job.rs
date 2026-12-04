//! The show of `bench_frame` as one frame job, drawn end to end by a
//! compositor backend: the CPU's on n threads, or the GPU's (feature `gpu`)
//! with its uploads and downloads. ms per frame, from the job to the
//! outputs' grains written.
//!
//! ```sh
//! cargo run --release --example bench_job -- 200 1080 cpu 4
//! cargo run --release --features gpu --example bench_job -- 200 2160 gpu
//! ```

use std::time::Instant;

use lm_mxl_mixer::compositor::config::{BorderPosition, CompositionLayer, LayerBorder, LayerFit};
use lm_mxl_mixer::compositor::cpu::CpuCompositor;
use lm_mxl_mixer::compositor::job::{Compositor, Drawing, FrameJob, JobSrc, OutputSink, Sources, SrcRef, Target};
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
        let p = libc::mmap(std::ptr::null_mut(), n, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_ANONYMOUS, -1, 0);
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
    inputs: Vec<[&'static mut [u8]; 2]>,
    /// The inputs' mappings live as long as this
    mapped: std::sync::Arc<()>,
    stills: Vec<std::sync::Arc<Vec<u8>>>,
    grain: usize,
}

impl Sources for Frames {
    fn source(&self, at: SrcRef) -> Option<Source10<'_>> {
        match at {
            SrcRef::Input(i) => Source10::new(&*self.inputs.get(i)?[self.grain], self.w, self.h, i >= 14),
            SrcRef::Still(j) => Source10::new(self.stills.get(j)?, self.w, self.h, true),
            _ => None,
        }
    }

    fn importable(&self, at: SrcRef) -> Option<(*const u8, std::sync::Arc<dyn std::any::Any + Send + Sync>)> {
        match at {
            SrcRef::Input(i) if import() => Some((self.inputs.get(i)?[self.grain].as_ptr(), self.mapped.clone())),
            _ => None,
        }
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
    let inp = |n: usize| src(SrcRef::Input(n - 1));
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
    let mut scene1: Vec<_> = (0..4).map(|i| boxed(inp(5 + i), (i % 2) as f64 * 0.5, (i / 2) as f64 * 0.5, 0.5, 0.5, 0)).collect();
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
    let me2 = vec![Layer::full(inp(13)), boxed(inp(14), 0.65, 0.05, 0.3, 0.3, 4), linear(inp(15))];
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
            d(Target::Output(4), None, vec![Layer::full(if standby { inp(15) } else { inp(1) })], None),
            d(Target::Output(2), None, clean, None),
            d(Target::Output(0), None, pgm, Some((Target::Output(2), dsks))),
            d(Target::Output(1), None, vec![Layer::full(inp(2)), pip], None),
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
    let mut f = Frames {
        w,
        h,
        inputs: (1..=16u32)
            .map(|i| {
                let key = (i >= 15).then_some(false);
                [grain(&frame(w, h, i, key)), grain(&frame(w, h, 100 + i, key))]
            })
            .collect(),
        mapped: std::sync::Arc::new(()),
        stills: vec![std::sync::Arc::new(frame(w, h, 200, Some(false))), std::sync::Arc::new(frame(w, h, 201, Some(true)))],
        grain: 0,
    };
    let fb = v210::frame_bytes(w, h, false);
    let mut sink = Grains {
        out: (0..7).map(|_| [grain(&vec![0u8; fb]), grain(&vec![0u8; fb])]).collect(),
        grain: 0,
        mapped: std::sync::Arc::new(()),
    };
    #[cfg(feature = "gpu")]
    let mut gpu = (backend == "gpu").then(|| {
        let g = lm_mxl_mixer::gpu::GpuCompositor::new(std::env::var("MIXER_GPU").ok().as_deref(), true, threads).expect("GPU");
        println!("GPU: {}", g.adapter());
        g
    });
    let mut cpu = CpuCompositor::new(threads);
    let what = if backend == "cpu" { format!("cpu, {threads} threads") } else { backend.clone() };
    for (wipe, standby) in [(false, false), (true, false), (false, true)] {
        let jobs = [job(&f, wipe, standby), job(&f, wipe, standby)];
        let mut mb = 0.0;
        let mut ms = Vec::with_capacity(frames);
        #[cfg(feature = "gpu")]
        let mut times = [0f64; 7];
        for k in 0..frames + 5 {
            f.grain = k % 2;
            sink.grain = k % 2;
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
            if k >= 5 {
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                #[cfg(feature = "gpu")]
                if let Some(g) = gpu.as_ref() {
                    let t = g.times;
                    for (a, b) in times.iter_mut().zip([t.stage_in, t.record, t.upload, t.draw, t.download, t.wait, t.stage_out]) {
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
                "    CPU: copy in {:.2}, record {:.2}, copy out {:.2}; GPU done at: uploads {:.2}, drawing {:.2}, downloads {:.2} (submit to the end {:.2}); uploaded {mb:.1} MB",
                t[0], t[1], t[6], t[2], t[3], t[4], t[5]
            );
        }
    }
}
