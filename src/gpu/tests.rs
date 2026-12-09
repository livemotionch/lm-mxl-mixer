//! The GPU backend against the CPU's (docs/gpu-backend.md §5): the same
//! layers and frame jobs drawn by both, every sample compared.
//!
//! Needs a Vulkan device: a GPU, or lavapipe (`mesa-vulkan-drivers`) on a
//! machine without one. Without any the tests say so and pass, unless
//! `MIXER_GPU_TEST=require`.

use std::collections::HashMap;

use super::GpuCompositor;
use crate::compositor::config::{CompositionLayer, LayerFit};
use crate::compositor::cpu::CpuCompositor;
use crate::compositor::job::{
    Compositor, Drawing, FrameJob, JobSrc, OutputSink, Sources, SrcRef, Target,
};
use crate::compositor::kernels10::{KeyShape, BLACK10};
use crate::compositor::mixer10::{Layer, Layer10};
use crate::compositor::render10::{Keying, Source10, WipeMask, WipePattern};
use crate::compositor::testing::Lcg;
use crate::compositor::tests10::{compare, keyed, random_layer, read_canvas, Frame};
use crate::compositor::v210;

fn gpu() -> Option<GpuCompositor> {
    match GpuCompositor::new(std::env::var("MIXER_GPU").ok().as_deref(), true, 2) {
        Ok(g) => {
            eprintln!("GPU: {}", g.adapter());
            Some(g)
        }
        Err(e) if std::env::var("MIXER_GPU_TEST").as_deref() == Ok("require") => {
            panic!("no GPU: {e}")
        }
        Err(e) => {
            eprintln!("no GPU, test skipped: {e}");
            None
        }
    }
}

/// The test's frames as inputs (`premultiplied` per frame).
struct TestSources<'a> {
    frames: Vec<&'a Frame>,
    premultiplied: Vec<bool>,
}

impl Sources for TestSources<'_> {
    fn source(&self, at: SrcRef) -> Option<Source10<'_>> {
        match at {
            SrcRef::Input(i) => Some(
                self.frames
                    .get(i)?
                    .source()
                    .with_premultiplied(self.premultiplied[i]),
            ),
            _ => None,
        }
    }
}

/// Output grains in memory (filled with 0x55 before they are drawn, as the
/// tests10 renderer's canvas).
struct Capture {
    bytes: usize,
    out: HashMap<usize, Vec<u8>>,
}

impl OutputSink for Capture {
    fn write(&mut self, output: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String> {
        let mut g = vec![0x55u8; self.bytes];
        f(&mut g);
        self.out.insert(output, g);
        Ok(())
    }
}

/// Layers over the test's frames as a job's layers (each frame an input,
/// as `sources` has it).
fn job_layers(layers: &[Layer10], sources: &TestSources) -> Vec<Layer<JobSrc>> {
    layers
        .iter()
        .map(|l| {
            l.map_source(|s| {
                let i = sources
                    .frames
                    .iter()
                    .position(|f| std::ptr::eq(f.bytes_ptr(), s.data.as_ptr()))?;
                let at = SrcRef::Input(i);
                Some(JobSrc::of(at, &sources.source(at)?))
            })
        })
        .collect()
}

fn run(c: &mut dyn Compositor, job: &FrameJob, sources: &dyn Sources) -> HashMap<usize, Vec<u8>> {
    let mut sink = Capture {
        bytes: v210::frame_bytes(job.width, job.height, false),
        out: HashMap::new(),
    };
    for d in c.render(job, sources, &mut sink) {
        assert!(d.ok, "output {} not written", d.output);
    }
    sink.out
}

fn one(layers: Vec<Layer<JobSrc>>, width: usize, height: usize) -> FrameJob {
    FrameJob {
        index: 0,
        width,
        height,
        interval: 0.02,
        parallel: false,
        drawings: vec![Drawing {
            target: Target::Output(0),
            output: None,
            background: Some(BLACK10),
            layers,
            over: None,
        }],
    }
}

/// Every output of `job`, CPU against GPU, within `tolerance`; the number
/// of samples that differ at all.
fn same(
    gpu: &mut GpuCompositor,
    job: &FrameJob,
    sources: &TestSources,
    tolerance: i32,
    what: &str,
) -> usize {
    let want = run(&mut CpuCompositor::new(1), job, sources);
    let got = run(gpu, job, sources);
    assert_eq!(want.len(), got.len(), "{what}: outputs");
    let mut differ = 0;
    for (o, w) in &want {
        let (gw, gg) = (
            read_canvas(w, job.width, job.height),
            read_canvas(&got[o], job.width, job.height),
        );
        differ += gw
            .iter()
            .flatten()
            .zip(gg.iter().flatten())
            .filter(|(a, b)| a != b)
            .count();
        if std::env::var("DEBUG_DIFF").is_ok() {
            for (y, (a, b)) in gw.iter().zip(&gg).enumerate() {
                let bad: Vec<(usize, u16, u16)> = a
                    .iter()
                    .zip(b)
                    .enumerate()
                    .filter(|(_, (x, z))| (**x as i32 - **z as i32).abs() > tolerance)
                    .map(|(i, (x, z))| (i, *z, *x))
                    .collect();
                if !bad.is_empty() {
                    eprintln!(
                        "{what} output {o} row {y}: {} off, first (sample, got, want) {:?}",
                        bad.len(),
                        &bad[..bad.len().min(12)]
                    );
                }
            }
        }
        compare(&gg, &gw, tolerance, &format!("{what}, output {o}"));
    }
    differ
}

#[test]
fn random_layouts_match_the_cpu() {
    let Some(mut g) = gpu() else { return };
    let mut rng = Lcg(3);
    let (mut differ, mut samples) = (0, 0);
    for round in 0..400 {
        let (w, h) = [(100, 6), (96, 8), (52, 5), (148, 7)][round % 4];
        let (sw, sh) = [(w, h), (w, h), (64, 9), (200, 12)][(round / 4) % 4];
        let frames = vec![
            Frame::random(sw, sh, false, &mut rng),
            Frame::random(sw, sh, true, &mut rng),
        ];
        let n = 1 + rng.next_u32() as usize % 4;
        let layers: Vec<Layer10> = (0..n)
            .map(|_| random_layer(&mut rng, &frames, round, (sw, sh) == (w, h)).0)
            .collect();
        let refs: Vec<&Frame> = frames.iter().collect();
        let sources = TestSources {
            frames: refs.clone(),
            premultiplied: vec![false, round % 5 == 0],
        };
        let job = one(job_layers(&layers, &sources), w, h);
        if std::env::var("DEBUG_ROUND").ok() == Some(round.to_string()) {
            for l in &job.drawings[0].layers {
                eprintln!(
                    "layer {:?} fill {:?} clip {:?} mask {:?} keyed {} src {:?}",
                    l.layer,
                    l.fill,
                    l.clip,
                    l.mask,
                    !matches!(l.keying, Keying::None),
                    l.source
                );
            }
            eprintln!(
                "{:#?}",
                crate::compositor::mixer10::Mixer10::plan(&job.drawings[0].layers, w, h)
            );
        }
        // Masks compute their levels in f32 (an ulp apart: one code).
        differ += same(&mut g, &job, &sources, 1, &format!("round {round}"));
        samples += 2 * w * h;
    }
    eprintln!("{differ} of {samples} samples differ by one");
}

#[test]
fn premultiplied_and_scaled_keys_match_the_cpu() {
    let Some(mut g) = gpu() else { return };
    let mut rng = Lcg(11);
    let (w, h) = (96, 12);
    let straight = Frame::random(w, h, true, &mut rng);
    let pm = straight.premultiplied();
    let bg = Frame::random(w, h, false, &mut rng);
    let boxes = [
        CompositionLayer {
            fit: LayerFit::Stretch,
            ..Default::default()
        },
        CompositionLayer {
            x: 6.0 / 96.0,
            y: 1.0 / 12.0,
            w: 0.5,
            h: 0.5,
            fit: LayerFit::Stretch,
            ..Default::default()
        },
        CompositionLayer {
            x: 0.13,
            y: 0.2,
            w: 0.37,
            h: 0.61,
            fit: LayerFit::Stretch,
            alpha: 0.6,
            ..Default::default()
        },
    ];
    for (i, b) in boxes.iter().enumerate() {
        for (f, premultiplied) in [(&straight, false), (&pm, true)] {
            for wipe in [false, true] {
                let (mut l, _) = keyed(f, b.clone(), premultiplied);
                if wipe {
                    l.mask = Some(WipeMask {
                        pattern: WipePattern::Iris,
                        progress: 0.6,
                        soft: 0.2,
                        reverse: false,
                    });
                }
                let refs = vec![&bg, f];
                let base = Layer10::full(bg.source());
                let sources = TestSources {
                    frames: refs.clone(),
                    premultiplied: vec![false, premultiplied],
                };
                let job = one(job_layers(&[base, l], &sources), w, h);
                same(
                    &mut g,
                    &job,
                    &sources,
                    1,
                    &format!("box {i}, premultiplied {premultiplied}, wipe {wipe}"),
                );
            }
        }
    }
}

/// A whole frame as the engine has it: two scenes (one in the other), ME 2
/// with a PiP and a DSK, re-entered into ME 1, ME 1's clean feed, its
/// programme over it with a DSK, the preview; scenes and ME 2 also outputs.
#[test]
fn a_whole_frame_matches_the_cpu() {
    let Some(mut g) = gpu() else { return };
    let mut rng = Lcg(5);
    let (w, h) = (192, 108);
    let frames: Vec<Frame> = (0..6)
        .map(|i| Frame::random(w, h, i >= 4, &mut rng))
        .collect();
    let refs: Vec<&Frame> = frames.iter().collect();
    let src = |i: usize| JobSrc::of(SrcRef::Input(i), &frames[i].source());
    let drawn = |at: SrcRef| JobSrc::drawn(at, w, h);
    let boxed = |s: JobSrc, x: f64, y: f64, bw: f64| {
        let mut l = Layer::full(s);
        l.layer = CompositionLayer {
            x,
            y,
            w: bw,
            h: bw,
            fit: LayerFit::Stretch,
            ..Default::default()
        };
        l
    };
    let linear = |s: JobSrc| {
        let mut l = Layer::full(s);
        l.keying = Keying::Linear(KeyShape::linear(0.0, 1.0, false));
        l
    };
    let scene0 = vec![
        Layer::color(0xFF20_4060, 1.0),
        boxed(src(0), 0.0, 0.0, 0.5),
        boxed(src(1), 0.5, 0.0, 0.5),
        boxed(src(2), 0.0, 0.5, 0.5),
        linear(src(4)),
    ];
    let scene1 = vec![
        Layer::full(src(3)),
        boxed(drawn(SrcRef::Scene(0)), 0.31, 0.27, 0.37),
    ];
    let me2 = vec![
        Layer::full(src(2)),
        boxed(src(3), 0.6, 0.05, 0.3),
        linear(src(5)),
    ];
    let mut luma = Layer::full(src(1));
    luma.keying = Keying::Luma(KeyShape::luma(0.5, 0.1, false));
    let clean = vec![
        Layer::full(drawn(SrcRef::Scene(1))),
        Layer::full(src(0)).opacity(0.5),
        boxed(drawn(SrcRef::Me(1)), 0.65, 0.05, 0.3),
        luma,
    ];
    let mut pgm = clean.clone();
    pgm.push(linear(src(5)));
    let draw = |target,
                output,
                layers: Vec<Layer<JobSrc>>,
                over: Option<(Target, Vec<Layer<JobSrc>>)>| Drawing {
        target,
        output,
        background: Some(BLACK10),
        layers,
        over,
    };
    let job = FrameJob {
        index: 7,
        width: w,
        height: h,
        interval: 0.02,
        parallel: false,
        drawings: vec![
            draw(Target::Scene(0), Some(5), scene0, None),
            draw(Target::Scene(1), Some(6), scene1, None),
            draw(Target::Me(1), Some(3), me2, None),
            draw(Target::Output(4), None, vec![Layer::full(src(0))], None),
            draw(Target::Output(2), None, clean.clone(), None),
            draw(
                Target::Output(0),
                None,
                pgm,
                Some((Target::Output(2), vec![linear(src(5))])),
            ),
            draw(
                Target::Output(1),
                None,
                vec![
                    Layer::full(src(1)),
                    boxed(drawn(SrcRef::Me(1)), 0.65, 0.05, 0.3),
                ],
                None,
            ),
        ],
    };
    let sources = TestSources {
        frames: refs,
        premultiplied: vec![false; 6],
    };
    // Twice: the second frame has the first one's buffers and tables.
    for k in 0..2 {
        same(&mut g, &job, &sources, 1, &format!("frame {k}"));
    }
}

/// The kernels compile (no device needed).
#[test]
fn shaders_compile() {
    let words = super::vk::spirv().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(words[0], 0x0723_0203, "SPIR-V magic");
}

/// Stills stay on the GPU while they are shown; one replaced (a new upload
/// under the same number) is drawn new at once.
#[test]
fn resident_stills_follow_their_owner() {
    use std::sync::Arc;
    let Some(mut g) = gpu() else { return };
    struct Stills {
        input: Frame,
        stills: Vec<Arc<Frame>>,
    }
    impl Sources for Stills {
        fn source(&self, at: SrcRef) -> Option<Source10<'_>> {
            match at {
                SrcRef::Input(0) => Some(self.input.source()),
                SrcRef::Still(j) => Some(self.stills.get(j)?.source()),
                _ => None,
            }
        }
        fn owner(&self, at: SrcRef) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
            match at {
                SrcRef::Still(j) => Some(self.stills.get(j)?.clone()),
                _ => None,
            }
        }
    }
    let mut rng = Lcg(21);
    let (w, h) = (96, 10);
    let mut s = Stills {
        input: Frame::random(w, h, false, &mut rng),
        stills: vec![Arc::new(Frame::random(w, h, true, &mut rng))],
    };
    let job = |s: &Stills| {
        let still = JobSrc::of(SrcRef::Still(0), &s.source(SrcRef::Still(0)).unwrap());
        let mut l = Layer::full(still);
        l.keying = Keying::Linear(KeyShape::linear(0.0, 1.0, false));
        l.layer.x = 0.25;
        l.layer.w = 0.5;
        one(
            vec![
                Layer::full(JobSrc::of(SrcRef::Input(0), &s.input.source())),
                l,
            ],
            w,
            h,
        )
    };
    let cmp = |g: &mut GpuCompositor, s: &Stills, what: &str| {
        let j = job(s);
        let want = run(&mut CpuCompositor::new(1), &j, s);
        let got = run(g, &j, s);
        compare(
            &read_canvas(&got[&0], w, h),
            &read_canvas(&want[&0], w, h),
            1,
            what,
        );
    };
    for k in 0..3 {
        cmp(&mut g, &s, &format!("frame {k}"));
    }
    s.stills[0] = Arc::new(Frame::random(w, h, true, &mut rng));
    cmp(&mut g, &s, "replaced");
}

/// Only what the drawings read is uploaded: an input under an opaque
/// full-frame layer not at all, a v210a input shown without its key without
/// its key plane, a cropped input only its rows; the pictures are the CPU's.
#[test]
fn uploads_only_what_is_read() {
    let Some(mut g) = gpu() else { return };
    let mut rng = Lcg(31);
    let (w, h) = (96, 40);
    let frames = [
        Frame::random(w, h, false, &mut rng),
        Frame::random(w, h, true, &mut rng),
        Frame::random(w, h, false, &mut rng),
    ];
    let sources = TestSources {
        frames: frames.iter().collect(),
        premultiplied: vec![false; 3],
    };
    let src = |i: usize| JobSrc::of(SrcRef::Input(i), &sources.source(SrcRef::Input(i)).unwrap());
    let fill = v210::line_bytes(w) as u64 * h as u64;
    // Input 0 under input 1 (v210a, not keyed): input 1's fill only.
    let job = one(vec![Layer::full(src(0)), Layer::full(src(1))], w, h);
    same(&mut g, &job, &sources, 0, "covered");
    assert_eq!(g.times.uploaded, fill, "only input 1's fill");
    // Input 2 cropped to its top quarter, stretched over the frame.
    let mut cropped = Layer::full(src(2));
    cropped.layer.crop.bottom = 0.75;
    let job = one(vec![cropped], w, h);
    same(&mut g, &job, &sources, 1, "cropped");
    assert!(
        g.times.uploaded <= fill / 4 + 2 * v210::line_bytes(w) as u64,
        "{} of {fill}",
        g.times.uploaded
    );
    // Input 1 keyed with its key: the key plane goes up too.
    let mut keyed = Layer::full(src(1));
    keyed.keying = Keying::Linear(KeyShape::linear(0.0, 1.0, false));
    let job = one(vec![Layer::full(src(0)), keyed], w, h);
    same(&mut g, &job, &sources, 0, "keyed");
    assert_eq!(
        g.times.uploaded,
        2 * fill + v210::key_line_bytes(w) as u64 * h as u64
    );
}
