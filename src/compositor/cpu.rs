//! The CPU backend: the 10-bit renderer ([`Mixer10`]) behind
//! [`Compositor`]. Scenes and the programmes of MEs 2 and up are drawn into
//! buffers of their own (sources of what is drawn after them), outputs
//! straight into their grains; ME 1's programme as a copy of its clean
//! grain with the DSKs and FTB over it.

use std::collections::HashMap;
use std::time::Instant;

use super::job::{
    Compositor, Drawing, FrameJob, JobSrc, OutputDrawn, OutputSink, Sources, SrcRef, Target,
};
use super::mixer10::{Layer, Layer10, Mixer10};
use super::pool::StripPool;
use super::render10::Source10;
use super::v210;

pub struct CpuCompositor {
    pool: StripPool,
    /// Tables per drawing
    mixers: HashMap<Target, Mixer10>,
    /// Scenes' and MEs' frames
    bufs: HashMap<Target, Vec<u8>>,
}

impl CpuCompositor {
    /// Drawing on `threads` threads (strips) when a frame needs it.
    pub fn new(threads: usize) -> CpuCompositor {
        CpuCompositor {
            pool: StripPool::new(threads),
            mixers: HashMap::new(),
            bufs: HashMap::new(),
        }
    }
}

/// The frame of a job's source: from the engine, or a buffer drawn before.
fn resolve<'a>(
    s: &JobSrc,
    sources: &'a dyn Sources,
    bufs: &'a HashMap<Target, Vec<u8>>,
    width: usize,
    height: usize,
) -> Option<Source10<'a>> {
    let buf = |t: Target| Source10::new(bufs.get(&t)?, width, height, false);
    match s.at {
        SrcRef::Scene(k) => buf(Target::Scene(k)),
        SrcRef::Me(m) => buf(Target::Me(m)),
        at => sources.source(at),
    }
}

fn resolved<'a>(
    layers: &[Layer<JobSrc>],
    sources: &'a dyn Sources,
    bufs: &'a HashMap<Target, Vec<u8>>,
    width: usize,
    height: usize,
) -> Vec<Layer10<'a>> {
    layers
        .iter()
        .map(|l| l.map_source(|s| resolve(s, sources, bufs, width, height)))
        .collect()
}

fn copy_frame(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}

impl Compositor for CpuCompositor {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn render(
        &mut self,
        job: &FrameJob,
        sources: &dyn Sources,
        sink: &mut dyn OutputSink,
    ) -> Vec<OutputDrawn> {
        let (width, height) = (job.width, job.height);
        let frame_bytes = v210::frame_bytes(width, height, false);
        let CpuCompositor { pool, mixers, bufs } = self;
        // Every scene and ME of the job has a frame before anything is
        // drawn (one shown before it is drawn shows its last frame).
        for d in &job.drawings {
            if !matches!(d.target, Target::Output(_)) {
                let b = bufs.entry(d.target).or_default();
                if b.len() != frame_bytes {
                    *b = vec![0u8; frame_bytes];
                }
            }
        }
        let mut drawn: Vec<OutputDrawn> = Vec::new();
        // Output grains drawn this frame, for a drawing over one of them.
        // SAFETY of reading them later: a committed grain of our own ring is
        // overwritten only a history later.
        let mut grains: HashMap<Target, (*const u8, usize)> = HashMap::new();
        for d in &job.drawings {
            let mixer = mixers.entry(d.target).or_default();
            mixer.force_parallel = Some(job.parallel);
            let Drawing {
                target,
                output,
                background,
                layers,
                over,
            } = d;
            match *target {
                Target::Scene(_) | Target::Me(_) => {
                    // Out of the map while drawn: a drawing never shows itself.
                    let mut buf = bufs.remove(target).unwrap_or_default();
                    let ls = resolved(layers, sources, bufs, width, height);
                    let s = mixer.draw(
                        &mut buf,
                        width,
                        height,
                        &ls,
                        *background,
                        Some(pool),
                        job.interval,
                    );
                    drop(ls);
                    if let Some(o) = *output {
                        let ok = sink.write(o, &mut |p| copy_frame(p, &buf)).is_ok();
                        drawn.push(OutputDrawn {
                            output: o,
                            seconds: s.seconds,
                            parallel: s.parallel,
                            ok,
                        });
                    }
                    bufs.insert(*target, buf);
                }
                Target::Output(o) => {
                    let base = over
                        .as_ref()
                        .and_then(|(t, top)| grains.get(t).map(|g| (*g, top)));
                    let mut stats = None;
                    let mut grain = None;
                    let r = sink.write(o, &mut |p| {
                        let s = match base {
                            Some(((ptr, len), top)) => {
                                let t = Instant::now();
                                // SAFETY: see `grains`.
                                copy_frame(p, unsafe { std::slice::from_raw_parts(ptr, len) });
                                let ls = resolved(top, sources, bufs, width, height);
                                let mut s = mixer.draw(
                                    p,
                                    width,
                                    height,
                                    &ls,
                                    None,
                                    Some(pool),
                                    job.interval,
                                );
                                s.seconds = t.elapsed().as_secs_f64();
                                s
                            }
                            None => {
                                let ls = resolved(layers, sources, bufs, width, height);
                                mixer.draw(
                                    p,
                                    width,
                                    height,
                                    &ls,
                                    *background,
                                    Some(pool),
                                    job.interval,
                                )
                            }
                        };
                        stats = Some(s);
                        grain = Some((p.as_ptr() as *const u8, p.len()));
                    });
                    match (r, stats) {
                        (Ok(()), Some(s)) => {
                            if let Some(g) = grain {
                                grains.insert(*target, g);
                            }
                            drawn.push(OutputDrawn {
                                output: o,
                                seconds: s.seconds,
                                parallel: s.parallel,
                                ok: true,
                            });
                        }
                        _ => drawn.push(OutputDrawn {
                            output: o,
                            seconds: 0.0,
                            parallel: false,
                            ok: false,
                        }),
                    }
                }
            }
        }
        drawn
    }

    fn outputs_changed(&mut self) {
        self.mixers.retain(|t, _| !matches!(t, Target::Output(_)));
    }
}
