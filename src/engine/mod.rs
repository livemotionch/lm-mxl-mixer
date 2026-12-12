//! The frame engine: one thread that writes output grain `N` at its TAI
//! time, every frame.
//!
//! Per frame: the MEs' state machines give the scenes ([`Control::frame`]);
//! only the inputs some output shows are read ([`inputs`]); each ME is drawn
//! by the compositor's 10-bit renderer straight into its output grains (the
//! highest ME first, so that lower MEs can take its programme the same
//! frame). A frame that can't be drawn in time is skipped, never waited for.

pub mod audio;
pub mod backend;
pub mod inputs;
pub mod outputs;
pub mod scene;
pub mod scenes;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;

use crate::compositor::job::{Drawing, FrameJob, JobSrc, OutputSink, Sources, SrcRef, Target};
use crate::compositor::kernels10::BLACK10;
use crate::compositor::render10::Source10;
use crate::config::Config;
use crate::control::{Control, SourceKind};
use crate::mxlio::{self, Api, Clock};
use inputs::{InputCounters, InputFrame, InputState, Instances, Route, VideoInput};
use outputs::{OutputKind, Outputs};

/// Time per drawn frame, as a histogram (Prometheus buckets, ms).
pub const BUCKETS_MS: [f64; 10] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 40.0];

#[derive(Debug, Clone, Default, Serialize)]
pub struct Histogram {
    pub counts: [u64; BUCKETS_MS.len()],
    pub count: u64,
    pub sum_ms: f64,
    pub last_ms: f64,
    pub max_ms: f64,
}

impl Histogram {
    pub fn add(&mut self, ms: f64) {
        for (i, b) in BUCKETS_MS.iter().enumerate() {
            if ms <= *b {
                self.counts[i] += 1;
            }
        }
        self.count += 1;
        self.sum_ms += ms;
        self.last_ms = ms;
        self.max_ms = self.max_ms.max(ms);
    }
}

/// An input's state for the API and metrics.
#[derive(Debug, Clone, Serialize)]
pub struct InputStatus {
    pub id: String,
    pub state: InputState,
    pub route: Option<Route>,
    pub flow: Option<crate::mxlio::flowdef::InputFlow>,
    pub error: Option<String>,
    pub counters: InputCounters,
    /// How its v210a fill is drawn (2.2): the setting, or with `auto` what
    /// the flow says (`flow.alpha`)
    pub alpha: crate::mxlio::flowdef::Alpha,
    pub alpha_setting: crate::control::AlphaSetting,
    /// Where the GPU took its last frame from: `gpu-copy` (the flow's GPU
    /// copy) or `host` (uploaded); `None` when it was not uploaded
    pub from: Option<&'static str>,
    /// Who fills its flow's GPU copy: `native` (the flow's writer, in step
    /// with its host grains) or `agent` (mxl-gpu-agent); `None`: no copy
    /// (yet), or not read on the GPU
    pub gpu_copy_kind: Option<&'static str>,
}

/// An output's state.
#[derive(Debug, Clone, Default, Serialize)]
pub struct OutputStatus {
    pub key: String,
    pub label: String,
    pub flow_id: String,
    pub frames: u64,
    pub errors: u64,
    pub render: Histogram,
    pub parallel: bool,
    /// Frames published as the flow's GPU copy (docs/gpu-backend.md §13)
    pub gpu_copy: u64,
    /// Host grains committed without payload (flagged invalid,
    /// `MIXER_GPU_FLOWS_HOST=on-demand` while no core reader reads the flow)
    pub host_skipped: u64,
}

/// What the GPU did since the start (sums; the averages per frame are these
/// over `frames`).
#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuTotals {
    pub frames: u64,
    /// ms after a frame's start: its uploads done, its drawing done, its
    /// downloads done (sums)
    pub upload_ms: f64,
    pub draw_ms: f64,
    pub download_ms: f64,
    /// Bytes uploaded from host memory, and copied on the GPU from inputs'
    /// GPU copies
    pub uploaded_bytes: u64,
    pub device_copied_bytes: u64,
    /// Frames drawn twice: a slot of an input's GPU copy no longer held its
    /// grain once the GPU had drawn from it
    pub redrawn: u64,
}

/// What the engine did, for `/metrics` and the UI.
#[derive(Debug, Clone, Default, Serialize)]
pub struct EngineStats {
    pub running: bool,
    pub format: String,
    pub frames: u64,
    /// Output grains not written: the engine was more than a frame late
    pub missed: u64,
    /// Frames finished after the next frame's time
    pub late: u64,
    /// The whole frame (all outputs)
    pub frame: Histogram,
    pub threads: usize,
    pub simd: &'static str,
    /// The compositor drawing the frames: `cpu` or `gpu`
    pub backend: &'static str,
    /// The GPU and its driver, when the GPU draws
    pub adapter: Option<String>,
    /// Times the GPU failed and the CPU took over
    pub backend_fallbacks: u64,
    /// GPU copies of flows (docs/gpu-backend.md §13): `on`, or why not
    pub gpu_flows: String,
    pub gpu: GpuTotals,
    pub inputs: Vec<InputStatus>,
    pub outputs: Vec<OutputStatus>,
    pub index: u64,
}

/// What the engine and the rest share.
pub struct Shared {
    pub control: Mutex<Control>,
    /// Routes of the input and key receivers, by receiver key (`in-1`,
    /// `key-1`, ...)
    pub routes: Mutex<HashMap<String, Route>>,
    pub stats: Mutex<EngineStats>,
    pub stop: AtomicBool,
    /// Frames for the preview encoder
    pub preview: Mutex<Option<crate::preview::Tap>>,
    /// Routes of the audio receivers
    pub audio_routes: Mutex<Vec<Option<Route>>>,
    pub audio: Mutex<audio::AudioStats>,
    /// Which grains this mixer writes (an update without interruption,
    /// mxl-handover)
    pub handover: Arc<mxl_handover::Handover>,
}

impl Shared {
    /// `audio_inputs`: the audio receivers (the inputs at start).
    pub fn new(control: Control, audio_inputs: usize) -> Arc<Shared> {
        Shared::with_handover(
            control,
            audio_inputs,
            Arc::new(mxl_handover::Handover::active()),
        )
    }

    /// [`Shared::new`] of a mixer that starts as `handover` says (a standby).
    pub fn with_handover(
        control: Control,
        audio_inputs: usize,
        handover: Arc<mxl_handover::Handover>,
    ) -> Arc<Shared> {
        Arc::new(Shared {
            control: Mutex::new(control),
            routes: Mutex::new(HashMap::new()),
            stats: Mutex::new(EngineStats::default()),
            stop: AtomicBool::new(false),
            preview: Mutex::new(None),
            audio_routes: Mutex::new(vec![None; audio_inputs]),
            audio: Mutex::new(audio::AudioStats::default()),
            handover,
        })
    }

    pub fn control(&self) -> std::sync::MutexGuard<'_, Control> {
        self.control.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Run the engine on this thread until `shared.stop`.
pub fn run(
    config: Config,
    api: Api,
    shared: Arc<Shared>,
    mut outputs: Outputs,
    mut audio: Option<audio::AudioPath>,
    chosen: backend::Chosen,
) {
    crate::realtime::apply(true);
    let clock = Clock::new(api.clone());
    let f = config.format;
    let rate = mxlio::rational(f.rate_n, f.rate_d);
    let (width, height) = (f.width as usize, f.height as usize);
    let interval = config.interval();
    let mut compositor = chosen.compositor;
    // Sized by the topology; made again when it changes (between frames).
    let mut topology_rev = 0u64;
    let mut outputs_changed = true;
    let mut sources: Vec<SourceKind> = Vec::new();
    let mut inputs: Vec<VideoInput> = Vec::new();
    let mut instances = Instances::default();
    let mut mes = 0usize;
    // Scenes, drawn every frame before the MEs (each is an output), a scene
    // in another first.
    let mut n_scenes = 0usize;
    let hold_max_ns = config.hold_max.as_nanos() as u64;
    let wait_ns = if config.read_offset == 0 {
        config.input_wait_ns
    } else {
        0
    };
    {
        let mut st = lock(&shared.stats);
        st.running = true;
        st.format = f.name();
        st.threads = config.threads;
        st.simd = crate::compositor::kernels::simd_level();
        st.backend = compositor.name();
        st.adapter = chosen.adapter;
        st.gpu_flows = chosen.gpu_flows;
    }
    // One decision for the whole frame (on the time of
    // all drawings together): one thread while that takes under 70% of the
    // frame interval, parallel strips only to keep up.
    let mut threading = crate::compositor::mixer10::Threading::default();
    let mut n = clock.index_now(&rate) + 1;
    tracing::info!(
        "engine: {} on {} threads ({})",
        f.name(),
        config.threads,
        crate::compositor::kernels::simd_level(),
    );
    while !shared.stop.load(Ordering::Relaxed) {
        let t_n = clock.index_to_time(&rate, n);
        clock.sleep_until(t_n);
        let now_index = clock.index_now(&rate);
        if now_index > n + 1 {
            // More than a frame late: skip to now.
            let skipped = now_index - n - 1;
            lock(&shared.stats).missed += skipped;
            n = now_index;
            continue;
        }
        let started = Instant::now();
        let now = clock.now();
        let parallel = config.parallel.unwrap_or_else(|| threading.parallel());

        // A new topology: inputs, MEs, scenes and outputs follow.
        let rev = lock(&shared.control).topology_rev;
        if rev != topology_rev {
            topology_rev = rev;
            let (ids, kinds, t) = {
                let c = lock(&shared.control);
                let ids: Vec<String> = c.sources.iter().map(|s| s.id.clone()).collect();
                let kinds: Vec<SourceKind> = c.sources.iter().map(|s| s.kind).collect();
                (ids, kinds, c.topology().clone())
            };
            sources = kinds;
            // Inputs come first in the source list; a kept one keeps its
            // reader.
            let n_inputs = t.inputs.len();
            let mut old: HashMap<String, VideoInput> =
                inputs.drain(..).map(|i| (i.name.clone(), i)).collect();
            inputs = ids[..n_inputs]
                .iter()
                .map(|id| {
                    old.remove(id)
                        .unwrap_or_else(|| VideoInput::new(id.clone()))
                })
                .collect();
            for (_, gone) in old {
                gone.close(&mut instances);
            }
            mes = t.mes.len();
            n_scenes = t.scenes.len();
            outputs.sync(&config, &t);
            outputs_changed = true;
            tracing::info!(
                "engine: {} input and key receivers, {} ME(s), {} outputs",
                inputs.len(),
                mes,
                outputs.list.len()
            );
        }

        // Outputs opened (a new ME's) or closed: their mixers and counters.
        if outputs.take_opened() || outputs_changed {
            outputs_changed = false;
            compositor.outputs_changed();
            let mut st = lock(&shared.stats);
            let mut kept: HashMap<String, OutputStatus> =
                st.outputs.drain(..).map(|o| (o.key.clone(), o)).collect();
            st.outputs = outputs
                .list
                .iter()
                .map(|o| {
                    kept.remove(&o.key).unwrap_or_else(|| OutputStatus {
                        key: o.key.clone(),
                        label: o.label.clone(),
                        flow_id: o.flow_id.to_string(),
                        ..Default::default()
                    })
                })
                .collect();
        }

        // Routes from IS-05.
        {
            let routes = lock(&shared.routes);
            // A GPU reads the grains through writable views of them.
            let writable = compositor.name() == "gpu";
            let gpu_flows = compositor.gpu_flows();
            for input in inputs.iter_mut() {
                input.set_route(&mut instances, routes.get(&input.name).cloned());
                input.writable = writable;
                input.gpu_flows = gpu_flows;
            }
        }
        shared.handover.set_ready(outputs.all_open());
        // A standby, or a mixer that handed over: no grain of this frame
        // (the other mixer writes it). The inputs stay open, the engine on
        // time. A standby with the state draws the frame all the same, into
        // a scratch buffer: threads, caches and the GPU are warm when it
        // takes over (cold, its first frames on a show came late).
        let dry = !shared.handover.writes(n);
        if dry && !shared.handover.warms() {
            for input in inputs.iter_mut() {
                input.poll(&api, &mut instances, &clock, now);
            }
            lock(&shared.stats).index = n;
            n += 1;
            continue;
        }
        let crate::control::FrameAll {
            topology_rev: frame_rev,
            mes: me_outs,
            scenes: scene_frames,
            scene_order,
            players: mp_frames,
            stills,
            clips,
            input_alpha,
        } = lock(&shared.control).frame_all(t_n);
        // A topology changed since the check above: next frame.
        if frame_rev != topology_rev {
            continue;
        }

        // The sources the outputs draw.
        let mut needed: Vec<usize> = Vec::new();
        for (m, o) in me_outs.iter().enumerate() {
            scene::sources_of(&o.frame.program, &o.keyers, &o.dsks, &mut needed);
            if outputs.has(m, OutputKind::Preview) {
                scene::sources_of(&o.frame.preview, &o.keyers, &o.dsks, &mut needed);
            }
        }
        // Every scene is drawn (an output): its sources.
        for f in &scene_frames {
            f.sources(&mut needed);
        }
        for (input, alpha) in inputs.iter_mut().zip(&input_alpha) {
            input.alpha_setting = *alpha;
        }
        let input_time = clock.index_to_time(&rate, n.saturating_sub(config.read_offset));
        let frames: Vec<Option<InputFrame>> = inputs
            .iter_mut()
            .enumerate()
            .map(|(i, input)| {
                if needed.contains(&i) {
                    input.frame(
                        &api,
                        &mut instances,
                        &clock,
                        input_time,
                        now,
                        wait_ns,
                        hold_max_ns,
                    )
                } else {
                    input.poll(&api, &mut instances, &clock, now);
                    None
                }
            })
            .collect();

        // The frame's drawings: the scenes (each also an output), the MEs
        // highest first (ME 2 and up into their frames: re-entry), ME 1's
        // clean feed, its programme over it, the previews.
        let host = EngineSources {
            frames: &frames,
            stills: &stills,
            players: &mp_frames,
            clips: &clips,
            width,
            height,
        };
        let job = {
            let host_src = |at: SrcRef| host.source(at).map(|s| JobSrc::of(at, &s));
            // What source `i` is to a drawing of scene `scene` or ME `me`.
            let info = |i: usize, scene: Option<usize>, me: Option<usize>| -> Option<JobSrc> {
                let Some(kind) = sources.get(i) else {
                    // A still of the media pool, straight (past the sources).
                    return host_src(SrcRef::Still(i - sources.len()));
                };
                match kind {
                    SourceKind::Input(_) => host_src(SrcRef::Input(i)),
                    SourceKind::MediaPlayer(j) => host_src(SrcRef::Player(*j)),
                    // A scene: drawn before (not itself).
                    SourceKind::Scene(k) => (*k < n_scenes && scene != Some(*k))
                        .then(|| JobSrc::drawn(SrcRef::Scene(*k), width, height)),
                    // An ME after this one (re-entry); a scene shows none.
                    SourceKind::Me(j) => me
                        .filter(|m| *j > *m && *j < mes)
                        .map(|_| JobSrc::drawn(SrcRef::Me(*j), width, height)),
                }
            };
            let clip_src = |c: usize, i: usize| host_src(SrcRef::Clip { clip: c, frame: i });
            let mut drawings = Vec::new();
            for &j in &scene_order {
                let Some(f) = scene_frames.get(j) else {
                    continue;
                };
                drawings.push(Drawing {
                    target: Target::Scene(j),
                    output: outputs.find(j, OutputKind::Scene),
                    background: Some(BLACK10),
                    layers: f.layers(&|i| info(i, Some(j), None)),
                    over: None,
                });
            }
            for m in (0..mes).rev() {
                let o = &me_outs[m];
                let src = |i: usize| info(i, None, Some(m));
                let layers = |scene: &[crate::vision::transition::SceneLayer]| {
                    scene::layers(
                        scene, &src, &clip_src, &o.keyers, &o.dsks, f.width, f.height,
                    )
                };
                if m > 0 {
                    // An ME's programme: its frame (re-entry), its output.
                    drawings.push(Drawing {
                        target: Target::Me(m),
                        output: outputs.find(m, OutputKind::Program),
                        background: Some(BLACK10),
                        layers: layers(&o.frame.program),
                        over: None,
                    });
                } else {
                    // ME 1: programme and clean feed straight into the
                    // grains. The programme is the clean feed plus DSKs and
                    // FTB on top: the clean feed is drawn first, and the
                    // programme is a copy of it with only those layers drawn
                    // over it.
                    let clean_idx = outputs.find(0, OutputKind::Clean);
                    let prog = &o.frame.program;
                    let clean = &o.frame.clean;
                    if let Some(ci) = clean_idx {
                        drawings.push(Drawing {
                            target: Target::Output(ci),
                            output: None,
                            background: Some(BLACK10),
                            layers: layers(clean),
                            over: None,
                        });
                    }
                    if let Some(pi) = outputs.find(0, OutputKind::Program) {
                        let on_top = prog.len() >= clean.len() && prog[..clean.len()] == clean[..];
                        drawings.push(Drawing {
                            target: Target::Output(pi),
                            output: None,
                            background: Some(BLACK10),
                            layers: layers(prog),
                            over: clean_idx
                                .filter(|_| on_top)
                                .map(|ci| (Target::Output(ci), layers(&prog[clean.len()..]))),
                        });
                    }
                }
                if let Some(vi) = outputs.find(m, OutputKind::Preview) {
                    drawings.push(Drawing {
                        target: Target::Output(vi),
                        output: None,
                        background: Some(BLACK10),
                        layers: layers(&o.frame.preview),
                        over: None,
                    });
                }
            }
            FrameJob {
                index: n,
                width,
                height,
                interval,
                parallel,
                drawings,
            }
        };
        let pgm = outputs.find(0, OutputKind::Program);
        let pvw = outputs.find(0, OutputKind::Preview);
        if dry {
            let size = outputs
                .list
                .first()
                .map_or(0, |o| o.writer.grain_size(height));
            let _ = compositor.render(&job, &host, &mut DrySink(vec![0; size]));
            drop(job);
            if config.parallel.is_none() {
                threading.took(parallel, started.elapsed().as_secs_f64(), interval);
            }
            lock(&shared.stats).index = n;
            n += 1;
            continue;
        }
        let drawn = compositor.render(
            &job,
            &host,
            &mut EngineSink {
                outputs: &mut outputs,
                n,
                preview: &shared.preview,
                pgm,
                pvw,
                open: HashMap::new(),
                height,
            },
        );
        drop(job);
        // Where the GPU took the inputs from, what it published.
        let report = compositor.report();
        if let Some(r) = &report {
            for (i, input) in inputs.iter_mut().enumerate() {
                input.from = if r.inputs_gpu.contains(&i) {
                    input.counters.gpu_copy += 1;
                    Some("gpu-copy")
                } else if r.inputs_host.contains(&i) {
                    Some("host")
                } else {
                    None
                };
                let native = r.inputs_native.contains(&i);
                input.gpu_copy_kind = if r.inputs_dropped.contains(&i) {
                    input.counters.gpu_copy_dropped += 1;
                    Some("agent-dropped")
                } else if native {
                    Some("native")
                } else if r.inputs_agent.contains(&i) {
                    Some("agent")
                } else {
                    None
                };
                if native && r.inputs_gpu.contains(&i) {
                    input.counters.gpu_copy_native += 1;
                }
                if r.inputs_fallback.contains(&i) {
                    input.counters.gpu_copy_fallback += 1;
                    if r.inputs_unwaited.contains(&i) {
                        input.counters.gpu_copy_unwaited += 1;
                    }
                }
            }
        }
        if compositor.failed() {
            // The GPU can't draw: the CPU does from the next frame on (a
            // restart tries the GPU again).
            tracing::error!("engine: the GPU failed, drawing on the CPU from now on");
            compositor = backend::Chosen::cpu(&config).compositor;
            outputs_changed = true;
            let mut st = lock(&shared.stats);
            st.backend = compositor.name();
            st.adapter = None;
            st.backend_fallbacks += 1;
            st.gpu_flows = "off (drawing on the CPU)".into();
        }
        {
            let mut st = lock(&shared.stats);
            if let Some(r) = &report {
                for &o in &r.outputs_gpu {
                    if let Some(os) = st.outputs.get_mut(o) {
                        os.gpu_copy += 1;
                    }
                }
                for &o in &r.outputs_skipped {
                    if let Some(os) = st.outputs.get_mut(o) {
                        os.host_skipped += 1;
                    }
                }
                let g = &mut st.gpu;
                g.frames += 1;
                g.upload_ms += r.gpu_ms[0];
                g.draw_ms += r.gpu_ms[1];
                g.download_ms += r.gpu_ms[2];
                g.uploaded_bytes += r.uploaded;
                g.device_copied_bytes += r.device_copied;
                g.redrawn += r.redrawn as u64;
            }
            for d in drawn {
                let Some(os) = st.outputs.get_mut(d.output) else {
                    continue;
                };
                if d.ok {
                    os.frames += 1;
                    os.render.add(d.seconds * 1e3);
                    os.parallel = d.parallel;
                } else {
                    os.errors += 1;
                }
            }
        }

        // Programme audio for this frame.
        if let Some(a) = audio.as_mut() {
            a.set_routes(&mut instances, &lock(&shared.audio_routes));
            let t1 = clock.index_to_time(&rate, n + 1);
            let (w0, w1) = {
                let c = lock(&shared.control);
                (
                    c.audio_weights(t_n, a.inputs()),
                    c.audio_weights(t1, a.inputs()),
                )
            };
            let offset = config.read_offset * f.frame_ns();
            a.frame(
                &api,
                &mut instances,
                &clock,
                t_n,
                t1,
                offset,
                &w0,
                &w1,
                config.input_wait_ns,
            );
            if a.stats.frames % 25 == 1 {
                *lock(&shared.audio) = a.stats.clone();
            }
        }

        // The preview mosaic: the sources' pictures.
        if let Some(tap) = lock(&shared.preview).as_mut() {
            if tap.wants_sources() {
                let pics: Vec<Option<(&[u8], usize, usize)>> = frames
                    .iter()
                    .map(|fr| {
                        fr.as_ref()
                            .map(|fr| (unsafe { fr.grain.data() }, fr.width, fr.height))
                    })
                    .collect();
                tap.offer_sources(&pics);
            }
            tap.frame_done();
        }

        let secs = started.elapsed().as_secs_f64();
        if config.parallel.is_none() {
            threading.took(parallel, secs, interval);
        }
        shared.handover.wrote(n);
        let mut st = lock(&shared.stats);
        st.frames += 1;
        st.index = n;
        st.frame.add(secs * 1e3);
        if clock.now() > clock.index_to_time(&rate, n + 1) {
            st.late += 1;
        }
        if st.frames % 25 == 1 {
            st.inputs = inputs
                .iter()
                .map(|i| InputStatus {
                    id: i.name.clone(),
                    state: i.state,
                    route: i.route().cloned(),
                    flow: i.flow().cloned(),
                    error: i.error.clone(),
                    counters: i.counters,
                    alpha: i.alpha(),
                    alpha_setting: i.alpha_setting,
                    from: i.from,
                    gpu_copy_kind: i.gpu_copy_kind,
                })
                .collect();
        }
        drop(st);
        n += 1;
    }
    lock(&shared.stats).running = false;
    tracing::info!("engine stopped");
}

/// The engine's host sources of a frame: the inputs' grains (read in
/// place), the media pool's stills and clips, the media players.
struct EngineSources<'a> {
    frames: &'a [Option<InputFrame>],
    stills: &'a [Option<crate::media::StillRef>],
    players: &'a [Option<crate::media::StillRef>],
    clips: &'a [Option<crate::clips::ClipRef>],
    width: usize,
    height: usize,
}

impl Sources for EngineSources<'_> {
    fn source(&self, at: SrcRef) -> Option<Source10<'_>> {
        let (w, h) = (self.width, self.height);
        match at {
            SrcRef::Input(i) => {
                let fr = self.frames.get(i)?.as_ref()?;
                // SAFETY: the grain's reader is open for this frame.
                let data = unsafe { fr.grain.data() };
                Source10::new(data, fr.width, fr.height, fr.has_key)
                    .map(|s| s.with_premultiplied(fr.premultiplied))
            }
            SrcRef::Still(j) => Source10::new(&self.stills.get(j)?.as_ref()?.frame, w, h, true),
            SrcRef::Player(j) => Source10::new(&self.players.get(j)?.as_ref()?.frame, w, h, true),
            SrcRef::Clip { clip, frame } => Source10::new(
                self.clips.get(clip)?.as_ref()?.frames.frame(frame)?,
                w,
                h,
                true,
            ),
            SrcRef::Scene(_) | SrcRef::Me(_) => None,
        }
    }

    fn importable(&self, at: SrcRef) -> Option<(*const u8, Arc<dyn std::any::Any + Send + Sync>)> {
        match at {
            SrcRef::Input(i) => {
                let f = self.frames.get(i)?.as_ref()?;
                Some((f.writable?, f.mapped.clone()))
            }
            _ => None,
        }
    }

    fn flow_grain(&self, at: SrcRef) -> Option<crate::compositor::job::FlowGrain> {
        let SrcRef::Input(i) = at else { return None };
        let f = self.frames.get(i)?.as_ref()?;
        let (domain, flow) = f.flow.clone()?;
        Some(crate::compositor::job::FlowGrain {
            domain,
            flow,
            index: f.grain.index,
        })
    }

    fn owner(&self, at: SrcRef) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        Some(match at {
            SrcRef::Still(j) => self.stills.get(j)?.clone()?,
            SrcRef::Player(j) => self.players.get(j)?.clone()?,
            SrcRef::Clip { clip, .. } => self.clips.get(clip)?.clone()?,
            _ => return None,
        })
    }
}

/// A warming standby's frames: drawn into one scratch grain, written
/// nowhere (no grain opened, no GPU copy published).
struct DrySink(Vec<u8>);

impl OutputSink for DrySink {
    fn write(&mut self, _output: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String> {
        f(&mut self.0);
        Ok(())
    }

    fn host_needed(&self, _output: usize) -> bool {
        false
    }
}

/// The output grains of frame `n`; ME 1's PGM and PVW also feed the
/// preview tap.
struct EngineSink<'a> {
    outputs: &'a mut Outputs,
    n: u64,
    preview: &'a Mutex<Option<crate::preview::Tap>>,
    pgm: Option<usize>,
    pvw: Option<usize>,
    /// Grains opened for a GPU, by output
    open: HashMap<usize, crate::mxlio::OpenGrain>,
    /// Lines of a frame (the outputs' grain size)
    height: usize,
}

impl EngineSink<'_> {
    /// ME 1's PGM and PVW to the preview tap.
    fn tap(&self, output: usize, p: &[u8]) {
        if Some(output) == self.pgm {
            if let Some(tap) = lock(self.preview).as_mut() {
                tap.offer_program(p);
            }
        } else if Some(output) == self.pvw {
            if let Some(tap) = lock(self.preview).as_mut() {
                tap.offer_preview(p);
            }
        }
    }
}

impl Drop for EngineSink<'_> {
    /// Grains left open (a frame that failed) are given up.
    fn drop(&mut self) {
        let open: Vec<usize> = self.open.keys().copied().collect();
        for o in open {
            self.cancel(o);
        }
    }
}

impl OutputSink for EngineSink<'_> {
    fn write(&mut self, output: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String> {
        let (pgm, n) = (self.pgm, self.n);
        let mut written: Option<(*const u8, usize)> = None;
        let o = self.outputs.list.get_mut(output).ok_or("no such output")?;
        o.writer
            .write_grain(n, |p| {
                f(p);
                written = Some((p.as_ptr(), p.len()));
            })
            .map_err(|e| {
                if Some(output) == pgm {
                    tracing::warn!("PGM grain {n}: {e}");
                }
                e.to_string()
            })?;
        if let Some((p, len)) = written {
            // SAFETY: just committed to our own ring; overwritten a history later.
            self.tap(output, unsafe { std::slice::from_raw_parts(p, len) });
        }
        Ok(())
    }

    fn open(&mut self, output: usize) -> Result<crate::compositor::job::OpenOutput, String> {
        let n = self.n;
        let o = self.outputs.list.get_mut(output).ok_or("no such output")?;
        let g = o.writer.open_grain(n).map_err(|e| e.to_string())?;
        let open = crate::compositor::job::OpenOutput {
            ptr: g.ptr,
            len: g.len,
            mapped: o.writer.mapped.clone(),
        };
        self.open.insert(output, g);
        Ok(open)
    }

    fn commit(&mut self, output: usize) -> Result<(), String> {
        let g = self.open.remove(&output).ok_or("not open")?;
        let (p, len) = (g.ptr as *const u8, g.len);
        let o = self.outputs.list.get_mut(output).ok_or("no such output")?;
        if let Err(e) = o.writer.commit_grain(g) {
            if Some(output) == self.pgm {
                tracing::warn!("PGM grain {}: {e}", self.n);
            }
            return Err(e.to_string());
        }
        // SAFETY: as in `write`.
        self.tap(output, unsafe { std::slice::from_raw_parts(p, len) });
        Ok(())
    }

    fn cancel(&mut self, output: usize) {
        if let (Some(g), Some(o)) = (self.open.remove(&output), self.outputs.list.get_mut(output)) {
            o.writer.cancel_grain(g);
        }
    }

    fn flow(&self, output: usize) -> Option<crate::compositor::job::OutputFlow> {
        let o = self.outputs.list.get(output)?;
        let instance = o.writer.instance().clone();
        Some(crate::compositor::job::OutputFlow {
            domain: instance.domain.clone(),
            flow: o.flow_id,
            grain_size: o.writer.grain_size(self.height),
            instance,
        })
    }

    /// The preview tap reads ME 1's PGM and PVW grains.
    fn host_needed(&self, output: usize) -> bool {
        (Some(output) == self.pgm || Some(output) == self.pvw) && lock(self.preview).is_some()
    }

    fn skip(&mut self, output: usize) -> Result<(), String> {
        let n = self.n;
        let o = self.outputs.list.get_mut(output).ok_or("no such output")?;
        o.writer.write_invalid(n).map_err(|e| e.to_string())
    }
}
