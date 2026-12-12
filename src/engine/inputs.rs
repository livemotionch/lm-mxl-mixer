//! Video inputs: an IS-05 route (domain, flow) becomes a reader, and per
//! output frame the grain to draw.
//!
//! For output grain `N` the input's grain at the time of output grain
//! `N − read_offset` is wanted (a writer finishes grain `M` shortly after
//! its TAI time; one grain back is always complete). If it isn't there:
//!
//! - the writer is behind (or the grain still partial, a writer that commits
//!   slices): the newest complete grain before it (**late**);
//! - nothing newer than what was drawn last: that again (**held**), for up
//!   to `MIXER_HOLD_MAX_S`, also when the writer stopped or its flow went
//!   away (the old reader stays open, so the memory of the last grain stays
//!   mapped, until a new reader has a grain);
//! - after that, or never seen: black (**missed**).
//!
//! The output never waits for an input (with a read offset of 0 it waits
//! up to `MIXER_INPUT_WAIT_US` for the grain of the same index).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;

use serde::Serialize;
use uuid::Uuid;

use crate::control::AlphaSetting;
use crate::mxlio::flowdef::{Alpha, InputFlow};
use crate::mxlio::{self, Api, Clock, Grain, Instance, MxlError, VideoReader};

/// Where an input's flow is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Route {
    pub domain: PathBuf,
    pub flow: Uuid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InputState {
    /// Not routed
    #[default]
    NoRoute,
    /// Routed; the flow isn't there (yet)
    Waiting,
    /// The flow can't be read (format)
    Unsupported,
    /// Grains as expected
    Ok,
    /// The writer is behind or stopped: an older grain is drawn
    Holding,
    /// Held longer than the hold limit, or nothing to hold: black
    NoSignal,
}

/// Counters of an input since the start.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct InputCounters {
    pub frames: u64,
    /// An older grain than wanted (the writer was behind)
    pub late: u64,
    /// The last grain again
    pub held: u64,
    /// Nothing to draw (black)
    pub missed: u64,
    pub reopened: u64,
    /// Drawn from the flow's GPU copy (mxl-gpu, docs/gpu-backend.md §13)
    pub gpu_copy: u64,
    /// The GPU copy was wanted but not usable (none yet, not there in time,
    /// overwritten while drawn): drawn from the host grain
    pub gpu_copy_fallback: u64,
    /// Of `gpu_copy`: from a native copy (its writer uploads it, in step with
    /// its host grains; mxl-gpu 0.3)
    pub gpu_copy_native: u64,
    /// Of `gpu_copy_fallback`: an agent's copy not there yet and not waited
    /// for (read offset ≤ 1, docs/gpu-backend.md §13)
    pub gpu_copy_unwaited: u64,
    /// From host memory because the input stopped asking for its agent's
    /// copy (`MIXER_GPU_FLOWS_AGENT_DROP`, read offset ≤ 1; not counted in
    /// `gpu_copy_fallback`)
    pub gpu_copy_dropped: u64,
}

struct Open {
    reader: VideoReader,
    flow: InputFlow,
    rate: mxl_sys::Rational,
    inode: Option<u64>,
    /// Lives as long as the reader, and so its grains' mappings: a GPU keeps
    /// grain memory it imported while this lives
    mapped: Arc<()>,
    domain: PathBuf,
    flow_id: Uuid,
    /// The grains mapped writable for a GPU ([`mxlio::GrainFiles`]); `None`
    /// not tried yet, `Some(None)` failed
    files: Option<Option<mxlio::GrainFiles>>,
}

/// One input.
pub struct VideoInput {
    pub name: String,
    route: Option<Route>,
    open: Option<Open>,
    /// A reader that went away, kept while its last grain is held
    stale: Option<Open>,
    /// The reader being opened on the opener thread ([`Instances::ask`])
    pending: Option<Receiver<Result<Open, (InputState, String)>>>,
    /// The grain drawn last and whether it is in `stale`
    last: Option<(Grain, bool)>,
    /// TAI time the last grain was new
    last_new: u64,
    retry_at: u64,
    checked_at: u64,
    pub state: InputState,
    pub error: Option<String>,
    pub counters: InputCounters,
    /// The operator's setting (2.2): `auto` takes the flow's tag
    pub alpha_setting: AlphaSetting,
    /// A GPU draws: give it a writable view of the grains
    /// ([`InputFrame::writable`])
    pub writable: bool,
    /// The GPU takes grains from GPU copies of flows ([`InputFrame::flow`])
    pub gpu_flows: bool,
    /// Where the GPU took the last frame from (`gpu-copy`, `host`)
    pub from: Option<&'static str>,
    /// Who fills its GPU copy: `native` (its writer) or `agent`; `None`
    /// without one
    pub gpu_copy_kind: Option<&'static str>,
}

/// The frame of an input to draw.
#[derive(Clone)]
pub struct InputFrame {
    pub grain: Grain,
    /// The reader's mappings (see `Open::mapped`)
    pub mapped: Arc<()>,
    /// The same grain in a writable view (a GPU imports it from there), while
    /// `mapped` lives
    pub writable: Option<*const u8>,
    /// The flow (domain, id) the grain is of, when it comes from the current
    /// reader and a GPU may take it from the flow's GPU copy instead
    pub flow: Option<(PathBuf, Uuid)>,
    pub width: usize,
    pub height: usize,
    pub has_key: bool,
    /// The fill is premultiplied by the key ([`VideoInput::alpha`])
    pub premultiplied: bool,
}

/// The MXL instances by domain directory, on the opener thread.
pub type Domains = HashMap<PathBuf, Arc<Instance>>;

type Job = Box<dyn FnOnce(&mut Domains) + Send>;

/// MXL instances by domain directory, shared by all inputs (video and
/// audio), kept by a thread of their own (`mxl-opener`). Making an
/// instance, opening a reader and closing them all take longer than a frame
/// at times: a player that re-created its flows held the engine 80 ms on
/// the dev VM, and the grains it missed were never written. The engine
/// thread only asks ([`Instances::ask`]) and takes the reader at a later
/// frame (meanwhile the last grain is held); a reader or an instance it no
/// longer needs is closed there too ([`Instances::discard`]).
#[derive(Default)]
pub struct Instances {
    tx: Option<mpsc::Sender<Job>>,
}

impl Instances {
    fn run(&mut self, job: Job) {
        let tx = self.tx.get_or_insert_with(|| {
            let (tx, rx) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name("mxl-opener".into())
                .spawn(move || {
                    let mut domains = Domains::new();
                    for job in rx {
                        let run = std::panic::AssertUnwindSafe(|| job(&mut domains));
                        if std::panic::catch_unwind(run).is_err() {
                            tracing::error!("mxl-opener: a job panicked");
                        }
                    }
                })
                .expect("the MXL opener thread");
            tx
        });
        if let Err(mpsc::SendError(job)) = tx.send(job) {
            // Never: the thread ends only when this handle goes.
            tracing::error!("mxl-opener is gone: running a job on the engine thread");
            job(&mut Domains::new());
        }
    }

    /// `f` on the opener thread, in the order asked; its result at a later
    /// frame. A result no longer wanted (the receiver dropped) is dropped
    /// there.
    pub fn ask<T: Send + 'static>(
        &mut self,
        f: impl FnOnce(&mut Domains) -> T + Send + 'static,
    ) -> Receiver<T> {
        let (tx, rx) = mpsc::channel();
        self.run(Box::new(move |d| {
            let _ = tx.send(f(d));
        }));
        rx
    }

    /// Closed on the opener thread (a reader, its mappings, the last
    /// reference to an instance).
    pub fn discard<T: Send + 'static>(&mut self, x: T) {
        self.run(Box::new(move |_| drop(x)));
    }

    /// Stop handing out `instance` for its domain: the next open makes a
    /// new one. An MXL instance keeps one reader per flow id while anything
    /// holds it (a held grain does), so a flow its writer re-created would
    /// otherwise be opened again as the same invalid reader. Readers of the
    /// old instance keep it alive until they are dropped. Asked before the
    /// open that follows, so done before it.
    pub fn evict(&mut self, instance: &Arc<Instance>) {
        let instance = instance.clone();
        self.run(Box::new(move |domains| {
            if domains
                .get(&instance.domain)
                .is_some_and(|i| Arc::ptr_eq(i, &instance))
            {
                tracing::info!(
                    "MXL domain {}: a new instance for re-created flows",
                    instance.domain.display()
                );
                domains.remove(&instance.domain);
            }
        }));
    }
}

/// On the opener thread: the domain's instance, made on first use.
pub fn instance(domains: &mut Domains, api: &Api, domain: &Path) -> Result<Arc<Instance>, String> {
    if let Some(i) = domains.get(domain) {
        return Ok(i.clone());
    }
    let i = Instance::new(api, domain)?;
    domains.insert(domain.to_path_buf(), i.clone());
    Ok(i)
}

/// On the opener thread: a reader of the route's flow, its grains mapped
/// for a GPU when `writable`.
fn open_flow(
    domains: &mut Domains,
    api: &Api,
    name: &str,
    route: &Route,
    writable: bool,
) -> Result<Open, (InputState, String)> {
    let inst = instance(domains, api, &route.domain).map_err(|e| (InputState::Waiting, e))?;
    let def = inst
        .flow_def(route.flow)
        .map_err(|e| (InputState::Waiting, format!("flow {}: {e}", route.flow)))?;
    let flow = InputFlow::parse(&def).map_err(|e| (InputState::Unsupported, e))?;
    if let Some(why) = flow.unsupported() {
        return Err((InputState::Unsupported, why));
    }
    let reader = inst
        .video_reader(route.flow)
        .map_err(|e| (InputState::Waiting, format!("reader: {e}")))?;
    let rate = reader
        .grain_rate()
        .map_err(|e| (InputState::Waiting, format!("rate: {e}")))?;
    let files = writable.then(|| grain_files(&reader, &route.domain, route.flow, name));
    Ok(Open {
        reader,
        flow,
        rate,
        inode: mxlio::flow_inode(&route.domain, route.flow),
        mapped: Arc::new(()),
        domain: route.domain.clone(),
        flow_id: route.flow,
        files,
    })
}

/// The grains mapped writable for a GPU; `None` when that failed (copied).
fn grain_files(
    reader: &VideoReader,
    domain: &Path,
    flow: Uuid,
    name: &str,
) -> Option<mxlio::GrainFiles> {
    match reader
        .grain_count()
        .map_err(|e| e.to_string())
        .and_then(|c| mxlio::GrainFiles::open(domain, flow, c).map_err(|e| e.to_string()))
    {
        Ok(f) => Some(f),
        Err(e) => {
            tracing::warn!("{name}: grains not mapped for the GPU ({e}): copied");
            None
        }
    }
}

const RETRY_NS: u64 = 1_000_000_000;
const CHECK_NS: u64 = 1_000_000_000;

/// The newest complete, valid grain to draw instead of grain `wanted` (not
/// there, or partial) — older than `wanted`, newer than `last` (the grain
/// drawn last from this reader) — given the writer's `head`. With `wanted`
/// `None` (the reader is far behind): the newest complete grain.
///
/// The head is the newest grain the writer *began* committing: a writer that
/// commits slices (a grain in batches over its period) has its head partial
/// until the period ends, so the grain before it is the newest complete one.
/// (2.6 took only the head, and only when it was older than `wanted`: with
/// such a writer at a read offset of 1 the grain wanted is the head itself,
/// still partial, and the last grain was drawn again and again.)
fn newest_complete(
    head: u64,
    wanted: Option<u64>,
    last: Option<u64>,
    grain: impl Fn(u64) -> Option<Grain>,
) -> Option<Grain> {
    let top = match wanted {
        Some(w) => head.min(w.checked_sub(1)?),
        None => head,
    };
    // The head (partial at most while it is written) or the grain before.
    for i in [Some(top), top.checked_sub(1)].into_iter().flatten() {
        if last.is_some_and(|l| i <= l) {
            return None;
        }
        if let Some(g) = grain(i) {
            if g.index == i && !g.invalid() {
                return Some(g);
            }
        }
    }
    None
}

impl VideoInput {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            route: None,
            open: None,
            stale: None,
            pending: None,
            last: None,
            last_new: 0,
            retry_at: 0,
            checked_at: 0,
            state: InputState::NoRoute,
            error: None,
            counters: InputCounters::default(),
            alpha_setting: AlphaSetting::Auto,
            writable: false,
            gpu_flows: false,
            from: None,
            gpu_copy_kind: None,
        }
    }

    pub fn route(&self) -> Option<&Route> {
        self.route.as_ref()
    }

    /// How its fill is drawn: the setting, or with `auto` the flow's tag
    /// (straight without a flow).
    pub fn alpha(&self) -> Alpha {
        self.alpha_setting.resolve(self.flow().map(|f| f.alpha))
    }

    /// The flow's definition, once open.
    pub fn flow(&self) -> Option<&InputFlow> {
        self.open.as_ref().or(self.stale.as_ref()).map(|o| &o.flow)
    }

    /// A new route (`None`: unrouted). The current picture is held until the
    /// new flow has a grain.
    pub fn set_route(&mut self, instances: &mut Instances, route: Option<Route>) {
        if self.route == route {
            return;
        }
        self.route = route;
        self.pending = None;
        self.retire(instances);
        if self.route.is_none() {
            if let Some(s) = self.stale.take() {
                instances.discard(s);
            }
            self.last = None;
            self.state = InputState::NoRoute;
        }
        self.retry_at = 0;
    }

    /// Keep the current reader only for the held grain (closed otherwise,
    /// on the opener thread).
    fn retire(&mut self, instances: &mut Instances) {
        if let Some(o) = self.open.take() {
            match &mut self.last {
                Some((_, in_stale)) if !*in_stale => {
                    self.stale = Some(o);
                    *in_stale = true;
                }
                _ => instances.discard(o),
            }
        }
    }

    /// Everything it holds closed on the opener thread (an input the
    /// topology no longer has).
    pub fn close(mut self, instances: &mut Instances) {
        self.pending = None;
        instances.discard((self.open.take(), self.stale.take()));
    }

    /// The reader: asked of the opener thread (at most once per
    /// `RETRY_NS`), taken once it is there.
    fn try_open(&mut self, api: &Api, instances: &mut Instances, now: u64) {
        let Some(route) = self.route.clone() else {
            return;
        };
        if let Some(rx) = &self.pending {
            let result = match rx.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.pending = None;
                    return;
                }
            };
            self.pending = None;
            self.opened(&route, result);
            return;
        }
        if now < self.retry_at {
            return;
        }
        self.retry_at = now + RETRY_NS;
        let (api, name, writable) = (api.clone(), self.name.clone(), self.writable);
        self.pending =
            Some(instances.ask(move |domains| open_flow(domains, &api, &name, &route, writable)));
    }

    fn opened(&mut self, route: &Route, result: Result<Open, (InputState, String)>) {
        match result {
            Ok(o) => {
                tracing::info!(
                    "{}: reading {} ({} {}x{} {}/{})",
                    self.name,
                    route.flow,
                    o.flow.media_type,
                    o.flow.width,
                    o.flow.height,
                    o.rate.numerator,
                    o.rate.denominator
                );
                self.open = Some(o);
                self.error = None;
                if self.counters.frames > 0 {
                    self.counters.reopened += 1;
                }
            }
            Err((state, e)) => {
                if self.error.as_deref() != Some(e.as_str()) {
                    tracing::warn!("{}: {e}", self.name);
                }
                if self.last.is_none() {
                    self.state = state;
                }
                self.error = Some(e);
            }
        }
    }

    /// Once a second: a flow re-created by its writer (new inode) is opened
    /// again.
    fn check(&mut self, instances: &mut Instances, now: u64) {
        if now < self.checked_at + CHECK_NS {
            return;
        }
        self.checked_at = now;
        if let (Some(route), Some(o)) = (&self.route, &self.open) {
            let inode = mxlio::flow_inode(&route.domain, route.flow);
            if inode != o.inode {
                tracing::info!("{}: the flow was re-created; opening it again", self.name);
                instances.evict(o.reader.instance());
                self.retire(instances);
                self.retry_at = 0;
            }
        }
    }

    /// The grain to draw for the output frame whose input time is `time`
    /// (TAI ns of output grain `N − read_offset`). `wait_ns`: how long the
    /// grain may be waited for (read offset 0).
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &mut self,
        api: &Api,
        instances: &mut Instances,
        clock: &Clock,
        time: u64,
        now: u64,
        wait_ns: u64,
        hold_max_ns: u64,
    ) -> Option<InputFrame> {
        self.route.as_ref()?;
        self.check(instances, now);
        if self.open.is_none() {
            self.try_open(api, instances, now);
        }
        self.counters.frames += 1;
        let mut new_grain = None;
        if let Some(o) = &self.open {
            let index = clock.time_to_index(&o.rate, time);
            let got = if wait_ns > 0 {
                o.reader.wait_grain(index, wait_ns)
            } else {
                o.reader.grain(index)
            };
            match got {
                Ok(Some(g)) if !g.invalid() => new_grain = Some((g, false)),
                Ok(_) => {
                    // Not there (not yet, or partial): the newest complete
                    // grain before it, if newer than the last one drawn.
                    if let Ok(head) = o.reader.head() {
                        let last = self
                            .last
                            .as_ref()
                            .and_then(|(l, st)| (!*st).then_some(l.index));
                        new_grain = newest_complete(head, Some(index), last, |i| {
                            o.reader.grain(i).ok().flatten()
                        })
                        .map(|g| (g, true));
                    }
                }
                Err(MxlError::TooLate) => {
                    // Far behind the writer (a clock offset): its newest
                    // complete grain.
                    if let Ok(head) = o.reader.head() {
                        new_grain =
                            newest_complete(head, None, None, |i| o.reader.grain(i).ok().flatten())
                                .map(|g| (g, true));
                    }
                }
                Err(e) => {
                    // Opened again on a new instance (the old one would hand
                    // back the same reader), at most once per RETRY_NS: a
                    // reader that fails right after opening is not retried
                    // every frame.
                    if self.error.as_deref() != Some(e.to_string().as_str()) {
                        tracing::warn!("{}: {e}; opening the flow again", self.name);
                    }
                    if e == MxlError::FlowInvalid {
                        instances.evict(o.reader.instance());
                    }
                    self.error = Some(e.to_string());
                    self.retire(instances);
                }
            }
        }
        if let Some((g, late)) = new_grain {
            if late {
                self.counters.late += 1;
            }
            // The stale reader is no longer needed once a grain of the
            // current one is drawn.
            if let Some(s) = self.stale.take() {
                instances.discard(s);
            }
            self.last = Some((g, false));
            self.last_new = now;
            self.state = if late {
                InputState::Holding
            } else {
                InputState::Ok
            };
        } else if let Some(_) = &self.last {
            if now.saturating_sub(self.last_new) > hold_max_ns {
                self.counters.missed += 1;
                self.state = InputState::NoSignal;
                return None;
            }
            self.counters.held += 1;
            self.state = InputState::Holding;
        } else {
            self.counters.missed += 1;
            if self.open.is_some() {
                self.state = InputState::NoSignal;
            }
            return None;
        }
        let (grain, in_stale) = self.last?;
        let writable = self.writable;
        let gpu_flows = self.gpu_flows;
        let name = &self.name;
        let o = if in_stale {
            self.stale.as_mut()
        } else {
            self.open.as_mut()
        }?;
        if writable && o.files.is_none() {
            // A GPU took over after the reader was opened.
            o.files = Some(grain_files(&o.reader, &o.domain, o.flow_id, name));
        }
        let writable = o
            .files
            .as_ref()
            .and_then(|f| f.as_ref())
            .and_then(|f| f.payload(grain.index, grain.len));
        Some(InputFrame {
            grain,
            mapped: o.mapped.clone(),
            writable,
            // A held grain of a reader that went away (its flow re-created
            // or re-routed) is not the flow's grain of that index any more.
            flow: (gpu_flows && !in_stale).then(|| (o.domain.clone(), o.flow_id)),
            width: o.flow.width,
            height: o.flow.height,
            has_key: o.flow.has_key(),
            premultiplied: o.flow.has_key()
                && self.alpha_setting.resolve(Some(o.flow.alpha)) == Alpha::Premultiplied,
        })
    }

    /// For inputs no output draws this frame: keep the reader open and the
    /// state current, cheaply (once a second).
    pub fn poll(&mut self, api: &Api, instances: &mut Instances, clock: &Clock, now: u64) {
        if self.route.is_none() || now < self.checked_at + CHECK_NS {
            return;
        }
        self.check(instances, now);
        if self.open.is_none() {
            self.try_open(api, instances, now);
        }
        if let Some(o) = &self.open {
            let fresh = o.reader.head().ok().and_then(|h| {
                let t = clock.index_to_time(&o.rate, h);
                Some(now.saturating_sub(t) < 500_000_000)
            });
            self.state = match fresh {
                Some(true) => InputState::Ok,
                _ => InputState::NoSignal,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Grains `0..=complete` complete, `partial` (if any) begun.
    fn ring(complete: u64) -> impl Fn(u64) -> Option<Grain> {
        move |i| {
            (i <= complete).then_some(Grain {
                index: i,
                ptr: std::ptr::null(),
                len: 0,
                flags: 0,
            })
        }
    }

    #[test]
    fn a_partial_head_gives_the_grain_before() {
        // Read offset 1, a writer committing slices: grain 99 wanted, still
        // partial (the head); 98 complete. 2.6 held the last grain (97).
        let g = newest_complete(99, Some(99), Some(97), ring(98)).unwrap();
        assert_eq!(g.index, 98);
        // Never seen before.
        assert_eq!(
            newest_complete(99, Some(99), None, ring(98)).unwrap().index,
            98
        );
        // 98 already drawn: nothing newer, held.
        assert!(newest_complete(99, Some(99), Some(98), ring(98)).is_none());
    }

    #[test]
    fn a_writer_behind() {
        // Whole grains: 100 wanted, head 98 complete.
        assert_eq!(
            newest_complete(98, Some(100), Some(97), ring(98))
                .unwrap()
                .index,
            98
        );
        // Head 98 partial (slices), 97 complete and newer than 96.
        assert_eq!(
            newest_complete(98, Some(100), Some(96), ring(97))
                .unwrap()
                .index,
            97
        );
        // ... but not newer than 97.
        assert!(newest_complete(98, Some(100), Some(97), ring(97)).is_none());
    }

    #[test]
    fn far_behind_takes_the_newest_complete() {
        assert_eq!(
            newest_complete(500, None, Some(10), ring(500))
                .unwrap()
                .index,
            500
        );
        assert_eq!(
            newest_complete(500, None, None, ring(499)).unwrap().index,
            499
        );
    }

    #[test]
    fn invalid_grains_are_not_drawn() {
        let g = |i: u64| {
            Some(Grain {
                index: i,
                ptr: std::ptr::null(),
                len: 0,
                flags: if i == 98 {
                    mxl_sys::MXL_GRAIN_FLAG_INVALID
                } else {
                    0
                },
            })
        };
        assert_eq!(newest_complete(99, Some(99), None, g).unwrap().index, 97);
        assert!(newest_complete(0, Some(0), None, ring(0)).is_none());
    }
}
