//! Updates without interruption: a second mixer (the new version) takes
//! over the output flows of a running one at a grain index, so consumers
//! never see a missing grain (lm-mxl-stack docs/function-handover.md).
//!
//! The new mixer starts as a **standby** (`LM_HANDOVER=standby`): it opens
//! its output flows (MXL lets several writers hold one flow; only the last
//! one to let go deletes it), reads its inputs, but writes no grain, does
//! not register in NMOS, does not save its state and refuses control.
//! The orchestrator then
//!
//! 1. **freezes** the running mixer (`POST /api/v1/handover/freeze`): it
//!    refuses control from then on and answers its state (saved state, what
//!    is on air, its IS-05 connections). Refused while something moves (a
//!    transition, a fade): asked again until it settles;
//! 2. **loads** that state into the standby (`POST …/load`); waits until it
//!    is **ready** (`GET …`: every output open);
//! 3. picks grain `at` (about a second ahead) and tells the running mixer
//!    to **release** its flows there (it writes grains below `at`) and the
//!    standby to **activate** there (it writes grains from `at`);
//! 4. once the new mixer wrote `at`, stops the old one (it neither saves its
//!    state nor removes its output domain: they are the new one's now) and
//!    **registers** the new one in NMOS (`POST …/register`).
//!
//! `POST …/abort` undoes a step on either side: the old mixer writes again
//! (its writers are still open) and takes control again; a standby goes
//! back to waiting.
//!
//! A standby started while nobody else writes its flows (no other process
//! holds the programme flow's lock: after a reboot, or a crash of the old
//! mixer) is active at once: a container that keeps `LM_HANDOVER=standby`
//! after the handover never waits for a handover that can't come.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::api::App;
use crate::control::Saved;
use crate::vision::me::MeLive;

/// No grain index: never (standby) or no end (active).
pub const NEVER: u64 = u64::MAX;

/// How long a freeze holds without a release (the orchestrator went away).
const FREEZE_DEFAULT: Duration = Duration::from_secs(60);

/// An `at` must leave the engines this many grains to see it coming.
const MIN_LEAD: u64 = 2;

/// The handover state shared by the engine and the API.
pub struct Handover {
    /// The first grain this mixer writes (`NEVER`: a standby)
    write_from: AtomicU64,
    /// The first grain it no longer writes (`NEVER`: no end)
    write_until: AtomicU64,
    /// The last grain the engine wrote (0: none yet)
    pub last_written: AtomicU64,
    /// The engine has every output of the current topology open
    pub outputs_ready: AtomicBool,
    /// A standby got its state ([`load`])
    loaded: AtomicBool,
    /// Control is refused until then (freeze)
    frozen_until: Mutex<Option<Instant>>,
    /// Registered in NMOS on the orchestrator's word (standby only)
    pub registered: AtomicBool,
}

impl Default for Handover {
    fn default() -> Self {
        Handover::active()
    }
}

impl Handover {
    /// A mixer that writes from its start.
    pub fn active() -> Handover {
        Handover {
            write_from: AtomicU64::new(0),
            write_until: AtomicU64::new(NEVER),
            last_written: AtomicU64::new(0),
            outputs_ready: AtomicBool::new(false),
            loaded: AtomicBool::new(true),
            frozen_until: Mutex::new(None),
            registered: AtomicBool::new(true),
        }
    }

    /// A standby: writes nothing until activated.
    pub fn standby() -> Handover {
        let h = Handover::active();
        h.write_from.store(NEVER, Ordering::SeqCst);
        h.loaded.store(false, Ordering::SeqCst);
        h.registered.store(false, Ordering::SeqCst);
        h
    }

    /// Whether the engine writes grain `n`.
    pub fn writes(&self, n: u64) -> bool {
        n >= self.write_from.load(Ordering::Relaxed) && n < self.write_until.load(Ordering::Relaxed)
    }

    /// The engine wrote grain `n`.
    pub fn wrote(&self, n: u64) {
        self.last_written.store(n, Ordering::Relaxed);
    }

    /// A standby with the state loaded (also once activated, until its
    /// first grain): it draws every frame it doesn't write (written nowhere)
    /// to be warm when it takes over. Not a mixer that handed over.
    pub fn warms(&self) -> bool {
        self.loaded.load(Ordering::SeqCst) && !self.is_releasing()
    }

    /// Never activated: a standby.
    pub fn is_standby(&self) -> bool {
        self.write_from.load(Ordering::SeqCst) == NEVER
    }

    /// Told to stop writing at some grain (released or releasing).
    pub fn is_releasing(&self) -> bool {
        self.write_until.load(Ordering::SeqCst) != NEVER
    }

    /// Whether this mixer keeps its state and its output domain: it is the
    /// one on air (neither a standby nor one that handed over).
    pub fn owns_state(&self) -> bool {
        !self.is_standby() && !self.is_releasing()
    }

    fn frozen(&self) -> bool {
        let mut f = self.frozen_until.lock().unwrap_or_else(|e| e.into_inner());
        match *f {
            Some(t) if Instant::now() < t => true,
            Some(_) => {
                tracing::warn!("handover: the freeze ran out without a release; control again");
                *f = None;
                false
            }
            None => false,
        }
    }

    fn set_frozen(&self, d: Option<Duration>) {
        *self.frozen_until.lock().unwrap_or_else(|e| e.into_inner()) =
            d.map(|d| Instant::now() + d);
    }

    /// Why control is refused, if it is: a standby, frozen, handed over.
    pub fn refuses_control(&self) -> Option<&'static str> {
        if self.is_standby() {
            Some("standby: this mixer takes over from another one")
        } else if self.is_releasing() {
            Some("handed over to another mixer")
        } else if self.frozen() {
            Some("handing over to another mixer")
        } else {
            None
        }
    }

    /// `standby`, `active`, `releasing` (until its last grain), `released`.
    pub fn phase(&self) -> &'static str {
        let from = self.write_from.load(Ordering::SeqCst);
        let until = self.write_until.load(Ordering::SeqCst);
        let last = self.last_written.load(Ordering::SeqCst);
        if from == NEVER {
            "standby"
        } else if until != NEVER {
            if last + 1 >= until {
                "released"
            } else {
                "releasing"
            }
        } else if last < from {
            "activating"
        } else {
            "active"
        }
    }
}

/// Another process writes flow `flow` of domain `domain`: it holds the
/// shared lock libmxl's writers take on the flow's `data` file (readers
/// take none). No flow: nobody.
pub fn other_writer(domain: &std::path::Path, flow: uuid::Uuid) -> bool {
    use std::os::unix::io::AsRawFd;
    let path = crate::mxlio::flow_dir(domain, flow).join("data");
    let Ok(f) = std::fs::File::open(&path) else {
        return false;
    };
    // SAFETY: a lock on our own descriptor, given up when it closes.
    let r = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    r != 0
}

/// What a frozen mixer hands to the standby.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub saved: Saved,
    pub live: Vec<MeLive>,
    pub connections: Vec<mxl_nmos::SavedConnection>,
    /// The mixer's version, for the log
    #[serde(default)]
    pub version: String,
}

/// The routes under `/api/v1/handover`.
pub fn router() -> Router<App> {
    Router::new()
        .route("/api/v1/handover", get(status))
        .route("/api/v1/handover/freeze", post(freeze))
        .route("/api/v1/handover/load", post(load))
        .route("/api/v1/handover/release", post(release))
        .route("/api/v1/handover/activate", post(activate))
        .route("/api/v1/handover/register", post(register))
        .route("/api/v1/handover/abort", post(abort))
}

/// Refuses control (anything but GET, and the handover's own routes) while
/// this mixer is a standby, frozen or handed over: 503, `Retry-After: 1`.
pub async fn guard(State(app): State<App>, req: Request<axum::body::Body>, next: Next) -> Response {
    let read = matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    if !read && !req.uri().path().starts_with("/api/v1/handover") {
        if let Some(why) = app.shared.handover.refuses_control() {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                [("retry-after", "1")],
                Json(json!({"error": why})),
            )
                .into_response();
        }
    }
    next.run(req).await
}

type Answer = Result<Json<Value>, (StatusCode, Json<Value>)>;

fn refuse(status: StatusCode, code: &str, msg: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({"error": msg.into(), "code": code})))
}

fn engine_index(app: &App) -> u64 {
    app.shared.stats.lock().map(|s| s.index).unwrap_or(0)
}

async fn status(State(app): State<App>) -> Json<Value> {
    Json(status_json(&app))
}

fn status_json(app: &App) -> Value {
    let h = &app.shared.handover;
    let f = app.config.format;
    let busy = app.shared.control().animating();
    let at = |v: u64| if v == NEVER { Value::Null } else { json!(v) };
    json!({
        "phase": h.phase(),
        "version": crate::api::VERSION,
        "index": engine_index(app),
        "grain_rate": {"numerator": f.rate_n, "denominator": f.rate_d},
        "write_from": at(h.write_from.load(Ordering::SeqCst)),
        "write_until": at(h.write_until.load(Ordering::SeqCst)),
        "last_written": h.last_written.load(Ordering::SeqCst),
        "loaded": h.loaded.load(Ordering::SeqCst),
        "ready": h.loaded.load(Ordering::SeqCst) && h.outputs_ready.load(Ordering::SeqCst),
        "frozen": h.frozen(),
        "busy": busy,
        "registered": h.registered.load(Ordering::SeqCst),
    })
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct FreezeBody {
    timeout_ms: Option<u64>,
}

/// Running mixer: stop taking control and answer the state to carry over.
async fn freeze(State(app): State<App>, body: Option<Json<FreezeBody>>) -> Answer {
    let h = &app.shared.handover;
    if h.is_standby() || h.is_releasing() {
        return Err(refuse(
            StatusCode::CONFLICT,
            "not_active",
            format!("this mixer is {}", h.phase()),
        ));
    }
    let timeout = body
        .and_then(|b| b.0.timeout_ms)
        .map(Duration::from_millis)
        .unwrap_or(FREEZE_DEFAULT);
    let snapshot = {
        let c = app.shared.control();
        if c.animating() {
            return Err(refuse(
                StatusCode::CONFLICT,
                "busy",
                "a transition or fade runs; ask again when it ended",
            ));
        }
        // Frozen while the control lock is held: no command gets between
        // the state taken and the freeze.
        h.set_frozen(Some(timeout));
        Snapshot {
            saved: c.saved(),
            live: c.live(),
            connections: Vec::new(),
            version: crate::api::VERSION.to_string(),
        }
    };
    let snapshot = Snapshot {
        connections: app.node.connections(),
        ..snapshot
    };
    tracing::info!(
        "handover: frozen for {} s at grain {}",
        timeout.as_secs(),
        engine_index(&app)
    );
    Ok(Json(
        json!({"snapshot": snapshot, "index": engine_index(&app)}),
    ))
}

/// Standby: take over the frozen mixer's state.
async fn load(State(app): State<App>, Json(s): Json<Snapshot>) -> Answer {
    let h = &app.shared.handover;
    if !h.is_standby() {
        return Err(refuse(
            StatusCode::CONFLICT,
            "not_standby",
            format!("this mixer is {}", h.phase()),
        ));
    }
    // The media pool as it is on disk now (stills and clips added since
    // this standby started), off the async threads.
    {
        let (config, shared) = (app.config.clone(), app.shared.clone());
        let _ = tokio::task::spawn_blocking(move || reload_media(&config, &shared)).await;
    }
    let (old, mut warnings, new) = {
        let mut c = app.shared.control();
        let old = c.topology().clone();
        let w = c.apply(&s.saved);
        c.set_live(&s.live);
        (old, w, c.topology().clone())
    };
    if old != new {
        crate::nmos::sync(&app.node, &app.config, &app.shared, &old, &new);
    }
    for (_, key, reason) in app.node.restore(s.connections).await {
        warnings.push(format!("connection of {key}: {reason}"));
    }
    h.outputs_ready.store(false, Ordering::SeqCst);
    h.loaded.store(true, Ordering::SeqCst);
    tracing::info!(
        "handover: state of {} loaded ({} warning(s))",
        if s.version.is_empty() {
            "the running mixer"
        } else {
            &s.version
        },
        warnings.len()
    );
    for w in &warnings {
        tracing::warn!("handover: {w}");
    }
    Ok(Json(json!({"warnings": warnings})))
}

/// The media pool as it is on disk: stills and clips uploaded, replaced or
/// deleted since this standby started (those unchanged stay as they are).
fn reload_media(config: &crate::config::Config, shared: &crate::engine::Shared) {
    let store = crate::media::Store::of(config);
    let clips = store.load_clips(0..store.highest("clip"));
    let stills = store.load(0..store.highest("still"));
    let mut c = shared.control();
    let n = c.clips.len().max(clips.len());
    let mut clips = clips.into_iter();
    for slot in 0..n {
        let disk = clips.next().flatten();
        let have = c.clips.get(slot).cloned().flatten();
        if disk.as_ref().map(|d| d.info.uploaded) != have.as_ref().map(|h| h.info.uploaded) {
            c.set_clip(slot, disk.map(std::sync::Arc::new));
        }
    }
    let n = c.stills.len().max(stills.len());
    let mut stills = stills.into_iter();
    for slot in 0..n {
        let disk = stills.next().flatten();
        let have = c.stills.get(slot).cloned().flatten();
        if disk.as_ref().map(|d| d.info.uploaded) != have.as_ref().map(|h| h.info.uploaded) {
            c.set_still(slot, disk.map(std::sync::Arc::new));
        }
    }
}

#[derive(Deserialize)]
struct AtBody {
    at: u64,
}

fn check_at(app: &App, at: u64) -> Result<(), (StatusCode, Json<Value>)> {
    let now = engine_index(app);
    if at < now + MIN_LEAD {
        return Err(refuse(
            StatusCode::CONFLICT,
            "too_late",
            format!("grain {at} is too close: the engine is at {now}"),
        ));
    }
    Ok(())
}

/// Running, frozen mixer: write the grains below `at`, none from there.
async fn release(State(app): State<App>, Json(b): Json<AtBody>) -> Answer {
    let h = &app.shared.handover;
    if h.is_standby() || h.is_releasing() {
        return Err(refuse(
            StatusCode::CONFLICT,
            "not_active",
            format!("this mixer is {}", h.phase()),
        ));
    }
    if !h.frozen() {
        return Err(refuse(StatusCode::CONFLICT, "not_frozen", "freeze first"));
    }
    check_at(&app, b.at)?;
    h.write_until.store(b.at, Ordering::SeqCst);
    tracing::info!(
        "handover: writing up to grain {} (engine at {})",
        b.at - 1,
        engine_index(&app)
    );
    Ok(Json(status_json(&app)))
}

/// Standby with the state loaded: write from grain `at` on.
async fn activate(State(app): State<App>, Json(b): Json<AtBody>) -> Answer {
    let h = &app.shared.handover;
    if !h.is_standby() {
        return Err(refuse(
            StatusCode::CONFLICT,
            "not_standby",
            format!("this mixer is {}", h.phase()),
        ));
    }
    if !h.loaded.load(Ordering::SeqCst) {
        return Err(refuse(
            StatusCode::CONFLICT,
            "not_loaded",
            "load the state first",
        ));
    }
    check_at(&app, b.at)?;
    h.write_from.store(b.at, Ordering::SeqCst);
    tracing::info!(
        "handover: writing from grain {} (engine at {})",
        b.at,
        engine_index(&app)
    );
    Ok(Json(status_json(&app)))
}

/// Activated mixer: register in NMOS (once the old one deregistered: the
/// same node, sender and receiver ids).
async fn register(State(app): State<App>) -> Answer {
    let h = &app.shared.handover;
    if h.is_standby() {
        return Err(refuse(StatusCode::CONFLICT, "not_active", "activate first"));
    }
    if !h.registered.swap(true, Ordering::SeqCst) {
        app.node.start_registration();
        tracing::info!("handover: registering in NMOS");
    }
    Ok(Json(status_json(&app)))
}

/// Undo: a running mixer writes again and takes control; a standby that
/// has not written yet goes back to waiting (to be loaded again).
async fn abort(State(app): State<App>) -> Answer {
    let h = &app.shared.handover;
    if h.is_releasing() {
        h.write_until.store(NEVER, Ordering::SeqCst);
        tracing::warn!("handover aborted: writing again");
    } else if !h.is_standby()
        && h.last_written.load(Ordering::SeqCst) < h.write_from.load(Ordering::SeqCst)
    {
        h.write_from.store(NEVER, Ordering::SeqCst);
        tracing::warn!("handover aborted: standby again");
    }
    h.set_frozen(None);
    if h.is_standby() {
        h.loaded.store(false, Ordering::SeqCst);
    }
    Ok(Json(status_json(&app)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standby_writes_nothing_until_activated() {
        let h = Handover::standby();
        assert!(!h.writes(0) && !h.writes(1_000_000));
        assert_eq!(h.phase(), "standby");
        assert!(h.refuses_control().is_some());
        assert!(!h.owns_state());
        assert!(!h.warms(), "nothing to draw before the load");
        h.loaded.store(true, Ordering::SeqCst);
        assert!(h.warms());
        h.write_from.store(100, Ordering::SeqCst);
        assert!(h.warms(), "until its first grain");
        assert!(!h.writes(99) && h.writes(100) && h.writes(101));
        assert_eq!(h.phase(), "activating");
        h.wrote(100);
        assert_eq!(h.phase(), "active");
        assert!(h.owns_state());
        assert!(h.refuses_control().is_none());
    }

    #[test]
    fn released_writes_below_at_only() {
        let h = Handover::active();
        assert!(h.writes(0) && h.writes(5));
        h.write_until.store(100, Ordering::SeqCst);
        assert!(h.writes(99) && !h.writes(100));
        assert!(!h.warms(), "a mixer that handed over draws nothing more");
        h.wrote(98);
        assert_eq!(h.phase(), "releasing");
        h.wrote(99);
        assert_eq!(h.phase(), "released");
        assert!(!h.owns_state());
        assert!(h.refuses_control().is_some());
    }

    #[test]
    fn the_two_sides_write_every_grain_once() {
        let (old, new) = (Handover::active(), Handover::standby());
        old.write_until.store(50, Ordering::SeqCst);
        new.write_from.store(50, Ordering::SeqCst);
        for n in 0..200 {
            assert!(old.writes(n) ^ new.writes(n), "grain {n}");
        }
    }

    #[test]
    fn live_state_carries_over_and_waits_for_fades() {
        use crate::vision::me::Me;
        let mut a = Me::new(4, 2, 2, 50, 1);
        a.set_keyer(1, Some(true), true).unwrap();
        a.set_dsk(0, Some(true), true).unwrap();
        a.set_ftb(Some(true), true);
        assert!(!a.animating());
        let mut b = Me::new(4, 2, 2, 50, 1);
        b.set_live(&a.live());
        assert_eq!(b.live(), a.live());
        assert!(b.keyer_on(1) && !b.keyer_on(0) && b.dsk_on(0) && b.ftb_on());
        assert_eq!(
            (b.keyer_level(1), b.ftb_level()),
            (1.0, 1.0),
            "cut, no fade"
        );
        a.set_keyer(0, Some(true), false).unwrap();
        assert!(a.animating(), "a keyer fading in");
    }

    #[test]
    fn freeze_runs_out() {
        let h = Handover::active();
        h.set_frozen(Some(Duration::from_millis(0)));
        assert!(h.refuses_control().is_none());
        h.set_frozen(Some(Duration::from_secs(60)));
        assert_eq!(h.refuses_control(), Some("handing over to another mixer"));
    }

    #[test]
    fn other_writer_sees_the_shared_lock() {
        use std::os::unix::io::AsRawFd;
        let dir = tempfile::tempdir().unwrap();
        let flow = uuid::Uuid::new_v4();
        assert!(!other_writer(dir.path(), flow), "no flow: nobody");
        let fdir = crate::mxlio::flow_dir(dir.path(), flow);
        std::fs::create_dir_all(&fdir).unwrap();
        std::fs::write(fdir.join("data"), b"x").unwrap();
        assert!(!other_writer(dir.path(), flow), "no lock: nobody");
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(fdir.join("data"))
            .unwrap();
        assert_eq!(
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) },
            0
        );
        assert!(other_writer(dir.path(), flow), "a writer's shared lock");
        drop(f);
        assert!(!other_writer(dir.path(), flow));
    }
}
