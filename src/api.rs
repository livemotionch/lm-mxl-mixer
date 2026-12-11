//! The web API (`/api/v1/...`), the WebSocket state push, Prometheus
//! `/metrics` and the embedded UI. Routes and bodies follow FlowXer's where
//! there is an equivalent (`/mixer/cut`, `/mixer/auto`, `/mixer/preview`,
//! `/mixer/take`, `/mixer/position`, `/mixer/fade-to-black`,
//! `/panels/{id}/transition`, `/keyers/{id}`, `/tally/receivers`,
//! `/config/export`, `/config/import`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::engine::scenes::{LayerConfig, SceneConfig};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Query};
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, patch, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::Config;
use crate::control::{CommandError, Control, Saved, TransitionSettings};
use crate::engine::scenes::Layout;
use crate::engine::{Shared, BUCKETS_MS};
use crate::preview::MosaicLayout;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const UI: &str = include_str!(env!("MIXER_UI_HTML"));

#[derive(Clone)]
pub struct App {
    pub config: Arc<Config>,
    pub shared: Arc<Shared>,
    pub node: mxl_nmos::Node,
    pub mosaic: Option<Arc<MosaicLayout>>,
    pub started: Instant,
    pub tai_offset_s: i64,
}

type ApiResult = Result<Json<Value>, ApiError>;

#[derive(Debug)]
pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

impl From<CommandError> for ApiError {
    fn from(e: CommandError) -> Self {
        ApiError(
            StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST),
            e.message,
        )
    }
}

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}

/// An ME from `me` (1-based) or `panel_id` (`me-1`); ME 1 by default.
#[derive(Deserialize, Default)]
struct MeRef {
    me: Option<usize>,
    panel_id: Option<String>,
}

impl MeRef {
    fn me(&self) -> Result<usize, ApiError> {
        if let Some(m) = self.me {
            return Ok(m);
        }
        match &self.panel_id {
            None => Ok(1),
            Some(p) => parse_me(p),
        }
    }
}

fn parse_me(p: &str) -> Result<usize, ApiError> {
    p.strip_prefix("me-")
        .unwrap_or(p)
        .parse()
        .map_err(|_| bad(format!("panel {p:?}: expected me-<n>")))
}

#[derive(Deserialize)]
struct SourceBody {
    #[serde(flatten)]
    me: MeRef,
    #[serde(alias = "input_id", alias = "source_id")]
    source: Option<String>,
}

#[derive(Deserialize)]
struct TakeBody {
    #[serde(flatten)]
    me: MeRef,
    #[serde(alias = "input_id", alias = "source_id")]
    source: Option<String>,
    /// `cut` (default) or a transition kind: put the source on preview and
    /// run that transition
    transition: Option<String>,
    duration_ms: Option<u32>,
}

#[derive(Deserialize)]
struct PositionBody {
    #[serde(flatten)]
    me: MeRef,
    position: f64,
}

#[derive(Deserialize)]
struct FtbBody {
    #[serde(flatten)]
    me: MeRef,
    on: Option<bool>,
    #[serde(default)]
    cut: bool,
}

#[derive(Deserialize)]
struct NextBody {
    background: Option<bool>,
    ties: Option<Vec<bool>>,
}

#[derive(Deserialize, Default)]
struct OnAir {
    on: Option<bool>,
}

#[derive(Deserialize)]
struct LabelBody {
    label: Option<String>,
    /// 2.2, inputs: `auto`, `straight` or `premultiplied`
    alpha: Option<crate::control::AlphaSetting>,
}

#[derive(Deserialize)]
struct OrderBody {
    order: Vec<String>,
}

#[derive(Deserialize)]
struct TallyTargets {
    #[serde(alias = "receivers")]
    targets: Vec<Value>,
}

fn me_json(app: &App) -> Json<Value> {
    Json(app.shared.control().snapshot())
}

/// A command on the control state; the answer is the new state.
fn command(app: &App, f: impl FnOnce(&mut Control) -> Result<(), CommandError>) -> ApiResult {
    let mut c = app.shared.control();
    f(&mut c)?;
    Ok(Json(c.snapshot()))
}

/// Keyer ids: `me-<n>-key-<k>`, `me-<n>-dsk-<k>`, `dsk-<k>` (ME 1).
fn parse_keyer(id: &str) -> Result<(usize, usize, bool), ApiError> {
    let fail = || {
        bad(format!(
            "keyer {id:?}: expected me-<n>-key-<k>, me-<n>-dsk-<k> or dsk-<k>"
        ))
    };
    let (me, rest) = match id.strip_prefix("me-") {
        Some(r) => {
            let (m, rest) = r.split_once('-').ok_or_else(fail)?;
            (m.parse::<usize>().map_err(|_| fail())?, rest)
        }
        None => (1, id),
    };
    let (dsk, k) = if let Some(k) = rest.strip_prefix("key-") {
        (false, k)
    } else if let Some(k) = rest.strip_prefix("dsk-") {
        (true, k)
    } else {
        return Err(fail());
    };
    let k: usize = k.parse().map_err(|_| fail())?;
    if k == 0 {
        return Err(fail());
    }
    Ok((me, k, dsk))
}

/// A keyer id as (ME, index in its list, DSK): its number looked up (1.0:
/// `me-1-key-3` may be the second key of ME 1).
fn keyer_at(app: &App, id: &str) -> Result<(usize, usize, bool), ApiError> {
    let (me, n, dsk) = parse_keyer(id)?;
    let k = app.shared.control().keyer_index(me, n, dsk)?;
    Ok((me, k, dsk))
}

pub fn router(app: App) -> Router {
    Router::new()
        .route("/", get(|| async { Html(UI) }))
        .route("/livez", get(|| async { "ok" }))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .route("/api/v1/health", get(health))
        .route("/api/v1/state", get(state))
        .route("/api/v1/console", get(state))
        .route("/api/v1/ws", get(ws))
        .route("/api/v1/engine", get(engine))
        .route("/api/v1/inputs", get(inputs))
        .route("/api/v1/outputs", get(outputs))
        .route("/api/v1/preview", get(preview))
        .route("/api/v1/sources/order", put(order))
        .route("/api/v1/sources/{id}", patch(label))
        .route("/api/v1/mixer/preview", post(set_preview))
        .route("/api/v1/mixer/program", post(set_program))
        .route("/api/v1/mixer/take", post(take))
        .route("/api/v1/mixer/cut", post(cut))
        .route("/api/v1/mixer/auto", post(auto))
        .route("/api/v1/mixer/position", post(position))
        .route("/api/v1/mixer/fade-to-black", post(ftb))
        .route("/api/v1/panels/{id}/transition", patch(transition))
        .route("/api/v1/panels/{id}/next", patch(next))
        .route("/api/v1/panels/{id}/ftb", patch(ftb_rate))
        .route("/api/v1/keyers", get(keyers))
        .route("/api/v1/keyers/{id}", patch(keyer_patch))
        .route("/api/v1/keyers/{id}/auto", post(keyer_auto))
        .route("/api/v1/keyers/{id}/cut", post(keyer_cut))
        .route("/api/v1/layouts", get(layouts).post(layout_create))
        .route(
            "/api/v1/layouts/{id}",
            get(layout_get)
                .put(layout_put)
                .patch(layout_patch)
                .delete(layout_delete),
        )
        .route("/api/v1/scenes", get(scenes).post(scene_add))
        .route(
            "/api/v1/scenes/{id}",
            get(scene_get).patch(scene_patch).delete(scene_delete),
        )
        .route(
            "/api/v1/scenes/{id}/layers",
            put(scene_layers).post(scene_layer_add),
        )
        .route(
            "/api/v1/scenes/{id}/layers/{layer}",
            patch(scene_layer_patch).delete(scene_layer_delete),
        )
        .route("/api/v1/scenes/{id}/layout", post(scene_layout))
        .route("/api/v1/scenes/{id}/slots/{n}", put(scene_slot))
        .route("/api/v1/media", get(media))
        .route(
            "/api/v1/media/stills/{n}",
            put(still_upload)
                .patch(still_patch)
                .delete(still_delete)
                .layer(DefaultBodyLimit::max(crate::media::MAX_UPLOAD)),
        )
        .route("/api/v1/media/stills/{n}/thumb", get(still_thumb))
        .route("/api/v1/media/players/{id}", patch(player_patch))
        .route(
            "/api/v1/media/clips/{n}",
            put(clip_upload)
                .patch(clip_patch)
                .delete(clip_delete)
                .layer(DefaultBodyLimit::max(crate::clips::MAX_UPLOAD)),
        )
        .route("/api/v1/media/clips/{n}/thumb", get(clip_thumb))
        .route("/api/v1/media/clips/{n}/strip", get(clip_strip))
        .route("/api/v1/tally", get(tally))
        .route("/api/v1/tally/receivers", put(tally_receivers))
        .route(
            "/api/v1/topology",
            get(topology).put(topology_put).patch(topology_put),
        )
        .route("/api/v1/config", get(config))
        .route("/api/v1/config/export", get(export))
        .route("/api/v1/config/import", post(import))
        .merge(mxl_handover::router(
            app.shared.handover.clone(),
            Arc::new(crate::handover::Mixer(app.clone())),
        ))
        .layer(axum::middleware::from_fn_with_state(
            app.shared.handover.clone(),
            mxl_handover::guard,
        ))
        .with_state(app)
}

async fn readyz(State(app): State<App>) -> impl IntoResponse {
    let running = app.shared.stats.lock().map(|s| s.running).unwrap_or(false);
    let registered = !app.node.registration_required() || app.node.is_registered();
    if running && registered {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

async fn health(State(app): State<App>) -> Json<Value> {
    let st = app
        .shared
        .stats
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Json(json!({
        "status": if st.running { "ok" } else { "starting" },
        "version": VERSION,
        "uptime_s": app.started.elapsed().as_secs(),
        "format": app.config.format.name(),
        "frames": st.frames,
        "missed": st.missed,
        "late": st.late,
        "nmos": {
            "node_id": app.node.node_id(),
            "registered": app.node.is_registered(),
            "host": app.node.host().to_string(),
            "port": app.config.nmos_port,
        },
        "tai_offset_s": app.tai_offset_s,
        "backend": st.backend,
        "adapter": st.adapter,
    }))
}

async fn state(State(app): State<App>) -> Json<Value> {
    let mut v = app.shared.control().snapshot();
    let st = app
        .shared
        .stats
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    v["engine"] = json!({
        "format": st.format, "frames": st.frames, "missed": st.missed, "late": st.late,
        "frame_ms_last": st.frame.last_ms,
        "frame_ms_avg": if st.frame.count > 0 { st.frame.sum_ms / st.frame.count as f64 } else { 0.0 },
        "threads": st.threads, "simd": st.simd,
        "backend": st.backend, "adapter": st.adapter, "backend_fallbacks": st.backend_fallbacks,
        "gpu_flows": st.gpu_flows, "gpu": st.gpu,
        "outputs": st.outputs.iter().map(|o| json!({
            "key": o.key, "label": o.label, "frames": o.frames, "errors": o.errors,
            "render_ms_last": o.render.last_ms, "parallel": o.parallel,
            "gpu_copy": o.gpu_copy, "host_skipped": o.host_skipped,
        })).collect::<Vec<_>>(),
        "inputs": st.inputs,
    });
    v["preview"] = preview_json(&app);
    v["audio"] = json!(*app.shared.audio.lock().unwrap_or_else(|e| e.into_inner()));
    Json(v)
}

async fn engine(State(app): State<App>) -> Json<Value> {
    Json(
        serde_json::to_value(&*app.shared.stats.lock().unwrap_or_else(|e| e.into_inner()))
            .unwrap_or_default(),
    )
}

async fn inputs(State(app): State<App>) -> Json<Value> {
    Json(json!(
        app.shared
            .stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .inputs
    ))
}

async fn outputs(State(app): State<App>) -> Json<Value> {
    Json(json!(
        app.shared
            .stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .outputs
    ))
}

fn preview_json(app: &App) -> Value {
    let c = &app.config;
    let path = format!("{}/mosaic", c.preview_path_prefix.trim_matches('/'));
    match (&app.mosaic, &c.preview_whep_url) {
        (Some(m), whep) => json!({
            "enabled": true,
            "path": path,
            "whep_url": whep.as_ref().map(|w| format!("{}/{path}/whep", w.trim_end_matches('/'))),
            "hls_url": c.preview_hls_url.as_ref().map(|h| format!("{}/{path}/index.m3u8", h.trim_end_matches('/'))),
            "fps": c.preview_fps,
            "layout": **m,
        }),
        (None, _) => json!({"enabled": false, "reason": "PREVIEW_PUBLISH_URL is not set"}),
    }
}

async fn preview(State(app): State<App>) -> Json<Value> {
    Json(preview_json(&app))
}

async fn ws(State(app): State<App>, upgrade: WebSocketUpgrade) -> Response {
    upgrade.on_upgrade(move |socket| push(app, socket))
}

/// Push the state on every change (checked every 40 ms) and at least once a
/// second (engine numbers).
async fn push(app: App, mut socket: WebSocket) {
    let mut last = 0u64;
    let mut sent = Instant::now() - Duration::from_secs(10);
    let mut tick = tokio::time::interval(Duration::from_millis(40));
    loop {
        tokio::select! {
            _ = tick.tick() => {}
            msg = socket.recv() => match msg {
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                _ => continue,
            },
        }
        let rev = app.shared.control().revision;
        if rev == last && sent.elapsed() < Duration::from_secs(1) {
            continue;
        }
        last = rev;
        sent = Instant::now();
        let Json(v) = state(State(app.clone())).await;
        if socket
            .send(Message::Text(v.to_string().into()))
            .await
            .is_err()
        {
            return;
        }
    }
}

async fn label(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<LabelBody>,
) -> ApiResult {
    command(&app, |c| {
        if b.label.is_none() && b.alpha.is_none() {
            return Err(CommandError::bad("nothing to change: label or alpha"));
        }
        if let Some(alpha) = b.alpha {
            c.set_alpha(&id, alpha)?;
        }
        match &b.label {
            Some(label) => c.set_label(&id, label),
            None => Ok(()),
        }
    })
}

async fn order(State(app): State<App>, Json(b): Json<OrderBody>) -> ApiResult {
    command(&app, |c| c.set_order(&b.order))
}

async fn set_preview(State(app): State<App>, Json(b): Json<SourceBody>) -> ApiResult {
    let me = b.me.me()?;
    command(&app, |c| c.preview(me, b.source.as_deref()))
}

async fn set_program(State(app): State<App>, Json(b): Json<SourceBody>) -> ApiResult {
    let me = b.me.me()?;
    command(&app, |c| c.program(me, b.source.as_deref()))
}

async fn take(State(app): State<App>, Json(b): Json<TakeBody>) -> ApiResult {
    let me = b.me.me()?;
    command(&app, |c| match b.transition.as_deref() {
        None | Some("cut") => c.program(me, b.source.as_deref()),
        Some(kind) => {
            let kind: crate::vision::transition::TransitionKind =
                serde_json::from_value(json!(kind)).map_err(|_| {
                    CommandError::bad(format!(
                        "transition {kind:?}: cut, mix, dip, wipe, push or slide"
                    ))
                })?;
            let mut t = c
                .settings
                .get(me.saturating_sub(1))
                .map(|s| s.transition.clone())
                .unwrap_or_default();
            t.kind = kind;
            if let Some(d) = b.duration_ms {
                t.duration_ms = d;
            }
            c.set_transition(me, t)?;
            if b.source.is_some() {
                c.preview(me, b.source.as_deref())?;
            }
            c.auto(me)
        }
    })
}

async fn cut(State(app): State<App>, b: Option<Json<MeRef>>) -> ApiResult {
    let me = b.map(|b| b.0).unwrap_or_default().me()?;
    command(&app, |c| c.cut(me))
}

async fn auto(State(app): State<App>, b: Option<Json<MeRef>>) -> ApiResult {
    let me = b.map(|b| b.0).unwrap_or_default().me()?;
    command(&app, |c| c.auto(me))
}

async fn position(State(app): State<App>, Json(b): Json<PositionBody>) -> ApiResult {
    let me = b.me.me()?;
    command(&app, |c| c.tbar(me, b.position))
}

async fn ftb(State(app): State<App>, b: Option<Json<FtbBody>>) -> ApiResult {
    let (me, on, cut) = match b {
        Some(Json(b)) => (b.me.me()?, b.on, b.cut),
        None => (1, None, false),
    };
    command(&app, |c| c.ftb(me, on, cut))
}

/// Merge a partial JSON object into a serialisable value.
fn merge<T: serde::Serialize + serde::de::DeserializeOwned>(
    current: &T,
    patch: Value,
) -> Result<T, ApiError> {
    let mut v = serde_json::to_value(current).map_err(|e| bad(e.to_string()))?;
    merge_value(&mut v, patch);
    serde_json::from_value(v).map_err(|e| bad(e.to_string()))
}

fn merge_value(base: &mut Value, patch: Value) {
    match (base, patch) {
        (Value::Object(b), Value::Object(p)) => {
            for (k, v) in p {
                merge_value(b.entry(k).or_insert(Value::Null), v);
            }
        }
        (b, p) => *b = p,
    }
}

async fn transition(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(patch): Json<Value>,
) -> ApiResult {
    let me = parse_me(&id)?;
    let current: TransitionSettings = app
        .shared
        .control()
        .settings
        .get(me.saturating_sub(1))
        .map(|s| s.transition.clone())
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("no ME {me}")))?;
    let t = merge(&current, patch)?;
    command(&app, |c| c.set_transition(me, t))
}

async fn next(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<NextBody>,
) -> ApiResult {
    let me = parse_me(&id)?;
    command(&app, |c| c.set_ties(me, b.background, b.ties))
}

#[derive(Deserialize)]
struct RateBody {
    rate_ms: u32,
}

async fn ftb_rate(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<RateBody>,
) -> ApiResult {
    let me = parse_me(&id)?;
    command(&app, |c| c.set_ftb_rate(me, b.rate_ms))
}

async fn keyers(State(app): State<App>) -> Json<Value> {
    let v = app.shared.control().snapshot();
    let mut list = Vec::new();
    for me in v["mes"].as_array().into_iter().flatten() {
        for k in me["keyers"]
            .as_array()
            .into_iter()
            .flatten()
            .chain(me["dsks"].as_array().into_iter().flatten())
        {
            list.push(k.clone());
        }
    }
    Json(json!(list))
}

async fn keyer_patch(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(patch): Json<Value>,
) -> ApiResult {
    let (me, k, dsk) = keyer_at(&app, &id)?;
    let current = {
        let c = app.shared.control();
        let s = c
            .settings
            .get(me.saturating_sub(1))
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("no ME {me}")))?;
        let list = if dsk { &s.dsks } else { &s.keyers };
        list.get(k)
            .cloned()
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("no keyer {id}")))?
    };
    // `enabled` (FlowXer) puts the keyer on air or off.
    let onair = patch.get("enabled").and_then(|v| v.as_bool());
    let mut patch = patch;
    if let Some(o) = patch.as_object_mut() {
        o.remove("enabled");
    }
    let cfg = merge(&current, patch)?;
    command(&app, |c| {
        c.set_keyer(me, k, dsk, cfg)?;
        if let Some(on) = onair {
            c.key_onair(me, k, dsk, Some(on), true)?;
        }
        Ok(())
    })
}

async fn keyer_auto(
    State(app): State<App>,
    Path(id): Path<String>,
    b: Option<Json<OnAir>>,
) -> ApiResult {
    let (me, k, dsk) = keyer_at(&app, &id)?;
    let on = b.and_then(|b| b.0.on);
    command(&app, |c| c.key_onair(me, k, dsk, on, false))
}

async fn keyer_cut(
    State(app): State<App>,
    Path(id): Path<String>,
    b: Option<Json<OnAir>>,
) -> ApiResult {
    let (me, k, dsk) = keyer_at(&app, &id)?;
    let on = b.and_then(|b| b.0.on);
    command(&app, |c| c.key_onair(me, k, dsk, on, true))
}

/// `jump: true` in a patch: no fades or moves (a drag), not over the rate.
fn take_jump(patch: &mut Value) -> bool {
    patch
        .as_object_mut()
        .and_then(|o| o.remove("jump"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

#[derive(Deserialize)]
struct Load {
    layout: String,
    /// At once, not over the layers' rates
    #[serde(default)]
    jump: bool,
}

/// Load a layout onto a scene: the layers of the same slot (or fixed
/// source) move there, the others fade in or out; the slots stay.
async fn scene_layout(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(r): Json<Load>,
) -> ApiResult {
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    c.load_layout(j, &r.layout, !r.jump)?;
    Ok(Json(scene_json(&c, j)))
}

#[derive(Deserialize)]
struct Slot {
    source: Option<String>,
}

/// What slot `n` (1-based) of a scene shows; a cut.
async fn scene_slot(
    State(app): State<App>,
    Path((id, n)): Path<(String, usize)>,
    Json(b): Json<Slot>,
) -> ApiResult {
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    c.set_slot(j, n, b.source)?;
    Ok(Json(scene_json(&c, j)))
}

async fn layouts(State(app): State<App>) -> Json<Value> {
    Json(json!(app.shared.control().layouts))
}

async fn layout_get(State(app): State<App>, Path(id): Path<String>) -> ApiResult {
    let c = app.shared.control();
    Ok(Json(json!(c.layout(&id)?)))
}

/// A new layout or a layout's change: `from` (`scene-<n>`) takes that
/// scene's layers and background (the scene is then in it), else
/// `layers` (and `background`).
#[derive(Deserialize, Default)]
#[serde(default)]
struct LayoutBody {
    id: Option<String>,
    name: Option<String>,
    from: Option<String>,
    /// `null`: the scene keeps its own
    background: Option<Option<String>>,
    layers: Option<Value>,
}

fn layers_of(v: Value) -> Result<Vec<LayerConfig>, CommandError> {
    serde_json::from_value(v).map_err(|e| CommandError::bad(format!("layers: {e}")))
}

/// Add a layout (`id` optional: `layout-<n>`). The answer is the state
/// with `layout`, the new layout's id.
async fn layout_create(State(app): State<App>, Json(b): Json<LayoutBody>) -> ApiResult {
    let mut c = app.shared.control();
    let id = b.id.clone().unwrap_or_else(|| c.new_layout_id());
    if c.layout(&id).is_ok() {
        return Err(ApiError(
            StatusCode::CONFLICT,
            format!("layout {id:?} exists"),
        ));
    }
    match &b.from {
        Some(from) => {
            let j = c.scene_index(from)?;
            c.save_layout(j, &id, Some(b.name.as_deref().unwrap_or("")))?;
        }
        None => {
            let layers = b.layers.map(layers_of).transpose()?.unwrap_or_default();
            c.set_layout(Layout {
                id: id.clone(),
                name: b.name.unwrap_or_default(),
                background: b.background.flatten(),
                layers,
            })?;
        }
    }
    let mut v = c.snapshot();
    v["layout"] = json!(id.trim());
    Ok(Json(v))
}

/// Change a layout: `name`, `background`, `layers` (the whole list), or
/// `from` a scene (its layers now; it is in the layout then). The scenes
/// in it do not change.
async fn layout_patch(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<LayoutBody>,
) -> ApiResult {
    command(&app, |c| {
        let mut l = c.layout(&id)?.clone();
        if let Some(from) = &b.from {
            let j = c.scene_index(from)?;
            return c.save_layout(j, &id, b.name.as_deref());
        }
        if let Some(name) = b.name {
            l.name = name;
        }
        if let Some(bg) = b.background {
            l.background = bg;
        }
        if let Some(v) = b.layers {
            l.layers = layers_of(v)?;
        }
        c.set_layout(l)
    })
}

/// Replace a layout (or add it with this id).
async fn layout_put(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(mut l): Json<Layout>,
) -> ApiResult {
    l.id = id;
    command(&app, |c| c.set_layout(l))
}

async fn layout_delete(State(app): State<App>, Path(id): Path<String>) -> ApiResult {
    command(&app, |c| c.delete_layout(&id))
}

fn media_store(app: &App) -> crate::media::Store {
    crate::media::Store::of(&app.config)
}

/// One upload at a time (each is decoded by an ffmpeg child).
static UPLOADS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn media(State(app): State<App>) -> Json<Value> {
    Json(app.shared.control().media_json())
}

#[derive(Deserialize, Default)]
struct UploadQuery {
    name: Option<String>,
    /// The rate of an image sequence (`25`, `29.97`, `30000/1001`)
    fps: Option<String>,
}

/// Upload a still into slot `n` (1-based): the request body is the picture
/// (PNG, JPEG, TIFF, WebP, …), `?name=` its name. It replaces what was in
/// the slot; a media player showing that slot shows the new still.
async fn still_upload(
    State(app): State<App>,
    Path(n): Path<usize>,
    Query(q): Query<UploadQuery>,
    body: axum::body::Bytes,
) -> ApiResult {
    let slot = app.shared.control().still_index(n)?;
    if body.is_empty() {
        return Err(bad("the request body is the picture"));
    }
    let store = media_store(&app);
    let name = q.name.unwrap_or_else(|| format!("Still {n}"));
    let _one = UPLOADS.lock().await;
    let still = tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&store.dir).map_err(|e| format!("{}: {e}", store.dir.display()))?;
        std::fs::write(store.upload_path(slot), &body)
            .map_err(|e| format!("{}: {e}", store.upload_path(slot).display()))?;
        store.import(slot, &name)
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError(StatusCode::UNPROCESSABLE_ENTITY, e))?;
    tracing::info!(
        "media: still {n} {:?} ({}×{})",
        still.info.name,
        still.info.width,
        still.info.height
    );
    command(&app, |c| {
        c.set_still(slot, Some(Arc::new(still)));
        Ok(())
    })
}

#[derive(Deserialize)]
struct StillPatch {
    name: String,
}

/// Rename a still.
async fn still_patch(
    State(app): State<App>,
    Path(n): Path<usize>,
    Json(b): Json<StillPatch>,
) -> ApiResult {
    let (slot, info) = {
        let mut c = app.shared.control();
        let slot = c.still_index(n)?;
        (slot, c.rename_still(slot, &b.name)?)
    };
    media_store(&app)
        .save_info(slot, &info)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(me_json(&app))
}

/// Empty a still slot.
async fn still_delete(State(app): State<App>, Path(n): Path<usize>) -> ApiResult {
    let slot = app.shared.control().still_index(n)?;
    let _one = UPLOADS.lock().await;
    let store = media_store(&app);
    let _ = tokio::task::spawn_blocking(move || store.remove(slot)).await;
    command(&app, |c| {
        c.set_still(slot, None);
        Ok(())
    })
}

/// A still's thumbnail (PNG).
async fn still_thumb(State(app): State<App>, Path(n): Path<usize>) -> Result<Response, ApiError> {
    let c = app.shared.control();
    let slot = c.still_index(n)?;
    let still = c.stills[slot]
        .clone()
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("still {n} is empty")))?;
    drop(c);
    Ok((
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        still.thumb.to_vec(),
    )
        .into_response())
}

/// Upload a clip into slot `n` (1-based): the request body is the video
/// (streamed to disk), `?name=` its name. Decoding takes a while (a few
/// seconds per second of 1080p); a stinger on that slot takes the new clip.
async fn clip_upload(
    State(app): State<App>,
    Path(n): Path<usize>,
    Query(q): Query<UploadQuery>,
    body: axum::body::Body,
) -> ApiResult {
    use http_body_util::BodyExt;
    use tokio::io::AsyncWriteExt;
    let slot = app.shared.control().clip_index(n)?;
    let fps = match q.fps.as_deref().filter(|s| !s.trim().is_empty()) {
        None => None,
        Some(s) => Some(
            crate::sequence::parse_fps(s)
                .ok_or_else(|| bad(format!("fps {s:?}: expected 25, 29.97 or 30000/1001")))?,
        ),
    };
    let store = media_store(&app);
    let name = q.name.unwrap_or_else(|| format!("Clip {n}"));
    let _one = UPLOADS.lock().await;
    let path = store.clip_upload_path(slot);
    let internal = |e: String| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e);
    tokio::fs::create_dir_all(&store.dir)
        .await
        .map_err(|e| internal(e.to_string()))?;
    let mut file = tokio::fs::File::create(&path)
        .await
        .map_err(|e| internal(format!("{}: {e}", path.display())))?;
    let mut body = body;
    let mut size = 0usize;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|e| {
            let _ = std::fs::remove_file(&path);
            bad(format!("upload: {e}"))
        })?;
        if let Ok(data) = frame.into_data() {
            size += data.len();
            file.write_all(&data)
                .await
                .map_err(|e| internal(e.to_string()))?;
        }
    }
    file.flush().await.map_err(|e| internal(e.to_string()))?;
    drop(file);
    if size == 0 {
        let _ = std::fs::remove_file(&path);
        return Err(bad("the request body is the video"));
    }
    let clip = tokio::task::spawn_blocking(move || store.import_clip(slot, &name, fps))
        .await
        .map_err(|e| internal(e.to_string()))?
        .map_err(|e| ApiError(StatusCode::UNPROCESSABLE_ENTITY, e))?;
    tracing::info!(
        "media: clip {n} {:?} ({} frames, cut at {})",
        clip.info.name,
        clip.info.frames,
        clip.info.cut_frame
    );
    command(&app, |c| {
        c.set_clip(slot, Some(Arc::new(clip)));
        Ok(())
    })
}

#[derive(Deserialize)]
struct ClipPatch {
    name: Option<String>,
    cut_frame: Option<u32>,
    mix_frames: Option<u32>,
}

/// Rename a clip, set its cut frame or mix.
async fn clip_patch(
    State(app): State<App>,
    Path(n): Path<usize>,
    Json(b): Json<ClipPatch>,
) -> ApiResult {
    let (slot, info) = {
        let mut c = app.shared.control();
        let slot = c.clip_index(n)?;
        (
            slot,
            c.edit_clip(slot, b.name.as_deref(), b.cut_frame, b.mix_frames)?,
        )
    };
    media_store(&app)
        .save_clip_info(slot, &info)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(me_json(&app))
}

/// Empty a clip slot.
async fn clip_delete(State(app): State<App>, Path(n): Path<usize>) -> ApiResult {
    let slot = app.shared.control().clip_index(n)?;
    let _one = UPLOADS.lock().await;
    let store = media_store(&app);
    let _ = tokio::task::spawn_blocking(move || store.remove_clip(slot)).await;
    command(&app, |c| {
        c.set_clip(slot, None);
        Ok(())
    })
}

/// A clip's thumbnail (its cut frame, PNG).
async fn clip_thumb(State(app): State<App>, Path(n): Path<usize>) -> Result<Response, ApiError> {
    let c = app.shared.control();
    let slot = c.clip_index(n)?;
    let clip = c.clips[slot]
        .clone()
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("clip {n} is empty")))?;
    drop(c);
    Ok((
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        clip.thumb.to_vec(),
    )
        .into_response())
}

/// A clip's filmstrip: 10 frames side by side, evenly through it (PNG, alpha).
async fn clip_strip(State(app): State<App>, Path(n): Path<usize>) -> Result<Response, ApiError> {
    let c = app.shared.control();
    let slot = c.clip_index(n)?;
    let clip = c.clips[slot]
        .clone()
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("clip {n} is empty")))?;
    drop(c);
    if clip.strip.is_empty() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("clip {n} has no filmstrip"),
        ));
    }
    Ok((
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        clip.strip.to_vec(),
    )
        .into_response())
}

/// Set what a media player (`mp-<n>`) shows: `{"still": n}` (1-based) or
/// `{"still": null}`.
async fn player_patch(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(patch): Json<Value>,
) -> ApiResult {
    let (j, current) = {
        let c = app.shared.control();
        let j = c.player_index(&id)?;
        (j, c.players[j].clone())
    };
    let cfg = merge(&current, patch)?;
    command(&app, |c| c.set_player(j, cfg))
}

async fn tally(State(app): State<App>) -> Json<Value> {
    let c = app.shared.control();
    Json(json!(c
        .sources
        .iter()
        .zip(&c.tally)
        .map(|(s, t)| {
            let mut v =
                json!({"id": s.id, "label": s.label, "program": t.program, "preview": t.preview});
            // The NMOS resource it is the tally of (as the IS-07 senders' tag).
            if let Some((typ, key)) = crate::tally::resource_of(&s.id) {
                v["tally_of"] = json!(app.node.resource_id(typ, &key));
            }
            v
        })
        .collect::<Vec<_>>()))
}

async fn tally_receivers(State(app): State<App>, Json(b): Json<TallyTargets>) -> ApiResult {
    let mut targets = Vec::new();
    for t in b.targets {
        let s = match &t {
            Value::String(s) => s.clone(),
            Value::Object(o) => match (
                o.get("host").and_then(|v| v.as_str()),
                o.get("port").and_then(|v| v.as_u64()),
            ) {
                (Some(h), Some(p)) => format!("{h}:{p}"),
                _ => return Err(bad("receiver: expected \"host:port\" or {host, port}")),
            },
            _ => return Err(bad("receiver: expected \"host:port\" or {host, port}")),
        };
        if s.parse::<std::net::SocketAddr>().is_err() && !s.contains(':') {
            return Err(bad(format!("receiver {s:?}: expected host:port")));
        }
        targets.push(s);
    }
    command(&app, |c| {
        c.tally_targets = targets;
        c.revision += 1;
        Ok(())
    })
}

async fn topology(State(app): State<App>) -> Json<Value> {
    Json(json!({"topology": app.shared.control().topology(), "limits": crate::topology::LIMITS}))
}

#[derive(Deserialize, Default)]
struct ForceQuery {
    #[serde(default)]
    force: bool,
}

/// Change the topology: the whole of it (PUT) or some fields (PATCH; `mes`
/// is a whole list). Receivers, senders and media slots follow at once.
async fn topology_put(
    State(app): State<App>,
    Query(q): Query<ForceQuery>,
    Json(patch): Json<Value>,
) -> ApiResult {
    let (old, new, warnings) = {
        let mut c = app.shared.control();
        let old = c.topology().clone();
        let new = merge(&old, patch)?;
        let warnings = c.set_topology(new, q.force)?;
        (old, c.topology().clone(), warnings)
    };
    if old != new {
        crate::nmos::sync(&app.node, &app.config, &app.shared, &old, &new);
    }
    Ok(Json(json!({"topology": new, "warnings": warnings})))
}

async fn scenes(State(app): State<App>) -> Json<Value> {
    Json(app.shared.control().scenes_json())
}

/// One scene of [`Control::scenes_json`].
fn scene_json(c: &Control, j: usize) -> Value {
    c.scenes_json().get(j).cloned().unwrap_or(Value::Null)
}

async fn scene_get(State(app): State<App>, Path(id): Path<String>) -> ApiResult {
    let c = app.shared.control();
    let j = c.scene_index(&id)?;
    Ok(Json(scene_json(&c, j)))
}

/// A new scene, the next number after the highest (its output and NMOS
/// sender with it); the body, if any, its settings (`background`, `layers`,
/// `slots`; `layout`: loaded into it).
async fn scene_add(State(app): State<App>, body: Option<Json<Value>>) -> ApiResult {
    let (old, new, j) = {
        let mut c = app.shared.control();
        let mut v = body
            .map(|b| b.0)
            .filter(|v| !v.is_null())
            .unwrap_or_else(|| json!({}));
        let layout = v
            .as_object_mut()
            .and_then(|o| o.remove("layout"))
            .and_then(|l| l.as_str().map(str::to_string));
        if let Some(l) = &layout {
            c.layout(l)?;
        }
        let cfg: SceneConfig = merge(&SceneConfig::default(), v)?;
        let old = c.topology().clone();
        let mut t = old.clone();
        let n = t.scenes.next();
        t.scenes.0.push(n);
        c.set_topology(t, false)?;
        let j = c.topology().scenes.position(n).unwrap_or(0);
        if let Err(e) = c
            .set_scene(j, cfg, false)
            .and_then(|_| layout.map_or(Ok(()), |l| c.load_layout(j, &l, false)))
        {
            // Not made: the topology as it was.
            let _ = c.set_topology(old.clone(), true);
            return Err(e.into());
        }
        (old, c.topology().clone(), j)
    };
    crate::nmos::sync(&app.node, &app.config, &app.shared, &old, &new);
    let c = app.shared.control();
    Ok(Json(scene_json(&c, j)))
}

/// Take a scene away (409 when it is on air; `?force=true`).
async fn scene_delete(
    State(app): State<App>,
    Path(id): Path<String>,
    Query(q): Query<ForceQuery>,
) -> ApiResult {
    let (old, new, warnings) = {
        let mut c = app.shared.control();
        let j = c.scene_index(&id)?;
        let old = c.topology().clone();
        let mut t = old.clone();
        t.scenes.0.remove(j);
        let warnings = c.set_topology(t, q.force)?;
        (old, c.topology().clone(), warnings)
    };
    crate::nmos::sync(&app.node, &app.config, &app.shared, &old, &new);
    Ok(Json(json!({"topology": new, "warnings": warnings})))
}

/// Patch a scene: the fields given are merged in; `layers`, when given, is
/// the whole list (patch one layer with `/layers/{id}`). `jump: true`: no
/// fades or moves.
async fn scene_patch(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(mut patch): Json<Value>,
) -> ApiResult {
    let jump = take_jump(&mut patch);
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    let cfg = merge(&c.scenes[j], patch)?;
    c.set_scene(j, cfg, !jump)?;
    Ok(Json(scene_json(&c, j)))
}

/// The whole list of layers, bottom first (a layer keeps its state by its
/// `id`; one without gets a new one).
async fn scene_layers(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(layers): Json<Vec<Value>>,
) -> ApiResult {
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    let mut cfg = c.scenes[j].clone();
    cfg.layers = layers
        .into_iter()
        .map(|v| {
            // A layer given by id keeps what isn't given.
            let id = v.get("id").and_then(Value::as_u64).unwrap_or(0) as u32;
            let base = c.scenes[j]
                .layers
                .iter()
                .find(|l| id != 0 && l.id == id)
                .cloned()
                .unwrap_or_default();
            merge(&base, v)
        })
        .collect::<Result<_, _>>()?;
    c.set_scene(j, cfg, true)?;
    Ok(Json(scene_json(&c, j)))
}

/// A new layer on top (or at `index`, 0-based from the bottom, in the body).
async fn scene_layer_add(
    State(app): State<App>,
    Path(id): Path<String>,
    body: Option<Json<Value>>,
) -> ApiResult {
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    let mut v = body
        .map(|b| b.0)
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| json!({}));
    let at = v
        .as_object_mut()
        .and_then(|o| o.remove("index"))
        .and_then(|i| i.as_u64());
    if let Some(o) = v.as_object_mut() {
        o.remove("id");
    }
    let layer: LayerConfig = merge(&LayerConfig::default(), v)?;
    let mut cfg = c.scenes[j].clone();
    let at = at.map_or(cfg.layers.len(), |i| (i as usize).min(cfg.layers.len()));
    cfg.layers.insert(at, layer);
    c.set_scene(j, cfg, true)?;
    Ok(Json(scene_json(&c, j)))
}

fn layer_at(c: &Control, j: usize, layer: u32) -> Result<usize, ApiError> {
    c.scenes[j]
        .layers
        .iter()
        .position(|l| l.id == layer)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("no layer {layer}")))
}

/// Patch one layer (by its `id`): `{"on": true}` fades it in over its rate.
async fn scene_layer_patch(
    State(app): State<App>,
    Path((id, layer)): Path<(String, u32)>,
    Json(mut patch): Json<Value>,
) -> ApiResult {
    let jump = take_jump(&mut patch);
    if let Some(o) = patch.as_object_mut() {
        o.remove("id");
    }
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    let k = layer_at(&c, j, layer)?;
    let mut cfg = c.scenes[j].clone();
    cfg.layers[k] = merge(&cfg.layers[k], patch)?;
    c.set_scene(j, cfg, !jump)?;
    Ok(Json(scene_json(&c, j)))
}

async fn scene_layer_delete(
    State(app): State<App>,
    Path((id, layer)): Path<(String, u32)>,
) -> ApiResult {
    let mut c = app.shared.control();
    let j = c.scene_index(&id)?;
    let k = layer_at(&c, j, layer)?;
    let mut cfg = c.scenes[j].clone();
    cfg.layers.remove(k);
    c.set_scene(j, cfg, true)?;
    Ok(Json(scene_json(&c, j)))
}

async fn config(State(app): State<App>) -> Json<Value> {
    let c = &app.config;
    Json(json!({
        "version": VERSION,
        "format": c.format, "format_name": c.format.name(),
        "topology": app.shared.control().topology(),
        "clean_feed": c.clean_feed, "me_outputs": c.me_outputs,
        "audio": c.audio, "threads": c.threads,
        "backend": c.backend, "gpu": c.gpu,
        "gpu_flows": c.gpu_flows, "gpu_flows_host": c.gpu_flows_host, "gpu_flows_wait_us": c.gpu_flows_wait_ns / 1000,
        "gpu_flows_agent_drop": c.gpu_flows_agent_drop,
        "read_offset_grains": c.read_offset, "hold_max_s": c.hold_max.as_secs_f64(),
        "web_port": c.web_port, "nmos_port": c.nmos_port,
        "output_domain": {"dir": c.output_domain_dir, "id": c.output_domain_id},
    }))
}

async fn export(State(app): State<App>) -> Response {
    let saved = app.shared.control().saved();
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"lm-mxl-mixer-config.json\"",
            ),
        ],
        serde_json::to_string_pretty(&saved).unwrap_or_default(),
    )
        .into_response()
}

async fn import(State(app): State<App>, Json(mut v): Json<Value>) -> ApiResult {
    // An export of an older mixer: its key inputs are inputs now.
    let moved = crate::migrate::key_inputs(&mut v);
    let saved: Saved = serde_json::from_value(v).map_err(|e| bad(e.to_string()))?;
    let (old, mut warnings, new) = {
        let mut c = app.shared.control();
        let old = c.topology().clone();
        let w = c.apply(&saved);
        (old, w, c.topology().clone())
    };
    if old != new {
        crate::nmos::sync(&app.node, &app.config, &app.shared, &old, &new);
    }
    warnings.extend(
        moved
            .iter()
            .map(|(o, n)| format!("{o} is input {n} now (every input takes video with a key)")),
    );
    let mut v = me_json(&app).0;
    v["warnings"] = json!(warnings);
    Ok(Json(v))
}

async fn metrics(State(app): State<App>) -> Response {
    use std::fmt::Write;
    let st = app
        .shared
        .stats
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let mut m = String::new();
    let mut counter = |name: &str, help: &str, v: u64| {
        let _ = writeln!(m, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}");
    };
    counter("lm_mixer_frames_total", "Output frames drawn", st.frames);
    counter(
        "lm_mixer_frames_missed_total",
        "Output grains not written (the engine was more than a frame late)",
        st.missed,
    );
    counter(
        "lm_mixer_frames_late_total",
        "Frames finished after the next frame's time",
        st.late,
    );
    let hist = |m: &mut String, name: &str, labels: &str, h: &crate::engine::Histogram| {
        for (i, b) in BUCKETS_MS.iter().enumerate() {
            let sep = if labels.is_empty() { "" } else { "," };
            let _ = writeln!(
                m,
                "{name}_bucket{{{labels}{sep}le=\"{}\"}} {}",
                b / 1e3,
                h.counts[i]
            );
        }
        let sep = if labels.is_empty() { "" } else { "," };
        let _ = writeln!(m, "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {}", h.count);
        let l = if labels.is_empty() {
            String::new()
        } else {
            format!("{{{labels}}}")
        };
        let _ = writeln!(m, "{name}_sum{l} {}", h.sum_ms / 1e3);
        let _ = writeln!(m, "{name}_count{l} {}", h.count);
    };
    let _ = writeln!(m, "# HELP lm_mixer_frame_seconds Time to draw all outputs of a frame\n# TYPE lm_mixer_frame_seconds histogram");
    hist(&mut m, "lm_mixer_frame_seconds", "", &st.frame);
    let _ = writeln!(m, "# HELP lm_mixer_mix_seconds Time to draw one output frame (mix time per frame)\n# TYPE lm_mixer_mix_seconds histogram");
    for o in &st.outputs {
        hist(
            &mut m,
            "lm_mixer_mix_seconds",
            &format!("output=\"{}\"", o.key),
            &o.render,
        );
    }
    let _ = writeln!(m, "# HELP lm_mixer_output_errors_total Output grains that could not be written\n# TYPE lm_mixer_output_errors_total counter");
    for o in &st.outputs {
        let _ = writeln!(
            m,
            "lm_mixer_output_errors_total{{output=\"{}\"}} {}",
            o.key, o.errors
        );
    }
    let _ = writeln!(m, "# HELP lm_mixer_output_gpu_copy_frames_total Output frames published as the flow's GPU copy (mxl-gpu)\n# TYPE lm_mixer_output_gpu_copy_frames_total counter");
    for o in &st.outputs {
        let _ = writeln!(
            m,
            "lm_mixer_output_gpu_copy_frames_total{{output=\"{}\"}} {}",
            o.key, o.gpu_copy
        );
    }
    let _ = writeln!(m, "# HELP lm_mixer_output_host_skipped_total Output host grains committed without payload (flagged invalid; no core reader)\n# TYPE lm_mixer_output_host_skipped_total counter");
    for o in &st.outputs {
        let _ = writeln!(
            m,
            "lm_mixer_output_host_skipped_total{{output=\"{}\"}} {}",
            o.key, o.host_skipped
        );
    }
    let g = &st.gpu;
    let _ = writeln!(
        m,
        "# HELP lm_mixer_gpu_flows Whether inputs and outputs use GPU copies of flows (mxl-gpu)\n# TYPE lm_mixer_gpu_flows gauge\nlm_mixer_gpu_flows {}",
        (st.gpu_flows == "on") as u8
    );
    let _ = writeln!(m, "# HELP lm_mixer_gpu_frames_total Frames drawn on the GPU\n# TYPE lm_mixer_gpu_frames_total counter\nlm_mixer_gpu_frames_total {}", g.frames);
    let _ = writeln!(
        m,
        "# HELP lm_mixer_gpu_redrawn_total GPU frames drawn twice (a GPU copy's slot drawn from was overwritten meanwhile)\n# TYPE lm_mixer_gpu_redrawn_total counter\nlm_mixer_gpu_redrawn_total {}",
        g.redrawn
    );
    let _ = writeln!(m, "# HELP lm_mixer_gpu_stage_seconds_total Per GPU frame, the time after its start when a stage was done (uploads, drawing, downloads), summed\n# TYPE lm_mixer_gpu_stage_seconds_total counter");
    for (stage, ms) in [
        ("upload", g.upload_ms),
        ("draw", g.draw_ms),
        ("download", g.download_ms),
    ] {
        let _ = writeln!(
            m,
            "lm_mixer_gpu_stage_seconds_total{{stage=\"{stage}\"}} {}",
            ms / 1e3
        );
    }
    let _ = writeln!(m, "# HELP lm_mixer_gpu_bytes_total Bytes of inputs uploaded from host memory (up) and read on the GPU from GPU copies (device)\n# TYPE lm_mixer_gpu_bytes_total counter");
    let _ = writeln!(
        m,
        "lm_mixer_gpu_bytes_total{{dir=\"up\"}} {}\nlm_mixer_gpu_bytes_total{{dir=\"device\"}} {}",
        g.uploaded_bytes, g.device_copied_bytes
    );
    let _ = writeln!(m, "# HELP lm_mixer_parallel Whether an output is drawn in parallel strips\n# TYPE lm_mixer_parallel gauge");
    for o in &st.outputs {
        let _ = writeln!(
            m,
            "lm_mixer_parallel{{output=\"{}\"}} {}",
            o.key, o.parallel as u8
        );
    }
    let _ = writeln!(m, "# HELP lm_mixer_threads Drawing threads (strip pool)\n# TYPE lm_mixer_threads gauge\nlm_mixer_threads {}", st.threads);
    let _ = writeln!(
        m,
        "# HELP lm_mixer_backend The compositor drawing the frames\n# TYPE lm_mixer_backend gauge\nlm_mixer_backend{{backend=\"{}\"}} 1",
        st.backend
    );
    let _ = writeln!(
        m,
        "# HELP lm_mixer_backend_fallbacks_total Times the GPU failed and the CPU took over\n# TYPE lm_mixer_backend_fallbacks_total counter\nlm_mixer_backend_fallbacks_total {}",
        st.backend_fallbacks
    );
    for (name, help, f) in [
        ("lm_mixer_input_frames_late_total", "Frames drawn from an older grain than wanted (the writer was behind)", 0),
        ("lm_mixer_input_frames_held_total", "Frames drawn from the last grain again", 1),
        ("lm_mixer_input_frames_missed_total", "Frames with nothing to draw (black)", 2),
        ("lm_mixer_input_frames_gpu_copy_total", "Frames the GPU took from the flow's GPU copy (mxl-gpu)", 3),
        (
            "lm_mixer_input_frames_gpu_copy_fallback_total",
            "Frames whose GPU copy was wanted but not usable (none, not there in time, overwritten): from host memory",
            4,
        ),
        (
            "lm_mixer_input_frames_gpu_copy_native_total",
            "Frames the GPU took from a native GPU copy (filled by the flow's writer, in step with its host grains)",
            5,
        ),
        (
            "lm_mixer_input_frames_gpu_copy_unwaited_total",
            "Frames whose agent-filled GPU copy was not there and not waited for (read offset <= 1): from host memory",
            6,
        ),
        (
            "lm_mixer_input_frames_gpu_copy_dropped_total",
            "Frames from host memory because the input stopped asking for its agent-filled GPU copy (read offset <= 1, too few grains in time)",
            7,
        ),
    ] {
        let _ = writeln!(m, "# HELP {name} {help}\n# TYPE {name} counter");
        for i in &st.inputs {
            let c = &i.counters;
            let v = [c.late, c.held, c.missed, c.gpu_copy, c.gpu_copy_fallback, c.gpu_copy_native, c.gpu_copy_unwaited, c.gpu_copy_dropped][f];
            let _ = writeln!(m, "{name}{{input=\"{}\"}} {v}", i.id);
        }
    }
    let _ = writeln!(
        m,
        "# HELP lm_mixer_input_ok Whether an input delivers grains\n# TYPE lm_mixer_input_ok gauge"
    );
    for i in &st.inputs {
        let ok = matches!(i.state, crate::engine::inputs::InputState::Ok) as u8;
        let _ = writeln!(m, "lm_mixer_input_ok{{input=\"{}\"}} {ok}", i.id);
    }
    {
        let c = app.shared.control();
        let _ = writeln!(m, "# HELP lm_mixer_tally Tally of a source (1 program, 2 preview, 3 both)\n# TYPE lm_mixer_tally gauge");
        for (s, t) in c.sources.iter().zip(&c.tally) {
            let _ = writeln!(
                m,
                "lm_mixer_tally{{source=\"{}\"}} {}",
                s.id,
                t.program as u8 + 2 * t.preview as u8
            );
        }
    }
    if let Some(tap) = app
        .shared
        .preview
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        let _ = writeln!(
            m,
            "# HELP lm_mixer_preview_frames_total Preview mosaic frames sent to the encoder\n# TYPE lm_mixer_preview_frames_total counter\nlm_mixer_preview_frames_total {}\n# HELP lm_mixer_preview_dropped_total Preview frames dropped (encoder busy)\n# TYPE lm_mixer_preview_dropped_total counter\nlm_mixer_preview_dropped_total {}\n# HELP lm_mixer_preview_draw_seconds_total Time spent drawing the preview mosaic\n# TYPE lm_mixer_preview_draw_seconds_total counter\nlm_mixer_preview_draw_seconds_total {}",
            tap.drawn, tap.dropped, tap.draw_ms / 1e3
        );
    }
    {
        let a = app
            .shared
            .audio
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if a.mode.is_some() {
            let _ = writeln!(
                m,
                "# HELP lm_mixer_audio_frames_total Programme audio frames written\n# TYPE lm_mixer_audio_frames_total counter\nlm_mixer_audio_frames_total {}\n# HELP lm_mixer_audio_input_gaps_total Input audio not there in time (silence instead)\n# TYPE lm_mixer_audio_input_gaps_total counter\nlm_mixer_audio_input_gaps_total {}",
                a.frames, a.input_gaps
            );
            let _ = writeln!(
                m,
                "# HELP lm_mixer_audio_input_gaps_by_input_total Input audio not there in time, per input\n# TYPE lm_mixer_audio_input_gaps_by_input_total counter"
            );
            for ((name, _, _), gaps) in a.inputs.iter().zip(&a.input_gaps_by_input) {
                let input = name.trim_end_matches("-audio");
                let _ = writeln!(
                    m,
                    "lm_mixer_audio_input_gaps_by_input_total{{input=\"{input}\"}} {gaps}"
                );
            }
        }
    }
    let _ = writeln!(
        m,
        "# HELP lm_mixer_nmos_registered Whether the node is registered\n# TYPE lm_mixer_nmos_registered gauge\nlm_mixer_nmos_registered {}",
        app.node.is_registered() as u8
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], m).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::topology::Ids;

    #[test]
    fn keyer_ids() {
        assert_eq!(parse_keyer("me-1-key-2").ok(), Some((1, 2, false)));
        assert_eq!(parse_keyer("me-2-dsk-1").ok(), Some((2, 1, true)));
        assert_eq!(parse_keyer("dsk-1").ok(), Some((1, 1, true)));
        assert!(parse_keyer("me-1-key-0").is_err());
        assert!(parse_keyer("key").is_err());
        assert_eq!(parse_me("me-3").ok(), Some(3));
    }

    #[test]
    fn scene_routes_do_not_clash() {
        // As in `router` (axum panics on a clash).
        let h = || async { "" };
        let _: Router = Router::new()
            .route("/api/v1/layouts", get(h).post(h))
            .route("/api/v1/layouts/{id}", get(h).put(h).patch(h).delete(h))
            .route("/api/v1/scenes/{id}", get(h).patch(h).delete(h))
            .route("/api/v1/scenes/{id}/layers/{layer}", patch(h).delete(h))
            .route("/api/v1/scenes/{id}/layout", post(h))
            .route("/api/v1/scenes/{id}/slots/{n}", put(h));
    }

    #[test]
    fn merging_keeps_what_is_not_patched() {
        let t = TransitionSettings::default();
        let m: TransitionSettings =
            merge(&t, json!({"wipe": {"soft": 0.2}, "type": "wipe"})).unwrap();
        assert_eq!(m.wipe.soft, 0.2);
        assert_eq!(m.duration_ms, t.duration_ms);
        assert!(merge::<TransitionSettings>(&t, json!({"type": "nope"})).is_err());
    }
}
