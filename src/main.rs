//! lm-mxl-mixer: start-up and shutdown. Exit codes as the mxl-stack
//! functions: 0, 75 (a port can't be bound, libmxl can't be loaded),
//! 78 (invalid configuration), 143 (SIGTERM).

use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use lm_mxl_mixer::config::Config;
use lm_mxl_mixer::control::{self, Control};
use lm_mxl_mixer::engine::{self, outputs::Outputs, Shared};
use lm_mxl_mixer::mxlio::{self, domain};
use lm_mxl_mixer::{api, nmos, preview, tally, topology};
use mxl_handover::Handover;

const EX_CONFIG: u8 = 78;
const EX_UNAVAILABLE: u8 = 75;
const EX_TERM: u8 = 143;

fn fail(code: u8, message: impl std::fmt::Display) -> ExitCode {
    tracing::error!("{message}");
    eprintln!("lm-mxl-mixer: {message}");
    ExitCode::from(code)
}

fn main() -> ExitCode {
    let config = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("lm-mxl-mixer: invalid configuration: {e}");
            return ExitCode::from(EX_CONFIG);
        }
    };
    tracing_subscriber::fmt()
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::new(format!(
            "{},hyper=warn,reqwest=warn",
            config.log_level
        )))
        .init();
    // Real-time drawing threads (MIXER_RT_PRIORITY): before any of them starts.
    if let Err(e) = lm_mxl_mixer::realtime::start() {
        eprintln!("lm-mxl-mixer: invalid configuration: {e}");
        return ExitCode::from(EX_CONFIG);
    }
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => return fail(EX_UNAVAILABLE, format!("tokio runtime: {e}")),
    };
    runtime.block_on(run(config))
}

async fn run(config: Config) -> ExitCode {
    tracing::info!(
        "lm-mxl-mixer {} starting: {}",
        api::VERSION,
        config.format.name()
    );
    let tai_offset_s = mxl_nmos::clock::tai_utc_offset_secs();
    if tai_offset_s != mxl_nmos::clock::TAI_UTC_OFFSET_SECS as i64 {
        tracing::error!(
            "timing untrusted: CLOCK_TAI − CLOCK_REALTIME is {tai_offset_s} s, not {} s; every MXL time is off. Set the kernel TAI offset.",
            mxl_nmos::clock::TAI_UTC_OFFSET_SECS
        );
    }
    if let Err(e) = domain::check_scan_path(&config.scan_path) {
        return fail(EX_CONFIG, e);
    }
    if let Err(e) = std::fs::create_dir_all(&config.state_dir) {
        return fail(
            EX_CONFIG,
            format!("MIXER_STATE_DIR {}: {e}", config.state_dir.display()),
        );
    }
    // An update without interruption (mxl-handover): a standby only while
    // another process of this mixer runs (its presence lock in the state
    // directory, or a flow it writes). Before any flow is opened; the
    // presence is held for the whole run.
    let (handover, _presence) = match Handover::start(&config.state_dir, &config.output_domain_dir)
    {
        Ok(h) => h,
        Err(e) => {
            return fail(
                EX_CONFIG,
                format!(
                    "MIXER_STATE_DIR {}: presence lock: {e}",
                    config.state_dir.display()
                ),
            )
        }
    };
    let handover = std::sync::Arc::new(handover);
    let standby = handover.is_standby();
    let api = match mxlio::load() {
        Ok(a) => a,
        Err(e) => return fail(EX_UNAVAILABLE, e),
    };
    for (name, port) in [
        ("WEB_PORT", config.web_port),
        ("NMOS_PORT", config.nmos_port),
    ] {
        if let Err(e) = std::net::TcpListener::bind(("0.0.0.0", port)) {
            return fail(EX_UNAVAILABLE, format!("cannot bind {name} {port}: {e}"));
        }
    }
    let existed = config.output_domain_dir.exists();
    let mut config = config;
    let (created, foreign) = match domain::ensure_output_domain(
        &config.output_domain_dir,
        config.output_domain_id,
        &config.nmos_label,
        config.history_ns,
    ) {
        Ok(d) => {
            tracing::info!(
                "{} output domain {} ({})",
                if d.created { "created" } else { "using" },
                config.output_domain_dir.display(),
                d.id
            );
            config.output_domain_id = d.id;
            (d.created, d.foreign)
        }
        Err(e) => {
            if !existed || e.created {
                let _ = domain::remove_output_domain(&config.output_domain_dir, &config.scan_path);
            }
            return fail(EX_CONFIG, format!("MXL output domain: {e}"));
        }
    };
    let cleanup = config.cleanup_on_exit && !foreign;

    let abort = |config: &Config, code: u8, msg: String| {
        if created {
            let _ = domain::remove_output_domain(&config.output_domain_dir, &config.scan_path);
        }
        fail(code, msg)
    };

    // The operator state of the last run.
    let state_path = config.state_dir.join("state.json");
    let (saved, moved) = match control::load_saved(&state_path) {
        Some((s, moved)) => (Some(s), moved),
        None => (None, Vec::new()),
    };
    for (old, new) in &moved {
        tracing::info!("{old} is input {new} now (1.2: every input takes video with a key)");
    }
    let media_dir = config.state_dir.join("media");
    let (topology, from) = topology::at_start(saved.as_ref(), &config, &media_dir);
    tracing::info!(
        "topology from {from}: {} inputs, {} ME(s), {} media player(s), {} scene(s)",
        topology.inputs.len(),
        topology.mes.len(),
        topology.media_players.len(),
        topology.scenes.len()
    );
    let mut control = Control::with_topology(&config, topology.clone());
    if let Some(saved) = &saved {
        let saved = control::Saved {
            topology: None,
            ..saved.clone()
        };
        for w in control.apply(&saved) {
            tracing::warn!("saved state: {w}");
        }
    }
    let shared = Shared::with_handover(control, topology.inputs.len(), handover);

    // The media pool, loaded in the background: whatever is on disk.
    {
        let store = lm_mxl_mixer::media::Store::of(&config);
        let (shared, slots, clip_slots) = (
            shared.clone(),
            store.highest("still"),
            store.highest("clip"),
        );
        std::thread::spawn(move || {
            let clips = store.load_clips(0..clip_slots);
            let n = clips.iter().filter(|s| s.is_some()).count();
            for (slot, c) in clips.into_iter().enumerate() {
                if let Some(c) = c {
                    shared
                        .control()
                        .set_clip(slot, Some(std::sync::Arc::new(c)));
                }
            }
            if n > 0 {
                tracing::info!("media: {n} clips loaded");
            }
            let stills = store.load(0..slots);
            let n = stills.iter().filter(|s| s.is_some()).count();
            let mut c = shared.control();
            for (slot, s) in stills.into_iter().enumerate() {
                if let Some(s) = s {
                    c.set_still(slot, Some(std::sync::Arc::new(s)));
                }
            }
            if n > 0 {
                tracing::info!("media: {n} stills loaded");
            }
        });
    }

    let outputs = match Outputs::new(&api, &config, &config.output_domain_dir, &topology) {
        Ok(o) => o,
        Err(e) => return abort(&config, EX_CONFIG, format!("MXL outputs: {e}")),
    };
    let audio = match lm_mxl_mixer::engine::audio::AudioPath::new(
        &api,
        &config.output_domain_dir,
        config.audio,
        config.audio_channels,
        topology.inputs.len(),
        &config.seed,
        &format!("{} PGM Audio", config.label),
        &format!("{} PGM", config.label),
    ) {
        Ok(a) => a,
        Err(e) => return abort(&config, EX_CONFIG, format!("MXL audio output: {e}")),
    };
    let connections_path = config.state_dir.join("connections.json");
    let node = match nmos::build(&config, &topology, shared.clone(), connections_path.clone()) {
        Ok(n) => n,
        Err(e) => return abort(&config, EX_CONFIG, format!("NMOS: {e}")),
    };
    let mut saved = nmos::load_connections(&connections_path);
    if !moved.is_empty() {
        // The routes of the key inputs of before go to the inputs they are now.
        lm_mxl_mixer::migrate::connections(&mut saved, &moved);
        if let Ok(b) = serde_json::to_vec_pretty(&saved) {
            let _ = std::fs::write(&connections_path, b);
        }
    }
    if !saved.is_empty() {
        for (_, key, reason) in node.restore(saved).await {
            tracing::warn!("saved connection of {key} not restored: {reason}");
        }
    }
    let nmos_server = match node.bind(([0, 0, 0, 0], config.nmos_port).into()).await {
        Ok(s) => s,
        Err(e) => return abort(&config, EX_UNAVAILABLE, e.to_string()),
    };
    let web_addr: SocketAddr = ([0, 0, 0, 0], config.web_port).into();
    let web_listener = match tokio::net::TcpListener::bind(web_addr).await {
        Ok(l) => l,
        Err(e) => {
            return abort(
                &config,
                EX_UNAVAILABLE,
                format!("cannot bind WEB_PORT {web_addr}: {e}"),
            )
        }
    };

    // Previews.
    let mosaic = config.preview_publish_url.as_ref().map(|url| {
        let ids: Vec<String> = shared
            .control()
            .sources
            .iter()
            .map(|s| s.id.clone())
            .collect();
        let layout = preview::layout(&ids);
        let (tx, rx) = preview::channel();
        let path = format!("{}/mosaic", config.preview_path_prefix.trim_matches('/'));
        preview::spawn_encoder(
            config.ffmpeg.clone(),
            format!("{}/{path}", url.trim_end_matches('/')),
            layout.width,
            layout.height,
            config.preview_fps,
            config.preview_kbps,
            rx,
        );
        *shared.preview.lock().unwrap() = Some(preview::Tap::new(
            layout.clone(),
            config.format.fps(),
            config.preview_fps,
            config.format.width as usize,
            config.format.height as usize,
            tx,
        ));
        Arc::new(layout)
    });

    // TSL out is gone (2.9): an old instance's TSL_TARGETS/TSL_SCREEN do nothing.
    if ["TSL_TARGETS", "TSL_SCREEN"]
        .iter()
        .any(|v| std::env::var_os(v).is_some_and(|v| !v.is_empty()))
    {
        tracing::info!(
            "TSL_TARGETS/TSL_SCREEN ignored: no TSL out since 2.9 (tally over IS-07; the stack speaks TSL)"
        );
    }

    // The compositor: the CPU, or the GPU (MIXER_BACKEND).
    let chosen = match engine::backend::choose(&config) {
        Ok(c) => c,
        Err(e) => return abort(&config, EX_CONFIG, e),
    };

    let config = Arc::new(config);
    let engine_thread = {
        let (config, api, shared) = ((*config).clone(), api.clone(), shared.clone());
        std::thread::Builder::new()
            .name("engine".into())
            .spawn(move || engine::run(config, api, shared, outputs, audio, chosen))
            .expect("engine thread")
    };

    // Save the operator state when it changed (at most once a second).
    {
        let shared = shared.clone();
        let path = state_path.clone();
        tokio::spawn(async move {
            let mut last = shared.control().saved();
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            loop {
                tick.tick().await;
                // A standby's or a handed-over mixer's state is the other one's.
                if !shared.handover.owns_state() {
                    continue;
                }
                let now = shared.control().saved();
                if now != last {
                    if let Err(e) = control::store_saved(&path, &now) {
                        tracing::error!("saving {}: {e}", path.display());
                    }
                    last = now;
                }
            }
        });
    }

    let app = api::App {
        config: config.clone(),
        shared: shared.clone(),
        node: node.clone(),
        mosaic,
        started: Instant::now(),
        tai_offset_s,
    };
    let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
    let web = tokio::spawn(async move {
        axum::serve(web_listener, api::router(app))
            .with_graceful_shutdown(async move {
                let _ = stop_rx.wait_for(|s| *s).await;
            })
            .await
    });
    let nmos_task = tokio::spawn(nmos_server.run());
    tally::spawn_is07(node.clone(), shared.clone());
    if !standby {
        node.start_registration();
    }
    tracing::info!(
        "web on {web_addr}, NMOS node {} on {}:{}",
        node.node_id(),
        node.host(),
        config.nmos_port
    );

    let term = wait_for_signal().await;
    tracing::info!("shutting down");
    let deadline = config.shutdown_timeout;
    let sequence = async {
        shared.stop.store(true, Ordering::Relaxed);
        let _ = tokio::task::spawn_blocking(move || engine_thread.join()).await;
        // A standby never registered: the node's ids are the running mixer's.
        if shared.handover.is_registered() {
            node.shutdown(
                deadline
                    .saturating_sub(Duration::from_secs(1))
                    .max(Duration::from_secs(1)),
            )
            .await;
        }
        // A standby's state and flows, or those of a mixer that handed
        // over, are the other mixer's: kept as they are.
        let owns = shared.handover.owns_state();
        if !owns {
            tracing::info!("handover: leaving the state and the output domain to the other mixer");
        }
        if owns {
            if let Err(e) = control::store_saved(&state_path, &shared.control().saved()) {
                tracing::error!("saving {}: {e}", state_path.display());
            }
        }
        if cleanup && owns {
            match domain::remove_output_domain(&config.output_domain_dir, &config.scan_path) {
                Ok(()) => tracing::info!(
                    "removed output domain {}",
                    config.output_domain_dir.display()
                ),
                Err(e) => tracing::error!("output domain cleanup failed: {e}"),
            }
        }
        let _ = stop_tx.send(true);
        let _ = web.await;
        nmos_task.abort();
    };
    if tokio::time::timeout(deadline, sequence).await.is_err() {
        tracing::error!(
            "shutdown did not finish within SHUTDOWN_TIMEOUT_S ({} s)",
            deadline.as_secs()
        );
    }
    if term {
        ExitCode::from(EX_TERM)
    } else {
        ExitCode::SUCCESS
    }
}

/// `true` for SIGTERM, `false` for Ctrl-C.
async fn wait_for_signal() -> bool {
    let mut term = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(s) => s,
        Err(_) => {
            let _ = tokio::signal::ctrl_c().await;
            return false;
        }
    };
    tokio::select! {
        _ = term.recv() => true,
        _ = tokio::signal::ctrl_c() => false,
    }
}
