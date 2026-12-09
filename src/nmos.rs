//! The NMOS node (IS-04, IS-05 with the MXL transport, BCP-007-03) on
//! `mxl-nmos` (Livemotion's fork, with IS-07): one Device, a receiver per
//! video input, a sender per output flow, and per input two IS-07 tally
//! sources with their WebSocket senders ([`crate::tally`]).

use std::path::PathBuf;
use std::sync::Arc;

use mxl_nmos::{
    media_types, ActiveConnection, Component, Device, Flow, Format, MxlDomain, Node,
    NodeImplementation, Rational, Receiver, ReceiverCaps, ResourceType, Role, Sender, Source,
    StagedConnection,
};
use serde_json::json;
use uuid::Uuid;

use crate::config::Config;
use crate::engine::inputs::Route;
use crate::engine::outputs;
use crate::engine::Shared;
use crate::mxlio::domain;
use crate::topology::Topology;

pub const DEVICE: &str = "mixer";

/// Whether a receiver key is a video or key input's (`in-<n>`, `key-<n>`).
fn video_key(key: &str) -> bool {
    let n = key.strip_prefix("in-");
    n.is_some_and(|n| n.parse::<usize>().is_ok())
}

/// BCP-002-01 group hint `<group>:<role>` from a label: "VM PGM Video" is
/// role Video of group "VM PGM", so a video and its audio ("VM In 1 Video",
/// "VM In 1 Audio") are one group and every output or input its own (the
/// stacks group senders and receivers by it).
fn hint(tags: &mut mxl_nmos::Tags, label: &str) {
    let (group, role) = crate::mxlio::flowdef::group_role(label);
    mxl_nmos::add_group_hint(tags, group, role);
}

fn receiver(key: &str, label: String) -> Receiver {
    let types = vec![
        media_types::VIDEO_V210.to_string(),
        media_types::VIDEO_V210A.to_string(),
    ];
    let mut r = Receiver::mxl(key, DEVICE, Format::Video, types.clone());
    r.description = format!(
        "{label}: video (video/v210), or video with a key (v210a: a browser graphic, …) for keys"
    );
    r.label = label.clone();
    r.caps = ReceiverCaps {
        media_types: types,
        constraint_sets: vec![json!({
            "urn:x-nmos:cap:format:frame_width": {"minimum": 2, "maximum": 3840},
            "urn:x-nmos:cap:format:frame_height": {"minimum": 2, "maximum": 2160},
            "urn:x-nmos:cap:format:interlace_mode": {"enum": ["progressive"]},
        })],
        version: None,
    };
    hint(&mut r.tags, &label);
    r
}

/// Build the node. Activations of receivers set the engine's routes; they
/// are accepted at once and never wait for media.
pub fn build(
    config: &Config,
    topology: &Topology,
    shared: Arc<Shared>,
    connections: PathBuf,
) -> Result<Node, String> {
    let scan = config.scan_path.clone();
    let own = config.output_domain_dir.clone();
    let audio_keys: Vec<String> =
        crate::engine::audio::receivers(config.audio, config.inputs, &config.label)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
    let audio_cb = audio_keys.clone();
    let implementation = NodeImplementation::new(move |activation| {
        let shared = shared.clone();
        let audio_keys = audio_cb.clone();
        Box::pin(async move {
            if activation.role == Role::Receiver {
                if let Some(i) = audio_keys.iter().position(|k| *k == activation.key) {
                    let route = match (
                        activation.master_enable,
                        activation.domain_path,
                        activation.mxl_flow_id,
                    ) {
                        (true, Some(domain), Some(flow)) => Some(Route { domain, flow }),
                        _ => None,
                    };
                    tracing::info!("IS-05: {} → {:?}", activation.key, route);
                    if let Some(r) = shared
                        .audio_routes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(i)
                    {
                        *r = route;
                    }
                    return Ok(());
                }
                if video_key(&activation.key) {
                    let route = match (
                        activation.master_enable,
                        activation.domain_path,
                        activation.mxl_flow_id,
                    ) {
                        (true, Some(domain), Some(flow)) => Some(Route { domain, flow }),
                        _ => None,
                    };
                    tracing::info!("IS-05: {} → {:?}", activation.key, route);
                    let mut routes = shared.routes.lock().unwrap_or_else(|e| e.into_inner());
                    match route {
                        Some(r) => routes.insert(activation.key.clone(), r),
                        None => routes.remove(&activation.key),
                    };
                    drop(routes);
                    shared.control().revision += 1;
                }
            }
            Ok(())
        })
    })
    .domains(move || {
        domain::scan(&scan, &own)
            .into_iter()
            .map(|d| MxlDomain {
                id: d.id,
                label: d.label,
                path: d.path,
            })
            .collect()
    })
    .on_connections_changed(move |all| {
        if let Err(e) = std::fs::write(
            &connections,
            serde_json::to_vec_pretty(&all).unwrap_or_default(),
        ) {
            tracing::error!("saving the IS-05 connections failed: {e}");
        }
    });
    let node = Node::new(config.nmos_settings()?, implementation).map_err(|e| e.to_string())?;
    let err = |e: mxl_nmos::Error| e.to_string();
    node.insert_device(
        Device::new(DEVICE, "Vision Mixer").description("CPU vision mixer (lm-mxl-mixer)"),
    )
    .map_err(err)?;
    for key in topology.receiver_keys() {
        insert_input(&node, config, &key)?;
    }
    for (key, label) in crate::engine::audio::receivers(config.audio, config.inputs, &config.label)
    {
        let types = vec![media_types::AUDIO_FLOAT32.to_string()];
        let mut r = Receiver::mxl(&key, DEVICE, Format::Audio, types.clone());
        r.description = format!("{label}: audio (float32, 48 kHz)");
        r.label = label.clone();
        r.caps = ReceiverCaps {
            media_types: types,
            constraint_sets: vec![json!({
                "urn:x-nmos:cap:format:channel_count": {"minimum": 1, "maximum": 64},
                "urn:x-nmos:cap:format:sample_rate": {"enum": [{"numerator": 48000, "denominator": 1}]},
                "urn:x-nmos:cap:format:sample_depth": {"enum": [32]}
            })],
            version: None,
        };
        hint(&mut r.tags, &label);
        node.insert_receiver(r).map_err(err)?;
    }
    if config.audio != crate::config::AudioMode::Off {
        let key = "pgm-audio";
        let label = format!("{} PGM Audio", config.label);
        let flow_id = crate::engine::audio::flow_id(&config.seed);
        let channels: Vec<mxl_nmos::Channel> = (0..config.audio_channels)
            .map(|c| mxl_nmos::Channel::new(format!("Ch {}", c + 1)))
            .collect();
        let mut source = Source::audio(key, DEVICE, channels);
        source.label = label.clone();
        hint(&mut source.tags, &label);
        node.insert_source(source).map_err(err)?;
        let mut flow = Flow::audio(
            key,
            key,
            DEVICE,
            media_types::AUDIO_FLOAT32,
            Rational::new(48_000, 1),
            Some(32),
        );
        flow.label = label.clone();
        hint(&mut flow.tags, &label);
        node.insert_flow(flow).map_err(err)?;
        let mut sender = Sender::mxl(key, key, DEVICE);
        sender.label = label.clone();
        sender.description =
            "Programme audio of ME 1 (audio follows video, or passed through)".into();
        sender.mxl_domain_id = Some(config.output_domain_id);
        sender.mxl_flow_id = Some(flow_id);
        hint(&mut sender.tags, &label);
        node.insert_sender(sender).map_err(err)?;
        node.set_staged(
            Role::Sender,
            key,
            StagedConnection {
                master_enable: true,
                peer_id: None,
                mxl_domain_id: Some(config.output_domain_id).into(),
                mxl_flow_id: Some(flow_id).into(),
            },
        )
        .map_err(err)?;
        node.set_active(
            Role::Sender,
            key,
            ActiveConnection {
                master_enable: true,
                peer_id: None,
                mxl_domain_id: Some(config.output_domain_id),
                mxl_flow_id: Some(flow_id),
            },
        )
        .map_err(err)?;
    }
    for (key, _me, _kind, label, description) in outputs::plan(config, topology) {
        crate::tally::insert_output_sources(&node, DEVICE, &key, &label)
            .map_err(|e| e.to_string())?;
        insert_output(&node, config, &key, label, description)?;
    }
    Ok(node)
}

/// The receiver of video input `key` (`in-<n>`): video, or video with a
/// key (v210a).
fn insert_input(node: &Node, config: &Config, key: &str) -> Result<(), String> {
    let n = key.rsplit('-').next().unwrap_or("");
    node.insert_receiver(receiver(key, format!("{} In {n} Video", config.label)))
        .map_err(|e| e.to_string())?;
    if let Some(n) = crate::tally::input_number(key) {
        crate::tally::insert_sources(node, DEVICE, n).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// An output's source, flow and sender (always active: the flow is
/// written all the time).
fn insert_output(
    node: &Node,
    config: &Config,
    key: &str,
    label: String,
    description: String,
) -> Result<(), String> {
    let err = |e: mxl_nmos::Error| e.to_string();
    let f = &config.format;
    let flow_id: Uuid = outputs::flow_id(&config.seed, key);
    let mut source = Source::video(key, DEVICE);
    source.label = label.clone();
    source.description = description.clone();
    source.grain_rate = Some(Rational::new(f.rate_n, f.rate_d));
    hint(&mut source.tags, &label);
    node.insert_source(source).map_err(err)?;
    let mut flow = Flow::video(
        key,
        key,
        DEVICE,
        media_types::VIDEO_V210,
        Rational::new(f.rate_n, f.rate_d),
        f.width,
        f.height,
        Component::ycbcr_422(f.width, f.height, 10),
    );
    flow.label = label.clone();
    flow.description = description.clone();
    hint(&mut flow.tags, &label);
    node.insert_flow(flow).map_err(err)?;
    let mut sender = Sender::mxl(key, key, DEVICE);
    sender.label = label.clone();
    sender.description = description;
    sender.mxl_domain_id = Some(config.output_domain_id);
    sender.mxl_flow_id = Some(flow_id);
    hint(&mut sender.tags, &label);
    node.insert_sender(sender).map_err(err)?;
    // Senders are always active: the flow is written all the time.
    node.set_staged(
        Role::Sender,
        key,
        StagedConnection {
            master_enable: true,
            peer_id: None,
            mxl_domain_id: Some(config.output_domain_id).into(),
            mxl_flow_id: Some(flow_id).into(),
        },
    )
    .map_err(err)?;
    node.set_active(
        Role::Sender,
        key,
        ActiveConnection {
            master_enable: true,
            peer_id: None,
            mxl_domain_id: Some(config.output_domain_id),
            mxl_flow_id: Some(flow_id),
        },
    )
    .map_err(err)?;
    Ok(())
}

/// Follow a topology change: receivers of inputs added and senders of
/// outputs of MEs added are registered, those removed taken away (with
/// their connections and routes).
pub fn sync(node: &Node, config: &Config, shared: &Shared, old: &Topology, new: &Topology) {
    let (was, now) = (old.receiver_keys(), new.receiver_keys());
    for key in was.iter().filter(|k| !now.contains(k)) {
        if let Err(e) = node.erase(ResourceType::Receiver, key) {
            tracing::warn!("NMOS: removing receiver {key}: {e}");
        }
        shared
            .routes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
        if let Some(n) = crate::tally::input_number(key) {
            crate::tally::erase_sources(node, n);
        }
    }
    for key in now.iter().filter(|k| !was.contains(k)) {
        if let Err(e) = insert_input(node, config, key) {
            tracing::error!("NMOS: receiver {key}: {e}");
        }
    }
    // The tally of the inputs added, on their new IS-07 sources.
    shared.control().tally_changed.notify_one();
    let (was, now) = (outputs::plan(config, old), outputs::plan(config, new));
    for (key, ..) in was.iter().filter(|w| !now.iter().any(|n| n.0 == w.0)) {
        for typ in [
            ResourceType::Sender,
            ResourceType::Flow,
            ResourceType::Source,
        ] {
            if let Err(e) = node.erase(typ, key) {
                tracing::warn!("NMOS: removing {typ:?} {key}: {e}");
            }
        }
        crate::tally::erase_output_sources(node, key);
    }
    for (key, _, _, label, description) in
        now.into_iter().filter(|n| !was.iter().any(|w| w.0 == n.0))
    {
        let tally = crate::tally::insert_output_sources(node, DEVICE, &key, &label)
            .map_err(|e| e.to_string());
        if let Err(e) = tally.and_then(|()| insert_output(node, config, &key, label, description)) {
            tracing::error!("NMOS: output {key}: {e}");
        }
    }
    // The tally of the outputs added (scenes, ME programmes), on their new IS-07 sources.
    shared.control().tally_changed.notify_one();
}

/// The saved IS-05 connections of the last run.
pub fn load_connections(path: &std::path::Path) -> Vec<mxl_nmos::SavedConnection> {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}
