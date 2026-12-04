//! Tally out.
//!
//! - **IS-07** (lm-mxl-stack `docs/tally-is07.md` §4.2.1): per mixer input
//!   `n` two boolean IS-07 sources on the NMOS node, with WebSocket senders
//!   labelled `In {n} Tally Program` and `In {n} Tally Preview`; per scene
//!   `n` two more labelled after its output (`<label> Scene {n} Tally
//!   Program`/`Preview`), so a scene's own Source lights in the stack. Set at
//!   once on every change of the tally, `origin_timestamp` the TAI time of
//!   the grain the change is on.
//! - **TSL UMD 5.0** (UDP), as the other mxl-stack functions speak it: one
//!   display message per source (index = source number − 1, in the order of
//!   the source list), red on the programme of ME 1, green on its preview,
//!   the source's label as text. Sent on every change and once a second.
//!
//! Program and preview are those of `GET /api/v1/tally`: on air on the
//! programme of ME 1 (cut, during a transition, a keyer's or DSK's source
//! while it is up, through re-entered MEs and scenes), and on its preview.

use std::net::UdpSocket;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mxl_nmos::nmos_events::Timestamp;
use mxl_nmos::{EventSource, Node, ResourceType};

use crate::control::{Control, Tally};
use crate::engine::Shared;

/// Key of the IS-07 source (and its flow and sender) of input `n`'s
/// programme (`program`) or preview tally.
pub fn event_key(n: usize, program: bool) -> String {
    format!("in-{n}-tally-{}", if program { "program" } else { "preview" })
}

/// Label of the IS-07 source, flow and sender of input `n`'s tally.
pub fn event_label(n: usize, program: bool) -> String {
    format!("In {n} Tally {}", if program { "Program" } else { "Preview" })
}

/// The number of an input's id or receiver key (`in-<n>`).
pub fn input_number(id: &str) -> Option<usize> {
    id.strip_prefix("in-")?.parse().ok()
}

/// Key of the IS-07 source of scene `n`'s programme or preview tally.
pub fn scene_event_key(n: usize, program: bool) -> String {
    format!("scene-{n}-tally-{}", if program { "program" } else { "preview" })
}

/// Label of scene `n`'s IS-07 tally: its output's (`<label> Scene {n}`)
/// followed by ` Tally Program` or ` Tally Preview`.
pub fn scene_event_label(label: &str, n: usize, program: bool) -> String {
    format!("{label} Scene {n} Tally {}", if program { "Program" } else { "Preview" })
}

/// The number of a scene's id or output key (`scene-<n>`).
pub fn scene_number(id: &str) -> Option<usize> {
    id.strip_prefix("scene-")?.parse().ok()
}

/// The tally of every mixer input, as `(n, tally)` in the order of the sources.
pub fn inputs(c: &Control) -> Vec<(usize, Tally)> {
    c.sources
        .iter()
        .zip(&c.tally)
        .filter_map(|(s, t)| Some((input_number(&s.id)?, *t)))
        .collect()
}

/// The tally of every scene, as `(n, tally)`.
pub fn scenes(c: &Control) -> Vec<(usize, Tally)> {
    c.sources
        .iter()
        .zip(&c.tally)
        .filter_map(|(s, t)| Some((scene_number(&s.id)?, *t)))
        .collect()
}

/// The value of each IS-07 source: `(key, value)`, two per input.
pub fn events(inputs: &[(usize, Tally)]) -> Vec<(String, bool)> {
    inputs
        .iter()
        .flat_map(|(n, t)| [(event_key(*n, true), t.program), (event_key(*n, false), t.preview)])
        .collect()
}

/// The value of each scene's IS-07 source: `(key, value)`, two per scene.
pub fn scene_events(scenes: &[(usize, Tally)]) -> Vec<(String, bool)> {
    scenes
        .iter()
        .flat_map(|(n, t)| [(scene_event_key(*n, true), t.program), (scene_event_key(*n, false), t.preview)])
        .collect()
}

/// TAI nanoseconds as an IS-07 timestamp.
pub fn timestamp(tai_ns: u64) -> Timestamp {
    Timestamp::new(tai_ns / 1_000_000_000, (tai_ns % 1_000_000_000) as u32)
}

/// Register the two IS-07 sources of input `n` (they start off).
pub fn insert_sources(node: &Node, device: &str, n: usize) -> Result<(), mxl_nmos::Error> {
    for program in [true, false] {
        let what = if program { "programme of ME 1 (red)" } else { "preview of ME 1 (green)" };
        node.insert_event_source(
            EventSource::boolean(event_key(n, program), device)
                .label(event_label(n, program))
                .description(format!("Tally of input {n}: on the {what}")),
        )?;
    }
    Ok(())
}

/// Register the two IS-07 sources of scene `n` (they start off).
pub fn insert_scene_sources(node: &Node, device: &str, label: &str, n: usize) -> Result<(), mxl_nmos::Error> {
    for program in [true, false] {
        let what = if program { "on air on the programme of ME 1 (red)" } else { "on the preview of ME 1 (green)" };
        node.insert_event_source(
            EventSource::boolean(scene_event_key(n, program), device)
                .label(scene_event_label(label, n, program))
                .description(format!("Tally of scene {n}: {what}")),
        )?;
    }
    Ok(())
}

/// Take scene `n`'s IS-07 sources away.
pub fn erase_scene_sources(node: &Node, n: usize) {
    erase_keys(node, [scene_event_key(n, true), scene_event_key(n, false)]);
}

/// Take input `n`'s IS-07 sources away.
pub fn erase_sources(node: &Node, n: usize) {
    erase_keys(node, [event_key(n, true), event_key(n, false)]);
}

fn erase_keys(node: &Node, keys: [String; 2]) {
    for key in keys {
        for typ in [ResourceType::Sender, ResourceType::Flow, ResourceType::Source] {
            if let Err(e) = node.erase(typ, &key) {
                tracing::warn!("NMOS: removing {typ:?} {key}: {e}");
            }
        }
    }
}

/// Set the IS-07 sources to the tally now (only those that changed are
/// pushed to subscribers), at the grain the tally changed on.
pub fn publish(node: &Node, shared: &Shared) {
    let (values, time) = {
        let c = shared.control();
        let mut v = events(&inputs(&c));
        v.extend(scene_events(&scenes(&c)));
        (v, c.tally_time)
    };
    let origin = if time == 0 { Timestamp::now() } else { timestamp(time) };
    for (key, value) in values {
        match node.set_event_at(&key, value, origin) {
            Ok(true) => tracing::debug!("IS-07: {key} {value} at {origin}"),
            Ok(false) => {}
            // An input added a moment ago: its sources come with the NMOS sync,
            // which publishes again.
            Err(e) => tracing::debug!("IS-07: {key}: {e}"),
        }
    }
}

/// Keep the IS-07 sources on the tally: published at once on every change
/// the engine notifies ([`Control::tally_changed`]).
pub fn spawn_is07(node: Node, shared: Arc<Shared>) -> tokio::task::JoinHandle<()> {
    let changed = shared.control().tally_changed.clone();
    tokio::spawn(async move {
        loop {
            publish(&node, &shared);
            changed.notified().await;
        }
    })
}

/// TSL 5.0 tally colours (2 bits): off, red, green, amber.
fn colour(program: bool, preview: bool) -> u16 {
    match (program, preview) {
        (true, false) => 1,
        (false, true) => 2,
        (true, true) => 1,
        (false, false) => 0,
    }
}

/// One TSL 5.0 packet with a display message per entry
/// (`(index, program, preview, text)`).
pub fn packet(screen: u16, entries: &[(u16, bool, bool, String)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(0u8); // version
    body.push(0u8); // flags: ASCII text
    body.extend_from_slice(&screen.to_le_bytes());
    for (index, program, preview, text) in entries {
        let c = colour(*program, *preview);
        // Bits 0–1 RH tally, 2–3 text tally, 4–5 LH tally, 6–7 brightness (3).
        let control: u16 = c | (c << 2) | (c << 4) | (3 << 6);
        let text: Vec<u8> = text.bytes().filter(|b| b.is_ascii()).take(64).collect();
        body.extend_from_slice(&index.to_le_bytes());
        body.extend_from_slice(&control.to_le_bytes());
        body.extend_from_slice(&(text.len() as u16).to_le_bytes());
        body.extend_from_slice(&text);
    }
    let mut out = (body.len() as u16).to_le_bytes().to_vec();
    out.extend(body);
    out
}

/// Send tally to the configured targets until the process ends.
pub fn spawn(shared: Arc<Shared>, screen: u16) {
    std::thread::Builder::new()
        .name("tsl".into())
        .spawn(move || {
            let Ok(socket) = UdpSocket::bind("0.0.0.0:0") else {
                tracing::error!("TSL: cannot open a UDP socket");
                return;
            };
            let mut last: Option<(Vec<(u16, bool, bool, String)>, Vec<String>)> = None;
            let mut sent = Instant::now();
            while !shared.stop.load(std::sync::atomic::Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(20));
                let (entries, targets) = {
                    let c = shared.control();
                    let e: Vec<(u16, bool, bool, String)> = c
                        .sources
                        .iter()
                        .zip(&c.tally)
                        .enumerate()
                        .map(|(i, (s, t))| (i as u16, t.program, t.preview, s.label.clone()))
                        .collect();
                    (e, c.tally_targets.clone())
                };
                let now = (entries.clone(), targets.clone());
                if last.as_ref() == Some(&now) && sent.elapsed() < Duration::from_secs(1) {
                    continue;
                }
                if targets.is_empty() {
                    last = Some(now);
                    continue;
                }
                let p = packet(screen, &entries);
                for t in &targets {
                    if let Err(e) = socket.send_to(&p, t.as_str()) {
                        tracing::debug!("TSL to {t}: {e}");
                    }
                }
                last = Some(now);
                sent = Instant::now();
            }
        })
        .expect("tsl thread");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn control() -> Control {
        let mut c = Config::from_env().unwrap();
        c.inputs = 4;
        c.mes = 2;
        c.keyers_per_me = 1;
        c.dsks = 1;
        Control::new(&c)
    }

    /// `(key, value)` of the sources that are on.
    fn on(c: &Control) -> Vec<String> {
        events(&inputs(c)).into_iter().filter(|(_, v)| *v).map(|(k, _)| k).collect()
    }

    #[test]
    fn two_sources_per_input() {
        let c = control();
        let all: Vec<String> = events(&inputs(&c)).into_iter().map(|(k, _)| k).collect();
        assert_eq!(
            all,
            [1, 2, 3, 4]
                .iter()
                .flat_map(|n| [format!("in-{n}-tally-program"), format!("in-{n}-tally-preview")])
                .collect::<Vec<_>>(),
            "ME re-entry, players and scenes have none"
        );
        assert_eq!(event_label(3, true), "In 3 Tally Program");
        assert_eq!(scene_event_label("VM", 2, false), "VM Scene 2 Tally Preview");
        assert_eq!((scene_number("scene-2"), scene_number("in-2")), (Some(2), None));
        assert_eq!(event_label(3, false), "In 3 Tally Preview");
        assert_eq!(input_number("in-12"), Some(12));
        assert_eq!(input_number("me-2"), None);
    }

    #[test]
    fn cut_and_preview() {
        let mut c = control();
        c.program(1, Some("in-1")).unwrap();
        c.preview(1, Some("in-2")).unwrap();
        c.frame(1_000);
        assert_eq!(on(&c), ["in-1-tally-program", "in-2-tally-preview"]);
        assert_eq!(c.tally_time, 1_000, "the grain the change is on");
        c.cut(1).unwrap();
        c.frame(2_000);
        assert_eq!(on(&c), ["in-1-tally-preview", "in-2-tally-program"]);
        assert_eq!(c.tally_time, 2_000);
        // Nothing changes: the time stays.
        c.frame(3_000);
        assert_eq!(c.tally_time, 2_000);
    }

    #[test]
    fn transition_has_both_on_program() {
        let mut c = control();
        c.program(1, Some("in-1")).unwrap();
        c.preview(1, Some("in-3")).unwrap();
        c.frame(0);
        c.tbar(1, 0.5).unwrap();
        c.frame(40_000_000);
        assert_eq!(on(&c), ["in-1-tally-program", "in-3-tally-program", "in-3-tally-preview"]);
        c.tbar(1, 1.0).unwrap();
        c.frame(80_000_000);
        assert_eq!(on(&c), ["in-1-tally-preview", "in-3-tally-program"]);
    }

    #[test]
    fn keyer_source_while_up_and_through_re_entry() {
        let mut c = control();
        c.program(1, Some("in-1")).unwrap();
        c.preview(1, Some("in-2")).unwrap();
        let mut k = c.settings[0].keyers[0].clone();
        k.source = Some("in-4".into());
        c.set_keyer(1, 0, false, k).unwrap();
        c.frame(0);
        assert_eq!(on(&c), ["in-1-tally-program", "in-2-tally-preview"]);
        c.key_onair(1, 0, false, Some(true), true).unwrap();
        c.frame(1);
        assert_eq!(on(&c), ["in-1-tally-program", "in-2-tally-preview", "in-4-tally-program"]);
        c.key_onair(1, 0, false, Some(false), true).unwrap();
        c.frame(2);
        assert_eq!(on(&c), ["in-1-tally-program", "in-2-tally-preview"]);
        // ME 2 on the programme of ME 1: its programme is on air.
        c.program(2, Some("in-3")).unwrap();
        c.program(1, Some("me-2")).unwrap();
        c.frame(3);
        assert_eq!(on(&c), ["in-2-tally-preview", "in-3-tally-program"]);
    }

    #[test]
    fn a_topology_change_keeps_the_tally_until_the_next_frame() {
        let mut c = control();
        c.program(1, Some("in-2")).unwrap();
        c.preview(1, Some("in-3")).unwrap();
        c.frame(0);
        let mut t = c.topology().clone();
        t.inputs = crate::topology::Ids::upto(5);
        c.set_topology(t, true).unwrap();
        assert_eq!(on(&c), ["in-2-tally-program", "in-3-tally-preview"]);
        assert_eq!(inputs(&c).len(), 5);
    }

    #[test]
    fn tai_timestamp() {
        assert_eq!(timestamp(1_700_000_037_500_000_000).to_string(), "1700000037:500000000");
    }


    #[test]
    fn tsl5_packet() {
        let p = packet(0, &[(0, true, false, "Cam 1".into()), (1, false, true, "Cam 2".into())]);
        assert_eq!(u16::from_le_bytes([p[0], p[1]]) as usize, p.len() - 2);
        assert_eq!(&p[2..6], &[0, 0, 0, 0]);
        // First message: index 0, red everywhere, full brightness, "Cam 1".
        assert_eq!(&p[6..8], &[0, 0]);
        assert_eq!(u16::from_le_bytes([p[8], p[9]]), 1 | 1 << 2 | 1 << 4 | 3 << 6);
        assert_eq!(u16::from_le_bytes([p[10], p[11]]), 5);
        assert_eq!(&p[12..17], b"Cam 1");
        assert_eq!(u16::from_le_bytes([p[19], p[20]]), 2 | 2 << 2 | 2 << 4 | 3 << 6);
    }
}
