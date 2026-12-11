//! Updates without interruption: the mixer's side of mxl-handover (the
//! state machine, the routes and the control guard are the crate's;
//! lm-mxl-stack docs/function-handover.md is the contract). What is the
//! mixer's: the snapshot a frozen mixer hands over (its saved state, what
//! is on air beyond it, its IS-05 connections), loading it into a standby
//! (the media pool read again from disk), when something moves (a
//! transition, a fade, a scene layer fading or moving), registering.
//! The engine asks `Handover::writes` per grain and draws the frames it
//! doesn't write while `Handover::warms` (engine/mod.rs).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::App;
use crate::control::Saved;
use crate::vision::me::MeLive;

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

/// The mixer as an mxl-handover function.
pub struct Mixer(pub App);

impl mxl_handover::Function for Mixer {
    fn version(&self) -> String {
        crate::api::VERSION.to_string()
    }

    fn grain_index(&self) -> u64 {
        self.0.shared.stats.lock().map(|s| s.index).unwrap_or(0)
    }

    fn grain_rate(&self) -> (u32, u32) {
        (self.0.config.format.rate_n, self.0.config.format.rate_d)
    }

    fn busy(&self) -> bool {
        self.0.shared.control().animating()
    }

    fn snapshot(&self, freeze: &dyn Fn()) -> Result<Value, mxl_handover::Busy> {
        let (saved, live) = {
            let c = self.0.shared.control();
            if c.animating() {
                return Err(mxl_handover::Busy("a transition or fade runs".into()));
            }
            // Frozen while the control lock is held: no command gets
            // between the state taken and the freeze.
            freeze();
            (c.saved(), c.live())
        };
        let s = Snapshot {
            saved,
            live,
            connections: self.0.node.connections(),
            version: crate::api::VERSION.to_string(),
        };
        Ok(serde_json::to_value(s).unwrap_or(Value::Null))
    }

    async fn load(&self, snapshot: Value) -> Result<Vec<String>, String> {
        let app = &self.0;
        let s: Snapshot = serde_json::from_value(snapshot).map_err(|e| e.to_string())?;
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
        tracing::info!(
            "handover: the state of {} taken over",
            if s.version.is_empty() {
                "the running mixer"
            } else {
                &s.version
            }
        );
        Ok(warnings)
    }

    fn register(&self) {
        self.0.node.start_registration();
    }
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

#[cfg(test)]
mod tests {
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
    fn a_snapshot_of_2_8_loads() {
        // 2.8's snapshot has the TSL receivers in its saved state.
        let v = serde_json::json!({
            "saved": {"labels": {"in-1": "Cam 1"}, "mes": [], "media_players": [],
                      "tally_targets": ["10.0.0.40:8900"]},
            "live": [],
            "connections": [],
            "version": "2.8.3",
        });
        let s: super::Snapshot = serde_json::from_value(v).unwrap();
        assert_eq!(s.saved.labels["in-1"], "Cam 1");
        assert_eq!(s.version, "2.8.3");
    }
}
