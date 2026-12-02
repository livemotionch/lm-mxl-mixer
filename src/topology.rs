//! The mixer's topology: how many inputs, key inputs, MEs (each with its
//! own upstream keyers and DSKs), SuperSources, media players and media
//! pool slots it has. It is kept in the saved state and changed at run time
//! (`PUT /api/v1/topology`): the engine, the NMOS node and the sources
//! follow between two frames, nothing restarts.
//!
//! Ids never move: an input added is `in-<n+1>`, a removed one is the last.
//! The `MIXER_*` counts of the environment only give the first start's
//! topology (a mixer without a saved one).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::control::Saved;

/// The keyers of one ME.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeShape {
    /// Upstream keyers
    pub keyers: usize,
    /// Downstream keyers
    pub dsks: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Topology {
    /// Video inputs `in-1`…
    pub inputs: usize,
    /// Fill + key inputs `key-1`…
    pub key_inputs: usize,
    /// MEs `me-1`… (at least one), each with its keyers
    pub mes: Vec<MeShape>,
    /// SuperSources `ssrc-1`…
    pub super_sources: usize,
    /// Media players `mp-1`…
    pub media_players: usize,
    /// Still slots of the media pool
    pub stills: usize,
    /// Clip slots of the media pool (stingers)
    pub clips: usize,
}

/// The most of each the API takes. Not a limit of the mixer: nothing is sized
/// for a count, an input no output shows is not read, and what an ME costs
/// depends on the host (the engine counts missed grains). Only a guard against
/// a malformed request (thousands of NMOS receivers from a typo).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Limits {
    pub inputs: usize,
    pub key_inputs: usize,
    pub mes: usize,
    pub keyers: usize,
    pub dsks: usize,
    pub super_sources: usize,
    pub media_players: usize,
    pub stills: usize,
    pub clips: usize,
}

/// The guard for every count.
pub const MAX_EACH: usize = 999;

pub const LIMITS: Limits = Limits {
    inputs: MAX_EACH,
    key_inputs: MAX_EACH,
    mes: MAX_EACH,
    keyers: MAX_EACH,
    dsks: MAX_EACH,
    super_sources: MAX_EACH,
    media_players: MAX_EACH,
    stills: MAX_EACH,
    clips: MAX_EACH,
};

impl Topology {
    /// From the environment's counts (`MIXER_INPUTS`, …): the same keyers
    /// and DSKs on every ME.
    pub fn from_config(c: &Config) -> Topology {
        Topology {
            inputs: c.inputs,
            key_inputs: c.key_inputs,
            mes: vec![MeShape { keyers: c.keyers_per_me, dsks: c.dsks }; c.mes],
            super_sources: c.super_sources,
            media_players: c.media_players,
            stills: c.stills,
            clips: c.clips,
        }
    }

    /// ME `m` (0-based) with `keyers` upstream keyers and `dsks` DSKs.
    pub fn keyers_and_dsks(&mut self, m: usize, keyers: usize, dsks: usize) {
        if let Some(s) = self.mes.get_mut(m) {
            *s = MeShape { keyers, dsks };
        }
    }

    /// Within [`LIMITS`] (at least one input and one ME).
    pub fn check(&self) -> Result<(), String> {
        let l = LIMITS;
        let range = |what: &str, v: usize, lo: usize, hi: usize| {
            if v < lo || v > hi {
                Err(format!("{what}: {lo}–{hi}, not {v}"))
            } else {
                Ok(())
            }
        };
        range("inputs", self.inputs, 1, l.inputs)?;
        range("key_inputs", self.key_inputs, 0, l.key_inputs)?;
        range("mes", self.mes.len(), 1, l.mes)?;
        for (m, s) in self.mes.iter().enumerate() {
            range(&format!("ME {} keyers", m + 1), s.keyers, 0, l.keyers)?;
            range(&format!("ME {} dsks", m + 1), s.dsks, 0, l.dsks)?;
        }
        range("super_sources", self.super_sources, 0, l.super_sources)?;
        range("media_players", self.media_players, 0, l.media_players)?;
        range("stills", self.stills, 0, l.stills)?;
        range("clips", self.clips, 0, l.clips)?;
        Ok(())
    }

    /// The topology of a mixer that ran before topologies were saved
    /// (0.6.0 and older), from its saved state: a label per source, the
    /// settings of every ME, keyer, DSK, SuperSource and player. Counts its
    /// environment sets (`env`) win; the media pool keeps every slot that
    /// holds something on disk.
    pub fn infer(saved: &Saved, env: &EnvSizes, defaults: &Topology, media: &Path) -> Topology {
        let count = |prefix: &str| {
            saved
                .labels
                .keys()
                .filter_map(|id| id.strip_prefix(prefix)?.parse::<usize>().ok())
                .max()
                .unwrap_or(0)
        };
        let highest = |prefix: &str| -> usize {
            std::fs::read_dir(media)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let rest = name.strip_prefix(prefix)?;
                    rest.split('.').next()?.parse::<usize>().ok()
                })
                .max()
                .unwrap_or(0)
        };
        let mes: Vec<MeShape> = if saved.mes.is_empty() {
            defaults.mes.clone()
        } else {
            saved
                .mes
                .iter()
                .map(|m| MeShape { keyers: m.keyers.len(), dsks: m.dsks.len() })
                .collect()
        };
        let mes = match (env.mes, env.keyers_per_me, env.dsks) {
            (None, None, None) => mes,
            (n, k, d) => {
                let n = n.unwrap_or(mes.len());
                (0..n)
                    .map(|m| {
                        let was = mes.get(m).copied().unwrap_or(defaults.mes[0]);
                        MeShape { keyers: k.unwrap_or(was.keyers), dsks: d.unwrap_or(was.dsks) }
                    })
                    .collect()
            }
        };
        let or_saved = |env: Option<usize>, saved: usize, default: usize| env.unwrap_or(if saved > 0 { saved } else { default });
        let t = Topology {
            inputs: or_saved(env.inputs, count("in-"), defaults.inputs),
            key_inputs: env.key_inputs.unwrap_or_else(|| count("key-")),
            mes,
            super_sources: env.super_sources.unwrap_or(saved.super_sources.len()),
            media_players: env.media_players.unwrap_or(saved.media_players.len()),
            stills: env.stills.unwrap_or_else(|| defaults.stills.max(highest("still-"))),
            clips: env.clips.unwrap_or_else(|| defaults.clips.max(highest("clip-"))),
        };
        t.clamped()
    }

    /// Clamped into [`LIMITS`].
    pub fn clamped(mut self) -> Topology {
        let l = LIMITS;
        self.inputs = self.inputs.clamp(1, l.inputs);
        self.key_inputs = self.key_inputs.min(l.key_inputs);
        if self.mes.is_empty() {
            self.mes.push(MeShape { keyers: 0, dsks: 0 });
        }
        self.mes.truncate(l.mes);
        for s in &mut self.mes {
            s.keyers = s.keyers.min(l.keyers);
            s.dsks = s.dsks.min(l.dsks);
        }
        self.super_sources = self.super_sources.min(l.super_sources);
        self.media_players = self.media_players.min(l.media_players);
        self.stills = self.stills.min(l.stills);
        self.clips = self.clips.min(l.clips);
        self
    }

    /// The source ids, in the source list's order: inputs, key inputs, MEs
    /// 2… (re-entry), SuperSources, media players.
    pub fn source_ids(&self) -> Vec<String> {
        let mut v = Vec::new();
        v.extend((1..=self.inputs).map(|n| format!("in-{n}")));
        v.extend((1..=self.key_inputs).map(|n| format!("key-{n}")));
        v.extend((2..=self.mes.len()).map(|n| format!("me-{n}")));
        v.extend((1..=self.super_sources).map(|n| format!("ssrc-{n}")));
        v.extend((1..=self.media_players).map(|n| format!("mp-{n}")));
        v
    }

    /// The NMOS receiver keys of the video and key inputs.
    pub fn receiver_keys(&self) -> Vec<String> {
        (1..=self.inputs)
            .map(|n| format!("in-{n}"))
            .chain((1..=self.key_inputs).map(|n| format!("key-{n}")))
            .collect()
    }

    /// What changes from `self` to `new`, in words (for logs).
    pub fn describe_change(&self, new: &Topology) -> String {
        let mut parts: Vec<String> = Vec::new();
        let mut num = |what: &str, a: usize, b: usize| {
            if a != b {
                parts.push(format!("{what} {a}→{b}"));
            }
        };
        num("inputs", self.inputs, new.inputs);
        num("key inputs", self.key_inputs, new.key_inputs);
        num("MEs", self.mes.len(), new.mes.len());
        for (m, (a, b)) in self.mes.iter().zip(&new.mes).enumerate() {
            num(&format!("ME {} keyers", m + 1), a.keyers, b.keyers);
            num(&format!("ME {} DSKs", m + 1), a.dsks, b.dsks);
        }
        num("SuperSources", self.super_sources, new.super_sources);
        num("media players", self.media_players, new.media_players);
        num("still slots", self.stills, new.stills);
        num("clip slots", self.clips, new.clips);
        if parts.is_empty() {
            "no change".into()
        } else {
            parts.join(", ")
        }
    }
}

/// The `MIXER_*` counts the environment sets (unset: `None`).
#[derive(Debug, Clone, Default)]
pub struct EnvSizes {
    pub inputs: Option<usize>,
    pub key_inputs: Option<usize>,
    pub mes: Option<usize>,
    pub keyers_per_me: Option<usize>,
    pub dsks: Option<usize>,
    pub super_sources: Option<usize>,
    pub media_players: Option<usize>,
    pub stills: Option<usize>,
    pub clips: Option<usize>,
}

impl EnvSizes {
    pub fn any(&self) -> bool {
        [
            self.inputs,
            self.key_inputs,
            self.mes,
            self.keyers_per_me,
            self.dsks,
            self.super_sources,
            self.media_players,
            self.stills,
            self.clips,
        ]
        .iter()
        .any(Option::is_some)
    }
}

/// The start's topology: the saved one; a saved state without one (an
/// older mixer's) gives it by [`Topology::infer`]; no saved state: the
/// environment's counts.
pub fn at_start(saved: Option<&Saved>, config: &Config, media: &Path) -> (Topology, &'static str) {
    let defaults = Topology::from_config(config);
    match saved {
        Some(Saved { topology: Some(t), .. }) => {
            if config.env_sizes.any() {
                tracing::info!("topology: the saved one; MIXER_* sizes only apply at the first start");
            }
            (t.clone().clamped(), "saved")
        }
        Some(s) => (Topology::infer(s, &config.env_sizes, &defaults, media), "the last run's state"),
        None => (defaults, "the environment"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::MeSettings;
    use crate::engine::scene::KeyerConfig;

    fn base() -> Topology {
        Topology {
            inputs: 8,
            key_inputs: 2,
            mes: vec![MeShape { keyers: 2, dsks: 2 }],
            super_sources: 1,
            media_players: 2,
            stills: 20,
            clips: 4,
        }
    }

    #[test]
    fn infers_an_older_state() {
        let mut saved = Saved::default();
        for id in ["in-1", "in-2", "in-3", "key-1", "me-2", "mp-1"] {
            saved.labels.insert(id.into(), id.into());
        }
        let me = |k: usize, d: usize| MeSettings {
            keyers: vec![KeyerConfig::default(); k],
            dsks: vec![KeyerConfig::default(); d],
            ..Default::default()
        };
        saved.mes = vec![me(3, 1), me(1, 0)];
        saved.media_players = vec![Default::default()];
        let dir = std::env::temp_dir().join(format!("lm-topo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("still-31.json"), "{}").unwrap();
        let t = Topology::infer(&saved, &EnvSizes::default(), &base(), &dir);
        assert_eq!(t.inputs, 3);
        assert_eq!(t.key_inputs, 1);
        assert_eq!(t.mes, vec![MeShape { keyers: 3, dsks: 1 }, MeShape { keyers: 1, dsks: 0 }]);
        assert_eq!(t.super_sources, 0);
        assert_eq!(t.media_players, 1);
        assert_eq!(t.stills, 31, "a still on disk keeps its slot");
        assert_eq!(t.clips, 4);
        // The environment's counts win.
        let env = EnvSizes { inputs: Some(12), keyers_per_me: Some(2), ..Default::default() };
        let t = Topology::infer(&saved, &env, &base(), &dir);
        assert_eq!(t.inputs, 12);
        assert_eq!(t.mes, vec![MeShape { keyers: 2, dsks: 1 }, MeShape { keyers: 2, dsks: 0 }]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn checks_limits() {
        assert!(base().check().is_ok());
        assert!(Topology { inputs: 0, ..base() }.check().is_err());
        assert!(Topology { mes: vec![], ..base() }.check().is_err());
        // No limit of the mixer's own: 40 inputs, 6 MEs with 8 keys each.
        assert!(Topology { inputs: 40, mes: vec![MeShape { keyers: 8, dsks: 6 }; 6], super_sources: 4, media_players: 8, ..base() }.check().is_ok());
        assert!(Topology { inputs: MAX_EACH + 1, ..base() }.check().is_err());
        assert_eq!(
            base().source_ids(),
            ["in-1", "in-2", "in-3", "in-4", "in-5", "in-6", "in-7", "in-8", "key-1", "key-2", "ssrc-1", "mp-1", "mp-2"]
        );
    }
}
