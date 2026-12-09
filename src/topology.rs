//! The mixer's topology: how many inputs, MEs (each with its
//! own upstream keyers and DSKs), media players, scenes and media
//! pool slots it has. It is kept in the saved state and changed at run time
//! (`PUT /api/v1/topology`): the engine, the NMOS node and the sources
//! follow between two frames, nothing restarts.
//!
//! 1.0: each kind is a list of the numbers it has (`inputs: [1, 2, 5]` is
//! `in-1`, `in-2`, `in-5`), so any one is taken away, not only the last; an
//! added one is the next number after the highest. Ids never move. The MEs
//! stay a count in order (ME n is the n-th: the cascade's order and its
//! outputs' names), added at the end, the last taken away. A count where a
//! list goes (`"inputs": 8`, a state or client of 0.9 and older) is 1…n. The
//! media pool has no size: a still or clip is there when it is uploaded.
//! The `MIXER_*` counts of the environment only give the first start's
//! topology (a mixer without a saved one).

use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::config::Config;
use crate::control::Saved;

/// The numbers of one kind (ascending, each ≥ 1): its ids are `<prefix>-<n>`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Ids(pub Vec<usize>);

impl Ids {
    /// 1…n (a count of 0.9 and older).
    pub fn upto(n: usize) -> Ids {
        Ids((1..=n).collect())
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().copied()
    }
    /// Where number `n` is (its 0-based index in the engine's lists).
    pub fn position(&self, n: usize) -> Option<usize> {
        self.0.iter().position(|&x| x == n)
    }
    pub fn contains(&self, n: usize) -> bool {
        self.0.contains(&n)
    }
    /// The number an added one gets: the next after the highest.
    pub fn next(&self) -> usize {
        self.0.last().map_or(1, |n| n + 1)
    }
    fn check(&self, what: &str, min: usize) -> Result<(), String> {
        if self.0.len() < min || self.0.len() > MAX_EACH {
            return Err(format!(
                "{what}: {min}–{MAX_EACH} of them, not {}",
                self.0.len()
            ));
        }
        if self.0.first().is_some_and(|&n| n == 0) || self.0.last().is_some_and(|&n| n > MAX_NUMBER)
        {
            return Err(format!("{what}: numbers 1–{MAX_NUMBER}"));
        }
        if self.0.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!("{what}: numbers ascending, each once"));
        }
        Ok(())
    }
}

impl Serialize for Ids {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Ids {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Ids, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum CountOrList {
            Count(usize),
            List(Vec<usize>),
        }
        Ok(match CountOrList::deserialize(d)? {
            CountOrList::Count(n) => Ids::upto(n),
            CountOrList::List(v) => Ids(v),
        })
    }
}

/// The keyers of one ME.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MeShape {
    /// Upstream keyers `me-<m>-key-<n>`
    pub keyers: Ids,
    /// Downstream keyers `me-<m>-dsk-<n>`
    pub dsks: Ids,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Topology {
    /// Video inputs `in-<n>` (at least one); each takes video with a key
    /// (v210a) too. 1.2: the key inputs of before (`key_inputs`) are inputs
    /// ([`crate::migrate`]).
    pub inputs: Ids,
    /// MEs `me-1`… in order (at least one), each with its keyers
    pub mes: Vec<MeShape>,
    /// Media players `mp-<n>`
    pub media_players: Ids,
    /// Scenes `scene-<n>`, each also an output (missing before 1.1: none)
    #[serde(default)]
    pub scenes: Ids,
}

/// The most of each the API takes. Not a limit of the mixer: nothing is sized
/// for a count, an input no output shows is not read, and what an ME costs
/// depends on the host (the engine counts missed grains). Only a guard against
/// a malformed request (thousands of NMOS receivers from a typo).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Limits {
    pub inputs: usize,
    pub mes: usize,
    pub keyers: usize,
    pub dsks: usize,
    pub media_players: usize,
    pub stills: usize,
    pub clips: usize,
    pub scenes: usize,
    pub scene_layers: usize,
}

/// The guard for every count.
pub const MAX_EACH: usize = 999;
/// The highest number an id takes (inputs, keys, stills, …).
pub const MAX_NUMBER: usize = 9999;

pub const LIMITS: Limits = Limits {
    inputs: MAX_EACH,
    mes: MAX_EACH,
    keyers: MAX_EACH,
    dsks: MAX_EACH,
    media_players: MAX_EACH,
    stills: MAX_EACH,
    clips: MAX_EACH,
    scenes: MAX_EACH,
    scene_layers: crate::engine::scenes::MAX_LAYERS,
};

impl Topology {
    /// From the environment's counts (`MIXER_INPUTS`, …): the same keyers
    /// and DSKs on every ME.
    pub fn from_config(c: &Config) -> Topology {
        Topology {
            inputs: Ids::upto(c.inputs),
            mes: vec![
                MeShape {
                    keyers: Ids::upto(c.keyers_per_me),
                    dsks: Ids::upto(c.dsks)
                };
                c.mes
            ],
            media_players: Ids::upto(c.media_players),
            scenes: Ids::upto(c.scenes),
        }
    }

    /// ME `m` (0-based) with keyers 1…`keyers` and DSKs 1…`dsks`.
    pub fn keyers_and_dsks(&mut self, m: usize, keyers: usize, dsks: usize) {
        if let Some(s) = self.mes.get_mut(m) {
            *s = MeShape {
                keyers: Ids::upto(keyers),
                dsks: Ids::upto(dsks),
            };
        }
    }

    /// Within the guard (at least one input and one ME), each list ascending.
    pub fn check(&self) -> Result<(), String> {
        self.inputs.check("inputs", 1)?;
        if self.mes.is_empty() || self.mes.len() > MAX_EACH {
            return Err(format!("mes: 1–{MAX_EACH}, not {}", self.mes.len()));
        }
        for (m, s) in self.mes.iter().enumerate() {
            s.keyers.check(&format!("ME {} keyers", m + 1), 0)?;
            s.dsks.check(&format!("ME {} dsks", m + 1), 0)?;
        }
        self.media_players.check("media_players", 0)?;
        self.scenes.check("scenes", 0)?;
        Ok(())
    }

    /// The topology of a mixer that ran before topologies were saved
    /// (0.6.0 and older), from its saved state: a label per source, the
    /// settings of every ME, keyer, DSK, scene and player. Counts its
    /// environment sets (`env`) win.
    pub fn infer(saved: &Saved, env: &EnvSizes, defaults: &Topology, _media: &Path) -> Topology {
        let count = |prefix: &str| {
            saved
                .labels
                .keys()
                .filter_map(|id| id.strip_prefix(prefix)?.parse::<usize>().ok())
                .max()
                .unwrap_or(0)
        };
        let mes: Vec<MeShape> = if saved.mes.is_empty() {
            defaults.mes.clone()
        } else {
            saved
                .mes
                .iter()
                .map(|m| MeShape {
                    keyers: Ids::upto(m.keyers.len()),
                    dsks: Ids::upto(m.dsks.len()),
                })
                .collect()
        };
        let mes = match (env.mes, env.keyers_per_me, env.dsks) {
            (None, None, None) => mes,
            (n, k, d) => {
                let n = n.unwrap_or(mes.len());
                (0..n)
                    .map(|m| {
                        let was = mes
                            .get(m)
                            .cloned()
                            .unwrap_or_else(|| defaults.mes[0].clone());
                        MeShape {
                            keyers: k.map(Ids::upto).unwrap_or(was.keyers),
                            dsks: d.map(Ids::upto).unwrap_or(was.dsks),
                        }
                    })
                    .collect()
            }
        };
        let or_saved = |env: Option<usize>, saved: usize, default: usize| {
            env.unwrap_or(if saved > 0 { saved } else { default })
        };
        let t = Topology {
            inputs: Ids::upto(or_saved(env.inputs, count("in-"), defaults.inputs.len())),
            mes,
            media_players: Ids::upto(env.media_players.unwrap_or(saved.media_players.len())),
            scenes: Ids::upto(env.scenes.unwrap_or(saved.scenes.len())),
        };
        t.clamped()
    }

    /// Made valid: each list ascending, each number once, within the guard;
    /// at least one input (`in-1`) and one ME.
    pub fn clamped(mut self) -> Topology {
        fn fix(ids: &mut Ids) {
            ids.0.retain(|&n| (1..=MAX_NUMBER).contains(&n));
            ids.0.sort_unstable();
            ids.0.dedup();
            ids.0.truncate(MAX_EACH);
        }
        fix(&mut self.inputs);
        if self.inputs.is_empty() {
            self.inputs = Ids::upto(1);
        }
        if self.mes.is_empty() {
            self.mes.push(MeShape::default());
        }
        self.mes.truncate(MAX_EACH);
        for s in &mut self.mes {
            fix(&mut s.keyers);
            fix(&mut s.dsks);
        }
        fix(&mut self.media_players);
        fix(&mut self.scenes);
        self
    }

    /// The source ids, in the source list's order: inputs, MEs
    /// 2… (re-entry), media players, scenes.
    pub fn source_ids(&self) -> Vec<String> {
        let mut v = self.receiver_keys();
        v.extend((2..=self.mes.len()).map(|n| format!("me-{n}")));
        v.extend(self.media_players.iter().map(|n| format!("mp-{n}")));
        v.extend(self.scenes.iter().map(|n| format!("scene-{n}")));
        v
    }

    /// The NMOS receiver keys of the video inputs.
    pub fn receiver_keys(&self) -> Vec<String> {
        self.inputs.iter().map(|n| format!("in-{n}")).collect()
    }

    /// The id of keyer number `n` (DSK when `dsk`) of ME `m` (1-based).
    pub fn keyer_id(m: usize, n: usize, dsk: bool) -> String {
        format!("me-{m}-{}-{n}", if dsk { "dsk" } else { "key" })
    }

    /// What changes from `self` to `new`, in words (for logs).
    pub fn describe_change(&self, new: &Topology) -> String {
        let mut parts: Vec<String> = Vec::new();
        let mut ids = |what: &str, a: &Ids, b: &Ids| {
            let added: Vec<String> = b
                .iter()
                .filter(|n| !a.contains(*n))
                .map(|n| n.to_string())
                .collect();
            let gone: Vec<String> = a
                .iter()
                .filter(|n| !b.contains(*n))
                .map(|n| n.to_string())
                .collect();
            if !added.is_empty() {
                parts.push(format!("{what} +{}", added.join(",")));
            }
            if !gone.is_empty() {
                parts.push(format!("{what} -{}", gone.join(",")));
            }
        };
        ids("inputs", &self.inputs, &new.inputs);
        for (m, (a, b)) in self.mes.iter().zip(&new.mes).enumerate() {
            ids(&format!("ME {} keyers", m + 1), &a.keyers, &b.keyers);
            ids(&format!("ME {} DSKs", m + 1), &a.dsks, &b.dsks);
        }
        ids("media players", &self.media_players, &new.media_players);
        ids("scenes", &self.scenes, &new.scenes);
        if self.mes.len() != new.mes.len() {
            parts.push(format!("MEs {}→{}", self.mes.len(), new.mes.len()));
        }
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
    pub mes: Option<usize>,
    pub keyers_per_me: Option<usize>,
    pub dsks: Option<usize>,
    pub scenes: Option<usize>,
    pub media_players: Option<usize>,
    pub stills: Option<usize>,
    pub clips: Option<usize>,
}

impl EnvSizes {
    pub fn any(&self) -> bool {
        [
            self.inputs,
            self.mes,
            self.keyers_per_me,
            self.dsks,
            self.scenes,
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
        Some(Saved {
            topology: Some(t), ..
        }) => {
            if config.env_sizes.any() {
                tracing::info!(
                    "topology: the saved one; MIXER_* sizes only apply at the first start"
                );
            }
            (t.clone().clamped(), "saved")
        }
        Some(s) => (
            Topology::infer(s, &config.env_sizes, &defaults, media),
            "the last run's state",
        ),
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
            inputs: Ids::upto(8),
            mes: vec![MeShape {
                keyers: Ids::upto(2),
                dsks: Ids::upto(2),
            }],
            media_players: Ids::upto(2),
            scenes: Ids::upto(1),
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
        assert_eq!(t.inputs, Ids::upto(3));
        assert_eq!(
            t.mes,
            vec![
                MeShape {
                    keyers: Ids::upto(3),
                    dsks: Ids::upto(1)
                },
                MeShape {
                    keyers: Ids::upto(1),
                    dsks: Ids::upto(0)
                }
            ]
        );
        assert_eq!(t.scenes, Ids::upto(0));
        assert_eq!(t.media_players, Ids::upto(1));
        // The environment's counts win.
        let env = EnvSizes {
            inputs: Some(12),
            keyers_per_me: Some(2),
            ..Default::default()
        };
        let t = Topology::infer(&saved, &env, &base(), &dir);
        assert_eq!(t.inputs, Ids::upto(12));
        assert_eq!(
            t.mes,
            vec![
                MeShape {
                    keyers: Ids::upto(2),
                    dsks: Ids::upto(1)
                },
                MeShape {
                    keyers: Ids::upto(2),
                    dsks: Ids::upto(0)
                }
            ]
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn lists_and_counts() {
        // A count (0.9 and older) is 1…n; a list is kept; any one can go.
        let t: Topology = serde_json::from_str(r#"{"inputs": 3, "key_inputs": [2], "mes": [{"keyers": [1, 3], "dsks": 1}], "super_sources": [], "media_players": 2, "stills": 20, "clips": 4}"#).unwrap();
        assert_eq!(t.inputs, Ids(vec![1, 2, 3]));
        assert_eq!(t.mes[0].keyers, Ids(vec![1, 3]));
        assert!(t.check().is_ok());
        assert_eq!(t.source_ids(), ["in-1", "in-2", "in-3", "mp-1", "mp-2"]);
        assert_eq!(
            serde_json::to_value(&t).unwrap()["inputs"],
            serde_json::json!([1, 2, 3])
        );
        assert_eq!(t.mes[0].keyers.next(), 4);
        assert_eq!(Ids::default().next(), 1);
        // Ascending, each once, numbers from 1.
        for bad in [vec![2, 1], vec![1, 1], vec![0, 1], vec![1, MAX_NUMBER + 1]] {
            assert!(
                Topology {
                    inputs: Ids(bad.clone()),
                    ..t.clone()
                }
                .check()
                .is_err(),
                "{bad:?}"
            );
        }
        assert_eq!(
            Topology {
                inputs: Ids(vec![3, 1, 3, 0]),
                ..t.clone()
            }
            .clamped()
            .inputs,
            Ids(vec![1, 3])
        );
    }

    #[test]
    fn checks_limits() {
        assert!(base().check().is_ok());
        assert!(Topology {
            inputs: Ids::upto(0),
            ..base()
        }
        .check()
        .is_err());
        assert!(Topology {
            mes: vec![],
            ..base()
        }
        .check()
        .is_err());
        // No limit of the mixer's own: 40 inputs, 6 MEs with 8 keys each.
        assert!(Topology {
            inputs: Ids::upto(40),
            mes: vec![
                MeShape {
                    keyers: Ids::upto(8),
                    dsks: Ids::upto(6)
                };
                6
            ],
            scenes: Ids::upto(4),
            media_players: Ids::upto(8),
            ..base()
        }
        .check()
        .is_ok());
        assert!(Topology {
            inputs: Ids::upto(MAX_EACH + 1),
            ..base()
        }
        .check()
        .is_err());
        assert_eq!(
            base().source_ids(),
            [
                "in-1", "in-2", "in-3", "in-4", "in-5", "in-6", "in-7", "in-8", "mp-1", "mp-2",
                "scene-1"
            ]
        );
    }
}
