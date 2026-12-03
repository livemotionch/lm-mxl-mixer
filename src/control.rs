//! The operator's state: the sources, each ME's state machine and keyer
//! settings, tally. Shared by the API (commands) and the engine (one
//! [`Control::frame`] per output frame), behind one mutex held only briefly.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::Config;
use crate::engine::scene::{self, KeyerConfig};
use crate::engine::scenes::{SceneConfig, SceneFrame, SceneRuntime, MAX_LAYERS};
use crate::engine::supersource::{self, SsFrame, SsLayout, SsRuntime, SuperSourceConfig};
use crate::compositor::config::parse_color;
use crate::clips::{ClipInfo, ClipRef};
use crate::media::{PlayerConfig, StillInfo, StillRef};
use crate::vision::me::{Me, MeFrame, TransitionSpec, VisionError};
use crate::topology::{Ids, MeShape, Topology, LIMITS, MAX_NUMBER};
use crate::vision::transition::{Direction, StingerSpec, TransitionKind, WipeParams};

/// What a source is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "index")]
pub enum SourceKind {
    /// Video input (0-based): video, or video with a key (v210a)
    Input(usize),
    /// The programme of ME `index` (0-based; ME 2 is 1)
    Me(usize),
    /// SuperSource `index` (0-based)
    SuperSource(usize),
    /// Media player `index` (0-based): a still of the media pool, its
    /// alpha as the key
    MediaPlayer(usize),
    /// Scene `index` (0-based): layers, also an output
    Scene(usize),
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceDef {
    pub id: String,
    pub label: String,
    #[serde(flatten)]
    pub kind: SourceKind,
}

/// An error for the API: status and message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandError {
    pub status: u16,
    pub message: String,
}

impl CommandError {
    pub fn bad(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: message.into(),
        }
    }
    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: 409,
            message: message.into(),
        }
    }
}

impl From<VisionError> for CommandError {
    fn from(e: VisionError) -> Self {
        match e {
            VisionError::NoInput(_) | VisionError::NoKeyer(_) => CommandError::not_found(e.to_string()),
            _ => CommandError::conflict(e.to_string()),
        }
    }
}

pub type CmdResult = Result<(), CommandError>;

/// Transition settings as the API sees them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransitionSettings {
    #[serde(rename = "type")]
    pub kind: TransitionKind,
    pub duration_ms: u32,
    pub direction: Direction,
    pub wipe: WipeParams,
    /// `#RRGGBB`
    pub dip_color: String,
    /// The clip of a stinger (its length, cut frame and mix are the clip's)
    pub stinger: StingerSettings,
}

/// A stinger's clip.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StingerSettings {
    /// Clip slot, 1-based
    pub clip: Option<usize>,
}

impl Default for TransitionSettings {
    fn default() -> Self {
        Self {
            kind: TransitionKind::Mix,
            duration_ms: 1000,
            direction: Direction::LeftToRight,
            wipe: WipeParams::default(),
            dip_color: "#000000".into(),
            stinger: StingerSettings::default(),
        }
    }
}

impl TransitionSettings {
    /// The ME's spec; a stinger takes its clip's length and cut from `clips`
    /// (an empty slot: no length, AUTO cuts).
    fn spec(&self, clips: &[Option<ClipRef>]) -> Result<TransitionSpec, CommandError> {
        let dip = parse_color(&self.dip_color)
            .ok_or_else(|| CommandError::bad(format!("dip_color {:?}: expected #RRGGBB", self.dip_color)))?;
        if self.duration_ms > 60_000 {
            return Err(CommandError::bad("duration_ms: at most 60000"));
        }
        Ok(TransitionSpec {
            kind: self.kind,
            duration_ms: self.duration_ms,
            direction: self.direction,
            wipe: WipeParams {
                soft: self.wipe.soft.clamp(0.0, 1.0),
                ..self.wipe
            },
            dip_argb: dip | 0xFF00_0000,
            stinger: self.stinger_spec(clips)?,
        })
    }

    fn stinger_spec(&self, clips: &[Option<ClipRef>]) -> Result<StingerSpec, CommandError> {
        let Some(n) = self.stinger.clip else {
            if self.kind == TransitionKind::Stinger {
                return Err(CommandError::bad("stinger.clip: a stinger needs a clip"));
            }
            return Ok(StingerSpec::default());
        };
        if n == 0 || n > MAX_NUMBER {
            return Err(CommandError::not_found(format!("stinger.clip: no clip {n} (1–{MAX_NUMBER})")));
        }
        // A number without a clip (yet: the pool loads after the state): no
        // length until it is there.
        Ok(match clips.get(n - 1).and_then(Option::as_ref) {
            Some(c) => StingerSpec {
                clip: n - 1,
                frames: c.info.frames,
                cut_frame: c.info.cut_frame,
                mix_frames: c.info.mix_frames,
            },
            None => StingerSpec {
                clip: n - 1,
                ..Default::default()
            },
        })
    }
}

/// Settings of one ME (saved, exported).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MeSettings {
    pub program: Option<String>,
    pub preview: Option<String>,
    pub transition: TransitionSettings,
    pub background: bool,
    pub ties: Vec<bool>,
    pub ftb_ms: u32,
    pub keyers: Vec<KeyerConfig>,
    pub dsks: Vec<KeyerConfig>,
}

/// Everything saved in `state.json` and in the config export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Saved {
    /// The topology (missing in states of 0.6.0 and older)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology: Option<Topology>,
    pub labels: BTreeMap<String, String>,
    /// The order of the sources on the buses (missing in states of 0.8 and
    /// older, and empty: the topology's order)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    pub mes: Vec<MeSettings>,
    pub super_sources: Vec<SuperSourceConfig>,
    /// The SuperSource layouts (missing in states of 0.7 and older: the
    /// presets)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ss_layouts: Option<Vec<SsLayout>>,
    pub media_players: Vec<PlayerConfig>,
    /// The scenes (missing before 1.1)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scenes: Vec<SceneConfig>,
    pub tally_targets: Vec<String>,
}

/// Tally of a source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Tally {
    /// On air on the programme of ME 1 (red)
    pub program: bool,
    /// On the preview of ME 1 (green)
    pub preview: bool,
}

/// One ME's frame: its scenes and the keyers they need.
pub struct MeOut {
    pub frame: MeFrame,
    pub keyers: Vec<(KeyerConfig, Option<usize>)>,
    pub dsks: Vec<(KeyerConfig, Option<usize>)>,
}

/// What the engine draws a frame from: the MEs, the SuperSources, the
/// stills on the media players, the clips (stingers).
pub struct FrameAll {
    /// The topology the frame is of ([`Control::topology_rev`])
    pub topology_rev: u64,
    pub mes: Vec<MeOut>,
    pub super_sources: Vec<SsFrame>,
    /// Every scene (each is an output: drawn every frame)
    pub scenes: Vec<SceneFrame>,
    pub players: Vec<Option<StillRef>>,
    /// The media pool's stills (still `n` at `n - 1`): a source index past
    /// the sources (`sources.len() + n - 1`) is one of them ([`Control::resolve`])
    pub stills: Vec<Option<StillRef>>,
    pub clips: Vec<Option<ClipRef>>,
}

pub struct Control {
    /// The sources in the engine's order (the topology's: ids never move)
    pub sources: Vec<SourceDef>,
    /// The same ids in the order of the buses' buttons (the operator's),
    /// [`Control::set_order`]; the state lists the sources in this order
    pub order: Vec<String>,
    pub mes: Vec<Me>,
    pub settings: Vec<MeSettings>,
    pub tally: Vec<Tally>,
    pub tally_targets: Vec<String>,
    pub super_sources: Vec<SuperSourceConfig>,
    ss_runtime: Vec<SsRuntime>,
    /// The SuperSource layouts, for every SuperSource
    pub ss_layouts: Vec<SsLayout>,
    pub scenes: Vec<SceneConfig>,
    scene_runtime: Vec<SceneRuntime>,
    /// The media pool's still slots
    pub stills: Vec<Option<StillRef>>,
    pub players: Vec<PlayerConfig>,
    /// The media pool's clip slots
    pub clips: Vec<Option<ClipRef>>,
    /// Bumped on every change (the UI's WebSocket pushes then)
    pub revision: u64,
    topology: Topology,
    /// Bumped when the topology changes (the engine follows)
    pub topology_rev: u64,
    /// The frame rate (new MEs)
    rate: (u32, u32),
}

impl Control {
    /// The environment's topology (tests, a first start).
    pub fn new(config: &Config) -> Control {
        Control::with_topology(config, Topology::from_config(config))
    }

    pub fn with_topology(config: &Config, topology: Topology) -> Control {
        let f = &config.format;
        let mut c = Control {
            tally: Vec::new(),
            sources: Vec::new(),
            order: Vec::new(),
            mes: Vec::new(),
            settings: Vec::new(),
            tally_targets: config.tsl_targets.clone(),
            ss_runtime: Vec::new(),
            super_sources: Vec::new(),
            ss_layouts: SsLayout::presets(),
            scenes: Vec::new(),
            scene_runtime: Vec::new(),
            stills: Vec::new(),
            players: Vec::new(),
            clips: Vec::new(),
            revision: 1,
            topology: Topology {
                inputs: Ids::default(),
                mes: Vec::new(),
                super_sources: Ids::default(),
                media_players: Ids::default(),
                scenes: Ids::default(),
            },
            topology_rev: 0,
            rate: (f.rate_n, f.rate_d),
        };
        c.resize(&topology, &mut Vec::new());
        c.topology_rev = 1;
        c
    }

    /// Default label of a source id.
    fn default_label(id: &str, t: &Topology) -> String {
        let n = id.rsplit('-').next().unwrap_or("");
        match id.split('-').next() {
            Some("in") => format!("In {n}"),
            Some("me") => format!("ME {n}"),
            Some("ssrc") if t.super_sources.len() == 1 => "SuperSource".into(),
            Some("ssrc") => format!("SuperSource {n}"),
            Some("mp") => format!("MP {n}"),
            Some("scene") => format!("Scene {n}"),
            _ => id.to_string(),
        }
    }

    /// What a source id is, its index the place of its number in `t`'s
    /// list (the engine's lists are dense: `in-1`, `in-5` are inputs 0 and 1).
    fn kind_of(id: &str, t: &Topology) -> SourceKind {
        let (prefix, n) = id.rsplit_once('-').unwrap_or((id, "1"));
        let n = n.parse::<usize>().unwrap_or(1);
        let at = |ids: &Ids| ids.position(n).unwrap_or(0);
        match prefix {
            "in" => SourceKind::Input(at(&t.inputs)),
            "me" => SourceKind::Me(n.saturating_sub(1)),
            "ssrc" => SourceKind::SuperSource(at(&t.super_sources)),
            "scene" => SourceKind::Scene(at(&t.scenes)),
            _ => SourceKind::MediaPlayer(at(&t.media_players)),
        }
    }

    /// A new keyer, number `n`.
    fn default_keyer(n: usize) -> KeyerConfig {
        KeyerConfig {
            label: format!("Key {n}"),
            ..Default::default()
        }
    }

    /// A new DSK, number `n`, the `k`-th of its ME: on the `k`-th key input,
    /// if there is one.
    /// A new DSK, number `n`: no source yet, its key type Auto (the
    /// source's alpha when it has one).
    fn default_dsk(n: usize) -> KeyerConfig {
        KeyerConfig {
            label: format!("DSK {n}"),
            ..Default::default()
        }
    }

    /// Still `n` of the media pool as a source id (`still-<n>`), its number.
    pub fn still_number(id: &str) -> Option<usize> {
        id.strip_prefix("still-")?.parse().ok().filter(|n| (1..=MAX_NUMBER).contains(n))
    }

    /// What the engine draws for a source id: a source's index, or for a
    /// still of the media pool (`still-<n>`, 1.2: a key, a DSK, a scene
    /// layer or a SuperSource box shows it straight, no media player
    /// needed) the index after the sources (`sources.len() + n - 1`, see
    /// [`FrameAll::stills`]). None: no such source, or a still that isn't
    /// there (nothing is drawn).
    pub fn resolve(&self, id: &str) -> Option<usize> {
        if let Some(n) = Self::still_number(id) {
            return self.stills.get(n - 1)?.as_ref().map(|_| self.sources.len() + n - 1);
        }
        self.source_index(id)
    }

    /// A still id is valid when its number is (it may be uploaded later, or
    /// was deleted: nothing is drawn then).
    fn still_ok(field: &str, id: &str) -> Option<CmdResult> {
        if !id.starts_with("still-") {
            return None;
        }
        Some(match Self::still_number(id) {
            Some(_) => Ok(()),
            None => Err(CommandError::bad(format!("{field}: still-<n>, n 1–{MAX_NUMBER}"))),
        })
    }

    /// Keyer number `n` (a DSK when `dsk`) of ME `me` (1-based): its index
    /// in the ME's list.
    pub fn keyer_index(&self, me: usize, n: usize, dsk: bool) -> Result<usize, CommandError> {
        let shape = me.checked_sub(1).and_then(|m| self.topology.mes.get(m)).ok_or_else(|| CommandError::not_found(format!("no ME {me}")))?;
        let ids = if dsk { &shape.dsks } else { &shape.keyers };
        ids.position(n).ok_or_else(|| CommandError::not_found(format!("no {} {n} on ME {me}", if dsk { "DSK" } else { "key" })))
    }

    /// The id of keyer `k` (0-based, a DSK when `dsk`) of ME `m` (0-based).
    fn keyer_id(&self, m: usize, k: usize, dsk: bool) -> String {
        let shape = &self.topology.mes[m];
        let ids = if dsk { &shape.dsks } else { &shape.keyers };
        Topology::keyer_id(m + 1, ids.0.get(k).copied().unwrap_or(k + 1), dsk)
    }

    /// The topology as it is.
    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// Change the topology (`PUT /api/v1/topology`). Refused (409) when it
    /// would take away something on air: a source on the programme, a keyer
    /// or DSK on, a running transition's source; with `force` those go
    /// (black, off). A media slot that holds a still or clip is never taken
    /// away (delete it first). References to what goes (buses, keyer and
    /// SuperSource sources, a player's still, a stinger's clip) are cleared
    /// and reported.
    pub fn set_topology(&mut self, new: Topology, force: bool) -> Result<Vec<String>, CommandError> {
        new.check().map_err(CommandError::bad)?;
        if new == self.topology {
            return Ok(Vec::new());
        }
        let ids = new.source_ids();
        let mut on_air: Vec<String> = Vec::new();
        for (i, s) in self.sources.iter().enumerate() {
            if !ids.contains(&s.id) && self.tally.get(i).is_some_and(|t| t.program) {
                on_air.push(format!("{} ({}) is on air", s.label, s.id));
            }
        }
        for (m, me) in self.mes.iter().enumerate() {
            let gone_me = m >= new.mes.len();
            let shape = new.mes.get(m).cloned().unwrap_or_default();
            let was = &self.topology.mes[m];
            for (k, n) in was.keyers.iter().enumerate() {
                if !shape.keyers.contains(n) && (me.keyer_on(k) || me.keyer_level(k) > 0.0) {
                    on_air.push(format!("ME {} key {n} is on", m + 1));
                }
            }
            for (k, n) in was.dsks.iter().enumerate() {
                if !shape.dsks.contains(n) && (me.dsk_on(k) || me.dsk_level(k) > 0.0) {
                    on_air.push(format!("ME {} DSK {n} is on", m + 1));
                }
            }
            if !gone_me && me.in_transition() {
                if let Some((from, to)) = me.transition_sources() {
                    for i in [from, to].into_iter().flatten() {
                        if !ids.contains(&self.sources[i].id) {
                            on_air.push(format!("ME {} is in a transition with {}", m + 1, self.sources[i].id));
                        }
                    }
                }
            }
        }
        if !on_air.is_empty() && !force {
            on_air.dedup();
            return Err(CommandError::conflict(format!("{} (force to take it away anyway)", on_air.join("; "))));
        }
        let mut warnings = on_air;
        tracing::info!("topology: {}", self.topology.describe_change(&new));
        self.resize(&new, &mut warnings);
        self.topology_rev += 1;
        self.changed();
        Ok(warnings)
    }

    /// Make every list the size `t` says; clear references to what went.
    fn resize(&mut self, t: &Topology, warnings: &mut Vec<String>) {
        let (rate_n, rate_d) = self.rate;
        // Sources: by id, labels kept.
        let ids = t.source_ids();
        let old: Vec<String> = self.sources.iter().map(|s| s.id.clone()).collect();
        let labels: BTreeMap<String, String> = self.sources.iter().map(|s| (s.id.clone(), s.label.clone())).collect();
        self.sources = ids
            .iter()
            .map(|id| SourceDef {
                id: id.clone(),
                // Its own name follows the topology (SuperSource → SuperSource 1).
                label: labels
                    .get(id)
                    .filter(|l| **l != Self::default_label(id, &self.topology))
                    .cloned()
                    .unwrap_or_else(|| Self::default_label(id, t)),
                kind: Self::kind_of(id, t),
            })
            .collect();
        // The order: what stays keeps its place, a new source goes after the
        // one before it in the topology's order (a new input after the last
        // input), the first of all at the front.
        self.order.retain(|id| ids.contains(id));
        for (k, id) in ids.iter().enumerate() {
            if !self.order.contains(id) {
                let at = ids[..k].iter().rev().find_map(|p| self.order.iter().position(|x| x == p)).map_or(0, |i| i + 1);
                self.order.insert(at, id.clone());
            }
        }
        let n = self.sources.len();
        let map = |i: usize| -> Option<usize> { old.get(i).and_then(|id| ids.iter().position(|x| x == id)) };
        let gone = |id: &Option<String>| id.as_deref().is_some_and(|s| s != "black" && !s.starts_with("still-") && !ids.iter().any(|x| x == s));

        // MEs.
        self.mes.truncate(t.mes.len());
        self.settings.truncate(t.mes.len());
        for (m, me) in self.mes.iter_mut().enumerate() {
            let (p, v) = (me.program(), me.preview());
            me.remap_sources(n, &map);
            if p.is_some() && me.program().is_none() {
                warnings.push(format!("ME {} programme: {} is gone (black)", m + 1, old[p.unwrap()]));
            }
            if v.is_some() && me.preview().is_none() {
                warnings.push(format!("ME {} preview: {} is gone (black)", m + 1, old[v.unwrap()]));
            }
        }
        // A new ME's keyers are made below (from none).
        let old_shapes: Vec<MeShape> = (0..t.mes.len()).map(|m| self.topology.mes.get(m).filter(|_| m < self.mes.len()).cloned().unwrap_or_default()).collect();
        while self.mes.len() < t.mes.len() {
            self.mes.push(Me::new(n, 0, 0, rate_n, rate_d));
            self.settings.push(MeSettings {
                background: true,
                ftb_ms: 1000,
                ..Default::default()
            });
        }
        // Keyers and DSKs by number: each kept one keeps its settings and
        // state wherever it is in the list, a new one is made, any one goes.
        let from = |was: &Ids, now: &Ids| -> Vec<Option<usize>> { now.iter().map(|n| was.position(n)).collect() };
        for (m, shape) in t.mes.iter().enumerate() {
            let was = &old_shapes[m];
            let me = &mut self.mes[m];
            let st = &mut self.settings[m];
            if was.keyers != shape.keyers {
                let map = from(&was.keyers, &shape.keyers);
                me.remap_keyers(&map, 500);
                let old = std::mem::take(&mut st.keyers);
                st.keyers = shape.keyers.iter().zip(&map).map(|(n, o)| o.and_then(|i| old.get(i).cloned()).unwrap_or_else(|| Self::default_keyer(n))).collect();
                for (k, c) in st.keyers.iter().enumerate() {
                    me.keyer_ms[k] = c.rate_ms;
                }
                st.ties = me.ties.clone();
                if !me.next_background && !me.ties.iter().any(|&t| t) {
                    me.next_background = true;
                    st.background = true;
                }
            }
            if was.dsks != shape.dsks {
                let map = from(&was.dsks, &shape.dsks);
                me.remap_dsks(&map, 500);
                let old = std::mem::take(&mut st.dsks);
                st.dsks = shape
                    .dsks
                    .iter()
                    .zip(&map)
                    .map(|(n, o)| o.and_then(|i| old.get(i).cloned()).unwrap_or_else(|| Self::default_dsk(n)))
                    .collect();
                for (k, c) in st.dsks.iter().enumerate() {
                    me.dsk_ms[k] = c.rate_ms;
                }
            }
            for (what, list, ids) in [("key", &mut st.keyers, &shape.keyers), ("DSK", &mut st.dsks, &shape.dsks)] {
                for (c, n) in list.iter_mut().zip(ids.iter()) {
                    if gone(&c.source) {
                        warnings.push(format!("ME {} {what} {n}: {} is gone", m + 1, c.source.take().unwrap_or_default()));
                    }
                }
            }
        }

        // SuperSources and media players by number.
        if self.topology.super_sources != t.super_sources {
            let (old, old_rt) = (std::mem::take(&mut self.super_sources), std::mem::take(&mut self.ss_runtime));
            let mut old: Vec<Option<(SuperSourceConfig, SsRuntime)>> = old.into_iter().zip(old_rt).map(Some).collect();
            for n in t.super_sources.iter() {
                let kept = self.topology.super_sources.position(n).and_then(|i| old.get_mut(i)?.take());
                let (cfg, rt) = kept.unwrap_or_else(|| {
                    let cfg = SuperSourceConfig {
                        layout: self.known_layout(SuperSourceConfig::default().layout),
                        ..Default::default()
                    };
                    let rt = SsRuntime::new(&cfg);
                    (cfg, rt)
                });
                self.super_sources.push(cfg);
                self.ss_runtime.push(rt);
            }
        }
        if self.topology.media_players != t.media_players {
            let mut old: Vec<Option<PlayerConfig>> = std::mem::take(&mut self.players).into_iter().map(Some).collect();
            self.players = t
                .media_players
                .iter()
                .map(|n| self.topology.media_players.position(n).and_then(|i| old.get_mut(i)?.take()).unwrap_or_default())
                .collect();
        }
        if self.topology.scenes != t.scenes {
            let (old, old_rt) = (std::mem::take(&mut self.scenes), std::mem::take(&mut self.scene_runtime));
            let mut old: Vec<Option<(SceneConfig, SceneRuntime)>> = old.into_iter().zip(old_rt).map(Some).collect();
            for n in t.scenes.iter() {
                let kept = self.topology.scenes.position(n).and_then(|i| old.get_mut(i)?.take());
                let (cfg, rt) = kept.unwrap_or_else(|| (SceneConfig::default(), SceneRuntime::default()));
                self.scenes.push(cfg);
                self.scene_runtime.push(rt);
            }
        }
        for (j, cfg) in self.scenes.iter_mut().enumerate() {
            let n = t.scenes.0.get(j).copied().unwrap_or(j + 1);
            let mut cleared = false;
            for l in cfg.layers.iter_mut() {
                if gone(&l.source) {
                    warnings.push(format!("Scene {n} layer {}: {} is gone", l.id, l.source.take().unwrap_or_default()));
                    cleared = true;
                }
            }
            if cleared {
                self.scene_runtime[j].changed(cfg, false);
            }
        }
        for (j, cfg) in self.super_sources.iter_mut().enumerate() {
            if gone(&cfg.art.source) {
                warnings.push(format!("SuperSource {} art: {} is gone", j + 1, cfg.art.source.take().unwrap_or_default()));
            }
            for (b, bx) in cfg.boxes.iter_mut().enumerate() {
                if gone(&bx.source) {
                    warnings.push(format!("SuperSource {} box {}: {} is gone", j + 1, b + 1, bx.source.take().unwrap_or_default()));
                }
            }
        }

        for m in 0..self.mes.len() {
            if let Ok(spec) = self.settings[m].transition.spec(&self.clips) {
                self.mes[m].spec = spec;
            }
        }

        self.tally = vec![Tally::default(); n];
        self.topology = t.clone();
        for m in 0..self.mes.len() {
            self.sync_settings(m);
        }
    }

    pub fn source_index(&self, id: &str) -> Option<usize> {
        self.sources.iter().position(|s| s.id == id)
    }

    fn me_index(&self, me: usize) -> Result<usize, CommandError> {
        if me >= 1 && me <= self.mes.len() {
            Ok(me - 1)
        } else {
            Err(CommandError::not_found(format!("no ME {me}")))
        }
    }

    /// A source an ME may take (`None`: black). ME `m` can't take its own
    /// programme or a lower ME's (re-entry goes from higher MEs down).
    fn bus_source(&self, m: usize, id: Option<&str>) -> Result<Option<usize>, CommandError> {
        let Some(id) = id.filter(|s| *s != "black") else {
            return Ok(None);
        };
        let i = self
            .source_index(id)
            .ok_or_else(|| CommandError::not_found(format!("no source {id:?}")))?;
        if let SourceKind::Me(j) = self.sources[i].kind {
            if j <= m {
                return Err(CommandError::bad(format!(
                    "ME {} can only take the programme of a higher ME",
                    m + 1
                )));
            }
        }
        Ok(Some(i))
    }

    fn changed(&mut self) {
        self.revision += 1;
    }

    fn sync_settings(&mut self, m: usize) {
        let me = &self.mes[m];
        let id = |i: Option<usize>| i.map(|i| self.sources[i].id.clone());
        let (p, v) = (id(me.program()), id(me.preview()));
        self.settings[m].program = p;
        self.settings[m].preview = v;
    }

    pub fn preview(&mut self, me: usize, source: Option<&str>) -> CmdResult {
        let m = self.me_index(me)?;
        let s = self.bus_source(m, source)?;
        self.mes[m].set_preview(s)?;
        self.sync_settings(m);
        self.changed();
        Ok(())
    }

    pub fn program(&mut self, me: usize, source: Option<&str>) -> CmdResult {
        let m = self.me_index(me)?;
        let s = self.bus_source(m, source)?;
        self.mes[m].set_program(s)?;
        self.sync_settings(m);
        self.changed();
        Ok(())
    }

    pub fn cut(&mut self, me: usize) -> CmdResult {
        let m = self.me_index(me)?;
        self.mes[m].cut()?;
        self.sync_settings(m);
        self.changed();
        Ok(())
    }

    pub fn auto(&mut self, me: usize) -> CmdResult {
        let m = self.me_index(me)?;
        self.mes[m].auto()?;
        self.sync_settings(m);
        self.changed();
        Ok(())
    }

    pub fn tbar(&mut self, me: usize, position: f64) -> CmdResult {
        let m = self.me_index(me)?;
        if !position.is_finite() {
            return Err(CommandError::bad("position must be 0–1"));
        }
        self.mes[m].set_tbar(position)?;
        self.sync_settings(m);
        self.changed();
        Ok(())
    }

    pub fn ftb(&mut self, me: usize, on: Option<bool>, cut: bool) -> CmdResult {
        let m = self.me_index(me)?;
        self.mes[m].set_ftb(on, cut);
        self.changed();
        Ok(())
    }

    pub fn set_ftb_rate(&mut self, me: usize, ms: u32) -> CmdResult {
        let m = self.me_index(me)?;
        if ms == 0 || ms > 60_000 {
            return Err(CommandError::bad("rate_ms: 1–60000"));
        }
        self.mes[m].ftb_ms = ms;
        self.settings[m].ftb_ms = ms;
        self.changed();
        Ok(())
    }

    pub fn set_transition(&mut self, me: usize, t: TransitionSettings) -> CmdResult {
        let m = self.me_index(me)?;
        self.mes[m].spec = t.spec(&self.clips)?;
        self.settings[m].transition = t;
        self.changed();
        Ok(())
    }

    pub fn set_ties(&mut self, me: usize, background: Option<bool>, ties: Option<Vec<bool>>) -> CmdResult {
        let m = self.me_index(me)?;
        let n = self.mes[m].keyers();
        let ties = ties.unwrap_or_else(|| self.mes[m].ties.clone());
        if ties.len() != n {
            return Err(CommandError::bad(format!("ties: {n} values expected")));
        }
        let background = background.unwrap_or(self.mes[m].next_background);
        if !background && !ties.iter().any(|&t| t) {
            return Err(CommandError::bad("the next transition needs the background or a keyer"));
        }
        self.mes[m].ties = ties.clone();
        self.mes[m].next_background = background;
        self.settings[m].ties = ties;
        self.settings[m].background = background;
        self.changed();
        Ok(())
    }

    fn check_keyer(&self, m: usize, cfg: &KeyerConfig, upstream: bool) -> CmdResult {
        if let Some(s) = &cfg.source {
            match Self::still_ok("source", s) {
                Some(r) => r?,
                None => {
                    self.bus_source(m, Some(s))?;
                }
            }
        }
        if !upstream && cfg.mode == scene::KeyMode::Pip {
            return Err(CommandError::bad("a DSK can't be a PiP"));
        }
        if parse_color(&cfg.dme.border.color).is_none() {
            return Err(CommandError::bad("dme.border.color: expected #RRGGBB"));
        }
        let c = &cfg.dme.crop;
        if c.left + c.right >= 1.0 || c.top + c.bottom >= 1.0 || [c.left, c.right, c.top, c.bottom].iter().any(|v| *v < 0.0) {
            return Err(CommandError::bad("dme.crop: fractions, left + right and top + bottom below 1"));
        }
        Ok(())
    }

    /// Replace a keyer's settings (`dsk`: a downstream keyer).
    pub fn set_keyer(&mut self, me: usize, keyer: usize, dsk: bool, cfg: KeyerConfig) -> CmdResult {
        let m = self.me_index(me)?;
        self.check_keyer(m, &cfg, !dsk)?;
        let list = if dsk { &mut self.settings[m].dsks } else { &mut self.settings[m].keyers };
        let slot = list
            .get_mut(keyer)
            .ok_or_else(|| CommandError::not_found(format!("no keyer {}", keyer + 1)))?;
        *slot = cfg.clone();
        if dsk {
            self.mes[m].dsk_ms[keyer] = cfg.rate_ms;
        } else {
            self.mes[m].keyer_ms[keyer] = cfg.rate_ms;
        }
        self.changed();
        Ok(())
    }

    /// On, off or toggle a keyer, cut or faded (AUTO).
    pub fn key_onair(&mut self, me: usize, keyer: usize, dsk: bool, on: Option<bool>, cut: bool) -> CmdResult {
        let m = self.me_index(me)?;
        if dsk {
            self.mes[m].set_dsk(keyer, on, cut)?;
        } else {
            self.mes[m].set_keyer(keyer, on, cut)?;
        }
        self.changed();
        Ok(())
    }

    /// A SuperSource by id (`ssrc-<n>`) or 1-based number: its index.
    pub fn super_source_index(&self, id: &str) -> Result<usize, CommandError> {
        let n: Option<usize> = id.strip_prefix("ssrc-").unwrap_or(id).parse().ok();
        n.and_then(|n| self.topology.super_sources.position(n))
            .ok_or_else(|| CommandError::not_found(format!("no SuperSource {id:?}")))
    }

    /// A source a SuperSource may show: an input, a key input or a media
    /// player.
    fn ss_source(&self, field: &str, id: &Option<String>) -> CmdResult {
        let Some(id) = id.as_deref() else { return Ok(()) };
        if let Some(r) = Self::still_ok(field, id) {
            return r;
        }
        let i = self
            .source_index(id)
            .ok_or_else(|| CommandError::not_found(format!("{field}: no source {id:?}")))?;
        match self.sources[i].kind {
            SourceKind::Input(_) | SourceKind::MediaPlayer(_) => Ok(()),
            _ => Err(CommandError::bad(format!("{field}: a SuperSource shows inputs, stills and media players, not {id:?}"))),
        }
    }

    /// Replace a SuperSource's settings (index 0-based). Its boxes move to
    /// their new places over its rate.
    pub fn set_super_source(&mut self, j: usize, cfg: SuperSourceConfig) -> CmdResult {
        self.set_super_source_with(j, cfg, true)
    }

    /// As [`Control::set_super_source`]; `animate` false: the boxes jump
    /// (a box dragged by hand).
    pub fn set_super_source_with(&mut self, j: usize, mut cfg: SuperSourceConfig, animate: bool) -> CmdResult {
        if j >= self.super_sources.len() {
            return Err(CommandError::not_found(format!("no SuperSource {}", j + 1)));
        }
        if cfg.boxes.len() > supersource::BOXES {
            return Err(CommandError::bad(format!("boxes: at most {}", supersource::BOXES)));
        }
        cfg.boxes.resize_with(supersource::BOXES, Default::default);
        if parse_color(&cfg.background).is_none() {
            return Err(CommandError::bad("background: expected #RRGGBB"));
        }
        if cfg.rate_ms > 10_000 {
            return Err(CommandError::bad("rate_ms: at most 10000"));
        }
        self.ss_source("art.source", &cfg.art.source)?;
        for (i, b) in cfg.boxes.iter().enumerate() {
            let n = i + 1;
            self.ss_source(&format!("boxes[{n}].source"), &b.source)?;
            check_box(n, &b.border, &b.crop, [b.x, b.y, b.w, b.h])?;
        }
        cfg.layout = self.known_layout(cfg.layout.take());
        if animate {
            self.ss_runtime[j].changed(&cfg);
        } else {
            self.ss_runtime[j].changed(&SuperSourceConfig { rate_ms: 0, ..cfg.clone() });
        }
        self.super_sources[j] = cfg;
        self.changed();
        Ok(())
    }

    /// `id` if it is a layout, else none.
    fn known_layout(&self, id: Option<String>) -> Option<String> {
        id.filter(|id| self.ss_layouts.iter().any(|l| &l.id == id))
    }

    /// A layout by id.
    pub fn layout(&self, id: &str) -> Result<&SsLayout, CommandError> {
        self.ss_layouts
            .iter()
            .find(|l| l.id == id)
            .ok_or_else(|| CommandError::not_found(format!("no SuperSource layout {id:?}")))
    }

    /// An id for a new layout: `layout-<n>`, the next free.
    pub fn new_layout_id(&self) -> String {
        (1..).map(|n| format!("layout-{n}")).find(|id| self.layout(id).is_err()).unwrap_or_default()
    }

    /// Add a layout, or replace the one with its id. A SuperSource in it
    /// stays where it is (its boxes do not move; it may no longer match).
    pub fn set_layout(&mut self, mut l: SsLayout) -> CmdResult {
        let id = l.id.trim().to_string();
        if id.is_empty() || id.len() > 64 || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return Err(CommandError::bad("id: 1–64 letters, digits, - and _"));
        }
        l.id = id;
        l.name = l.name.trim().to_string();
        if l.name.is_empty() {
            l.name = l.id.clone();
        }
        if l.name.chars().count() > 40 {
            return Err(CommandError::bad("name: at most 40 characters"));
        }
        if l.boxes.len() > supersource::BOXES {
            return Err(CommandError::bad(format!("boxes: at most {}", supersource::BOXES)));
        }
        l.boxes.resize_with(supersource::BOXES, Default::default);
        for (i, b) in l.boxes.iter().enumerate() {
            check_box(i + 1, &b.border, &b.crop, [b.x, b.y, b.w, b.h])?;
        }
        match self.ss_layouts.iter().position(|x| x.id == l.id) {
            Some(i) => self.ss_layouts[i] = l,
            None if self.ss_layouts.len() >= supersource::MAX_LAYOUTS => {
                return Err(CommandError::conflict(format!("at most {} layouts", supersource::MAX_LAYOUTS)))
            }
            None => self.ss_layouts.push(l),
        }
        self.changed();
        Ok(())
    }

    /// Save SuperSource `j`'s boxes as layout `id` (new or replaced; `name`
    /// none keeps the name, or the id for a new one); the SuperSource is in
    /// it then.
    pub fn save_layout(&mut self, j: usize, id: &str, name: Option<&str>) -> CmdResult {
        let cfg = self
            .super_sources
            .get(j)
            .ok_or_else(|| CommandError::not_found(format!("no SuperSource {}", j + 1)))?;
        let name = name.map(str::to_string).or_else(|| self.layout(id).ok().map(|l| l.name.clone())).unwrap_or_default();
        let l = SsLayout::of(id, &name, cfg);
        self.set_layout(l)?;
        self.super_sources[j].layout = Some(id.trim().to_string());
        self.changed();
        Ok(())
    }

    /// Remove a layout; the SuperSources in it keep their boxes.
    pub fn delete_layout(&mut self, id: &str) -> CmdResult {
        self.layout(id)?;
        self.ss_layouts.retain(|l| l.id != id);
        for cfg in &mut self.super_sources {
            if cfg.layout.as_deref() == Some(id) {
                cfg.layout = None;
            }
        }
        self.changed();
        Ok(())
    }

    /// Put SuperSource `j`'s boxes in layout `id`: where they are, which
    /// are on, crop, fit and border; each box keeps its source. They move
    /// there over the SuperSource's rate (`animate` false: at once).
    pub fn recall_layout(&mut self, j: usize, id: &str, animate: bool) -> CmdResult {
        let l = self.layout(id)?.clone();
        let mut cfg = self
            .super_sources
            .get(j)
            .cloned()
            .ok_or_else(|| CommandError::not_found(format!("no SuperSource {}", j + 1)))?;
        cfg.boxes = l.apply(&cfg.boxes);
        cfg.layout = Some(l.id);
        self.set_super_source_with(j, cfg, animate)
    }

    /// A scene by id (`scene-<n>`) or number: its index.
    pub fn scene_index(&self, id: &str) -> Result<usize, CommandError> {
        let n: Option<usize> = id.strip_prefix("scene-").unwrap_or(id).parse().ok();
        n.and_then(|n| self.topology.scenes.position(n))
            .ok_or_else(|| CommandError::not_found(format!("no scene {id:?}")))
    }

    /// The id of scene `j` (0-based).
    pub fn scene_id(&self, j: usize) -> String {
        format!("scene-{}", self.topology.scenes.0.get(j).copied().unwrap_or(j + 1))
    }

    /// Replace a scene's settings (index 0-based). Layers turned on or off
    /// fade, changed boxes move, each over its rate (`animate` false: at
    /// once). A layer shows an input, a key input, a media player or a
    /// SuperSource; layers without a number get one.
    pub fn set_scene(&mut self, j: usize, mut cfg: SceneConfig, animate: bool) -> CmdResult {
        if j >= self.scenes.len() {
            return Err(CommandError::not_found(format!("no scene {}", j + 1)));
        }
        if cfg.layers.len() > MAX_LAYERS {
            return Err(CommandError::bad(format!("layers: at most {MAX_LAYERS}")));
        }
        if parse_color(&cfg.background).is_none() {
            return Err(CommandError::bad("background: expected #RRGGBB"));
        }
        for (i, l) in cfg.layers.iter().enumerate() {
            let n = i + 1;
            if let Some(r) = l.source.as_deref().and_then(|id| Self::still_ok(&format!("layers[{n}].source"), id)) {
                r?;
            } else if let Some(id) = l.source.as_deref() {
                let s = self
                    .source_index(id)
                    .ok_or_else(|| CommandError::not_found(format!("layers[{n}].source: no source {id:?}")))?;
                match self.sources[s].kind {
                    SourceKind::Input(_) | SourceKind::MediaPlayer(_) | SourceKind::SuperSource(_) => {}
                    _ => return Err(CommandError::bad(format!("layers[{n}].source: a layer shows inputs, stills, media players and SuperSources, not {id:?}"))),
                }
            }
            if !(0.0..=1.0).contains(&l.opacity) {
                return Err(CommandError::bad(format!("layers[{n}].opacity: 0–1")));
            }
            if l.rate_ms > 10_000 {
                return Err(CommandError::bad(format!("layers[{n}].rate_ms: at most 10000")));
            }
            for (what, v) in [("clip", l.clip), ("soft", l.soft)] {
                if !(0.0..=1.0).contains(&v) {
                    return Err(CommandError::bad(format!("layers[{n}].{what}: 0–1")));
                }
            }
            if !(1.0..=100.0).contains(&l.gain) {
                return Err(CommandError::bad(format!("layers[{n}].gain: 1–100")));
            }
            check_box(n, &l.border, &l.crop, [l.x, l.y, l.w, l.h])?;
        }
        cfg.number_layers();
        self.scene_runtime[j].changed(&cfg, animate);
        self.scenes[j] = cfg;
        self.changed();
        Ok(())
    }

    /// A media player by id (`mp-<n>`) or 1-based number: its index.
    pub fn player_index(&self, id: &str) -> Result<usize, CommandError> {
        let n: Option<usize> = id.strip_prefix("mp-").unwrap_or(id).parse().ok();
        n.and_then(|n| self.topology.media_players.position(n))
            .ok_or_else(|| CommandError::not_found(format!("no media player {id:?}")))
    }

    /// A still's number (1-based, any up to the guard: the pool has no size;
    /// a number without a still is where an upload puts a new one): its index.
    pub fn still_index(&self, n: usize) -> Result<usize, CommandError> {
        if (1..=MAX_NUMBER).contains(&n) {
            Ok(n - 1)
        } else {
            Err(CommandError::not_found(format!("no still {n} (1–{MAX_NUMBER})")))
        }
    }

    /// The number a new still gets: the lowest without one.
    pub fn free_still(&self) -> usize {
        self.stills.iter().position(Option::is_none).unwrap_or(self.stills.len()) + 1
    }

    /// The number a new clip gets: the lowest without one.
    pub fn free_clip(&self) -> usize {
        self.clips.iter().position(Option::is_none).unwrap_or(self.clips.len()) + 1
    }

    /// Set what a media player shows (a still's number, or none; a number
    /// without a still shows nothing until one is there: the pool loads after
    /// the saved state).
    pub fn set_player(&mut self, j: usize, cfg: PlayerConfig) -> CmdResult {
        if j >= self.players.len() {
            return Err(CommandError::not_found(format!("no media player {}", j + 1)));
        }
        if let Some(n) = cfg.still {
            self.still_index(n)?;
        }
        self.players[j] = cfg;
        self.changed();
        Ok(())
    }

    /// Put a still at its number (0-based index), or take it out of the pool:
    /// the players that showed it show nothing.
    pub fn set_still(&mut self, slot: usize, still: Option<StillRef>) {
        if slot >= MAX_NUMBER {
            return;
        }
        if slot >= self.stills.len() {
            self.stills.resize(slot + 1, None);
        }
        let gone = still.is_none();
        self.stills[slot] = still;
        if gone {
            for p in &mut self.players {
                if p.still == Some(slot + 1) {
                    p.still = None;
                }
            }
            while self.stills.last().is_some_and(Option::is_none) {
                self.stills.pop();
            }
        }
        self.changed();
    }

    /// Rename a still (0-based slot): its new info.
    pub fn rename_still(&mut self, slot: usize, name: &str) -> Result<StillInfo, CommandError> {
        let still = self
            .stills
            .get(slot)
            .cloned()
            .flatten()
            .ok_or_else(|| CommandError::not_found(format!("still {} is empty", slot + 1)))?;
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 64 {
            return Err(CommandError::bad("name: 1–64 characters"));
        }
        let info = StillInfo {
            name: name.to_string(),
            ..still.info.clone()
        };
        self.stills[slot] = Some(std::sync::Arc::new(crate::media::Still {
            info: info.clone(),
            frame: still.frame.clone(),
            thumb: still.thumb.clone(),
        }));
        self.changed();
        Ok(info)
    }

    /// A clip's number (1-based, any up to the guard): its index.
    pub fn clip_index(&self, n: usize) -> Result<usize, CommandError> {
        if (1..=MAX_NUMBER).contains(&n) {
            Ok(n - 1)
        } else {
            Err(CommandError::not_found(format!("no clip {n} (1–{MAX_NUMBER})")))
        }
    }

    /// Put a clip at its number (0-based index), or take it out of the pool:
    /// a stinger on it has no clip any more (a mix where it was the next
    /// transition).
    pub fn set_clip(&mut self, slot: usize, clip: Option<ClipRef>) {
        if slot >= MAX_NUMBER {
            return;
        }
        if slot >= self.clips.len() {
            self.clips.resize(slot + 1, None);
        }
        let gone = clip.is_none();
        self.clips[slot] = clip;
        if gone {
            for st in &mut self.settings {
                if st.transition.stinger.clip == Some(slot + 1) {
                    st.transition.stinger.clip = None;
                    if st.transition.kind == TransitionKind::Stinger {
                        st.transition.kind = TransitionKind::Mix;
                    }
                }
            }
            while self.clips.last().is_some_and(Option::is_none) {
                self.clips.pop();
            }
            for m in 0..self.mes.len() {
                if let Ok(spec) = self.settings[m].transition.spec(&self.clips) {
                    self.mes[m].spec = spec;
                }
            }
        }
        self.refresh_stingers();
        self.changed();
    }

    /// Change a clip's name, cut frame or mix (0-based slot): its new info.
    pub fn edit_clip(&mut self, slot: usize, name: Option<&str>, cut_frame: Option<u32>, mix_frames: Option<u32>) -> Result<ClipInfo, CommandError> {
        let clip = self
            .clips
            .get(slot)
            .cloned()
            .flatten()
            .ok_or_else(|| CommandError::not_found(format!("clip {} is empty", slot + 1)))?;
        let mut info = clip.info.clone();
        if let Some(name) = name {
            let name = name.trim();
            if name.is_empty() || name.chars().count() > 64 {
                return Err(CommandError::bad("name: 1–64 characters"));
            }
            info.name = name.to_string();
        }
        if let Some(c) = cut_frame {
            if c >= info.frames {
                return Err(CommandError::bad(format!("cut_frame: 0–{}", info.frames - 1)));
            }
            info.cut_frame = c;
        }
        if let Some(m) = mix_frames {
            info.mix_frames = m;
        }
        if info.mix_frames > info.frames - info.cut_frame {
            return Err(CommandError::bad(format!("mix_frames: at most {} (to the clip's end)", info.frames - info.cut_frame)));
        }
        self.clips[slot] = Some(std::sync::Arc::new(crate::clips::Clip {
            info: info.clone(),
            frames: clip.frames.clone(),
            thumb: clip.thumb.clone(),
            strip: clip.strip.clone(),
        }));
        self.refresh_stingers();
        self.changed();
        Ok(info)
    }

    /// The MEs' stinger specs from the clips as they are now.
    fn refresh_stingers(&mut self) {
        for m in 0..self.mes.len() {
            if let Ok(s) = self.settings[m].transition.stinger_spec(&self.clips) {
                self.mes[m].spec.stinger = s;
            }
        }
    }

    /// The media pool for the API and the UI.
    pub fn media_json(&self) -> Value {
        json!({
            // Only what is in the pool (1.0: no empty slots); `index` is its number.
            "stills": self.stills.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|s| json!({
                "index": i + 1,
                "still": &s.info,
            }))).collect::<Vec<_>>(),
            "clips": self.clips.iter().enumerate().filter_map(|(i, c)| c.as_ref().map(|c| json!({
                "index": i + 1,
                "clip": &c.info,
            }))).collect::<Vec<_>>(),
            "pool": true,
            "players": self.players.iter().zip(self.topology.media_players.iter()).map(|(p, n)| json!({
                "id": format!("mp-{n}"),
                "config": p,
            })).collect::<Vec<_>>(),
        })
    }

    pub fn set_label(&mut self, source: &str, label: &str) -> CmdResult {
        let i = self
            .source_index(source)
            .ok_or_else(|| CommandError::not_found(format!("no source {source:?}")))?;
        let label = label.trim();
        if label.chars().count() > 64 {
            return Err(CommandError::bad("label: at most 64 characters"));
        }
        // Empty: its own name again (In 3, MP 1, ...).
        self.sources[i].label = if label.is_empty() { Self::default_label(source, &self.topology) } else { label.to_string() };
        self.changed();
        Ok(())
    }

    /// The order of the buses' buttons: the given ids in that order, then
    /// any source not given in the order it had. An id that is no source (any
    /// more) is left out; one given twice is refused.
    pub fn set_order(&mut self, ids: &[String]) -> CmdResult {
        let mut order: Vec<String> = Vec::with_capacity(self.order.len());
        for id in ids {
            if order.contains(id) {
                return Err(CommandError::bad(format!("order: {id:?} twice")));
            }
            if self.source_index(id).is_some() {
                order.push(id.clone());
            }
        }
        for id in &self.order {
            if !order.contains(id) {
                order.push(id.clone());
            }
        }
        if order != self.order {
            self.order = order;
            self.changed();
        }
        Ok(())
    }

    /// Advance every ME to the frame at `time` (TAI ns). MEs whose
    /// programme another ME takes come first in the result's order (the
    /// last ME first); tally is updated.
    pub fn frame(&mut self, time: u64) -> Vec<MeOut> {
        self.frame_all(time).mes
    }

    /// [`Control::frame`] and the SuperSources of the frame.
    pub fn frame_all(&mut self, time: u64) -> FrameAll {
        let mut ss = Vec::with_capacity(self.super_sources.len());
        let mut moved = false;
        for (j, cfg) in self.super_sources.iter().enumerate() {
            let was = self.ss_runtime[j].moving.is_some();
            let moving = self.ss_runtime[j].advance(cfg, time);
            moved |= was != moving;
            let idx = |s: &Option<String>| s.as_deref().and_then(|s| self.resolve(s));
            ss.push(SsFrame {
                config: cfg.clone(),
                geometry: self.ss_runtime[j].drawn.clone(),
                art: idx(&cfg.art.source),
                boxes: cfg.boxes.iter().map(|b| idx(&b.source)).collect(),
            });
        }
        let mut scenes = Vec::with_capacity(self.scenes.len());
        for (j, cfg) in self.scenes.iter().enumerate() {
            let was = self.scene_runtime[j].busy();
            let busy = self.scene_runtime[j].advance(cfg, time);
            moved |= was != busy;
            scenes.push(SceneFrame::of(cfg, &self.scene_runtime[j], |s| self.resolve(s)));
        }
        if moved {
            self.changed();
        }
        let mut outs = Vec::with_capacity(self.mes.len());
        let mut changed = false;
        for m in 0..self.mes.len() {
            let frame = self.mes[m].frame(Some(time));
            changed |= frame.events.changed;
            let resolve = |cfgs: &[KeyerConfig]| {
                cfgs.iter()
                    .map(|c| (c.clone(), c.source.as_deref().and_then(|s| self.resolve(s))))
                    .collect::<Vec<_>>()
            };
            outs.push(MeOut {
                keyers: resolve(&self.settings[m].keyers),
                dsks: resolve(&self.settings[m].dsks),
                frame,
            });
        }
        if changed {
            for m in 0..self.mes.len() {
                self.sync_settings(m);
            }
        }
        // Tally of ME 1: what its programme shows, through re-entered MEs.
        let mut program = Vec::new();
        let mut todo = vec![0usize];
        let mut seen = vec![false; outs.len()];
        while let Some(m) = todo.pop() {
            if seen[m] {
                continue;
            }
            seen[m] = true;
            let o = &outs[m];
            let mut s = Vec::new();
            scene::sources_of(&o.frame.program, &o.keyers, &o.dsks, &mut s);
            let mut k = 0;
            while k < s.len() {
                let i = s[k];
                k += 1;
                // A still (past the sources) has no tally.
                let Some(src) = self.sources.get(i) else { continue };
                match src.kind {
                    SourceKind::Me(j) => todo.push(j),
                    // What a SuperSource on air shows is on air too.
                    SourceKind::SuperSource(j) => {
                        if let Some(f) = ss.get(j) {
                            f.sources(&mut s);
                        }
                    }
                    // And what a scene on air shows.
                    SourceKind::Scene(j) => {
                        if let Some(f) = scenes.get(j) {
                            f.sources(&mut s);
                        }
                    }
                    _ => {}
                }
                if !program.contains(&i) {
                    program.push(i);
                }
            }
        }
        let preview = self.mes.first().and_then(|m| m.preview());
        let tally: Vec<Tally> = (0..self.sources.len())
            .map(|i| Tally {
                program: program.contains(&i),
                preview: preview == Some(i),
            })
            .collect();
        if tally != self.tally || changed {
            self.tally = tally;
            self.changed();
        }
        let players = self
            .players
            .iter()
            .map(|p| p.still.and_then(|n| self.stills.get(n.checked_sub(1)?).cloned().flatten()))
            .collect();
        FrameAll {
            topology_rev: self.topology_rev,
            mes: outs,
            super_sources: ss,
            scenes,
            players,
            stills: self.stills.clone(),
            clips: self.clips.clone(),
        }
    }

    /// Audio follows video: each video input's level in the programme of
    /// ME 1 at TAI `time` (equal-power through transitions, a dip through
    /// silence, FTB), through re-entered MEs.
    pub fn audio_weights(&self, time: u64, inputs: usize) -> Vec<f64> {
        let mut w = vec![0.0; inputs];
        self.add_weights(0, 1.0, time, &mut w, 0);
        w
    }

    fn add_weights(&self, m: usize, gain: f64, time: u64, w: &mut [f64], depth: usize) {
        let Some(me) = self.mes.get(m) else { return };
        if depth > self.mes.len() {
            return;
        }
        let gain = gain * (1.0 - me.ftb_at(time)).clamp(0.0, 1.0);
        if gain <= 0.0 {
            return;
        }
        for (i, s) in self.sources.iter().enumerate() {
            let pw = me.program_weight(i, time);
            if pw <= 0.0 {
                continue;
            }
            match s.kind {
                SourceKind::Input(k) => {
                    if let Some(v) = w.get_mut(k) {
                        *v += gain * pw;
                    }
                }
                SourceKind::Me(j) if j > m => self.add_weights(j, gain * pw, time, w, depth + 1),
                _ => {}
            }
        }
    }

    /// The saved state.
    pub fn saved(&self) -> Saved {
        Saved {
            topology: Some(self.topology.clone()),
            labels: self.sources.iter().map(|s| (s.id.clone(), s.label.clone())).collect(),
            order: self.order.clone(),
            mes: self.settings.clone(),
            super_sources: self.super_sources.clone(),
            ss_layouts: Some(self.ss_layouts.clone()),
            media_players: self.players.clone(),
            scenes: self.scenes.clone(),
            tally_targets: self.tally_targets.clone(),
        }
    }

    /// Apply a saved state (start-up, config import). Unknown sources and
    /// keyers beyond the configured counts are left out; what is invalid
    /// is reported.
    pub fn apply(&mut self, saved: &Saved) -> Vec<String> {
        let mut warnings = Vec::new();
        if let Some(t) = &saved.topology {
            match self.set_topology(t.clone().clamped(), true) {
                Ok(w) => warnings.extend(w.into_iter().map(|w| format!("topology: {w}"))),
                Err(e) => warnings.push(format!("topology: {}", e.message)),
            }
        }
        for (id, label) in &saved.labels {
            if let Err(e) = self.set_label(id, label) {
                warnings.push(format!("label {id}: {}", e.message));
            }
        }
        if !saved.order.is_empty() {
            if let Err(e) = self.set_order(&saved.order) {
                warnings.push(format!("order: {}", e.message));
            }
        }
        for (m, s) in saved.mes.iter().enumerate().take(self.mes.len()) {
            let me = m + 1;
            let mut warn = |what: &str, r: CmdResult| {
                if let Err(e) = r {
                    warnings.push(format!("ME {me} {what}: {}", e.message));
                }
            };
            warn("transition", self.set_transition(me, s.transition.clone()));
            for (k, cfg) in s.keyers.iter().enumerate().take(self.mes[m].keyers()) {
                warn("keyer", self.set_keyer(me, k, false, cfg.clone()));
            }
            for (k, cfg) in s.dsks.iter().enumerate().take(self.mes[m].dsks()) {
                warn("dsk", self.set_keyer(me, k, true, cfg.clone()));
            }
            let mut ties = s.ties.clone();
            ties.resize(self.mes[m].keyers(), false);
            warn("ties", self.set_ties(me, Some(s.background || !ties.iter().any(|&t| t)), Some(ties)));
            self.mes[m].ftb_ms = s.ftb_ms.max(1);
            self.settings[m].ftb_ms = self.mes[m].ftb_ms;
            warn("program", self.program(me, s.program.as_deref()));
            warn("preview", self.preview(me, s.preview.as_deref()));
        }
        if let Some(layouts) = &saved.ss_layouts {
            self.ss_layouts.clear();
            for l in layouts {
                if let Err(e) = self.set_layout(l.clone()) {
                    warnings.push(format!("SuperSource layout {}: {}", l.id, e.message));
                }
            }
        }
        for (j, cfg) in saved.super_sources.iter().enumerate().take(self.super_sources.len()) {
            let mut cfg = cfg.clone();
            if saved.ss_layouts.is_none() {
                // A state of 0.7 or older: the preset its boxes are in.
                cfg.layout = self.ss_layouts.iter().find(|l| l.matches(&cfg.boxes)).map(|l| l.id.clone());
            }
            if let Err(e) = self.set_super_source(j, SuperSourceConfig { rate_ms: 0, ..cfg.clone() }) {
                warnings.push(format!("SuperSource {}: {}", j + 1, e.message));
            } else {
                self.super_sources[j].rate_ms = cfg.rate_ms;
            }
        }
        for (j, cfg) in saved.scenes.iter().enumerate().take(self.scenes.len()) {
            if let Err(e) = self.set_scene(j, cfg.clone(), false) {
                warnings.push(format!("scene {}: {}", j + 1, e.message));
            }
        }
        for (j, cfg) in saved.media_players.iter().enumerate().take(self.players.len()) {
            if let Err(e) = self.set_player(j, cfg.clone()) {
                warnings.push(format!("media player {}: {}", j + 1, e.message));
            }
        }
        self.tally_targets = saved.tally_targets.clone();
        self.changed();
        warnings
    }

    /// The whole state for the UI and `GET /api/v1/state`.
    pub fn snapshot(&self) -> Value {
        let name = |i: Option<usize>| i.map(|i| self.sources[i].id.clone()).unwrap_or_else(|| "black".into());
        let mes: Vec<Value> = self
            .mes
            .iter()
            .enumerate()
            .map(|(m, me)| {
                let s = &self.settings[m];
                json!({
                    "id": format!("me-{}", m + 1),
                    "program": name(me.program()),
                    "preview": name(me.preview()),
                    "transition": s.transition,
                    "transition_running": me.transition_progress().is_some(),
                    "transition_progress": me.transition_progress(),
                    "auto_running": me.auto_running(),
                    "tbar": me.tbar_position(),
                    "tbar_rest": me.tbar_rest_position(),
                    "background": me.next_background,
                    "ties": me.ties,
                    "ftb": {"on": me.ftb_on(), "level": me.ftb_level(), "rate_ms": me.ftb_ms},
                    "keyers": s.keyers.iter().enumerate().map(|(k, c)| json!({
                        "id": self.keyer_id(m, k, false),
                        "on": me.keyer_on(k), "level": me.keyer_level(k), "config": c,
                    })).collect::<Vec<_>>(),
                    "dsks": s.dsks.iter().enumerate().map(|(k, c)| json!({
                        "id": self.keyer_id(m, k, true),
                        "on": me.dsk_on(k), "level": me.dsk_level(k), "config": c,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        json!({
            "revision": self.revision,
            "topology": self.topology,
            "limits": LIMITS,
            // In the order of the buses' buttons; `name` is its own (In 3, MP 1),
            // what an empty label gives.
            "sources": self.order.iter().filter_map(|id| self.source_index(id)).map(|i| {
                let s = &self.sources[i];
                json!({ "id": s.id, "label": s.label, "name": Self::default_label(&s.id, &self.topology), "kind": s.kind, "tally": self.tally[i] })
            }).collect::<Vec<_>>(),
            "ordered": true,
            "mes": mes,
            "super_sources": self.super_sources.iter().enumerate().map(|(j, c)| json!({
                "id": format!("ssrc-{}", self.topology.super_sources.0.get(j).copied().unwrap_or(j + 1)),
                "config": c,
                "moving": self.ss_runtime[j].moving.is_some(),
                // The boxes were changed since the layout was recalled or saved.
                "layout_changed": c.layout.as_deref().and_then(|id| self.layout(id).ok()).is_some_and(|l| !l.matches(&c.boxes)),
            })).collect::<Vec<_>>(),
            "ss_layouts": self.ss_layouts,
            "scenes": self.scenes_json(),
            "media": self.media_json(),
            "tally_targets": self.tally_targets,
        })
    }
}

impl Control {
    /// The scenes for the API: id, settings, each layer's level now.
    pub fn scenes_json(&self) -> Value {
        Value::Array(
            self.scenes
                .iter()
                .enumerate()
                .map(|(j, c)| {
                    let rt = &self.scene_runtime[j];
                    json!({
                        "id": self.scene_id(j),
                        "config": c,
                        "levels": (0..c.layers.len()).map(|k| rt.level(k)).collect::<Vec<_>>(),
                        "busy": rt.busy(),
                    })
                })
                .collect(),
        )
    }
}

/// A SuperSource box's (or a layout box's) border, crop and place.
fn check_box(n: usize, border: &crate::engine::scene::Border, c: &crate::engine::scene::Crop, [x, y, w, h]: [f64; 4]) -> CmdResult {
    if parse_color(&border.color).is_none() {
        return Err(CommandError::bad(format!("box {n} border.color: expected #RRGGBB")));
    }
    if border.width > 64 {
        return Err(CommandError::bad(format!("box {n} border.width: at most 64")));
    }
    if c.left + c.right >= 1.0 || c.top + c.bottom >= 1.0 || [c.left, c.right, c.top, c.bottom].iter().any(|v| *v < 0.0) {
        return Err(CommandError::bad(format!("box {n} crop: fractions, left + right and top + bottom below 1")));
    }
    if ![x, y, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 || w > 2.0 || h > 2.0 {
        return Err(CommandError::bad(format!("box {n}: x, y, w, h are canvas fractions, w and h 0–2")));
    }
    Ok(())
}

/// Load `state.json` (missing or invalid: defaults, the invalid file kept
/// as `.bad`).
/// The saved state, made current ([`crate::migrate`]); also the key inputs
/// it moved to inputs (their connections follow).
pub fn load_saved(path: &Path) -> Option<(Saved, Vec<(String, String)>)> {
    let text = std::fs::read_to_string(path).ok()?;
    let parsed = serde_json::from_str::<Value>(&text).and_then(|mut v| {
        let moved = crate::migrate::key_inputs(&mut v);
        serde_json::from_value::<Saved>(v).map(|s| (s, moved))
    });
    match parsed {
        Ok(s) => Some(s),
        Err(e) => {
            tracing::error!("{} is not valid ({e}); starting with defaults", path.display());
            let _ = std::fs::rename(path, path.with_extension("json.bad"));
            None
        }
    }
}

/// Write `state.json` atomically.
pub fn store_saved(path: &Path, saved: &Saved) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(saved)?)?;
    std::fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::topology::Ids;

    fn config() -> Config {
        // Defaults from an empty environment, with 2 MEs.
        let mut c = Config::from_env().unwrap();
        c.inputs = 4;
        c.mes = 2;
        c.keyers_per_me = 2;
        c.dsks = 1;
        c.stills = 3;
        c.media_players = 1;
        c.clips = 2;
        c
    }

    fn ids(c: &Control) -> Vec<&str> {
        c.sources.iter().map(|s| s.id.as_str()).collect()
    }

    #[test]
    fn topology_adds_sources_and_keeps_buses_by_id() {
        let mut c = Control::new(&config());
        c.set_label("mp-1", "Logo").unwrap();
        c.program(1, Some("mp-1")).unwrap();
        c.preview(1, Some("in-3")).unwrap();
        c.program(2, Some("in-4")).unwrap();
        let mut t = c.topology().clone();
        t.inputs = Ids::upto(6);
        t.mes.push(MeShape { keyers: Ids::upto(1), dsks: Ids::upto(0) });
        t.media_players = Ids::upto(2);
        let rev = c.topology_rev;
        assert_eq!(c.set_topology(t, false).unwrap(), Vec::<String>::new());
        assert!(c.topology_rev > rev);
        assert_eq!(
            ids(&c),
            ["in-1", "in-2", "in-3", "in-4", "in-5", "in-6", "me-2", "me-3", "ssrc-1", "mp-1", "mp-2"]
        );
        // Buses follow their sources' new places.
        assert_eq!(c.settings[0].program.as_deref(), Some("mp-1"));
        assert_eq!(c.settings[0].preview.as_deref(), Some("in-3"));
        assert_eq!(c.settings[1].program.as_deref(), Some("in-4"));
        assert_eq!(c.sources[9].label, "Logo");
        // The new ME works and re-enters.
        assert_eq!(c.mes.len(), 3);
        c.preview(3, Some("in-6")).unwrap();
        c.cut(3).unwrap();
        c.program(1, Some("me-3")).unwrap();
        c.frame(0);
        let on: Vec<&str> = c.sources.iter().zip(&c.tally).filter(|(_, t)| t.program).map(|(s, _)| s.id.as_str()).collect();
        assert_eq!(on, ["in-6", "me-3"]);
        assert_eq!(c.snapshot()["topology"]["inputs"], json!([1, 2, 3, 4, 5, 6]));
    }

    #[test]
    fn topology_refuses_to_take_away_what_is_on_air() {
        let mut c = Control::new(&config());
        c.program(1, Some("in-4")).unwrap();
        c.preview(1, Some("in-3")).unwrap();
        c.frame(0);
        let mut t = c.topology().clone();
        t.inputs = Ids::upto(3);
        let e = c.set_topology(t.clone(), false).unwrap_err();
        assert_eq!(e.status, 409);
        assert!(e.message.contains("in-4"), "{}", e.message);
        assert_eq!(c.topology().inputs.len(), 4, "nothing changed");
        // Forced: black, reported.
        let w = c.set_topology(t, true).unwrap();
        assert!(w.iter().any(|w| w.contains("programme")), "{w:?}");
        assert_eq!(c.mes[0].program(), None);
        assert_eq!(c.settings[0].preview.as_deref(), Some("in-3"));

        // A keyer on air.
        c.key_onair(1, 1, false, Some(true), true).unwrap();
        c.frame(40_000_000);
        let mut t = c.topology().clone();
        t.mes[0].keyers = Ids::upto(1);
        assert_eq!(c.set_topology(t.clone(), false).unwrap_err().status, 409);
        c.key_onair(1, 1, false, Some(false), true).unwrap();
        c.frame(80_000_000);
        c.set_topology(t, false).unwrap();
        assert_eq!(c.mes[0].keyers(), 1);
        assert_eq!(c.settings[0].keyers.len(), 1);
        assert_eq!(c.snapshot()["mes"][0]["ties"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn topology_clears_references_to_what_goes() {
        let mut c = Control::new(&config());
        let mut k = c.settings[0].keyers[0].clone();
        k.source = Some("in-4".into());
        c.set_keyer(1, 0, false, k).unwrap();
        let mut ss = c.super_sources[0].clone();
        ss.boxes[0].source = Some("mp-1".into());
        c.set_super_source(0, ss).unwrap();
        c.program(1, Some("in-1")).unwrap();
        c.frame(0);
        let mut t = c.topology().clone();
        t.inputs = Ids::upto(3);
        t.media_players = Ids::upto(0);
        t.mes.pop();
        let w = c.set_topology(t, false).unwrap();
        assert_eq!(w.len(), 2, "{w:?}");
        assert_eq!(c.settings[0].keyers[0].source, None);
        assert_eq!(c.super_sources[0].boxes[0].source, None);
        assert!(c.players.is_empty());
        assert_eq!(ids(&c), ["in-1", "in-2", "in-3", "ssrc-1"]);
        // Added again: empty.
        let mut t = c.topology().clone();
        t.keyers_and_dsks(0, 3, 2);
        t.media_players = Ids::upto(1);
        c.set_topology(t, false).unwrap();
        assert_eq!(c.players[0].still, None);
        assert_eq!(c.settings[0].keyers.len(), 3);
        assert_eq!(c.settings[0].dsks[1].source, None, "a new DSK has no source");
        assert_eq!(c.settings[0].dsks[1].mode, scene::KeyMode::Auto, "its key: the source's alpha, else its luma");
        assert_eq!(c.set_keyer(1, 2, false, Control::default_keyer(3)), Ok(()));
        assert_eq!(c.set_topology(Topology { inputs: Ids::upto(0), ..c.topology().clone() }, false).unwrap_err().status, 400);
    }

    #[test]
    fn saved_topology_round_trips() {
        let mut c = Control::new(&config());
        let mut t = c.topology().clone();
        t.inputs = Ids::upto(10);
        t.mes[1].dsks = Ids::upto(3);
        c.set_topology(t.clone(), false).unwrap();
        c.set_label("in-10", "Cam 10").unwrap();
        let saved = c.saved();
        assert_eq!(saved.topology.as_ref(), Some(&t));
        let mut d = Control::new(&config());
        assert_eq!(d.apply(&saved), Vec::<String>::new());
        assert_eq!(d.topology(), &t);
        assert_eq!(d.sources[9].label, "Cam 10");
        assert_eq!(d.settings[1].dsks.len(), 3);
    }

    #[test]
    fn sources_and_buses() {
        let mut c = Control::new(&config());
        let ids: Vec<&str> = c.sources.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["in-1", "in-2", "in-3", "in-4", "me-2", "ssrc-1", "mp-1"]);
        c.preview(1, Some("in-3")).unwrap();
        c.cut(1).unwrap();
        assert_eq!(c.settings[0].program.as_deref(), Some("in-3"));
        // Re-entry only from higher MEs.
        c.preview(1, Some("me-2")).unwrap();
        assert_eq!(c.preview(2, Some("me-2")).unwrap_err().status, 400);
        assert_eq!(c.preview(1, Some("nope")).unwrap_err().status, 404);
        assert_eq!(c.cut(3).unwrap_err().status, 404);
        c.preview(1, Some("black")).unwrap();
        assert_eq!(c.mes[0].preview(), None);
    }

    #[test]
    fn order_of_the_buttons_is_kept_and_followed() {
        let mut c = Control::new(&config());
        let ids = |c: &Control| c.snapshot()["sources"].as_array().unwrap().iter().map(|s| s["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(ids(&c), vec!["in-1", "in-2", "in-3", "in-4", "me-2", "ssrc-1", "mp-1"]);
        // Given ids first, the rest after in their order; a gone id left out; twice refused.
        c.set_order(&["mp-1".into(), "in-3".into(), "nope".into()]).unwrap();
        assert_eq!(ids(&c), vec!["mp-1", "in-3", "in-1", "in-2", "in-4", "me-2", "ssrc-1"]);
        assert_eq!(c.set_order(&["in-1".into(), "in-1".into()]).unwrap_err().status, 400);
        // The engine's order does not move.
        assert_eq!(c.sources[0].id, "in-1");
        // A new input after the last input, a new player after the player; a removed one goes.
        let mut t = c.topology().clone();
        t.inputs = Ids::upto(5);
        t.media_players = Ids::upto(2);
        c.set_topology(t.clone(), true).unwrap();
        assert_eq!(ids(&c), vec!["mp-1", "mp-2", "in-3", "in-1", "in-2", "in-4", "in-5", "me-2", "ssrc-1"]);
        t.inputs = Ids::upto(2);
        c.set_topology(t, true).unwrap();
        assert_eq!(ids(&c), vec!["mp-1", "mp-2", "in-1", "in-2", "me-2", "ssrc-1"]);
        // Saved and applied.
        let saved = c.saved();
        let mut d = Control::new(&config());
        assert!(d.apply(&saved).is_empty());
        assert_eq!(ids(&d), ids(&c));
    }

    #[test]
    fn a_label_emptied_is_its_own_name_again() {
        let mut c = Control::new(&config());
        c.set_label("in-2", "Cam wide").unwrap();
        assert_eq!(c.snapshot()["sources"][1]["label"], "Cam wide");
        assert_eq!(c.snapshot()["sources"][1]["name"], "In 2");
        c.set_label("in-2", " ").unwrap();
        assert_eq!(c.snapshot()["sources"][1]["label"], "In 2");
        // The name follows the topology: SuperSource, then SuperSource 1 with two.
        let mut t = c.topology().clone();
        t.super_sources = Ids::upto(2);
        c.set_topology(t, true).unwrap();
        let ss = c.sources.iter().find(|s| s.id == "ssrc-1").unwrap();
        assert_eq!(ss.label, "SuperSource 1");
    }

    #[test]
    fn tally_follows_re_entry() {
        let mut c = Control::new(&config());
        c.program(2, Some("in-4")).unwrap();
        c.program(1, Some("me-2")).unwrap();
        c.preview(1, Some("in-2")).unwrap();
        c.frame(0);
        let t: Vec<(bool, bool)> = c.tally.iter().map(|t| (t.program, t.preview)).collect();
        assert_eq!(t, vec![(false, false), (false, true), (false, false), (true, false), (true, false), (false, false), (false, false)]);
    }

    #[test]
    fn audio_follows_video_through_re_entry_and_ftb() {
        let mut c = Control::new(&config());
        c.program(1, Some("in-2")).unwrap();
        assert_eq!(c.audio_weights(0, 4), vec![0.0, 1.0, 0.0, 0.0]);
        c.program(2, Some("in-3")).unwrap();
        c.program(1, Some("me-2")).unwrap();
        assert_eq!(c.audio_weights(0, 4), vec![0.0, 0.0, 1.0, 0.0]);
        // T-bar halfway in ME 1 from ME 2 (in-3) to in-1: equal power.
        c.preview(1, Some("in-1")).unwrap();
        c.tbar(1, 0.5).unwrap();
        let w = c.audio_weights(0, 4);
        assert!((w[0] - w[2]).abs() < 1e-9 && (w[0] * w[0] + w[2] * w[2] - 1.0).abs() < 1e-9);
        c.tbar(1, 0.0).unwrap();
        c.ftb(1, Some(true), true).unwrap();
        assert_eq!(c.audio_weights(0, 4), vec![0.0; 4]);
    }

    #[test]
    fn saved_state_round_trips() {
        let mut c = Control::new(&config());
        c.set_label("in-1", "Cam 1").unwrap();
        c.preview(1, Some("in-2")).unwrap();
        c.set_transition(
            1,
            TransitionSettings {
                kind: TransitionKind::Wipe,
                duration_ms: 500,
                ..Default::default()
            },
        )
        .unwrap();
        c.set_ties(1, Some(true), Some(vec![true, false])).unwrap();
        let saved = c.saved();
        let mut d = Control::new(&config());
        assert!(d.apply(&saved).is_empty());
        assert_eq!(d.saved(), saved);
        assert_eq!(d.sources[0].label, "Cam 1");
        assert!(c.set_ties(1, Some(false), Some(vec![false, false])).is_err());
        let bad = TransitionSettings {
            dip_color: "red".into(),
            ..Default::default()
        };
        assert_eq!(c.set_transition(1, bad).unwrap_err().status, 400);
    }

    #[test]
    fn super_source_layouts() {
        let mut c = Control::new(&config());
        // A new SuperSource is in the 2-up layout.
        assert_eq!(c.super_sources[0].layout.as_deref(), Some("side"));
        assert!(c.layout("side").unwrap().matches(&c.super_sources[0].boxes));
        let mut cfg = c.super_sources[0].clone();
        cfg.boxes[0].source = Some("in-2".into());
        cfg.boxes[3].source = Some("in-4".into());
        c.set_super_source(0, cfg).unwrap();
        // Recalling a layout keeps each box's source.
        c.recall_layout(0, "quad", true).unwrap();
        let ss = &c.super_sources[0];
        assert_eq!(ss.layout.as_deref(), Some("quad"));
        assert!(ss.boxes.iter().all(|b| b.enabled));
        assert_eq!(ss.boxes[0].source.as_deref(), Some("in-2"));
        assert_eq!(ss.boxes[3].source.as_deref(), Some("in-4"));
        assert_eq!((ss.boxes[3].x, ss.boxes[3].y), (0.51, 0.51));
        assert!(c.snapshot()["super_sources"][0]["layout_changed"] == json!(false));
        // A box moved: still in the layout, changed.
        let mut cfg = c.super_sources[0].clone();
        cfg.boxes[1].x = 0.6;
        c.set_super_source(0, cfg).unwrap();
        assert!(c.snapshot()["super_sources"][0]["layout_changed"] == json!(true));
        // A source changed is no layout change.
        c.recall_layout(0, "quad", false).unwrap();
        let mut cfg = c.super_sources[0].clone();
        cfg.boxes[1].source = Some("in-1".into());
        c.set_super_source(0, cfg).unwrap();
        assert!(c.snapshot()["super_sources"][0]["layout_changed"] == json!(false));
        // Saved as a new layout: no sources in it, the SuperSource in it.
        let mut cfg = c.super_sources[0].clone();
        cfg.boxes[1].x = 0.6;
        c.set_super_source(0, cfg).unwrap();
        let id = c.new_layout_id();
        assert_eq!(id, "layout-1");
        c.save_layout(0, &id, Some("Wide 2")).unwrap();
        assert_eq!(c.super_sources[0].layout.as_deref(), Some("layout-1"));
        let saved = serde_json::to_value(c.layout("layout-1").unwrap()).unwrap();
        assert_eq!(saved["name"], "Wide 2");
        assert!(saved["boxes"][1].get("source").is_none());
        assert_eq!(saved["boxes"][1]["x"], 0.6);
        // Changing a layout does not move a SuperSource in it.
        let mut l = c.layout("layout-1").unwrap().clone();
        l.boxes[0].w = 0.3;
        c.set_layout(l).unwrap();
        assert_eq!(c.super_sources[0].boxes[0].w, 0.47);
        assert!(c.snapshot()["super_sources"][0]["layout_changed"] == json!(true));
        // Invalid layouts are refused.
        let mut bad = c.layout("quad").unwrap().clone();
        bad.boxes[0].crop.left = 0.7;
        bad.boxes[0].crop.right = 0.5;
        assert_eq!(c.set_layout(bad).unwrap_err().status, 400);
        let bad = SsLayout {
            id: "a b".into(),
            ..Default::default()
        };
        assert_eq!(c.set_layout(bad).unwrap_err().status, 400);
        assert_eq!(c.recall_layout(0, "nope", true).unwrap_err().status, 404);
        // Layouts are saved; a removed one leaves its SuperSources out of any.
        let saved = c.saved();
        let mut d = Control::new(&config());
        assert!(d.apply(&saved).is_empty());
        assert_eq!(d.ss_layouts, c.ss_layouts);
        assert_eq!(d.super_sources[0].layout.as_deref(), Some("layout-1"));
        d.delete_layout("layout-1").unwrap();
        assert_eq!(d.super_sources[0].layout, None);
        assert_eq!(d.super_sources[0].boxes, c.super_sources[0].boxes);
        // A state of 0.7: the presets, each SuperSource in the one its boxes are in.
        let mut old = c.saved();
        old.ss_layouts = None;
        old.super_sources[0].boxes = c.layout("pip").unwrap().apply(&old.super_sources[0].boxes);
        old.super_sources[0].layout = None;
        let mut e = Control::new(&config());
        assert!(e.apply(&old).is_empty());
        assert_eq!(e.ss_layouts, SsLayout::presets());
        assert_eq!(e.super_sources[0].layout.as_deref(), Some("pip"));
    }

    #[test]
    fn super_source() {
        let mut c = Control::new(&config());
        let mut cfg = c.super_sources[0].clone();
        cfg.boxes[0].source = Some("in-2".into());
        cfg.boxes[1].source = Some("in-3".into());
        cfg.boxes[2].source = Some("in-4".into()); // disabled: not on air
        cfg.art.source = Some("in-1".into());
        c.set_super_source(0, cfg.clone()).unwrap();
        // A SuperSource shows inputs, stills and media players only.
        let mut bad = cfg.clone();
        bad.boxes[3].source = Some("me-2".into());
        assert_eq!(c.set_super_source(0, bad).unwrap_err().status, 400);
        let mut bad = cfg.clone();
        bad.boxes[0].crop.left = 0.6;
        bad.boxes[0].crop.right = 0.5;
        assert_eq!(c.set_super_source(0, bad).unwrap_err().status, 400);
        assert_eq!(c.super_source_index("ssrc-2").unwrap_err().status, 404);
        // On air: its boxes and art are on air too.
        c.program(1, Some("ssrc-1")).unwrap();
        c.frame(0);
        let on: Vec<&str> = c.sources.iter().zip(&c.tally).filter(|(_, t)| t.program).map(|(s, _)| s.id.as_str()).collect();
        assert_eq!(on, vec!["in-1", "in-2", "in-3", "ssrc-1"]);
        // Saved and restored.
        let saved = c.saved();
        let mut d = Control::new(&config());
        assert!(d.apply(&saved).is_empty());
        assert_eq!(d.super_sources[0], cfg);
    }

    #[test]
    fn scenes() {
        use crate::engine::scenes::{LayerConfig, SceneConfig};
        let mut c = Control::new(&config());
        assert!(c.scenes.is_empty());
        // A scene is a source after the others, and an output.
        let mut t = c.topology().clone();
        t.scenes = Ids(vec![1, 4]);
        c.set_topology(t, false).unwrap();
        assert_eq!(c.scene_index("scene-4").unwrap(), 1);
        assert_eq!(c.scene_index("scene-2").unwrap_err().status, 404);
        let ids: Vec<&str> = c.sources.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(&ids[ids.len() - 2..], ["scene-1", "scene-4"]);
        assert_eq!(c.sources.iter().find(|s| s.id == "scene-4").unwrap().label, "Scene 4");
        let l = |id: u32, src: &str| LayerConfig { id, source: Some(src.into()), rate_ms: 0, ..Default::default() };
        let cfg = SceneConfig {
            layers: vec![l(0, "in-2"), l(0, "mp-1"), LayerConfig { on: false, ..l(0, "in-4") }],
            ..Default::default()
        };
        c.set_scene(0, cfg, true).unwrap();
        // Layers get numbers; a new one is on top, keyed with its alpha.
        assert_eq!(c.scenes[0].layers.iter().map(|l| l.id).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(c.scenes[0].layers[1].key, crate::engine::scenes::LayerKey::Alpha);
        // A layer shows inputs, key inputs, media players and SuperSources; not an ME or a scene.
        for bad in ["me-2", "scene-4", "nope"] {
            let mut b = c.scenes[0].clone();
            b.layers[0].source = Some(bad.into());
            assert!(c.set_scene(0, b, true).is_err(), "{bad}");
        }
        let mut b = c.scenes[0].clone();
        b.layers[0].opacity = 1.5;
        assert_eq!(c.set_scene(0, b, true).unwrap_err().status, 400);
        // On air: its visible layers are on air too (not the one that is off).
        c.program(1, Some("scene-1")).unwrap();
        c.frame(0);
        let on: Vec<&str> = c.sources.iter().zip(&c.tally).filter(|(_, t)| t.program).map(|(s, _)| s.id.as_str()).collect();
        assert_eq!(on, vec!["in-2", "mp-1", "scene-1"]);
        // Every scene is in the frame (drawn as an output), shown or not.
        assert_eq!(c.frame_all(0).scenes.len(), 2);
        // On air: not taken away without force.
        let mut t = c.topology().clone();
        t.scenes = Ids(vec![4]);
        assert_eq!(c.set_topology(t, false).unwrap_err().status, 409);
        // Saved and restored.
        let saved = c.saved();
        let mut d = Control::new(&config());
        assert!(d.apply(&saved).is_empty(), "{:?}", d.apply(&saved));
        assert_eq!(d.scenes, c.scenes);
        // A source that goes is cleared from the layers.
        let mut t = c.topology().clone();
        t.inputs = Ids(vec![1, 3, 4]);
        let w = c.set_topology(t, true).unwrap();
        assert!(w.iter().any(|w| w.contains("Scene 1 layer 1: in-2 is gone")), "{w:?}");
        assert_eq!(c.scenes[0].layers[0].source, None);
        // A state of 1.0 (no scenes) loads.
        let old: Saved = serde_json::from_value(json!({"topology": {"inputs": [1], "key_inputs": [], "mes": [{"keyers": [], "dsks": []}], "super_sources": [], "media_players": []}})).unwrap();
        assert!(old.topology.unwrap().scenes.is_empty());
    }

    #[test]
    fn a_still_straight_on_a_key_a_layer_and_a_box() {
        use crate::engine::scenes::{LayerConfig, SceneConfig};
        use crate::media::{Still, StillInfo};
        let mut c = Control::new(&config());
        let info = StillInfo { name: "Bug".into(), width: 4, height: 2, alpha: true, bytes: 9, uploaded: 1 };
        c.set_still(2, Some(std::sync::Arc::new(Still { info, frame: vec![1u8; 8].into(), thumb: vec![].into() })));
        // A key on a still: no media player; its type Auto (the still's alpha).
        let mut k = c.settings[0].dsks[0].clone();
        assert_eq!(k.mode, scene::KeyMode::Auto);
        k.source = Some("still-3".into());
        c.set_keyer(1, 0, true, k).unwrap();
        let n = c.sources.len();
        assert_eq!(c.resolve("still-3"), Some(n + 2));
        assert_eq!(c.resolve("still-1"), None, "not uploaded: nothing drawn");
        let f = c.frame_all(0);
        assert_eq!(f.mes[0].dsks[0].1, Some(n + 2));
        assert!(f.stills[2].is_some());
        // A still number, not anything else.
        let mut bad = c.settings[0].dsks[0].clone();
        bad.source = Some("still-x".into());
        assert_eq!(c.set_keyer(1, 0, true, bad).unwrap_err().status, 400);
        // A layer and a SuperSource box too.
        let mut t = c.topology().clone();
        t.scenes = Ids(vec![1]);
        c.set_topology(t, false).unwrap();
        c.set_scene(0, SceneConfig { layers: vec![LayerConfig { source: Some("still-3".into()), ..Default::default() }], ..Default::default() }, false).unwrap();
        let mut ss = c.super_sources[0].clone();
        ss.boxes[0].source = Some("still-3".into());
        c.set_super_source(0, ss).unwrap();
        let f = c.frame_all(0);
        assert_eq!(f.scenes[0].layers[0].2, Some(n + 1 + 2), "a scene adds a source: the stills come after it");
        // On air, the still has no tally (it is no button), its key has.
        c.key_onair(1, 0, true, Some(true), true).unwrap();
        c.frame(0);
        assert_eq!(c.tally.len(), c.sources.len());
        // A topology change keeps the references to stills.
        let mut t = c.topology().clone();
        t.inputs = Ids(vec![1, 2]);
        c.set_topology(t, true).unwrap();
        assert_eq!(c.settings[0].dsks[0].source.as_deref(), Some("still-3"));
        assert_eq!(c.scenes[0].layers[0].source.as_deref(), Some("still-3"));
        // A deleted still: the key keeps it, nothing is drawn.
        c.set_still(2, None);
        assert_eq!(c.frame_all(0).mes[0].dsks[0].1, None);
        assert_eq!(c.settings[0].dsks[0].source.as_deref(), Some("still-3"));
    }

    #[test]
    fn media_players() {
        use crate::media::{Still, StillInfo};
        let mut c = Control::new(&config());
        assert_eq!(c.player_index("mp-2").unwrap_err().status, 404);
        assert_eq!(c.set_player(0, PlayerConfig { still: Some(MAX_NUMBER + 1) }).unwrap_err().status, 404);
        // A slot that is still empty: nothing shown.
        c.set_player(0, PlayerConfig { still: Some(2) }).unwrap();
        assert!(c.frame_all(0).players[0].is_none());
        let info = StillInfo { name: "Logo".into(), width: 4, height: 2, alpha: true, bytes: 9, uploaded: 1 };
        c.set_still(1, Some(std::sync::Arc::new(Still { info: info.clone(), frame: vec![1u8; 8].into(), thumb: vec![].into() })));
        assert_eq!(c.frame_all(0).players[0].as_ref().unwrap().info, info);
        assert_eq!(c.rename_still(1, " Bug ").unwrap().name, "Bug");
        assert_eq!(c.rename_still(0, "x").unwrap_err().status, 404);
        // Only what is in the pool, by its number.
        assert_eq!(c.media_json()["stills"], json!([{"index": 2, "still": {"name": "Bug", "width": 4, "height": 2, "alpha": true, "bytes": 9, "uploaded": 1}}]));
        assert_eq!(c.free_still(), 1);
        // A media player is a source for keyers, the buses and SuperSources.
        c.preview(1, Some("mp-1")).unwrap();
        let mut ss = c.super_sources[0].clone();
        ss.art.source = Some("mp-1".into());
        c.set_super_source(0, ss).unwrap();
        // Saved: what each player shows (the stills are kept on their own).
        let mut d = Control::new(&config());
        assert!(d.apply(&c.saved()).is_empty());
        assert_eq!(d.players[0].still, Some(2));
        // Deleted from the pool: the players that showed it show nothing.
        c.set_still(1, None);
        assert_eq!(c.players[0].still, None);
        assert_eq!(c.media_json()["stills"], json!([]));
    }

    #[test]
    fn any_key_player_or_input_is_taken_away_and_the_rest_keep_theirs() {
        let mut c = Control::new(&config());
        let mut t = c.topology().clone();
        t.mes[0].keyers = Ids::upto(3);
        t.media_players = Ids::upto(3);
        c.set_topology(t, false).unwrap();
        // Key 3 named and on air, player 3 on still 7.
        let mut k = c.settings[0].keyers[2].clone();
        k.label = "Bug".into();
        c.set_keyer(1, 2, false, k).unwrap();
        c.key_onair(1, 2, false, Some(true), true).unwrap();
        c.set_player(2, PlayerConfig { still: Some(7) }).unwrap();
        // Key 2, player 2 and input 2 go.
        let mut t = c.topology().clone();
        t.mes[0].keyers = Ids(vec![1, 3]);
        t.media_players = Ids(vec![1, 3]);
        t.inputs = Ids(vec![1, 3, 4]);
        c.set_topology(t, false).unwrap();
        let snap = c.snapshot();
        let keys: Vec<(&str, &str, bool)> = snap["mes"][0]["keyers"].as_array().unwrap().iter().map(|k| (k["id"].as_str().unwrap(), k["config"]["label"].as_str().unwrap(), k["on"].as_bool().unwrap())).collect();
        assert_eq!(keys, [("me-1-key-1", "Key 1", false), ("me-1-key-3", "Bug", true)]);
        assert_eq!(c.keyer_index(1, 3, false), Ok(1));
        assert_eq!(c.keyer_index(1, 2, false).unwrap_err().status, 404);
        assert_eq!(c.player_index("mp-3"), Ok(1));
        assert_eq!(c.players[1].still, Some(7));
        assert_eq!(c.sources.iter().find(|s| s.id == "in-3").map(|s| s.kind), Some(SourceKind::Input(1)));
        // A new key is number 4, after key 3; a key on air is not taken away.
        let mut t = c.topology().clone();
        t.mes[0].keyers = Ids(vec![1, 3, 4]);
        c.set_topology(t, false).unwrap();
        assert_eq!(c.snapshot()["mes"][0]["keyers"][2]["config"]["label"], "Key 4");
        let mut t = c.topology().clone();
        t.mes[0].keyers = Ids(vec![1, 4]);
        assert_eq!(c.set_topology(t, false).unwrap_err().status, 409);
        // Saved and restored with the gaps.
        // As at a start: the saved topology first, then the rest.
        let mut d = Control::with_topology(&config(), c.topology().clone());
        let w = d.apply(&c.saved());
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(d.topology().mes[0].keyers, Ids(vec![1, 3, 4]));
        assert_eq!(d.settings[0].keyers[1].label, "Bug");
    }

    #[test]
    fn stinger_takes_its_clip() {
        use crate::clips::{Clip, ClipInfo, Frames};
        let mut c = Control::new(&config());
        let sting = |clip: Option<usize>| TransitionSettings {
            kind: TransitionKind::Stinger,
            stinger: StingerSettings { clip },
            ..Default::default()
        };
        assert_eq!(c.set_transition(1, sting(None)).unwrap_err().status, 400);
        assert_eq!(c.set_transition(1, sting(Some(MAX_NUMBER + 1))).unwrap_err().status, 404);
        // An empty slot: no length yet.
        c.set_transition(1, sting(Some(2))).unwrap();
        assert_eq!(c.mes[0].spec.stinger.frames, 0);
        // A clip arrives: the stinger takes its length and cut.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.v210a");
        std::fs::write(&path, vec![0u8; 3 * 16]).unwrap();
        let info = ClipInfo { name: "Sting".into(), frames: 3, width: 8, height: 2, alpha: true, bytes: 1, uploaded: 1, cut_frame: 1, mix_frames: 0, sequence: None };
        let clip = Clip { info, frames: std::sync::Arc::new(Frames::open(&path, 16).unwrap()), thumb: vec![].into(), strip: vec![].into() };
        c.set_clip(1, Some(std::sync::Arc::new(clip)));
        assert_eq!(c.mes[0].spec.stinger, StingerSpec { clip: 1, frames: 3, cut_frame: 1, mix_frames: 0 });
        assert_eq!(c.edit_clip(1, None, Some(3), None).unwrap_err().status, 400);
        assert_eq!(c.edit_clip(1, None, Some(2), Some(2)).unwrap_err().status, 400);
        c.edit_clip(1, Some("Logo sting"), Some(2), Some(1)).unwrap();
        assert_eq!(c.mes[0].spec.stinger.cut_frame, 2);
        assert_eq!(c.media_json()["clips"][0]["index"], 2);
        assert_eq!(c.media_json()["clips"][0]["clip"]["name"], "Logo sting");
        // Saved with the ME: the clip is found again.
        let mut d = Control::new(&config());
        assert!(d.apply(&c.saved()).is_empty());
        assert_eq!(d.settings[0].transition.stinger.clip, Some(2));
        // Deleted: the stinger has no clip (a mix now), the pool is empty again.
        c.set_clip(1, None);
        assert_eq!(c.mes[0].spec.stinger.frames, 0);
        assert_eq!(c.settings[0].transition.stinger.clip, None);
        assert_eq!(c.settings[0].transition.kind, TransitionKind::Mix);
        assert_eq!(c.media_json()["clips"], json!([]));
        assert_eq!(c.free_clip(), 1);
    }
}
