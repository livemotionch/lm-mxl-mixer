//! Scenes: sources of their own (`scene-<n>`) made of layers, bottom up,
//! each one source keyed with its alpha (or luma, or opaque) in a box, at
//! an opacity, on or off. Every scene is also an output of the mixer
//! (`VM Scene <n> Video`): drawn every frame, so the multiview, an encoder
//! or another function can take it without anything set up.
//!
//! (Not to be confused with [`crate::engine::scene`]: an ME's frame as
//! layers.)
//!
//! A layer turned on or off fades over its `rate_ms` (0: a cut); a change of
//! its box or crop moves it there over the same time, eased. Layers keep a
//! number (`id`) of their own, so a reordered or changed list fades and
//! moves the right ones; a layer taken away fades out.
//!
//! 2.0: a layer shows a fixed source or one of the scene's **slots**
//! (`slot`: what the scene has there, kept when another layout is loaded).
//! A **layout** ([`Layout`], kept by the mixer for every scene) is a list of
//! layers, each with a slot or a fixed source; loaded onto a scene, the
//! layers of the same slot (or fixed source) move to their new place, the
//! others fade in or out. SuperSources are scenes now ([`crate::migrate`]).

use serde::{Deserialize, Serialize};

use crate::compositor::config::{
    BorderPosition, CompositionLayer, LayerBorder, LayerCrop, LayerFit,
};
use crate::compositor::kernels10::KeyShape;
use crate::compositor::mixer10::{Layer, SourceInfo};
use crate::compositor::render10::Keying;
use crate::engine::scene::{Border, Crop};

/// Most layers a scene takes (a guard, not a limit of the renderer).
pub const MAX_LAYERS: usize = 32;
/// Most slots a scene has.
pub const MAX_SLOTS: usize = 16;
/// Most layouts the mixer keeps.
pub const MAX_LAYOUTS: usize = 64;

/// Where a layer is: what moves.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Geometry {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub crop: Crop,
}

impl Geometry {
    pub(crate) fn lerp(a: &Geometry, b: &Geometry, t: f64) -> Geometry {
        let l = |x: f64, y: f64| x + (y - x) * t;
        Geometry {
            x: l(a.x, b.x),
            y: l(a.y, b.y),
            w: l(a.w, b.w),
            h: l(a.h, b.h),
            crop: Crop {
                left: l(a.crop.left, b.crop.left),
                right: l(a.crop.right, b.crop.right),
                top: l(a.crop.top, b.crop.top),
                bottom: l(a.crop.bottom, b.crop.bottom),
            },
        }
    }
}

/// How a layer is keyed over what is under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LayerKey {
    /// The source's own alpha: a still or clip with transparency, a fill +
    /// key input. A source without one is opaque.
    #[default]
    Alpha,
    /// The source's luma: transparent below `clip`, opaque `soft` above
    Luma,
    /// Opaque
    None,
}

/// One layer of a scene or a layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerConfig {
    /// The layer's own number in its scene (given by the mixer; kept when
    /// the list is reordered)
    pub id: u32,
    /// A label ("Guest", "Frame")
    pub name: String,
    /// A fixed source: an input, a still, a media player or another scene;
    /// none: nothing (or the slot's)
    pub source: Option<String>,
    /// 1-based: the layer shows what the scene has in this slot (`source`
    /// is not used)
    pub slot: Option<u32>,
    pub on: bool,
    pub key: LayerKey,
    /// Alpha: lifts the key's start. Luma: where the key starts.
    pub clip: f32,
    /// Luma: the soft edge
    pub soft: f32,
    /// Alpha: steepness (≥ 1)
    pub gain: f32,
    pub invert: bool,
    /// 0–1
    pub opacity: f64,
    /// Left and top edge, width and height, fractions of the canvas
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// Of the source, fractions
    pub crop: Crop,
    /// `letterbox`: the (cropped) picture keeps its shape inside the box;
    /// `stretch`: it fills the box
    pub fit: LayerFit,
    pub border: Border,
    /// On and off fade, and a box change moves, over this time (ms; 0: at once)
    pub rate_ms: u32,
}

impl Default for LayerConfig {
    /// Full frame, keyed with its alpha, on, a half-second fade.
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            source: None,
            slot: None,
            on: true,
            key: LayerKey::Alpha,
            clip: 0.0,
            soft: 0.1,
            gain: 1.0,
            invert: false,
            opacity: 1.0,
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
            crop: Crop::default(),
            fit: LayerFit::Letterbox,
            border: Border::default(),
            rate_ms: 500,
        }
    }
}

impl LayerConfig {
    pub fn geometry(&self) -> Geometry {
        Geometry {
            x: self.x,
            y: self.y,
            w: self.w,
            h: self.h,
            crop: self.crop,
        }
    }

    /// How it is keyed over `source` (`has_key`: the source has a key plane).
    fn keying(&self, has_key: bool) -> Keying {
        match self.key {
            LayerKey::Alpha if has_key => {
                Keying::Linear(KeyShape::linear(self.clip, self.gain, self.invert))
            }
            LayerKey::Alpha | LayerKey::None => Keying::None,
            LayerKey::Luma => Keying::Luma(KeyShape::luma(self.clip, self.soft, self.invert)),
        }
    }

    /// The same layer, its number left out (what a layout compares).
    fn unnumbered(&self) -> LayerConfig {
        LayerConfig {
            id: 0,
            ..self.clone()
        }
    }
}

/// A scene's settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneConfig {
    /// `#RRGGBB`: under every layer
    pub background: String,
    /// Bottom first
    pub layers: Vec<LayerConfig>,
    /// What each slot shows (slot 1 first); kept when a layout is loaded
    pub slots: Vec<Option<String>>,
    /// The layout last loaded or saved; none: none. The layers may have
    /// been changed since ([`Layout::matches`]).
    pub layout: Option<String>,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self {
            background: "#000000".into(),
            layers: Vec::new(),
            slots: Vec::new(),
            layout: None,
        }
    }
}

impl SceneConfig {
    /// Give the layers without a number (0) or with one taken twice the
    /// next free numbers.
    pub fn number_layers(&mut self) {
        let next = self.layers.iter().map(|l| l.id).max().unwrap_or(0) + 1;
        self.number_layers_from(next);
    }

    /// As [`SceneConfig::number_layers`], new numbers from `next` on.
    pub fn number_layers_from(&mut self, mut next: u32) {
        let mut seen: Vec<u32> = Vec::new();
        next = next.max(self.layers.iter().map(|l| l.id).max().unwrap_or(0) + 1);
        for l in &mut self.layers {
            if l.id == 0 || seen.contains(&l.id) {
                l.id = next;
                next += 1;
            }
            seen.push(l.id);
        }
    }

    /// What layer `l` shows: its slot's source, or its own.
    pub fn source_of<'a>(&'a self, l: &'a LayerConfig) -> Option<&'a str> {
        match l.slot {
            Some(n) => self.slots.get((n as usize).checked_sub(1)?)?.as_deref(),
            None => l.source.as_deref(),
        }
    }

    /// Slots grown (with nothing) to the highest a layer uses.
    pub fn grow_slots(&mut self) {
        let top = self.layers.iter().filter_map(|l| l.slot).max().unwrap_or(0) as usize;
        if self.slots.len() < top {
            self.slots.resize(top, None);
        }
    }

    /// Every source id it shows or may show (fixed sources and slots).
    pub fn source_ids(&self) -> impl Iterator<Item = &str> {
        self.layers
            .iter()
            .filter_map(|l| l.source.as_deref())
            .chain(self.slots.iter().filter_map(|s| s.as_deref()))
    }
}

/// A layout: layers (each with a slot or a fixed source) a scene takes,
/// kept by the mixer for every scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Layout {
    pub id: String,
    pub name: String,
    /// The scene's background when loaded; none: the scene keeps its own
    pub background: Option<String>,
    /// Bottom first; numbers are not used
    pub layers: Vec<LayerConfig>,
}

impl Layout {
    /// A scene's layers and background as layout `id`.
    pub fn of(id: &str, name: &str, scene: &SceneConfig) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            background: Some(scene.background.clone()),
            layers: scene.layers.iter().map(LayerConfig::unnumbered).collect(),
        }
    }

    /// `scene` in this layout: its layers become the layout's, those of the
    /// same slot (or fixed source) keeping the number of the scene's (so
    /// they move), the others new numbers (after any the scene had: a
    /// layer taken away fades out by its own); slots kept, grown.
    pub fn apply(&self, scene: &SceneConfig) -> SceneConfig {
        let mut taken: Vec<u32> = Vec::new();
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let same = scene.layers.iter().find(|s| {
                    !taken.contains(&s.id)
                        && match l.slot {
                            Some(n) => s.slot == Some(n),
                            None => s.slot.is_none() && l.source.is_some() && s.source == l.source,
                        }
                });
                let id = same.map_or(0, |s| s.id);
                if id != 0 {
                    taken.push(id);
                }
                LayerConfig { id, ..l.clone() }
            })
            .collect();
        let mut out = SceneConfig {
            background: self
                .background
                .clone()
                .unwrap_or_else(|| scene.background.clone()),
            layers,
            slots: scene.slots.clone(),
            layout: Some(self.id.clone()),
        };
        out.number_layers_from(scene.layers.iter().map(|l| l.id).max().unwrap_or(0) + 1);
        out.grow_slots();
        out
    }

    /// Whether `scene`'s layers are this layout's (numbers left out; the
    /// background too when the layout has one).
    pub fn matches(&self, scene: &SceneConfig) -> bool {
        self.layers.len() == scene.layers.len()
            && self
                .layers
                .iter()
                .zip(&scene.layers)
                .all(|(a, b)| a.unnumbered() == b.unnumbered())
            && self
                .background
                .as_ref()
                .is_none_or(|bg| bg.eq_ignore_ascii_case(&scene.background))
    }

    /// The layouts a mixer starts with (those of the SuperSource and a full
    /// frame). A gap of 2 % around the boxes.
    pub fn presets() -> Vec<Layout> {
        let none = Crop::default();
        let half = Crop {
            left: 0.25,
            right: 0.25,
            top: 0.0,
            bottom: 0.0,
        };
        let g = |slot: u32, x: f64, y: f64, w: f64, h: f64, crop: Crop| LayerConfig {
            slot: Some(slot),
            key: LayerKey::None,
            x,
            y,
            w,
            h,
            crop,
            ..Default::default()
        };
        let l = |id: &str, name: &str, layers: Vec<LayerConfig>| Layout {
            id: id.into(),
            name: name.into(),
            background: None,
            layers,
        };
        vec![
            l("full", "Full", vec![g(1, 0.0, 0.0, 1.0, 1.0, none)]),
            l(
                "side",
                "2-up",
                vec![
                    g(1, 0.02, 0.265, 0.47, 0.47, none),
                    g(2, 0.51, 0.265, 0.47, 0.47, none),
                ],
            ),
            l(
                "side-crop",
                "2-up tall",
                vec![
                    g(1, 0.01, 0.02, 0.48, 0.96, half),
                    g(2, 0.51, 0.02, 0.48, 0.96, half),
                ],
            ),
            l(
                "three",
                "3-up",
                vec![
                    g(1, 0.02, 0.02, 0.47, 0.47, none),
                    g(2, 0.51, 0.02, 0.47, 0.47, none),
                    g(3, 0.265, 0.51, 0.47, 0.47, none),
                ],
            ),
            l(
                "quad",
                "Quad",
                vec![
                    g(1, 0.02, 0.02, 0.47, 0.47, none),
                    g(2, 0.51, 0.02, 0.47, 0.47, none),
                    g(3, 0.02, 0.51, 0.47, 0.47, none),
                    g(4, 0.51, 0.51, 0.47, 0.47, none),
                ],
            ),
            l(
                "big",
                "1 + 2",
                vec![
                    g(1, 0.02, 0.15, 0.66, 0.66, none),
                    g(2, 0.7, 0.15, 0.28, 0.32, none),
                    g(3, 0.7, 0.49, 0.28, 0.32, none),
                ],
            ),
            l(
                "pip",
                "PiP",
                vec![
                    g(1, 0.0, 0.0, 1.0, 1.0, none),
                    g(2, 0.66, 0.62, 0.3, 0.3, none),
                ],
            ),
        ]
    }
}

fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A ramp of one value from `from` to the target over a time; its start is
/// the first frame after the change.
#[derive(Debug, Clone, Copy)]
struct Ramp<T> {
    from: T,
    start: Option<u64>,
    duration_ns: u64,
}

impl<T: Copy> Ramp<T> {
    fn new(from: T, rate_ms: u32) -> Self {
        Self {
            from,
            start: None,
            duration_ns: rate_ms as u64 * 1_000_000,
        }
    }

    /// Progress at `time` (0–1, eased for geometry by the caller).
    fn progress(&mut self, time: u64) -> f64 {
        let start = *self.start.get_or_insert(time);
        if self.duration_ns == 0 {
            1.0
        } else {
            (time.saturating_sub(start) as f64 / self.duration_ns as f64).min(1.0)
        }
    }
}

/// One layer's runtime: how far it is faded in and where it is drawn.
#[derive(Debug, Clone)]
struct LayerRt {
    id: u32,
    level: f64,
    fade: Option<Ramp<f64>>,
    drawn: Geometry,
    moving: Option<Ramp<Geometry>>,
}

impl LayerRt {
    fn new(l: &LayerConfig) -> Self {
        Self {
            id: l.id,
            level: if l.on { 1.0 } else { 0.0 },
            fade: None,
            drawn: l.geometry(),
            moving: None,
        }
    }

    /// Fade towards `target` at `time`; returns whether it still fades.
    fn fade_to(&mut self, target: f64, time: u64) -> bool {
        if let Some(f) = self.fade.as_mut() {
            let t = f.progress(time);
            self.level = f.from + (target - f.from) * t;
            if t >= 1.0 {
                self.fade = None;
                self.level = target;
                false
            } else {
                true
            }
        } else {
            self.level = target;
            false
        }
    }
}

/// A layer taken away, fading out: what it was and what it showed.
#[derive(Debug, Clone)]
struct Leaving {
    cfg: LayerConfig,
    source: Option<String>,
    rt: LayerRt,
}

/// A scene's runtime: its layers' levels and geometry now, and the layers
/// fading out.
#[derive(Debug, Clone, Default)]
pub struct SceneRuntime {
    layers: Vec<LayerRt>,
    leaving: Vec<Leaving>,
}

impl SceneRuntime {
    pub fn new(cfg: &SceneConfig) -> Self {
        Self {
            layers: cfg.layers.iter().map(LayerRt::new).collect(),
            leaving: Vec::new(),
        }
    }

    /// The settings changed from `old` to `new`: a layer turned on or off
    /// fades, one whose box changed moves (over its rate; `animate` false:
    /// at once). A new layer is there at once (faded in when it is on and
    /// animated); a removed one fades out when animated, else goes.
    pub fn changed(&mut self, old_cfg: &SceneConfig, new: &SceneConfig, animate: bool) {
        let old = std::mem::take(&mut self.layers);
        if animate {
            for (r, l) in old.iter().zip(&old_cfg.layers) {
                if r.id != l.id
                    || new.layers.iter().any(|n| n.id == r.id)
                    || r.level <= 0.0
                    || l.rate_ms == 0
                {
                    continue;
                }
                let mut rt = r.clone();
                rt.fade = Some(Ramp::new(rt.level, l.rate_ms));
                rt.moving = None;
                self.leaving.push(Leaving {
                    cfg: LayerConfig {
                        on: false,
                        ..l.clone()
                    },
                    source: old_cfg.source_of(l).map(str::to_string),
                    rt,
                });
            }
        } else {
            self.leaving.clear();
        }
        for l in &new.layers {
            let target_level = if l.on { 1.0 } else { 0.0 };
            let target = l.geometry();
            let rate = if animate { l.rate_ms } else { 0 };
            let rt = match old.iter().find(|r| r.id == l.id) {
                Some(r) => {
                    let mut r = r.clone();
                    if r.fade.is_some() || r.level != target_level {
                        r.fade = (rate > 0).then(|| Ramp::new(r.level, rate));
                        if r.fade.is_none() {
                            r.level = target_level;
                        }
                    }
                    if r.drawn != target || r.moving.is_some() {
                        r.moving = (rate > 0).then(|| Ramp::new(r.drawn, rate));
                        if r.moving.is_none() {
                            r.drawn = target;
                        }
                    }
                    r
                }
                None => {
                    let mut r = LayerRt::new(l);
                    if l.on && rate > 0 {
                        r.level = 0.0;
                        r.fade = Some(Ramp::new(0.0, rate));
                    }
                    r
                }
            };
            self.layers.push(rt);
        }
    }

    /// Levels and geometry at `time` (TAI ns); returns whether anything
    /// still fades or moves.
    pub fn advance(&mut self, cfg: &SceneConfig, time: u64) -> bool {
        let mut busy = false;
        for (rt, l) in self.layers.iter_mut().zip(&cfg.layers) {
            busy |= rt.fade_to(if l.on { 1.0 } else { 0.0 }, time);
            let target = l.geometry();
            if let Some(m) = rt.moving.as_mut() {
                let t = m.progress(time);
                rt.drawn = Geometry::lerp(&m.from, &target, ease(t));
                if t >= 1.0 {
                    rt.moving = None;
                    rt.drawn = target;
                } else {
                    busy = true;
                }
            } else {
                rt.drawn = target;
            }
        }
        self.leaving.retain_mut(|g| g.rt.fade_to(0.0, time));
        busy || !self.leaving.is_empty()
    }

    /// Whether a layer fades or moves.
    pub fn busy(&self) -> bool {
        !self.leaving.is_empty()
            || self
                .layers
                .iter()
                .any(|l| l.fade.is_some() || l.moving.is_some())
    }

    /// The level of layer `k` (0–1).
    pub fn level(&self, k: usize) -> f64 {
        self.layers.get(k).map_or(0.0, |l| l.level)
    }
}

/// One layer of a scene for a frame.
#[derive(Debug, Clone)]
pub struct FrameLayer {
    pub cfg: LayerConfig,
    pub level: f64,
    pub geometry: Geometry,
    /// Its source's index
    pub source: Option<usize>,
}

/// One scene for a frame: its background and its layers (those fading out
/// first, over the background), each with its level, geometry and source
/// index.
#[derive(Debug, Clone)]
pub struct SceneFrame {
    pub background: String,
    pub layers: Vec<FrameLayer>,
}

impl SceneFrame {
    pub fn of(cfg: &SceneConfig, rt: &SceneRuntime, index: impl Fn(&str) -> Option<usize>) -> Self {
        let leaving = rt.leaving.iter().map(|g| FrameLayer {
            cfg: g.cfg.clone(),
            level: g.rt.level,
            geometry: g.rt.drawn,
            source: g.source.as_deref().and_then(&index),
        });
        let layers = cfg.layers.iter().enumerate().map(|(k, l)| {
            let (level, geometry) = rt
                .layers
                .get(k)
                .filter(|r| r.id == l.id)
                .map_or((if l.on { 1.0 } else { 0.0 }, l.geometry()), |r| {
                    (r.level, r.drawn)
                });
            FrameLayer {
                cfg: l.clone(),
                level,
                geometry,
                source: cfg.source_of(l).and_then(&index),
            }
        });
        Self {
            background: cfg.background.clone(),
            layers: leaving
                .collect::<Vec<_>>()
                .into_iter()
                .chain(layers)
                .collect(),
        }
    }

    /// The sources it shows (layers that are visible).
    pub fn sources(&self, out: &mut Vec<usize>) {
        for l in &self.layers {
            let Some(s) = l.source else { continue };
            if l.level * l.cfg.opacity > 0.0 && !out.contains(&s) {
                out.push(s);
            }
        }
    }

    /// Compositor layers, bottom first.
    pub fn layers<S: SourceInfo>(&self, frames: &dyn Fn(usize) -> Option<S>) -> Vec<Layer<S>> {
        let mut out = Vec::with_capacity(self.layers.len() + 1);
        let bg = crate::compositor::config::parse_color(&self.background).unwrap_or(0xFF00_0000);
        out.push(Layer::color(bg | 0xFF00_0000, 1.0));
        for fl in &self.layers {
            let (l, g) = (&fl.cfg, &fl.geometry);
            let alpha = (fl.level * l.opacity).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }
            let Some(src) = fl.source.and_then(frames) else {
                continue;
            };
            let mut layer = CompositionLayer {
                x: g.x,
                y: g.y,
                w: g.w.max(0.01),
                h: g.h.max(0.01),
                fit: l.fit,
                crop: LayerCrop {
                    left: g.crop.left,
                    right: g.crop.right,
                    top: g.crop.top,
                    bottom: g.crop.bottom,
                },
                alpha,
                ..Default::default()
            };
            if l.border.width > 0 {
                layer.border = LayerBorder {
                    width: l.border.width,
                    color: l.border.color.clone(),
                    position: BorderPosition::Outside,
                };
            }
            let keying = l.keying(src.has_key());
            out.push(Layer {
                source: Some(src),
                layer,
                fill: None,
                clip: None,
                keying,
                mask: None,
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compositor::kernels10::BLACK10;
    use crate::compositor::mixer10::Mixer10;
    use crate::compositor::render10::Source10;
    use crate::compositor::v210;

    const W: usize = 96;
    const H: usize = 54;

    fn layer(id: u32, source: &str) -> LayerConfig {
        LayerConfig {
            id,
            source: Some(source.into()),
            ..Default::default()
        }
    }

    #[test]
    fn numbers_layers() {
        let mut c = SceneConfig {
            layers: vec![layer(0, "a"), layer(3, "b"), layer(3, "c"), layer(0, "d")],
            ..Default::default()
        };
        c.number_layers();
        let ids: Vec<u32> = c.layers.iter().map(|l| l.id).collect();
        assert_eq!(ids, vec![4, 3, 5, 6]);
    }

    #[test]
    fn a_layer_fades_on_and_off_over_its_rate() {
        let mut c = SceneConfig {
            layers: vec![LayerConfig {
                on: false,
                rate_ms: 1000,
                ..layer(1, "a")
            }],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&c);
        assert_eq!(rt.level(0), 0.0);
        c.layers[0].on = true;
        rt.changed(&c, &c, true);
        assert!(rt.advance(&c, 1_000_000_000));
        assert_eq!(rt.level(0), 0.0, "the first frame starts where it was");
        assert!(rt.advance(&c, 1_500_000_000));
        assert!((rt.level(0) - 0.5).abs() < 1e-9);
        assert!(!rt.advance(&c, 2_000_000_000));
        assert_eq!(rt.level(0), 1.0);
        // Without animation: a cut.
        c.layers[0].on = false;
        rt.changed(&c, &c, false);
        assert!(!rt.advance(&c, 2_100_000_000));
        assert_eq!(rt.level(0), 0.0);
    }

    #[test]
    fn a_reordered_layer_keeps_its_state() {
        let mut c = SceneConfig {
            layers: vec![
                LayerConfig {
                    rate_ms: 0,
                    ..layer(1, "a")
                },
                LayerConfig {
                    rate_ms: 1000,
                    ..layer(2, "b")
                },
            ],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&c);
        c.layers[1].on = false;
        rt.changed(&c, &c, true);
        rt.advance(&c, 0);
        rt.advance(&c, 500_000_000);
        assert!((rt.level(1) - 0.5).abs() < 1e-9);
        // Swapped: the fading one (id 2) is now first, still half way.
        c.layers.swap(0, 1);
        rt.changed(&c, &c, true);
        assert!((rt.level(0) - 0.5).abs() < 1e-9);
        assert_eq!(rt.level(1), 1.0);
    }

    #[test]
    fn a_box_change_moves() {
        let mut c = SceneConfig {
            layers: vec![LayerConfig {
                rate_ms: 1000,
                ..layer(1, "a")
            }],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&c);
        c.layers[0].x = 0.5;
        rt.changed(&c, &c, true);
        rt.advance(&c, 0);
        assert_eq!(SceneFrame::of(&c, &rt, |_| None).layers[0].geometry.x, 0.0);
        rt.advance(&c, 500_000_000);
        assert!((SceneFrame::of(&c, &rt, |_| None).layers[0].geometry.x - 0.25).abs() < 1e-9);
        assert!(!rt.advance(&c, 1_000_000_000));
        assert_eq!(SceneFrame::of(&c, &rt, |_| None).layers[0].geometry.x, 0.5);
    }

    #[test]
    fn sources_are_the_visible_layers() {
        let c = SceneConfig {
            layers: vec![
                layer(1, "a"),
                LayerConfig {
                    on: false,
                    ..layer(2, "b")
                },
                LayerConfig {
                    opacity: 0.0,
                    ..layer(3, "c")
                },
                layer(4, "d"),
            ],
            ..Default::default()
        };
        let rt = SceneRuntime::new(&c);
        let f = SceneFrame::of(&c, &rt, |s| Some(s.as_bytes()[0] as usize));
        let mut s = Vec::new();
        f.sources(&mut s);
        assert_eq!(s, vec![b'a' as usize, b'd' as usize]);
    }

    fn slot(id: u32, n: u32, x: f64) -> LayerConfig {
        LayerConfig {
            id,
            slot: Some(n),
            x,
            w: 0.5,
            ..Default::default()
        }
    }

    #[test]
    fn a_slot_layer_shows_the_scenes_slot() {
        let c = SceneConfig {
            layers: vec![slot(1, 2, 0.0), layer(2, "logo"), slot(3, 5, 0.0)],
            slots: vec![Some("in-1".into()), Some("in-2".into())],
            ..Default::default()
        };
        assert_eq!(c.source_of(&c.layers[0]), Some("in-2"));
        assert_eq!(c.source_of(&c.layers[1]), Some("logo"));
        assert_eq!(
            c.source_of(&c.layers[2]),
            None,
            "a slot it has not: nothing"
        );
        let mut g = c.clone();
        g.grow_slots();
        assert_eq!(g.slots.len(), 5);
        let rt = SceneRuntime::new(&c);
        let f = SceneFrame::of(&c, &rt, |s| Some(s.len()));
        assert_eq!(
            f.layers.iter().map(|l| l.source).collect::<Vec<_>>(),
            vec![Some(4), Some(4), None]
        );
    }

    #[test]
    fn a_layout_keeps_the_slots_and_moves_their_layers() {
        let presets = Layout::presets();
        let side = presets.iter().find(|l| l.id == "side").unwrap();
        let three = presets.iter().find(|l| l.id == "three").unwrap();
        let mut scene = SceneConfig {
            layers: vec![layer(7, "frame")],
            slots: vec![Some("in-1".into()), Some("in-2".into())],
            ..Default::default()
        };
        scene = side.apply(&scene);
        assert_eq!(scene.layout.as_deref(), Some("side"));
        assert_eq!(
            scene.layers.iter().map(|l| l.id).collect::<Vec<_>>(),
            vec![8, 9],
            "new numbers after the scene's"
        );
        assert!(side.matches(&scene));
        let s3 = three.apply(&scene);
        assert_eq!(
            s3.layers.iter().map(|l| l.id).collect::<Vec<_>>(),
            vec![8, 9, 10],
            "slots 1 and 2 keep their layers"
        );
        assert_eq!(
            s3.slots,
            vec![Some("in-1".into()), Some("in-2".into()), None],
            "slots kept, grown"
        );
        assert_eq!(s3.source_of(&s3.layers[1]), Some("in-2"));
        assert!(three.matches(&s3) && !side.matches(&s3));
        let mut moved = s3.clone();
        moved.layers[0].x = 0.3;
        assert!(!three.matches(&moved));
        // Saved as a layout: no numbers, the background.
        let l = Layout::of("mine", "Mine", &moved);
        assert!(l.layers.iter().all(|x| x.id == 0));
        assert!(l.matches(&moved));
        // A fixed source keeps its layer too.
        let with_logo = Layout {
            layers: vec![slot(0, 1, 0.0), layer(0, "frame")],
            ..Default::default()
        };
        let s = with_logo.apply(&SceneConfig {
            layers: vec![layer(3, "frame"), slot(4, 1, 0.5)],
            ..Default::default()
        });
        assert_eq!(
            s.layers.iter().map(|l| l.id).collect::<Vec<_>>(),
            vec![4, 3]
        );
    }

    #[test]
    fn a_layer_taken_away_fades_out() {
        let old = SceneConfig {
            layers: vec![
                layer(1, "a"),
                LayerConfig {
                    rate_ms: 1000,
                    ..layer(2, "b")
                },
            ],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&old);
        let new = SceneConfig {
            layers: vec![layer(1, "a")],
            ..Default::default()
        };
        rt.changed(&old, &new, true);
        assert!(rt.advance(&new, 0));
        rt.advance(&new, 500_000_000);
        let f = SceneFrame::of(&new, &rt, |s| Some(s.len()));
        assert_eq!(f.layers.len(), 2, "the leaving one first, under the others");
        assert_eq!(f.layers[0].cfg.source.as_deref(), Some("b"));
        assert!((f.layers[0].level - 0.5).abs() < 1e-9);
        assert!(!rt.advance(&new, 1_000_000_000));
        assert_eq!(SceneFrame::of(&new, &rt, |_| None).layers.len(), 1);
        // Not animated: gone at once.
        let mut rt = SceneRuntime::new(&old);
        rt.changed(&old, &new, false);
        assert_eq!(SceneFrame::of(&new, &rt, |_| None).layers.len(), 1);
    }

    /// A v210a frame: fill `y` everywhere, key opaque in the left half.
    fn graphic(y: u16) -> Vec<u8> {
        let stride = v210::line_bytes(W);
        let fill = v210::frame_bytes(W, H, false);
        let mut f = vec![0u8; v210::frame_bytes(W, H, true)];
        for row in 0..H {
            v210::fill(
                &mut f[row * stride..(row + 1) * stride],
                0,
                2 * W,
                [y, 512, 512],
            );
        }
        // The key plane: one sample per pixel (64 transparent, 940 opaque).
        let kstride = v210::key_line_bytes(W);
        let keys: Vec<u16> = (0..W).map(|x| if x < W / 2 { 940 } else { 64 }).collect();
        for row in 0..H {
            v210::pack(
                &mut f[fill + row * kstride..fill + (row + 1) * kstride],
                0,
                &keys,
            );
        }
        f
    }

    fn luma(out: &[u8], x: usize, y: usize) -> u16 {
        let stride = v210::line_bytes(W);
        v210::sample(&out[y * stride..(y + 1) * stride], 2 * x + 1)
    }

    #[test]
    fn a_graphic_keys_with_its_alpha_over_the_layer_under_it() {
        let stride = v210::line_bytes(W);
        let mut camera = vec![0u8; v210::frame_bytes(W, H, false)];
        for row in 0..H {
            v210::fill(
                &mut camera[row * stride..(row + 1) * stride],
                0,
                2 * W,
                [500, 512, 512],
            );
        }
        // A dark graphic (a luma key at 0.5 would cut it out): alpha keeps it.
        let g = graphic(200);
        let c = SceneConfig {
            layers: vec![
                LayerConfig {
                    fit: LayerFit::Stretch,
                    ..layer(1, "cam")
                },
                LayerConfig {
                    fit: LayerFit::Stretch,
                    ..layer(2, "gfx")
                },
            ],
            ..Default::default()
        };
        let rt = SceneRuntime::new(&c);
        let f = SceneFrame::of(&c, &rt, |s| Some(if s == "cam" { 0 } else { 1 }));
        let src = |i: usize| {
            if i == 0 {
                Source10::new(&camera, W, H, false)
            } else {
                Source10::new(&g, W, H, true)
            }
        };
        let layers = f.layers(&src);
        let mut out = vec![0u8; v210::frame_bytes(W, H, false)];
        Mixer10::new().draw(&mut out, W, H, &layers, Some(BLACK10), None, 1.0);
        assert_eq!(
            luma(&out, 10, 20),
            200,
            "the graphic where its key is opaque"
        );
        assert_eq!(
            luma(&out, 80, 20),
            500,
            "the camera where it is transparent"
        );
    }

    #[test]
    fn opacity_and_level_mix_the_layer() {
        let stride = v210::line_bytes(W);
        let mut white = vec![0u8; v210::frame_bytes(W, H, false)];
        for row in 0..H {
            v210::fill(
                &mut white[row * stride..(row + 1) * stride],
                0,
                2 * W,
                [940, 512, 512],
            );
        }
        let c = SceneConfig {
            layers: vec![LayerConfig {
                fit: LayerFit::Stretch,
                opacity: 0.5,
                ..layer(1, "w")
            }],
            ..Default::default()
        };
        let rt = SceneRuntime::new(&c);
        let f = SceneFrame::of(&c, &rt, |_| Some(0));
        let src = |_: usize| Source10::new(&white, W, H, false);
        let mut out = vec![0u8; v210::frame_bytes(W, H, false)];
        Mixer10::new().draw(&mut out, W, H, &f.layers(&src), Some(BLACK10), None, 1.0);
        let y = luma(&out, 40, 20) as i32;
        assert!((y - 502).abs() <= 2, "half of white over black: {y}");
    }
}
