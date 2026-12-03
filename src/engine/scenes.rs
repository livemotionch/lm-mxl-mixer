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
//! moves the right ones.

use serde::{Deserialize, Serialize};

use crate::compositor::config::{BorderPosition, CompositionLayer, LayerBorder, LayerCrop, LayerFit};
use crate::compositor::kernels10::KeyShape;
use crate::compositor::mixer10::Layer10;
use crate::compositor::render10::{Keying, Source10};
use crate::engine::scene::{Border, Crop};
use crate::engine::supersource::Geometry;

/// Most layers a scene takes (a guard, not a limit of the renderer).
pub const MAX_LAYERS: usize = 32;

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

/// One layer of a scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerConfig {
    /// The layer's own number in its scene (given by the mixer; kept when
    /// the list is reordered)
    pub id: u32,
    /// An input, key input or media player; none: nothing
    pub source: Option<String>,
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
            source: None,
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
            LayerKey::Alpha if has_key => Keying::Linear(KeyShape::linear(self.clip, self.gain, self.invert)),
            LayerKey::Alpha | LayerKey::None => Keying::None,
            LayerKey::Luma => Keying::Luma(KeyShape::luma(self.clip, self.soft, self.invert)),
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
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self {
            background: "#000000".into(),
            layers: Vec::new(),
        }
    }
}

impl SceneConfig {
    /// Give the layers without a number (0) or with one taken twice the
    /// next free numbers.
    pub fn number_layers(&mut self) {
        let mut seen: Vec<u32> = Vec::new();
        let mut next = self.layers.iter().map(|l| l.id).max().unwrap_or(0) + 1;
        for l in &mut self.layers {
            if l.id == 0 || seen.contains(&l.id) {
                l.id = next;
                next += 1;
            }
            seen.push(l.id);
        }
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
}

/// A scene's runtime: its layers' levels and geometry now.
#[derive(Debug, Clone, Default)]
pub struct SceneRuntime {
    layers: Vec<LayerRt>,
}

impl SceneRuntime {
    pub fn new(cfg: &SceneConfig) -> Self {
        Self {
            layers: cfg.layers.iter().map(LayerRt::new).collect(),
        }
    }

    /// The settings changed to `new`: a layer turned on or off fades, one
    /// whose box changed moves (over its rate; `animate` false: at once).
    /// A new layer is there at once (faded in when it is on and animated);
    /// a removed one goes at once.
    pub fn changed(&mut self, new: &SceneConfig, animate: bool) {
        let old = std::mem::take(&mut self.layers);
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
            let target_level = if l.on { 1.0 } else { 0.0 };
            if let Some(f) = rt.fade.as_mut() {
                let t = f.progress(time);
                rt.level = f.from + (target_level - f.from) * t;
                if t >= 1.0 {
                    rt.fade = None;
                    rt.level = target_level;
                } else {
                    busy = true;
                }
            } else {
                rt.level = target_level;
            }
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
        busy
    }

    /// Whether a layer fades or moves.
    pub fn busy(&self) -> bool {
        self.layers.iter().any(|l| l.fade.is_some() || l.moving.is_some())
    }

    /// The level of layer `k` (0–1).
    pub fn level(&self, k: usize) -> f64 {
        self.layers.get(k).map_or(0.0, |l| l.level)
    }
}

/// One scene for a frame: its settings, each layer's level and geometry
/// and the source index of each layer.
#[derive(Debug, Clone)]
pub struct SceneFrame {
    pub config: SceneConfig,
    /// Per layer: level, geometry, source index
    pub layers: Vec<(f64, Geometry, Option<usize>)>,
}

impl SceneFrame {
    pub fn of(cfg: &SceneConfig, rt: &SceneRuntime, index: impl Fn(&str) -> Option<usize>) -> Self {
        Self {
            config: cfg.clone(),
            layers: cfg
                .layers
                .iter()
                .enumerate()
                .map(|(k, l)| {
                    let (level, g) = rt.layers.get(k).map_or((if l.on { 1.0 } else { 0.0 }, l.geometry()), |r| (r.level, r.drawn));
                    (level, g, l.source.as_deref().and_then(&index))
                })
                .collect(),
        }
    }

    /// The sources it shows (layers that are visible).
    pub fn sources(&self, out: &mut Vec<usize>) {
        for (k, (level, _, s)) in self.layers.iter().enumerate() {
            let Some(s) = *s else { continue };
            let opacity = self.config.layers.get(k).map_or(0.0, |l| l.opacity);
            if *level * opacity > 0.0 && !out.contains(&s) {
                out.push(s);
            }
        }
    }

    /// Compositor layers, bottom first.
    pub fn layers<'a>(&self, frames: &dyn Fn(usize) -> Option<Source10<'a>>) -> Vec<Layer10<'a>> {
        let mut out = Vec::with_capacity(self.layers.len() + 1);
        let bg = crate::compositor::config::parse_color(&self.config.background).unwrap_or(0xFF00_0000);
        out.push(Layer10::color(bg | 0xFF00_0000, 1.0));
        for (l, (level, g, src)) in self.config.layers.iter().zip(&self.layers) {
            let alpha = (level * l.opacity).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }
            let Some(src) = src.and_then(frames) else { continue };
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
            let keying = l.keying(src.key.is_some());
            out.push(Layer10 {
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
            layers: vec![LayerConfig { on: false, rate_ms: 1000, ..layer(1, "a") }],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&c);
        assert_eq!(rt.level(0), 0.0);
        c.layers[0].on = true;
        rt.changed(&c, true);
        assert!(rt.advance(&c, 1_000_000_000));
        assert_eq!(rt.level(0), 0.0, "the first frame starts where it was");
        assert!(rt.advance(&c, 1_500_000_000));
        assert!((rt.level(0) - 0.5).abs() < 1e-9);
        assert!(!rt.advance(&c, 2_000_000_000));
        assert_eq!(rt.level(0), 1.0);
        // Without animation: a cut.
        c.layers[0].on = false;
        rt.changed(&c, false);
        assert!(!rt.advance(&c, 2_100_000_000));
        assert_eq!(rt.level(0), 0.0);
    }

    #[test]
    fn a_reordered_layer_keeps_its_state() {
        let mut c = SceneConfig {
            layers: vec![LayerConfig { rate_ms: 0, ..layer(1, "a") }, LayerConfig { rate_ms: 1000, ..layer(2, "b") }],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&c);
        c.layers[1].on = false;
        rt.changed(&c, true);
        rt.advance(&c, 0);
        rt.advance(&c, 500_000_000);
        assert!((rt.level(1) - 0.5).abs() < 1e-9);
        // Swapped: the fading one (id 2) is now first, still half way.
        c.layers.swap(0, 1);
        rt.changed(&c, true);
        assert!((rt.level(0) - 0.5).abs() < 1e-9);
        assert_eq!(rt.level(1), 1.0);
    }

    #[test]
    fn a_box_change_moves() {
        let mut c = SceneConfig {
            layers: vec![LayerConfig { rate_ms: 1000, ..layer(1, "a") }],
            ..Default::default()
        };
        let mut rt = SceneRuntime::new(&c);
        c.layers[0].x = 0.5;
        rt.changed(&c, true);
        rt.advance(&c, 0);
        assert_eq!(SceneFrame::of(&c, &rt, |_| None).layers[0].1.x, 0.0);
        rt.advance(&c, 500_000_000);
        assert!((SceneFrame::of(&c, &rt, |_| None).layers[0].1.x - 0.25).abs() < 1e-9);
        assert!(!rt.advance(&c, 1_000_000_000));
        assert_eq!(SceneFrame::of(&c, &rt, |_| None).layers[0].1.x, 0.5);
    }

    #[test]
    fn sources_are_the_visible_layers() {
        let c = SceneConfig {
            layers: vec![layer(1, "a"), LayerConfig { on: false, ..layer(2, "b") }, LayerConfig { opacity: 0.0, ..layer(3, "c") }, layer(4, "d")],
            ..Default::default()
        };
        let rt = SceneRuntime::new(&c);
        let f = SceneFrame::of(&c, &rt, |s| Some(s.as_bytes()[0] as usize));
        let mut s = Vec::new();
        f.sources(&mut s);
        assert_eq!(s, vec![b'a' as usize, b'd' as usize]);
    }

    /// A v210a frame: fill `y` everywhere, key opaque in the left half.
    fn graphic(y: u16) -> Vec<u8> {
        let stride = v210::line_bytes(W);
        let fill = v210::frame_bytes(W, H, false);
        let mut f = vec![0u8; v210::frame_bytes(W, H, true)];
        for row in 0..H {
            v210::fill(&mut f[row * stride..(row + 1) * stride], 0, 2 * W, [y, 512, 512]);
        }
        // The key plane: one sample per pixel (64 transparent, 940 opaque).
        let kstride = v210::key_line_bytes(W);
        let keys: Vec<u16> = (0..W).map(|x| if x < W / 2 { 940 } else { 64 }).collect();
        for row in 0..H {
            v210::pack(&mut f[fill + row * kstride..fill + (row + 1) * kstride], 0, &keys);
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
            v210::fill(&mut camera[row * stride..(row + 1) * stride], 0, 2 * W, [500, 512, 512]);
        }
        // A dark graphic (a luma key at 0.5 would cut it out): alpha keeps it.
        let g = graphic(200);
        let c = SceneConfig {
            layers: vec![LayerConfig { fit: LayerFit::Stretch, ..layer(1, "cam") }, LayerConfig { fit: LayerFit::Stretch, ..layer(2, "gfx") }],
            ..Default::default()
        };
        let rt = SceneRuntime::new(&c);
        let f = SceneFrame::of(&c, &rt, |s| Some(if s == "cam" { 0 } else { 1 }));
        let src = |i: usize| if i == 0 { Source10::new(&camera, W, H, false) } else { Source10::new(&g, W, H, true) };
        let layers = f.layers(&src);
        let mut out = vec![0u8; v210::frame_bytes(W, H, false)];
        Mixer10::new().draw(&mut out, W, H, &layers, Some(BLACK10), None, 1.0);
        assert_eq!(luma(&out, 10, 20), 200, "the graphic where its key is opaque");
        assert_eq!(luma(&out, 80, 20), 500, "the camera where it is transparent");
    }

    #[test]
    fn opacity_and_level_mix_the_layer() {
        let stride = v210::line_bytes(W);
        let mut white = vec![0u8; v210::frame_bytes(W, H, false)];
        for row in 0..H {
            v210::fill(&mut white[row * stride..(row + 1) * stride], 0, 2 * W, [940, 512, 512]);
        }
        let c = SceneConfig {
            layers: vec![LayerConfig { fit: LayerFit::Stretch, opacity: 0.5, ..layer(1, "w") }],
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
