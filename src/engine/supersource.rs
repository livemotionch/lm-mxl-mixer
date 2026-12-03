//! SuperSource: a source of its own (`ssrc-<n>`) that the mixer draws
//! every frame it is used, before the MEs: a background (a colour or an art
//! source), up to four boxes, each one source in a rectangle with crop and
//! border, and the art over the boxes when it is in front (keyed, luma or
//! linear). Box 1 is on top.
//!
//! A change of the boxes' geometry moves them there over `rate_ms` (eased),
//! so a layout change is a move, not a jump; 0 cuts.

use serde::{Deserialize, Serialize};

use crate::compositor::config::{BorderPosition, CompositionLayer, LayerBorder, LayerCrop, LayerFit};
use crate::compositor::kernels10::KeyShape;
use crate::compositor::mixer10::Layer10;
use crate::compositor::render10::{Keying, Source10};
use crate::engine::scene::{Border, Crop};

/// Boxes per SuperSource.
pub const BOXES: usize = 4;

/// Where the art goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ArtPlace {
    /// Behind the boxes, full frame, opaque
    #[default]
    Background,
    /// In front of the boxes, keyed (a frame or graphic over them)
    Foreground,
}

/// How the art is keyed in front of the boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ArtKey {
    /// The art's own luma
    #[default]
    Luma,
    /// The art's key plane (a v210a fill + key source)
    Linear,
}

/// The art: a full-frame source behind or in front of the boxes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Art {
    /// Source id; none: the background colour alone
    pub source: Option<String>,
    pub place: ArtPlace,
    pub key: ArtKey,
    /// Luma: where the key starts. Linear: lifts the key's start.
    pub clip: f32,
    /// Luma: the soft edge
    pub soft: f32,
    /// Linear: steepness (≥ 1)
    pub gain: f32,
    pub invert: bool,
}

impl Default for Art {
    fn default() -> Self {
        Self {
            source: None,
            place: ArtPlace::Background,
            key: ArtKey::Luma,
            clip: 0.5,
            soft: 0.1,
            gain: 1.0,
            invert: false,
        }
    }
}

/// One box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SsBox {
    pub enabled: bool,
    pub source: Option<String>,
    /// Left and top edge, fractions of the canvas
    pub x: f64,
    pub y: f64,
    /// Width and height, fractions of the canvas
    pub w: f64,
    pub h: f64,
    /// Of the source, fractions
    pub crop: Crop,
    /// `letterbox`: the (cropped) picture keeps its shape inside the box;
    /// `stretch`: it fills the box
    pub fit: LayerFit,
    pub border: Border,
}

impl Default for SsBox {
    fn default() -> Self {
        Self {
            enabled: false,
            source: None,
            x: 0.0,
            y: 0.0,
            w: 0.5,
            h: 0.5,
            crop: Crop::default(),
            fit: LayerFit::Letterbox,
            border: Border::default(),
        }
    }
}

/// The geometry of a box: what moves.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Geometry {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub crop: Crop,
}

impl SsBox {
    pub fn geometry(&self) -> Geometry {
        Geometry {
            x: self.x,
            y: self.y,
            w: self.w,
            h: self.h,
            crop: self.crop,
        }
    }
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

/// A SuperSource's settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuperSourceConfig {
    /// `#RRGGBB`: behind everything (seen where neither art nor a box is)
    pub background: String,
    pub art: Art,
    pub boxes: Vec<SsBox>,
    /// A geometry change moves the boxes over this time, ms (0: at once)
    pub rate_ms: u32,
    /// The layout (§2.3a) last recalled onto the boxes or saved from them;
    /// none: no layout. The boxes may have been changed since
    /// ([`SsLayout::matches`]).
    pub layout: Option<String>,
}

impl Default for SuperSourceConfig {
    /// Two boxes side by side, a little apart, on dark grey.
    fn default() -> Self {
        let mut boxes: Vec<SsBox> = (0..BOXES).map(|_| SsBox::default()).collect();
        for (i, b) in boxes.iter_mut().enumerate() {
            let (col, row) = ((i % 2) as f64, (i / 2) as f64);
            b.x = 0.02 + col * 0.49;
            b.y = 0.02 + row * 0.49;
            b.w = 0.47;
            b.h = 0.47;
            b.enabled = i < 2;
        }
        // Side by side, centred vertically.
        boxes[0].y = 0.265;
        boxes[1].y = 0.265;
        Self {
            background: "#1a1a1a".into(),
            art: Art::default(),
            boxes,
            rate_ms: 500,
            layout: Some("side".into()),
        }
    }
}

/// Most layouts the mixer keeps.
pub const MAX_LAYOUTS: usize = 64;

/// One box of a layout: everything of a box but its source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayoutBox {
    pub enabled: bool,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub crop: Crop,
    pub fit: LayerFit,
    pub border: Border,
}

impl Default for LayoutBox {
    fn default() -> Self {
        Self::of(&SsBox::default())
    }
}

impl LayoutBox {
    /// A box's layout (its source left out).
    pub fn of(b: &SsBox) -> Self {
        Self {
            enabled: b.enabled,
            x: b.x,
            y: b.y,
            w: b.w,
            h: b.h,
            crop: b.crop,
            fit: b.fit,
            border: b.border.clone(),
        }
    }

    /// `b` in this layout: its source kept.
    pub fn onto(&self, b: &SsBox) -> SsBox {
        SsBox {
            enabled: self.enabled,
            source: b.source.clone(),
            x: self.x,
            y: self.y,
            w: self.w,
            h: self.h,
            crop: self.crop,
            fit: self.fit,
            border: self.border.clone(),
        }
    }
}

/// A SuperSource layout: where the boxes are and which are on, kept by
/// the mixer for every SuperSource. Not the boxes' sources: recalling a
/// layout keeps what each box shows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SsLayout {
    pub id: String,
    pub name: String,
    pub boxes: Vec<LayoutBox>,
}

impl Default for SsLayout {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            boxes: (0..BOXES).map(|_| LayoutBox::default()).collect(),
        }
    }
}

impl SsLayout {
    /// The layout of a SuperSource's boxes now.
    pub fn of(id: &str, name: &str, cfg: &SuperSourceConfig) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            boxes: cfg.boxes.iter().map(LayoutBox::of).collect(),
        }
    }

    /// The boxes in this layout, each box's source kept.
    pub fn apply(&self, boxes: &[SsBox]) -> Vec<SsBox> {
        boxes
            .iter()
            .enumerate()
            .map(|(i, b)| match self.boxes.get(i) {
                Some(l) => l.onto(b),
                None => b.clone(),
            })
            .collect()
    }

    /// Whether the boxes are in this layout (a box that is off: only that
    /// it is off).
    pub fn matches(&self, boxes: &[SsBox]) -> bool {
        let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
        boxes.iter().enumerate().all(|(i, b)| {
            let l = self.boxes.get(i).cloned().unwrap_or_default();
            if l.enabled != b.enabled {
                return false;
            }
            if !l.enabled {
                return true;
            }
            near(l.x, b.x)
                && near(l.y, b.y)
                && near(l.w, b.w)
                && near(l.h, b.h)
                && near(l.crop.left, b.crop.left)
                && near(l.crop.right, b.crop.right)
                && near(l.crop.top, b.crop.top)
                && near(l.crop.bottom, b.crop.bottom)
                && l.fit == b.fit
                && l.border == b.border
        })
    }

    /// The layouts a mixer starts with. A gap of 2 % around the boxes.
    pub fn presets() -> Vec<SsLayout> {
        let none = Crop::default();
        let half = Crop {
            left: 0.25,
            right: 0.25,
            top: 0.0,
            bottom: 0.0,
        };
        let g = |x: f64, y: f64, w: f64, h: f64, crop: Crop| LayoutBox {
            enabled: true,
            x,
            y,
            w,
            h,
            crop,
            fit: LayerFit::Letterbox,
            border: Border::default(),
        };
        let off = |b: LayoutBox| LayoutBox { enabled: false, ..b };
        let l = |id: &str, name: &str, boxes: Vec<LayoutBox>| SsLayout {
            id: id.into(),
            name: name.into(),
            boxes,
        };
        let off3 = || off(g(0.02, 0.51, 0.47, 0.47, none));
        let off4 = || off(g(0.51, 0.51, 0.47, 0.47, none));
        vec![
            l("side", "2-up", vec![g(0.02, 0.265, 0.47, 0.47, none), g(0.51, 0.265, 0.47, 0.47, none), off3(), off4()]),
            l("side-crop", "2-up tall", vec![g(0.01, 0.02, 0.48, 0.96, half), g(0.51, 0.02, 0.48, 0.96, half), off3(), off4()]),
            l("three", "3-up", vec![g(0.02, 0.02, 0.47, 0.47, none), g(0.51, 0.02, 0.47, 0.47, none), g(0.265, 0.51, 0.47, 0.47, none), off4()]),
            l("quad", "Quad", vec![g(0.02, 0.02, 0.47, 0.47, none), g(0.51, 0.02, 0.47, 0.47, none), g(0.02, 0.51, 0.47, 0.47, none), g(0.51, 0.51, 0.47, 0.47, none)]),
            l("big", "1 + 2", vec![g(0.02, 0.15, 0.66, 0.66, none), g(0.7, 0.15, 0.28, 0.32, none), g(0.7, 0.49, 0.28, 0.32, none), off4()]),
            l("pip", "PiP", vec![g(0.0, 0.0, 1.0, 1.0, none), g(0.66, 0.62, 0.3, 0.3, none), off3(), off4()]),
        ]
    }
}

/// A box move in progress.
#[derive(Debug, Clone)]
pub struct Move {
    from: Vec<Geometry>,
    /// TAI ns of the first frame; set by the first frame after the change
    start: Option<u64>,
    duration_ns: u64,
}

/// A SuperSource's runtime: where its boxes are drawn now.
#[derive(Debug, Clone, Default)]
pub struct SsRuntime {
    /// The geometry drawn last (what a move starts from)
    pub drawn: Vec<Geometry>,
    pub moving: Option<Move>,
}

fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    // Smoothstep: eased in and out.
    t * t * (3.0 - 2.0 * t)
}

impl SsRuntime {
    pub fn new(cfg: &SuperSourceConfig) -> Self {
        Self {
            drawn: cfg.boxes.iter().map(SsBox::geometry).collect(),
            moving: None,
        }
    }

    /// The settings changed from `old` to `new`: move the boxes whose
    /// geometry changed (or jump, with no rate).
    pub fn changed(&mut self, new: &SuperSourceConfig) {
        let target: Vec<Geometry> = new.boxes.iter().map(SsBox::geometry).collect();
        if target == self.drawn {
            self.moving = None;
            return;
        }
        if new.rate_ms == 0 {
            self.drawn = target;
            self.moving = None;
            return;
        }
        self.moving = Some(Move {
            from: self.drawn.clone(),
            start: None,
            duration_ns: new.rate_ms as u64 * 1_000_000,
        });
    }

    /// The geometry at `time` (TAI ns); returns whether it still moves.
    pub fn advance(&mut self, cfg: &SuperSourceConfig, time: u64) -> bool {
        let target: Vec<Geometry> = cfg.boxes.iter().map(SsBox::geometry).collect();
        let Some(m) = self.moving.as_mut() else {
            self.drawn = target;
            return false;
        };
        let start = *m.start.get_or_insert(time);
        let t = if m.duration_ns == 0 { 1.0 } else { time.saturating_sub(start) as f64 / m.duration_ns as f64 };
        if t >= 1.0 || m.from.len() != target.len() {
            self.drawn = target;
            self.moving = None;
            return false;
        }
        let e = ease(t);
        self.drawn = m.from.iter().zip(&target).map(|(a, b)| Geometry::lerp(a, b, e)).collect();
        true
    }
}

/// One SuperSource for a frame: its settings, the geometry to draw and the
/// source index of its art and of each box.
#[derive(Debug, Clone)]
pub struct SsFrame {
    pub config: SuperSourceConfig,
    pub geometry: Vec<Geometry>,
    pub art: Option<usize>,
    pub boxes: Vec<Option<usize>>,
}

impl SsFrame {
    /// The sources it shows (art, enabled boxes).
    pub fn sources(&self, out: &mut Vec<usize>) {
        let shown = self
            .config
            .boxes
            .iter()
            .zip(&self.boxes)
            .filter(|(b, _)| b.enabled)
            .filter_map(|(_, s)| *s);
        for s in self.art.into_iter().chain(shown) {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }

    /// Compositor layers, bottom first.
    pub fn layers<'a>(&self, frames: &dyn Fn(usize) -> Option<Source10<'a>>) -> Vec<Layer10<'a>> {
        let c = &self.config;
        let mut out = Vec::with_capacity(BOXES + 3);
        let bg = crate::compositor::config::parse_color(&c.background).unwrap_or(0xFF00_0000);
        out.push(Layer10::color(bg | 0xFF00_0000, 1.0));
        let art = self.art.and_then(frames);
        if let (Some(src), ArtPlace::Background) = (art, c.art.place) {
            out.push(Layer10 {
                source: Some(src),
                layer: CompositionLayer {
                    fit: LayerFit::Stretch,
                    ..Default::default()
                },
                fill: None,
                clip: None,
                keying: Keying::None,
                mask: None,
            });
        }
        // Box 1 on top: drawn last.
        for i in (0..c.boxes.len()).rev() {
            let b = &c.boxes[i];
            if !b.enabled {
                continue;
            }
            let Some(src) = self.boxes.get(i).copied().flatten().and_then(frames) else { continue };
            let g = self.geometry.get(i).copied().unwrap_or_else(|| b.geometry());
            let mut layer = CompositionLayer {
                x: g.x,
                y: g.y,
                w: g.w.max(0.01),
                h: g.h.max(0.01),
                fit: b.fit,
                crop: LayerCrop {
                    left: g.crop.left,
                    right: g.crop.right,
                    top: g.crop.top,
                    bottom: g.crop.bottom,
                },
                ..Default::default()
            };
            if b.border.width > 0 {
                layer.border = LayerBorder {
                    width: b.border.width,
                    color: b.border.color.clone(),
                    position: BorderPosition::Outside,
                };
            }
            out.push(Layer10 {
                source: Some(src),
                layer,
                fill: None,
                clip: None,
                keying: Keying::None,
                mask: None,
            });
        }
        if let (Some(src), ArtPlace::Foreground) = (art, c.art.place) {
            let a = &c.art;
            let keying = match a.key {
                ArtKey::Linear if src.key.is_some() => Keying::Linear(KeyShape::linear(a.clip, a.gain, a.invert)),
                ArtKey::Linear => Keying::None,
                ArtKey::Luma => Keying::Luma(KeyShape::luma(a.clip, a.soft, a.invert)),
            };
            out.push(Layer10 {
                source: Some(src),
                layer: CompositionLayer {
                    fit: LayerFit::Stretch,
                    ..Default::default()
                },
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

    #[test]
    fn default_is_two_boxes_side_by_side() {
        let c = SuperSourceConfig::default();
        assert_eq!(c.boxes.len(), BOXES);
        assert!(c.boxes[0].enabled && c.boxes[1].enabled && !c.boxes[2].enabled);
        assert!(c.boxes[0].x < c.boxes[1].x);
        assert_eq!(c.boxes[0].y, c.boxes[1].y);
    }

    #[test]
    fn a_change_moves_over_the_rate() {
        let mut c = SuperSourceConfig::default();
        let mut rt = SsRuntime::new(&c);
        let from = c.boxes[0].x;
        c.boxes[0].x = 0.5;
        c.rate_ms = 1000;
        rt.changed(&c);
        assert!(rt.advance(&c, 1_000_000_000));
        assert_eq!(rt.drawn[0].x, from, "the first frame starts where it was");
        assert!(rt.advance(&c, 1_500_000_000));
        assert!((rt.drawn[0].x - (from + (0.5 - from) * 0.5)).abs() < 1e-9, "half way at half time (smoothstep)");
        assert!(!rt.advance(&c, 2_000_000_000));
        assert_eq!(rt.drawn[0].x, 0.5);
    }

    #[test]
    fn no_rate_jumps() {
        let mut c = SuperSourceConfig::default();
        let mut rt = SsRuntime::new(&c);
        c.rate_ms = 0;
        c.boxes[1].w = 0.2;
        rt.changed(&c);
        assert!(rt.moving.is_none());
        assert_eq!(rt.drawn[1].w, 0.2);
    }

    #[test]
    fn sources_are_art_and_enabled_boxes() {
        let f = SsFrame {
            config: SuperSourceConfig::default(),
            geometry: vec![],
            art: Some(7),
            boxes: vec![Some(1), Some(2), Some(3), None],
        };
        let mut s = Vec::new();
        f.sources(&mut s);
        assert_eq!(s, vec![7, 1, 2]);
    }

    #[test]
    fn draws_boxes_over_the_background() {
        use crate::compositor::kernels10::BLACK10;
        use crate::compositor::mixer10::Mixer10;
        use crate::compositor::v210;
        let (w, h) = (96usize, 54usize);
        let stride = v210::line_bytes(w);
        let mut white = vec![0u8; v210::frame_bytes(w, h, false)];
        for y in 0..h {
            v210::fill(&mut white[y * stride..(y + 1) * stride], 0, 2 * w, [940, 512, 512]);
        }
        let mut config = SuperSourceConfig {
            background: "#000000".into(),
            rate_ms: 0,
            ..Default::default()
        };
        config.boxes[0] = SsBox {
            enabled: true,
            x: 0.0,
            y: 0.0,
            w: 0.5,
            h: 0.5,
            fit: LayerFit::Stretch,
            ..Default::default()
        };
        config.boxes[1].enabled = false;
        let f = SsFrame {
            geometry: config.boxes.iter().map(SsBox::geometry).collect(),
            config,
            art: None,
            boxes: vec![Some(0), None, None, None],
        };
        let src = |i: usize| if i == 0 { Source10::new(&white, w, h, false) } else { None };
        let layers = f.layers(&src);
        let mut out = vec![0u8; v210::frame_bytes(w, h, false)];
        Mixer10::new().draw(&mut out, w, h, &layers, Some(BLACK10), None, 1.0);
        let luma = |x: usize, y: usize| v210::sample(&out[y * stride..(y + 1) * stride], 2 * x + 1);
        assert_eq!(luma(10, 10), 940, "inside box 1");
        assert_eq!(luma(80, 40), 64, "background");
    }
}
