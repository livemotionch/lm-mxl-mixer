//! Keyer settings and the step from an ME's scene ([`SceneLayer`]s) to
//! the compositor's layers ([`Layer`]) for one output frame.

use serde::{Deserialize, Serialize};

use crate::compositor::config::{
    BorderPosition, CompositionLayer, LayerBorder, LayerCrop, LayerFit, PixelRect,
};
use crate::compositor::kernels10::KeyShape;
use crate::compositor::mixer10::{Layer, SourceInfo};
use crate::compositor::render10::Keying;
use crate::vision::transition::SceneLayer;

/// How a keyer cuts its source out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum KeyMode {
    /// 1.2, the default: the source's own alpha as it is when it has one (a
    /// still, a browser graphic or other v210a input), else its luma
    /// (`clip`, `soft`)
    #[default]
    Auto,
    /// The source's luma: transparent below `clip`, opaque `soft` above
    Luma,
    /// The key plane of a v210a source (fill + key)
    Linear,
    /// The source opaque in a box (picture in picture)
    Pip,
}

/// Crop of a box's source, fractions of the source.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Crop {
    pub left: f64,
    pub right: f64,
    pub top: f64,
    pub bottom: f64,
}

/// A box's border.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Border {
    /// Pixels; 0 = none
    pub width: u32,
    /// `#RRGGBB` or `#RRGGBBAA`
    pub color: String,
}

impl Default for Border {
    fn default() -> Self {
        Self {
            width: 0,
            color: "#ffffff".into(),
        }
    }
}

/// A DME box: where an upstream keyer's picture goes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DmeBox {
    pub enabled: bool,
    /// Left and top edge, fractions of the canvas
    pub x: f64,
    pub y: f64,
    /// Width and height, fractions of the canvas
    pub w: f64,
    pub h: f64,
    pub crop: Crop,
    pub border: Border,
}

impl Default for DmeBox {
    /// A third of the canvas in the top right: whole-number sizes (1/2,
    /// 1/3, 1/4 of the source) take the renderer's box filter, about 2–3×
    /// faster than other sizes.
    fn default() -> Self {
        Self {
            enabled: false,
            x: 0.625,
            y: 0.0556,
            w: 1.0 / 3.0,
            h: 1.0 / 3.0,
            crop: Crop::default(),
            border: Border::default(),
        }
    }
}

/// An upstream or downstream keyer's settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KeyerConfig {
    pub label: String,
    pub mode: KeyMode,
    /// Source id of the fill (and of the key, for a linear key)
    pub source: Option<String>,
    /// Luma: level where the key starts (0–1 of the video range).
    /// Linear: lifts the key's start.
    pub clip: f32,
    /// Luma: width of the soft edge (0–1)
    pub soft: f32,
    /// Linear: steepness (≥ 1)
    pub gain: f32,
    pub invert: bool,
    /// Upstream keyers only: a box (always one for a PiP)
    #[serde(rename = "dme")]
    pub dme: DmeBox,
    /// Fade time of AUTO, ms
    pub rate_ms: u32,
}

impl Default for KeyerConfig {
    fn default() -> Self {
        Self {
            label: String::new(),
            mode: KeyMode::Auto,
            source: None,
            clip: 0.5,
            soft: 0.1,
            gain: 1.0,
            invert: false,
            dme: DmeBox::default(),
            rate_ms: 500,
        }
    }
}

impl KeyerConfig {
    fn keying(&self, has_key: bool) -> Keying {
        match self.mode {
            KeyMode::Auto if has_key => Keying::Linear(KeyShape::linear(0.0, 1.0, self.invert)),
            KeyMode::Auto | KeyMode::Luma => {
                Keying::Luma(KeyShape::luma(self.clip, self.soft, self.invert))
            }
            KeyMode::Linear if has_key => {
                Keying::Linear(KeyShape::linear(self.clip, self.gain, self.invert))
            }
            // A linear key on a source without a key plane: opaque.
            KeyMode::Linear | KeyMode::Pip => Keying::None,
        }
    }

    /// The keyer's layer at `alpha`, over `source`'s current frame.
    pub fn layer<S: SourceInfo>(&self, source: S, alpha: f64, upstream: bool) -> Layer<S> {
        let boxed = upstream && (self.mode == KeyMode::Pip || self.dme.enabled);
        let mut layer = CompositionLayer {
            fit: LayerFit::Stretch,
            alpha,
            ..Default::default()
        };
        if boxed {
            let d = &self.dme;
            layer.x = d.x;
            layer.y = d.y;
            layer.w = d.w.max(0.01);
            layer.h = d.h.max(0.01);
            layer.crop = LayerCrop {
                left: d.crop.left,
                right: d.crop.right,
                top: d.crop.top,
                bottom: d.crop.bottom,
            };
            if d.border.width > 0 {
                layer.border = LayerBorder {
                    width: d.border.width,
                    color: d.border.color.clone(),
                    position: BorderPosition::Outside,
                };
            }
        }
        Layer {
            source: Some(source),
            layer,
            fill: None,
            clip: None,
            keying: self.keying(source.has_key()),
            mask: None,
        }
    }
}

/// The frame of each source this output frame (by source index).
pub type Frames<'a, S> = dyn Fn(usize) -> Option<S> + 'a;

/// A frame of a clip of the media pool (clip, frame; 0-based).
pub type Clips<'a, S> = dyn Fn(usize, usize) -> Option<S> + 'a;

/// A clip's frame as a layer: full frame, keyed with its alpha.
pub fn clip_layer<S: SourceInfo>(src: S) -> Layer<S> {
    let keying = if src.has_key() {
        Keying::Linear(KeyShape::linear(0.0, 1.0, false))
    } else {
        Keying::None
    };
    Layer {
        source: Some(src),
        layer: CompositionLayer {
            fit: LayerFit::Stretch,
            alpha: 1.0,
            ..Default::default()
        },
        fill: None,
        clip: None,
        keying,
        mask: None,
    }
}

/// Compositor layers for a scene. `keyers`/`dsks`: the ME's keyer settings
/// and each one's source index.
pub fn layers<S: SourceInfo>(
    scene: &[SceneLayer],
    frames: &Frames<'_, S>,
    clips: &Clips<'_, S>,
    keyers: &[(KeyerConfig, Option<usize>)],
    dsks: &[(KeyerConfig, Option<usize>)],
    width: u32,
    height: u32,
) -> Vec<Layer<S>> {
    let mut out = Vec::with_capacity(scene.len());
    for l in scene {
        match l {
            SceneLayer::Input {
                input,
                rect,
                alpha,
                clip,
                mask,
            } => {
                let Some(src) = frames(*input) else { continue };
                let layer = CompositionLayer {
                    x: rect.x,
                    y: rect.y,
                    w: rect.w,
                    h: rect.h,
                    fit: LayerFit::Stretch,
                    alpha: *alpha,
                    ..Default::default()
                };
                let clip = clip.map(|c| PixelRect {
                    x: (c.x * width as f64).round() as i32,
                    y: (c.y * height as f64).round() as i32,
                    width: ((c.x + c.w) * width as f64).round() as i32
                        - (c.x * width as f64).round() as i32,
                    height: ((c.y + c.h) * height as f64).round() as i32
                        - (c.y * height as f64).round() as i32,
                });
                out.push(Layer {
                    source: Some(src),
                    layer,
                    fill: None,
                    clip,
                    keying: Keying::None,
                    mask: *mask,
                });
            }
            SceneLayer::Fill { argb, alpha } => out.push(Layer::color(*argb, *alpha)),
            SceneLayer::Clip { clip, frame } => {
                if let Some(src) = clips(*clip, *frame) {
                    out.push(clip_layer(src));
                }
            }
            SceneLayer::Keyer { keyer, alpha } => {
                if let Some((cfg, Some(s))) = keyers.get(*keyer) {
                    if let Some(src) = frames(*s) {
                        out.push(cfg.layer(src, *alpha, true));
                    }
                }
            }
            SceneLayer::Dsk { dsk, alpha } => {
                if let Some((cfg, Some(s))) = dsks.get(*dsk) {
                    if let Some(src) = frames(*s) {
                        out.push(cfg.layer(src, *alpha, false));
                    }
                }
            }
        }
    }
    out
}

/// The sources a scene draws.
pub fn sources_of(
    scene: &[SceneLayer],
    keyers: &[(KeyerConfig, Option<usize>)],
    dsks: &[(KeyerConfig, Option<usize>)],
    out: &mut Vec<usize>,
) {
    for l in scene {
        let s = match l {
            SceneLayer::Input { input, .. } => Some(*input),
            SceneLayer::Keyer { keyer, .. } => keyers.get(*keyer).and_then(|k| k.1),
            SceneLayer::Dsk { dsk, .. } => dsks.get(*dsk).and_then(|k| k.1),
            SceneLayer::Fill { .. } | SceneLayer::Clip { .. } => None,
        };
        if let Some(s) = s {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_keys_with_the_alpha_else_the_luma() {
        let k = KeyerConfig::default();
        assert_eq!(k.mode, KeyMode::Auto);
        // A source with a key plane (a still, a browser graphic): its alpha as it is.
        assert!(
            matches!(k.keying(true), Keying::Linear(s) if s == KeyShape::linear(0.0, 1.0, false))
        );
        // Without: its luma.
        assert!(matches!(k.keying(false), Keying::Luma(s) if s == KeyShape::luma(0.5, 0.1, false)));
        let lin = KeyerConfig {
            mode: KeyMode::Linear,
            ..Default::default()
        };
        assert!(matches!(lin.keying(false), Keying::None));
    }
}
