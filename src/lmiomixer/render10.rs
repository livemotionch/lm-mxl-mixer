//! Drawing a frame into a v210 canvas at 10 bits.
//!
//! The same plan as the 8-bit renderer ([`super::layout::plan_snapped`],
//! even pixels horizontally): background rectangles, then per layer
//! (bottom-up) the parts not covered by opaque layers above, fills and
//! borders in the z-order. It is drawn per canvas row, in horizontal strips
//! on the [`StripPool`], straight into the v210 output (an MXL grain).
//!
//! Per row, each item writes only its own span of the row, picking the
//! cheapest way:
//!
//! - **Opaque, unscaled source**: the v210 words are copied
//!   ([`v210::copy`]); a cut is a `memcpy` of the grain.
//! - **Unscaled source at one level** (a mix, a dissolving keyer): the
//!   words are mixed in place ([`v210::mix`]), 3 samples per word, without
//!   unpacking.
//! - **Fills** (background, dips, borders, colour mattes): the 16-byte block
//!   of the colour is repeated, or mixed in.
//! - **Everything else** (keys with a level per pixel, soft wipes, scaled
//!   boxes, a picture moved by a number of pixels that isn't a multiple of
//!   3): the source span is unpacked to 16-bit samples (or filtered, for a
//!   scaled box), its levels made, and only the runs of 48 pixels that
//!   aren't fully transparent are unpacked from the canvas, blended and
//!   packed again; fully opaque runs are just packed.
//!
//! Scaling uses lmiomixer's filter tables ([`Table`]: area filter down,
//! bilinear up), vertical first (the source rows of an output row summed
//! with the vertical weights), then horizontal per channel.

// Index loops over several slices at once are intentional here.
#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;

use super::config::PixelRect;
use super::kernels::multiversion;
use super::kernels10::{self, KeyShape, ONE};
use super::layout::{Item, Plan};
use super::pool::StripPool;
use super::scale::Table;
use super::v210;

/// A v210 (or v210a) source frame.
#[derive(Clone, Copy)]
pub struct Source10<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    /// The key plane of a v210a frame: data and stride
    pub key: Option<(&'a [u8], usize)>,
}

impl<'a> Source10<'a> {
    /// A v210 frame (`with_key`: v210a, the key plane after the fill).
    pub fn new(data: &'a [u8], width: usize, height: usize, with_key: bool) -> Option<Self> {
        let stride = v210::line_bytes(width);
        if data.len() < v210::frame_bytes(width, height, with_key) {
            return None;
        }
        let key = with_key.then(|| (&data[stride * height..], v210::key_line_bytes(width)));
        Some(Self {
            data,
            stride,
            width,
            height,
            key,
        })
    }

    #[inline]
    pub fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.stride..(y + 1) * self.stride]
    }

    #[inline]
    fn key_row(&self, y: usize) -> Option<&'a [u8]> {
        self.key.map(|(k, s)| &k[y * s..(y + 1) * s])
    }
}

/// The output frame: v210 rows.
pub struct Canvas10 {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: strips write disjoint rows only (see `row`).
unsafe impl Send for Canvas10 {}
unsafe impl Sync for Canvas10 {}

impl Canvas10 {
    /// A canvas over `data` (at least `v210::frame_bytes(width, height)`).
    pub fn new(data: &mut [u8], width: usize, height: usize) -> Canvas10 {
        let stride = v210::line_bytes(width);
        assert!(data.len() >= stride * height, "v210 canvas too small");
        Canvas10 {
            width,
            height,
            stride,
            ptr: data.as_mut_ptr(),
            len: data.len(),
        }
    }

    /// # Safety
    /// No two threads may hold the same row at once.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, y: usize) -> &mut [u8] {
        let start = y * self.stride;
        assert!(start + self.stride <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), self.stride) }
    }
}

/// How a layer is keyed.
#[derive(Clone)]
pub enum Keying {
    /// Opaque (apart from the layer's opacity)
    None,
    /// The key plane of a v210a source
    Linear(KeyShape),
    /// A self key from the source's luma
    Luma(KeyShape),
}

/// A wipe's edge as a level per pixel: the layer shows where the pattern's
/// value is below the progress.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WipeMask {
    pub pattern: WipePattern,
    /// 0 – 1
    pub progress: f32,
    /// Width of the soft edge, as a fraction of the pattern's travel
    pub soft: f32,
    /// Grows from the other side
    pub reverse: bool,
}

/// Wipe shapes as a value per canvas position (0 where the wipe starts, 1
/// where it ends).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum WipePattern {
    /// Left to right
    #[default]
    Horizontal,
    /// Top to bottom
    Vertical,
    /// Two edges from the centre outwards, left and right
    BarnDoorVertical,
    /// Two edges from the centre outwards, up and down
    BarnDoorHorizontal,
    /// A box from the centre
    Box,
    /// A circle from the centre
    Iris,
    /// Top left to bottom right
    Diagonal,
}

impl WipePattern {
    pub const ALL: [WipePattern; 7] = [
        WipePattern::Horizontal,
        WipePattern::Vertical,
        WipePattern::BarnDoorVertical,
        WipePattern::BarnDoorHorizontal,
        WipePattern::Box,
        WipePattern::Iris,
        WipePattern::Diagonal,
    ];

    /// The pattern's value at canvas position (`u`, `v`) in 0–1.
    #[inline]
    pub fn value(self, u: f32, v: f32, aspect: f32) -> f32 {
        match self {
            WipePattern::Horizontal => u,
            WipePattern::Vertical => v,
            WipePattern::BarnDoorVertical => (u - 0.5).abs() * 2.0,
            WipePattern::BarnDoorHorizontal => (v - 0.5).abs() * 2.0,
            WipePattern::Box => ((u - 0.5).abs() * 2.0).max((v - 0.5).abs() * 2.0),
            WipePattern::Iris => {
                let (dx, dy) = ((u - 0.5) * aspect, v - 0.5);
                (dx * dx + dy * dy).sqrt() / (0.25 * aspect * aspect + 0.25).sqrt()
            }
            WipePattern::Diagonal => (u + v) * 0.5,
        }
    }

    /// The part of the canvas a hard wipe of this pattern shows at
    /// `progress`, if it is one rectangle (drawn with a clip instead of a
    /// mask: no per-pixel levels).
    pub fn clip_rect(self, progress: f32, reverse: bool, width: u32, height: u32) -> Option<PixelRect> {
        let p = progress.clamp(0.0, 1.0) as f64;
        let (w, h) = (width as f64, height as f64);
        let r = |x0: f64, y0: f64, x1: f64, y1: f64| PixelRect {
            x: x0.round() as i32,
            y: y0.round() as i32,
            width: (x1.round() - x0.round()) as i32,
            height: (y1.round() - y0.round()) as i32,
        };
        Some(match (self, reverse) {
            (WipePattern::Horizontal, false) => r(0.0, 0.0, w * p, h),
            (WipePattern::Horizontal, true) => r(w * (1.0 - p), 0.0, w, h),
            (WipePattern::Vertical, false) => r(0.0, 0.0, w, h * p),
            (WipePattern::Vertical, true) => r(0.0, h * (1.0 - p), w, h),
            (WipePattern::BarnDoorVertical, false) => {
                r(w * (0.5 - p / 2.0), 0.0, w * (0.5 + p / 2.0), h)
            }
            (WipePattern::BarnDoorHorizontal, false) => {
                r(0.0, h * (0.5 - p / 2.0), w, h * (0.5 + p / 2.0))
            }
            (WipePattern::Box, false) => r(
                w * (0.5 - p / 2.0),
                h * (0.5 - p / 2.0),
                w * (0.5 + p / 2.0),
                h * (0.5 + p / 2.0),
            ),
            _ => return None,
        })
    }
}

impl WipeMask {
    /// Q15 level at canvas pixel (`x`, `y`).
    pub fn level(&self, x: usize, y: usize, width: usize, height: usize) -> u16 {
        let mut out = [0u16; 1];
        self.row_levels(y, x, &mut out, width, height);
        out[0]
    }

    /// Q15 levels of pixels `x0..x0 + out.len()` of row `y`. One loop per
    /// pattern, so that each vectorises.
    pub fn row_levels(&self, y: usize, x0: usize, out: &mut [u16], width: usize, height: usize) {
        let (wf, hf) = (width as f32, height as f32);
        let (iw, ih) = (1.0 / wf, 1.0 / hf);
        let v = (y as f32 + 0.5) * ih;
        let aspect = wf * ih;
        let s = self.soft.max(0.0);
        let p = self.progress.clamp(0.0, 1.0);
        let top = p * (1.0 + s);
        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
        let reverse = self.reverse;
        // Pattern values first (one plain loop per pattern, vectorised),
        // then the levels.
        thread_local! {
            static VALUES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        VALUES.with(|vals| {
            let vals = &mut *vals.borrow_mut();
            if vals.len() < out.len() {
                vals.resize(out.len(), 0.0);
            }
            let vals = &mut vals[..out.len()];
            let u0 = (x0 as f32 + 0.5) * iw;
            match self.pattern {
                WipePattern::Horizontal => mask_values(vals, u0, iw, 0, 0.0, 0.0, 0.0),
                WipePattern::Vertical => vals.fill(v),
                WipePattern::BarnDoorVertical => mask_values(vals, u0, iw, 1, 0.0, 0.0, 0.0),
                WipePattern::BarnDoorHorizontal => vals.fill((v - 0.5).abs() * 2.0),
                WipePattern::Box => mask_values(vals, u0, iw, 2, (v - 0.5).abs() * 2.0, 0.0, 0.0),
                WipePattern::Iris => {
                    let norm = 1.0 / (0.25 * aspect * aspect + 0.25).sqrt();
                    mask_values(vals, u0, iw, 3, (v - 0.5) * (v - 0.5), aspect, norm)
                }
                WipePattern::Diagonal => mask_values(vals, u0, iw, 4, v, 0.0, 0.0),
            }
            mask_levels(out, vals, reverse, s, p, top, inv_s);
        });
    }
}

multiversion! {
    /// Wipe pattern values of a row: `u = u0 + i·iw`; `kind` 0 horizontal,
    /// 1 barn door, 2 box (`c`: the row's part), 3 iris (`c`: dy²), 4
    /// diagonal (`c`: v).
    pub fn mask_values(vals: &mut [f32], u0: f32, iw: f32, kind: u8, c: f32, aspect: f32, norm: f32) {
        const LANES: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let mut base = u0;
        let step = 8.0 * iw;
        macro_rules! each {
            (|$u:ident| $e:expr) => {{
                let mut chunks = vals.chunks_exact_mut(8);
                for ch in &mut chunks {
                    for k in 0..8 {
                        let $u = base + LANES[k] * iw;
                        ch[k] = $e;
                    }
                    base += step;
                }
                for (k, o) in chunks.into_remainder().iter_mut().enumerate() {
                    let $u = base + LANES[k] * iw;
                    *o = $e;
                }
            }};
        }
        match kind {
            0 => each!(|u| u),
            1 => each!(|u| (u - 0.5).abs() * 2.0),
            2 => each!(|u| ((u - 0.5).abs() * 2.0).max(c)),
            3 => each!(|u| {
                let dx = (u - 0.5) * aspect;
                (dx * dx + c).sqrt() * norm
            }),
            _ => each!(|u| (u + c) * 0.5),
        }
    }
}

multiversion! {
    /// Q15 levels of wipe pattern values.
    pub fn mask_levels(out: &mut [u16], vals: &mut [f32], reverse: bool, s: f32, p: f32, top: f32, inv_s: f32) {
        if reverse {
            for v in vals.iter_mut() {
                *v = 1.0 - *v;
            }
        }
        if s <= 0.0 {
            for (o, &v) in out.iter_mut().zip(vals.iter()) {
                *o = if v < p { ONE as u16 } else { 0 };
            }
        } else {
            for (o, &v) in out.iter_mut().zip(vals.iter()) {
                let a = ((top - v) * inv_s).max(0.0).min(1.0);
                *o = (a * ONE as f32 + 0.5) as i32 as u16;
            }
        }
    }
}

multiversion! {
    /// `acc += row · w`
    pub fn acc_rows(acc: &mut [u32], row: &[u16], w: u32) {
        for (a, &v) in acc.iter_mut().zip(row.iter()) {
            *a += v as u32 * w;
        }
    }
}

multiversion! {
    /// `acc += row`
    pub fn add_rows(acc: &mut [u16], row: &[u16]) {
        for (a, &v) in acc.iter_mut().zip(row.iter()) {
            *a = a.wrapping_add(v);
        }
    }
}

/// What makes a layer's tables valid.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerKey10 {
    pub width: usize,
    pub height: usize,
    /// Source pixels `(x0, y0, x1, y1)`
    pub crop: (u32, u32, u32, u32),
    /// Picture size in canvas pixels
    pub size: (i32, i32),
}

/// Sum of the fractional filter weights.
const WEIGHTS: u32 = 1024;

/// A layer's filter tables (scaled pictures only).
pub struct Prepared10 {
    pub key: LayerKey10,
    /// Unscaled: the source is drawn 1:1 (no tables)
    pub unscaled: bool,
    luma_x: Table,
    chroma_x: Table,
    y: Table,
}

impl Prepared10 {
    pub fn new(key: LayerKey10) -> Prepared10 {
        let (x0, y0, x1, y1) = key.crop;
        let (pw, ph) = (key.size.0.max(0) as usize, key.size.1.max(0) as usize);
        let unscaled = (x1 - x0) as usize == pw && (y1 - y0) as usize == ph && x0 % 2 == 0;
        let empty = || Table::new(0.0, 0.0, 0, 0);
        if unscaled {
            return Prepared10 {
                key,
                unscaled,
                luma_x: empty(),
                chroma_x: empty(),
                y: empty(),
            };
        }
        // 1/1024 weights: the sums stay in u32 (1023 · 1024 · 1024).
        let luma_x = Table::with_total(x0 as f64, x1 as f64, pw, key.width, WEIGHTS);
        let chroma_x = Table::with_total(
            x0 as f64 / 2.0,
            x1 as f64 / 2.0,
            pw / 2,
            key.width.div_ceil(2),
            WEIGHTS,
        );
        let y = Table::with_total(y0 as f64, y1 as f64, ph, key.height, WEIGHTS);
        Prepared10 {
            key,
            unscaled,
            luma_x,
            chroma_x,
            y,
        }
    }
}

/// One layer to draw this frame.
pub struct LayerInput10<'a> {
    pub source: Source10<'a>,
    pub prepared: &'a Prepared10,
    pub keying: Keying,
    pub mask: Option<WipeMask>,
}

/// Everything needed to draw a frame.
pub struct Frame10<'a> {
    pub canvas: &'a Canvas10,
    pub plan: &'a Plan,
    /// By layout index
    pub layers: Vec<Option<LayerInput10<'a>>>,
    /// Background colour `[Y, Cb, Cr]`; `None`: draw over what the canvas
    /// holds
    pub background: Option<[u16; 3]>,
}

/// Draw `frame`, on `pool` in strips if given.
pub fn render10(frame: &Frame10, pool: Option<&StripPool>) {
    let h = frame.canvas.height;
    let strips = match pool {
        Some(pool) if pool.threads() > 1 => (pool.threads() * 4).min(h / 8).max(1),
        _ => 1,
    };
    let edges: Vec<usize> = (0..=strips).map(|i| i * h / strips).collect();
    match pool {
        Some(pool) if strips > 1 => pool.run(strips, &|i| render_strip(frame, edges[i], edges[i + 1])),
        _ => render_strip(frame, 0, h),
    }
}

/// Per-thread buffers.
#[derive(Default)]
struct Scratch {
    /// The layer's samples for the span
    src: Vec<u16>,
    /// The canvas's samples of a run
    dst: Vec<u16>,
    /// Levels per pixel, then per sample
    alpha_px: Vec<u16>,
    alpha: Vec<u16>,
    /// Key plane samples
    key: Vec<u16>,
    /// Vertical sums (samples, key)
    acc: Vec<u32>,
    acc_key: Vec<u32>,
    row: Vec<u16>,
    key_row: Vec<u16>,
    tables: Vec<(KeyShape, Box<[u16; 1024]>)>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

fn grow<T: Default + Clone>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

impl Scratch {
    fn table(&mut self, shape: &KeyShape) -> usize {
        if let Some(i) = self.tables.iter().position(|(s, _)| s == shape) {
            return i;
        }
        if self.tables.len() > 16 {
            self.tables.clear();
        }
        self.tables.push((*shape, shape.table()));
        self.tables.len() - 1
    }
}

/// The span of row `y` inside `r`, as pixels `(x0, x1)`: even, inside the
/// canvas (rectangles are on even pixels already; this keeps them there).
fn span(r: &PixelRect, y: usize, width: usize) -> Option<(usize, usize)> {
    let yi = y as i32;
    if r.is_empty() || yi < r.y || yi >= r.y + r.height {
        return None;
    }
    let w = (width & !1) as i32;
    let x0 = (r.x.clamp(0, w) & !1) as usize;
    let x1 = (((r.x + r.width).clamp(0, w) + 1) & !1).min(w) as usize;
    (x0 < x1).then_some((x0, x1))
}

/// Draw rows `y0..y1` of the frame.
pub fn render_strip(frame: &Frame10, y0: usize, y1: usize) {
    let canvas = frame.canvas;
    let width = canvas.width;
    SCRATCH.with(|s| {
        let s = &mut *s.borrow_mut();
        for y in y0..y1 {
            // SAFETY: rows of this strip only.
            let row = unsafe { canvas.row(y) };
            if let Some(bg) = frame.background {
                for r in &frame.plan.background {
                    if let Some((x0, x1)) = span(r, y, width) {
                        v210::fill(row, 2 * x0, 2 * x1, bg);
                    }
                }
            }
            for item in &frame.plan.items {
                match item {
                    Item::Fill { rect, argb, alpha } => {
                        if let Some((x0, x1)) = span(rect, y, width) {
                            let c = kernels10::argb_to_ycbcr10(*argb);
                            let a = (*alpha as u32 * ONE + 127) / 255;
                            v210::mix_color(row, 2 * x0, 2 * x1, c, a);
                        }
                    }
                    Item::Layer {
                        index,
                        picture,
                        visible,
                        opacity,
                    } => {
                        let Some(Some(input)) = frame.layers.get(*index) else {
                            continue;
                        };
                        let opacity = (*opacity as u32 * ONE + 127) / 255;
                        for r in visible {
                            if let Some((x0, x1)) = span(r, y, width) {
                                draw_span(s, row, canvas, input, picture, opacity, y, x0, x1);
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Draw pixels `x0..x1` (even) of canvas row `y` of a layer.
#[allow(clippy::too_many_arguments)]
fn draw_span(
    s: &mut Scratch,
    row: &mut [u8],
    canvas: &Canvas10,
    input: &LayerInput10,
    picture: &PixelRect,
    opacity: u32,
    y: usize,
    x0: usize,
    x1: usize,
) {
    let prep = input.prepared;
    let src = &input.source;
    let (cx0, cy0, _, _) = prep.key.crop;
    let j = (y as i32 - picture.y) as usize;
    let n = x1 - x0;
    let plain = matches!(input.keying, Keying::None) && input.mask.is_none();

    if !prep.unscaled {
        if !filter_span(s, input, picture, j, x0, x1) {
            return;
        }
        if plain {
            put_filtered(s, row, x0, n, opacity);
            return;
        }
        grow(&mut s.alpha_px, n);
        match &input.keying {
            Keying::None => s.alpha_px[..n].fill(ONE as u16),
            Keying::Luma(shape) => {
                let t = s.table(shape);
                let (tables, src16, alpha) = (&s.tables, &s.src, &mut s.alpha_px);
                kernels10::luma_key(&src16[..2 * n], &tables[t].1, &mut alpha[..n]);
            }
            Keying::Linear(shape) if src.key.is_some() => {
                let t = s.table(shape);
                let (tables, key, alpha) = (&s.tables, &s.key, &mut s.alpha_px);
                kernels10::key_levels(&key[..n], &tables[t].1, &mut alpha[..n]);
            }
            Keying::Linear(_) => s.alpha_px[..n].fill(ONE as u16),
        }
        apply_mask(s, input, canvas, y, x0, n);
        kernels10::scale_alpha(&mut s.alpha_px[..n], opacity);
        blend_runs(s, row, x0, n, None);
        return;
    }

    // Unscaled: source pixel of canvas pixel x is sx0 + (x − x0).
    let sy = cy0 as usize + j;
    if sy >= src.height {
        return;
    }
    let sx0 = (cx0 as i64 + x0 as i64 - picture.x as i64) as usize;
    let srow = src.row(sy);
    let aligned = (2 * x0) % 3 == (2 * sx0) % 3;
    if plain {
        put_unscaled(s, row, srow, canvas.width, x0, sx0, n, opacity, aligned);
        return;
    }
    // Levels first: transparent runs never read the fill.
    grow(&mut s.alpha_px, n);
    let mut have_fill = false;
    match &input.keying {
        Keying::None => s.alpha_px[..n].fill(ONE as u16),
        Keying::Luma(shape) => {
            grow(&mut s.src, 2 * n);
            v210::unpack(srow, 2 * sx0, &mut s.src[..2 * n]);
            have_fill = true;
            let t = s.table(shape);
            let (tables, src16, alpha) = (&s.tables, &s.src, &mut s.alpha_px);
            kernels10::luma_key(&src16[..2 * n], &tables[t].1, &mut alpha[..n]);
        }
        Keying::Linear(shape) => match src.key_row(sy) {
            Some(krow) => {
                // A key row at or below the key's start is transparent.
                if !shape.invert && v210::max_key(krow, sx0, sx0 + n) as f32 <= shape.lo {
                    return;
                }
                grow(&mut s.key, n);
                v210::unpack_key(krow, sx0, &mut s.key[..n]);
                let t = s.table(shape);
                kernels10::key_levels(&s.key[..n], &s.tables[t].1, &mut s.alpha_px[..n]);
            }
            None => s.alpha_px[..n].fill(ONE as u16),
        },
    }
    apply_mask(s, input, canvas, y, x0, n);
    kernels10::scale_alpha(&mut s.alpha_px[..n], opacity);
    let fill = if have_fill { None } else { Some((srow, sx0, aligned)) };
    blend_runs(s, row, x0, n, fill);
}

/// Multiply the levels by the layer's wipe mask.
fn apply_mask(s: &mut Scratch, input: &LayerInput10, canvas: &Canvas10, y: usize, x0: usize, n: usize) {
    if let Some(mask) = &input.mask {
        grow(&mut s.key_row, n);
        mask.row_levels(y, x0, &mut s.key_row[..n], canvas.width, canvas.height);
        kernels10::mul_alpha(&mut s.alpha_px[..n], &s.key_row[..n]);
    }
}

/// An unscaled, unkeyed span: copied or mixed as words when the source's
/// words line up with the canvas's, else through 16-bit samples.
#[allow(clippy::too_many_arguments)]
fn put_unscaled(
    s: &mut Scratch,
    row: &mut [u8],
    srow: &[u8],
    width: usize,
    x0: usize,
    sx0: usize,
    n: usize,
    opacity: u32,
    aligned: bool,
) {
    let (d0, s0) = (2 * x0, 2 * sx0);
    if aligned {
        if opacity >= ONE && d0 == s0 && x0 == 0 && n == (width & !1) && srow.len() == row.len() {
            // A whole row in place: the bytes, padding included.
            row.copy_from_slice(srow);
            return;
        }
        let shift = (s0 as isize - d0 as isize) / 3 * 4;
        let srow = shifted(srow, shift, row.len());
        if opacity >= ONE {
            v210::copy(row, &srow, d0, d0 + 2 * n);
        } else {
            v210::mix(row, &srow, d0, d0 + 2 * n, opacity);
        }
        return;
    }
    grow(&mut s.src, 2 * n);
    v210::unpack(srow, s0, &mut s.src[..2 * n]);
    put_filtered(s, row, x0, n, opacity);
}

/// `s.src` (2·n samples) into the row at pixel `x0` with one level.
fn put_filtered(s: &mut Scratch, row: &mut [u8], x0: usize, n: usize, opacity: u32) {
    if opacity >= ONE {
        v210::pack(row, 2 * x0, &s.src[..2 * n]);
    } else {
        grow(&mut s.dst, 2 * n);
        v210::unpack(row, 2 * x0, &mut s.dst[..2 * n]);
        kernels10::mix16(&mut s.dst[..2 * n], &s.src[..2 * n], opacity);
        v210::pack(row, 2 * x0, &s.dst[..2 * n]);
    }
}

/// `row` offset by `shift` bytes (whole words), padded so that indices up to
/// `len` are valid. Borrowed when the shift is 0 or positive.
fn shifted(row: &[u8], shift: isize, len: usize) -> std::borrow::Cow<'_, [u8]> {
    if shift >= 0 {
        let s = shift as usize;
        if s + len <= row.len() {
            return std::borrow::Cow::Borrowed(&row[s..s + len]);
        }
        let mut v = vec![0u8; len];
        let n = row.len().saturating_sub(s).min(len);
        v[..n].copy_from_slice(&row[s..s + n]);
        std::borrow::Cow::Owned(v)
    } else {
        let s = (-shift) as usize;
        let mut v = vec![0u8; len];
        let n = len.saturating_sub(s).min(row.len());
        v[s..s + n].copy_from_slice(&row[..n]);
        std::borrow::Cow::Owned(v)
    }
}

/// Blend a layer's span (pixel `x0`, `n` pixels) into the row with the
/// levels in `s.alpha_px`, in runs of 48 pixels: transparent runs are
/// skipped, opaque runs written, the rest blended. The layer's samples are
/// `s.src`, or (`fill`) read here from the source row (`srow`, its first
/// pixel, whether its words line up) only for the runs that show.
fn blend_runs(s: &mut Scratch, row: &mut [u8], x0: usize, n: usize, fill: Option<(&[u8], usize, bool)>) {
    const RUN: usize = 48;
    grow(&mut s.alpha, 2 * n);
    grow(&mut s.dst, 2 * n);
    grow(&mut s.src, 2 * n);
    let mut i = 0;
    while i < n {
        let m = RUN.min(n - i);
        let (a0, a1) = (2 * i, 2 * (i + m));
        match kernels10::uniform(&s.alpha_px[i..i + m]) {
            Some(false) => {}
            Some(true) => match fill {
                Some((srow, sx0, true)) => {
                    let (d0, s0) = (2 * (x0 + i), 2 * (sx0 + i));
                    let shift = (s0 as isize - d0 as isize) / 3 * 4;
                    let srow = shifted(srow, shift, row.len());
                    v210::copy(row, &srow, d0, d0 + 2 * m);
                }
                Some((srow, sx0, false)) => {
                    v210::unpack(srow, 2 * (sx0 + i), &mut s.src[a0..a1]);
                    v210::pack(row, 2 * (x0 + i), &s.src[a0..a1]);
                }
                None => v210::pack(row, 2 * (x0 + i), &s.src[a0..a1]),
            },
            None => {
                if let Some((srow, sx0, _)) = fill {
                    v210::unpack(srow, 2 * (sx0 + i), &mut s.src[a0..a1]);
                }
                kernels10::alpha_to_samples(&s.alpha_px[i..i + m], &mut s.alpha[a0..a1]);
                let d = &mut s.dst[a0..a1];
                v210::unpack(row, 2 * (x0 + i), d);
                kernels10::blend16(d, &s.src[a0..a1], &s.alpha[a0..a1]);
                v210::pack(row, 2 * (x0 + i), d);
            }
        }
        i += m;
    }
}

/// `(sum + total / 2) / total` with a multiply: `total` is the same for a
/// whole layer.
#[derive(Clone, Copy)]
struct Divide {
    half: u64,
    mul: u64,
}

impl Divide {
    fn new(total: u32) -> Divide {
        let total = total.max(1) as u64;
        Divide {
            half: total / 2,
            mul: (1u64 << 40).div_ceil(total),
        }
    }

    #[inline(always)]
    fn div(self, sum: u32) -> u16 {
        (((sum as u64 + self.half) * self.mul) >> 40).min(1023) as u16
    }
}

/// Filter the picture's pixels `x0..x1` of canvas row `y = picture.y + j`
/// into `s.src` (and the key into `s.key`). `false`: nothing to draw.
fn filter_span(
    s: &mut Scratch,
    input: &LayerInput10,
    picture: &PixelRect,
    j: usize,
    x0: usize,
    x1: usize,
) -> bool {
    let prep = input.prepared;
    let src = &input.source;
    if j >= prep.y.len {
        return false;
    }
    let n = x1 - x0;
    // Outputs inside the picture.
    let ox0 = (x0 as i64 - picture.x as i64) as usize;
    let ox1 = ox0 + n;
    if ox1 > prep.luma_x.len {
        return false;
    }
    let key = matches!(input.keying, Keying::Linear(_)) && src.key.is_some();
    if let (Some(kx), Some(ky)) = (prep.luma_x.box_k, prep.y.box_k) {
        if prep.chroma_x.box_k == Some(kx) && ky * 1023 <= u16::MAX as u32 && !key {
            filter_box(s, input, j, ox0, n, kx as usize, ky as usize);
            return true;
        }
    }
    let (lx0, lx1) = prep.luma_x.source_range(ox0, ox1);
    let (cq0, cq1) = prep.chroma_x.source_range(ox0 / 2, ox1.div_ceil(2).min(prep.chroma_x.len));
    // Source pixels to read: even start, both channels' windows.
    let p0 = lx0.min(2 * cq0) & !1;
    let p1 = lx1.max(2 * cq1).min(src.width.div_ceil(2) * 2);
    let p1 = p1.max(p0);
    let np = p1 - p0;
    // Padding: taps may reach past the last read pixel (zero weight).
    let pad = 2 * (prep.luma_x.taps + 2 * prep.chroma_x.taps + 4);
    grow(&mut s.acc, 2 * np + pad);
    grow(&mut s.row, 2 * np);
    let acc = &mut s.acc[..2 * np + pad];
    acc.fill(0);
    if key {
        grow(&mut s.acc_key, np + pad);
        grow(&mut s.key_row, np);
        s.acc_key[..np + pad].fill(0);
    }
    let w = prep.y.weights(j);
    let start = prep.y.start[j] as usize;
    for (t, &wt) in w.iter().enumerate() {
        if wt == 0 {
            continue;
        }
        let sy = (start + t).min(src.height - 1);
        let srow = src.row(sy);
        let r = &mut s.row[..2 * np];
        v210::unpack(srow, 2 * p0, r);
        let wt = wt as u32;
        acc_rows(&mut acc[..2 * np], r, wt);
        if key {
            let kr = &mut s.key_row[..np];
            v210::unpack_key(src.key_row(sy).unwrap(), p0, kr);
            acc_rows(&mut s.acc_key[..np], kr, wt);
        }
    }
    let div = Divide::new(prep.y.total * prep.luma_x.total);
    grow(&mut s.src, 2 * n);
    let out = &mut s.src[..2 * n];
    // Luma: sample 2·p + 1 of pixel p.
    let lt = prep.luma_x.taps;
    for o in 0..n {
        let jx = ox0 + o;
        let st = prep.luma_x.start[jx] as usize - p0;
        let ws = prep.luma_x.weights(jx);
        let mut sum = 0u32;
        for t in 0..lt {
            sum += acc[2 * (st + t) + 1] * ws[t] as u32;
        }
        out[2 * o + 1] = div.div(sum);
    }
    // Chroma: pair q is samples 4q (Cb) and 4q + 2 (Cr).
    let ct = prep.chroma_x.taps;
    let cdiv = Divide::new(prep.y.total * prep.chroma_x.total);
    for o in 0..n / 2 {
        let jq = ox0 / 2 + o;
        if jq >= prep.chroma_x.len {
            break;
        }
        let st = prep.chroma_x.start[jq] as usize - p0 / 2;
        let ws = prep.chroma_x.weights(jq);
        let (mut cb, mut cr) = (0u32, 0u32);
        for t in 0..ct {
            let w = ws[t] as u32;
            cb += acc[4 * (st + t)] * w;
            cr += acc[4 * (st + t) + 2] * w;
        }
        out[4 * o] = cdiv.div(cb);
        out[4 * o + 2] = cdiv.div(cr);
    }
    if key {
        grow(&mut s.key, n);
        for o in 0..n {
            let jx = ox0 + o;
            let st = prep.luma_x.start[jx] as usize - p0;
            let ws = prep.luma_x.weights(jx);
            let mut sum = 0u32;
            for t in 0..lt {
                sum += s.acc_key[st + t] * ws[t] as u32;
            }
            s.key[o] = div.div(sum);
        }
    }
    true
}

/// Whole-number downscales (`kx` by `ky`, chroma by `kx` too): sums of
/// whole boxes, vertical in `u16`, no weights.
#[allow(clippy::too_many_arguments)]
fn filter_box(s: &mut Scratch, input: &LayerInput10, j: usize, ox0: usize, n: usize, kx: usize, ky: usize) {
    let prep = input.prepared;
    let src = &input.source;
    let p0 = prep.luma_x.start[ox0] as usize;
    let np = n * kx;
    let sy0 = prep.y.start[j] as usize;
    grow(&mut s.row, 2 * np);
    grow(&mut s.dst, 2 * np);
    let acc = &mut s.dst[..2 * np];
    v210::unpack(src.row(sy0.min(src.height - 1)), 2 * p0, acc);
    for t in 1..ky {
        let r = &mut s.row[..2 * np];
        v210::unpack(src.row((sy0 + t).min(src.height - 1)), 2 * p0, r);
        add_rows(acc, r);
    }
    let div = Divide::new((kx * ky) as u32);
    grow(&mut s.src, 2 * n);
    let out = &mut s.src[..2 * n];
    // Output pair q: source pixels p0 + 2q·kx ..; its samples start at
    // 4q·kx (pairs of the source: kx of them).
    if kx == 2 {
        for q in 0..n / 2 {
            let a = &acc[8 * q..8 * q + 8];
            out[4 * q] = div.div(a[0] as u32 + a[4] as u32);
            out[4 * q + 1] = div.div(a[1] as u32 + a[3] as u32);
            out[4 * q + 2] = div.div(a[2] as u32 + a[6] as u32);
            out[4 * q + 3] = div.div(a[5] as u32 + a[7] as u32);
        }
        return;
    }
    for q in 0..n / 2 {
        let a = &acc[4 * q * kx..4 * (q + 1) * kx];
        let (mut cb, mut cr, mut y0, mut y1) = (0u32, 0u32, 0u32, 0u32);
        for t in 0..kx {
            cb += a[4 * t] as u32;
            cr += a[4 * t + 2] as u32;
        }
        // Luma: pixels 0..kx and kx..2kx of the box pair (sample 2p + 1).
        for p in 0..kx {
            y0 += a[2 * p + 1] as u32;
            y1 += a[2 * (kx + p) + 1] as u32;
        }
        out[4 * q] = div.div(cb);
        out[4 * q + 1] = div.div(y0);
        out[4 * q + 2] = div.div(cr);
        out[4 * q + 3] = div.div(y1);
    }
}
