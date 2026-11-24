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
    #[inline]
    fn level(&self, x: usize, y: usize, width: usize, height: usize) -> u16 {
        let u = (x as f32 + 0.5) / width as f32;
        let v = (y as f32 + 0.5) / height as f32;
        let mut value = self.pattern.value(u, v, width as f32 / height as f32);
        if self.reverse {
            value = 1.0 - value;
        }
        let s = self.soft.max(0.0);
        let p = self.progress.clamp(0.0, 1.0);
        let a = if s <= 0.0 {
            if value < p {
                1.0
            } else {
                0.0
            }
        } else {
            ((p * (1.0 + s) - value) / s).clamp(0.0, 1.0)
        };
        (a * ONE as f32).round() as u16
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
    /// Background colour `[Y, Cb, Cr]`
    pub background: [u16; 3],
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
            for r in &frame.plan.background {
                if let Some((x0, x1)) = span(r, y, width) {
                    v210::fill(row, 2 * x0, 2 * x1, frame.background);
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

    if prep.unscaled {
        let sy = cy0 as usize + j;
        if sy >= src.height {
            return;
        }
        let sx0 = (cx0 as i64 + x0 as i64 - picture.x as i64) as usize;
        let srow = src.row(sy);
        if plain {
            let (d0, s0) = (2 * x0, 2 * sx0);
            if d0 % 3 == s0 % 3 {
                // Whole words line up: copy or mix the words in place.
                if opacity >= ONE && d0 == s0 && x0 == 0 && x1 == (canvas.width & !1) && srow.len() == row.len() {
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
        }
        grow(&mut s.src, 2 * n);
        v210::unpack(srow, 2 * sx0, &mut s.src[..2 * n]);
        if plain {
            if opacity >= ONE {
                v210::pack(row, 2 * x0, &s.src[..2 * n]);
            } else {
                grow(&mut s.dst, 2 * n);
                v210::unpack(row, 2 * x0, &mut s.dst[..2 * n]);
                kernels10::mix16(&mut s.dst[..2 * n], &s.src[..2 * n], opacity);
                v210::pack(row, 2 * x0, &s.dst[..2 * n]);
            }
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
            Keying::Linear(shape) => match src.key_row(sy) {
                Some(krow) => {
                    grow(&mut s.key, n);
                    v210::unpack_key(krow, sx0, &mut s.key[..n]);
                    let t = s.table(shape);
                    kernels10::key_levels(&s.key[..n], &s.tables[t].1, &mut s.alpha_px[..n]);
                }
                None => s.alpha_px[..n].fill(ONE as u16),
            },
        }
    } else {
        if !filter_span(s, input, picture, j, x0, x1) {
            return;
        }
        if plain {
            if opacity >= ONE {
                v210::pack(row, 2 * x0, &s.src[..2 * n]);
            } else {
                grow(&mut s.dst, 2 * n);
                v210::unpack(row, 2 * x0, &mut s.dst[..2 * n]);
                kernels10::mix16(&mut s.dst[..2 * n], &s.src[..2 * n], opacity);
                v210::pack(row, 2 * x0, &s.dst[..2 * n]);
            }
            return;
        }
        // Levels: the filtered key, or a luma key of the filtered picture.
        grow(&mut s.alpha_px, n);
        match &input.keying {
            Keying::None => s.alpha_px[..n].fill(ONE as u16),
            Keying::Luma(shape) => {
                let t = s.table(shape);
                let (tables, src16, alpha) = (&s.tables, &s.src, &mut s.alpha_px);
                kernels10::luma_key(&src16[..2 * n], &tables[t].1, &mut alpha[..n]);
            }
            Keying::Linear(shape) => {
                if src.key.is_some() {
                    let t = s.table(shape);
                    let (tables, key, alpha) = (&s.tables, &s.key, &mut s.alpha_px);
                    kernels10::key_levels(&key[..n], &tables[t].1, &mut alpha[..n]);
                } else {
                    s.alpha_px[..n].fill(ONE as u16);
                }
            }
        }
    }
    if let Some(mask) = &input.mask {
        for i in 0..n {
            let m = mask.level(x0 + i, y, canvas.width, canvas.height) as u32;
            s.alpha_px[i] = ((s.alpha_px[i] as u32 * m + 16384) >> 15) as u16;
        }
    }
    blend_runs(s, row, x0, n, opacity);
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

/// Blend `s.src` (2·n samples at pixel `x0`) into the row with the levels
/// in `s.alpha_px` times `opacity`, in runs of 48 pixels: transparent runs
/// are skipped, opaque runs packed, the rest blended.
fn blend_runs(s: &mut Scratch, row: &mut [u8], x0: usize, n: usize, opacity: u32) {
    const RUN: usize = 48;
    grow(&mut s.alpha, 2 * n);
    grow(&mut s.dst, 2 * n);
    kernels10::scale_alpha(&mut s.alpha_px[..n], opacity);
    kernels10::alpha_to_samples(&s.alpha_px[..n], &mut s.alpha[..2 * n]);
    let mut i = 0;
    while i < n {
        let m = RUN.min(n - i);
        let (a0, a1) = (2 * i, 2 * (i + m));
        match kernels10::uniform(&s.alpha[a0..a1]) {
            Some(false) => {}
            Some(true) => v210::pack(row, 2 * (x0 + i), &s.src[a0..a1]),
            None => {
                let d = &mut s.dst[a0..a1];
                v210::unpack(row, 2 * (x0 + i), d);
                kernels10::blend16(d, &s.src[a0..a1], &s.alpha[a0..a1]);
                v210::pack(row, 2 * (x0 + i), d);
            }
        }
        i += m;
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
    let key = matches!(input.keying, Keying::Linear(_)) && src.key.is_some();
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
        for i in 0..2 * np {
            acc[i] += r[i] as u32 * wt;
        }
        if key {
            let kr = &mut s.key_row[..np];
            v210::unpack_key(src.key_row(sy).unwrap(), p0, kr);
            for i in 0..np {
                s.acc_key[i] += kr[i] as u32 * wt;
            }
        }
    }
    let total = prep.y.total * prep.luma_x.total;
    let half = total / 2;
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
        out[2 * o + 1] = ((sum + half) / total).min(1023) as u16;
    }
    // Chroma: pair q is samples 4q (Cb) and 4q + 2 (Cr).
    let ct = prep.chroma_x.taps;
    let ctotal = prep.y.total * prep.chroma_x.total;
    let chalf = ctotal / 2;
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
        out[4 * o] = ((cb + chalf) / ctotal).min(1023) as u16;
        out[4 * o + 2] = ((cr + chalf) / ctotal).min(1023) as u16;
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
            s.key[o] = ((sum + half) / total).min(1023) as u16;
        }
    }
    true
}
