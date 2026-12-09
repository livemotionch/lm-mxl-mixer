//! 10-bit kernels on unpacked samples (UYVY order, one `u16` per sample, see
//! [`super::v210`]): blends with a level per sample, keys, and the colour
//! of fills.
//!
//! Levels (alpha, opacity, mix) are Q15: `0..=32768`, 32768 = opaque.

// Index loops over several slices at once are intentional here.
#![allow(clippy::needless_range_loop)]

use super::kernels::{level, multiversion};

/// Q15 one.
pub const ONE: u32 = 32768;

/// `dst = dst + (src − dst) · a / 32768`, one level for all samples.
pub fn mix16(dst: &mut [u16], src: &[u16], a: u32) {
    #[allow(unused_assignments, unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the CPU has the features (checked at run time).
        done = match level() {
            2 => unsafe { super::simd10::mix16_avx2(dst, src, a) },
            1 => unsafe { super::simd10::mix16_ssse3(dst, src, a) },
            _ => 0,
        };
    }
    mix16_scalar(&mut dst[done..], &src[done.min(src.len())..], a)
}

pub fn mix16_scalar(dst: &mut [u16], src: &[u16], a: u32) {
    let n = dst.len().min(src.len());
    let a = a.min(ONE) as i32;
    for i in 0..n {
        let d = dst[i] as i32;
        dst[i] = (d + (((src[i] as i32 - d) * a + 16384) >> 15)) as u16;
    }
}

/// `dst = dst + (src − dst) · alpha / 32768`, a level per sample.
pub fn blend16(dst: &mut [u16], src: &[u16], alpha: &[u16]) {
    #[allow(unused_assignments, unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the CPU has the features (checked at run time).
        done = match level() {
            2 => unsafe { super::simd10::blend16_avx2(dst, src, alpha) },
            1 => unsafe { super::simd10::blend16_ssse3(dst, src, alpha) },
            _ => 0,
        };
    }
    let n = dst.len().min(src.len()).min(alpha.len());
    blend16_scalar(&mut dst[done..n], &src[done..n], &alpha[done..n])
}

pub fn blend16_scalar(dst: &mut [u16], src: &[u16], alpha: &[u16]) {
    let n = dst.len().min(src.len()).min(alpha.len());
    for i in 0..n {
        let d = dst[i] as i32;
        let a = alpha[i].min(ONE as u16) as i32;
        dst[i] = (d + (((src[i] as i32 - d) * a + 16384) >> 15)) as u16;
    }
}

/// Black of the samples of a premultiplied blend, which start at a chroma
/// sample (UYVY order: even samples chroma 512, odd luma 64).
#[inline(always)]
fn black_of(i: usize) -> i32 {
    if i.is_multiple_of(2) {
        512
    } else {
        64
    }
}

/// Lowest and highest sample a premultiplied blend writes (the legal
/// 10-bit range: 0–3 and 1020–1023 are reserved in SDI).
pub const LEGAL: (i32, i32) = (4, 1019);

/// A premultiplied fill over `dst` (2.2): `dst + (src − black) − (dst −
/// black) · alpha / 32768` around the black point (Y 64, Cb/Cr 512), a
/// level per sample, clamped to [`LEGAL`]. The slices start at a chroma
/// sample.
pub fn premul16(dst: &mut [u16], src: &[u16], alpha: &[u16]) {
    #[allow(unused_assignments, unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the CPU has the features (checked at run time).
        done = match level() {
            2 => unsafe { super::simd10::premul16_avx2(dst, src, alpha, None) },
            1 => unsafe { super::simd10::premul16_ssse3(dst, src, alpha, None) },
            _ => 0,
        };
    }
    let n = dst.len().min(src.len()).min(alpha.len());
    premul16_scalar(&mut dst[done..n], &src[done..n], &alpha[done..n], None)
}

/// [`premul16`] with the fill scaled by `m` per sample (a fade, a wipe of
/// the layer: fill and key scaled together, `alpha` holds key · m):
/// `dst + (src − black) · m − (dst − black) · alpha`.
pub fn premul16_m(dst: &mut [u16], src: &[u16], alpha: &[u16], m: &[u16]) {
    #[allow(unused_assignments, unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the CPU has the features (checked at run time).
        done = match level() {
            2 => unsafe { super::simd10::premul16_avx2(dst, src, alpha, Some(m)) },
            1 => unsafe { super::simd10::premul16_ssse3(dst, src, alpha, Some(m)) },
            _ => 0,
        };
    }
    let n = dst.len().min(src.len()).min(alpha.len()).min(m.len());
    premul16_scalar(
        &mut dst[done..n],
        &src[done..n],
        &alpha[done..n],
        Some(&m[done..n]),
    )
}

/// The scalar twin of [`premul16`] and [`premul16_m`]. `dst` must start at
/// a chroma sample (an even sample of the row).
pub fn premul16_scalar(dst: &mut [u16], src: &[u16], alpha: &[u16], m: Option<&[u16]>) {
    let n = dst.len().min(src.len()).min(alpha.len());
    for i in 0..n {
        let b = black_of(i);
        let d = dst[i] as i32;
        let a = alpha[i].min(ONE as u16) as i32;
        let mut f = src[i] as i32 - b;
        if let Some(m) = m {
            f = (f * m[i].min(ONE as u16) as i32 + 16384) >> 15;
        }
        let v = d - (((d - b) * a + 16384) >> 15) + f;
        dst[i] = v.clamp(LEGAL.0, LEGAL.1) as u16;
    }
}

multiversion! {
    /// Premultiply planar samples by their key (a straight v210a source
    /// that is scaled, 2.2): `v = black + (v − black) · α`, α from the key
    /// in video range (64 → 0, 940 → 1); a chroma sample takes the mean α
    /// of its two pixels. `key` and `y` have 2 · `cb.len()` samples.
    pub fn premultiply_planar(y: &mut [u16], cb: &mut [u16], cr: &mut [u16], key: &[u16]) {
        let n = cb.len().min(cr.len()).min(y.len() / 2).min(key.len() / 2);
        // Q15 level of a key: (k − 64) / 876 by a multiply (exact at 64,
        // 502 and 940).
        let level = |k: u16| (((k as i32 - 64).clamp(0, 876) * 38305 + 512) >> 10).min(ONE as i32);
        let pm = |v: u16, a: i32, b: i32| (b + (((v as i32 - b) * a + 16384) >> 15)) as u16;
        for i in 0..n {
            let a0 = level(key[2 * i]);
            let a1 = level(key[2 * i + 1]);
            let ac = (a0 + a1 + 1) >> 1;
            y[2 * i] = pm(y[2 * i], a0, 64);
            y[2 * i + 1] = pm(y[2 * i + 1], a1, 64);
            cb[i] = pm(cb[i], ac, 512);
            cr[i] = pm(cr[i], ac, 512);
        }
    }
}

multiversion! {
    /// Levels per sample from levels per pixel (`px` covers whole pixel
    /// pairs): a luma sample takes its pixel's level, the pair's chroma the
    /// mean of the two.
    pub fn alpha_to_samples(px: &[u16], out: &mut [u16]) {
        for (p, o) in px.chunks_exact(2).zip(out.chunks_exact_mut(4)) {
            let (a0, a1) = (p[0], p[1]);
            let c = ((a0 as u32 + a1 as u32 + 1) / 2) as u16;
            o[0] = c;
            o[1] = a0;
            o[2] = c;
            o[3] = a1;
        }
    }
}

multiversion! {
    /// Scale levels by `opacity` (Q15).
    pub fn scale_alpha(alpha: &mut [u16], opacity: u32) {
        if opacity >= ONE {
            return;
        }
        for a in alpha.iter_mut() {
            *a = ((*a as u32 * opacity + 16384) >> 15) as u16;
        }
    }
}

multiversion! {
    /// `a = a · m` (Q15 levels).
    pub fn mul_alpha(alpha: &mut [u16], m: &[u16]) {
        for (a, &m) in alpha.iter_mut().zip(m) {
            *a = ((*a as u32 * m as u32 + 16384) >> 15) as u16;
        }
    }
}

multiversion! {
    /// Whether every level is 0 (`Some(false)`), every level is one
    /// (`Some(true)`), or neither (`None`).
    pub fn uniform(alpha: &[u16]) -> Option<bool> {
        let (mut or, mut and) = (0u16, u16::MAX);
        for &a in alpha {
            or |= a;
            // Levels are at most 32768: bit 15 is set only for "one".
            and &= a;
        }
        if or == 0 {
            Some(false)
        } else if and & 0x8000 != 0 {
            Some(true)
        } else {
            None
        }
    }
}

/// How a key level is made from a signal (a key plane or the fill's luma),
/// as 10-bit levels: `a = clamp((v − lo) · gain / span)`, inverted if asked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyShape {
    /// Signal level where the key starts (10-bit)
    pub lo: f32,
    /// Signal range from transparent to opaque (10-bit, > 0)
    pub span: f32,
    pub invert: bool,
}

impl KeyShape {
    /// A key plane in video range (64 → 0, 940 → 1), with `clip` (0–1:
    /// raises the level where the key starts) and `gain` (≥ 1: steeper).
    pub fn linear(clip: f32, gain: f32, invert: bool) -> KeyShape {
        let clip = clip.clamp(0.0, 1.0);
        let gain = gain.max(0.01);
        let lo = 64.0 + clip * 876.0;
        KeyShape {
            lo,
            span: ((940.0 - lo) / gain).max(1.0),
            invert,
        }
    }

    /// A luma key: transparent below `clip`, opaque `soft` above it (both
    /// fractions of the video range).
    pub fn luma(clip: f32, soft: f32, invert: bool) -> KeyShape {
        KeyShape {
            lo: 64.0 + clip.clamp(0.0, 1.0) * 876.0,
            span: (soft.clamp(0.0, 1.0) * 876.0).max(1.0),
            invert,
        }
    }

    /// Q15 level of a signal value.
    #[inline]
    pub fn level(&self, v: u16) -> u16 {
        let a = ((v as f32 - self.lo) / self.span).clamp(0.0, 1.0);
        let a = if self.invert { 1.0 - a } else { a };
        (a * ONE as f32).round() as u16
    }

    /// A lookup table over all 10-bit values.
    pub fn table(&self) -> Box<[u16; 1024]> {
        let mut t = Box::new([0u16; 1024]);
        for (v, a) in t.iter_mut().enumerate() {
            *a = self.level(v as u16);
        }
        t
    }
}

multiversion! {
    /// Per-pixel levels of a luma key from unpacked samples (UYVY order).
    pub fn luma_key(samples: &[u16], table: &[u16; 1024], out: &mut [u16]) {
        for (p, o) in samples.chunks_exact(2).zip(out.iter_mut()) {
            *o = table[(p[1] & 0x3FF) as usize];
        }
    }
}

multiversion! {
    /// Per-pixel levels from key samples.
    pub fn key_levels(key: &[u16], table: &[u16; 1024], out: &mut [u16]) {
        for (k, o) in key.iter().zip(out.iter_mut()) {
            *o = table[(*k & 0x3FF) as usize];
        }
    }
}

/// BT.709 video-range 10-bit `[Y, Cb, Cr]` of an ARGB colour.
pub fn argb_to_ycbcr10(argb: u32) -> [u16; 3] {
    let r = ((argb >> 16) & 0xFF) as f64 / 255.0;
    let g = ((argb >> 8) & 0xFF) as f64 / 255.0;
    let b = (argb & 0xFF) as f64 / 255.0;
    let (kr, kb) = (0.2126, 0.0722);
    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
    let cb = (b - y) / (2.0 * (1.0 - kb));
    let cr = (r - y) / (2.0 * (1.0 - kr));
    [
        (64.0 + 876.0 * y).round().clamp(4.0, 1019.0) as u16,
        (512.0 + 896.0 * cb).round().clamp(4.0, 1019.0) as u16,
        (512.0 + 896.0 * cr).round().clamp(4.0, 1019.0) as u16,
    ]
}

/// Black in 10-bit video range.
pub const BLACK10: [u16; 3] = [64, 512, 512];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours() {
        assert_eq!(argb_to_ycbcr10(0xFF00_0000), BLACK10);
        assert_eq!(argb_to_ycbcr10(0xFFFF_FFFF), [940, 512, 512]);
        // 100% red in BT.709 10-bit: Y 250, Cb 409, Cr 960
        assert_eq!(argb_to_ycbcr10(0xFFFF_0000), [250, 409, 960]);
    }

    #[test]
    fn keys() {
        let k = KeyShape::linear(0.0, 1.0, false);
        assert_eq!(k.level(64), 0);
        assert_eq!(k.level(940), ONE as u16);
        assert_eq!(k.level(1023), ONE as u16);
        assert_eq!(k.level(0), 0);
        assert!((k.level(502) as i32 - 16384).abs() <= 1);
        let inv = KeyShape::linear(0.0, 1.0, true);
        assert_eq!(inv.level(64), ONE as u16);
        let l = KeyShape::luma(0.5, 0.1, false);
        assert_eq!(l.level(64 + 438), 0);
        assert_eq!(l.level(64 + 438 + 88), ONE as u16);
    }

    #[test]
    fn blends() {
        let mut d = vec![100u16, 200, 900, 64];
        blend16(&mut d, &[900, 200, 100, 940], &[0, 16384, 32768, 16384]);
        assert_eq!(d, vec![100, 200, 100, 502]);
        let mut s = [0u16; 8];
        alpha_to_samples(&[0, 32768, 100, 300], &mut s);
        assert_eq!(s, [16384, 0, 16384, 32768, 200, 100, 200, 300]);
        assert_eq!(uniform(&[0, 0]), Some(false));
        assert_eq!(uniform(&[32768, 32768]), Some(true));
        assert_eq!(uniform(&[0, 32768]), None);
    }

    #[test]
    fn premultiplied_blends() {
        // Samples Cb Y Cr Y: a premultiplied fill over a grey canvas.
        let grey = [512u16, 502, 512, 502];
        // Opaque: the fill.
        let mut d = grey.to_vec();
        premul16(&mut d, &[600, 900, 400, 800], &[ONE as u16; 4]);
        assert_eq!(d, vec![600, 900, 400, 800]);
        // Transparent, black fill: the canvas.
        let mut d = grey.to_vec();
        premul16(&mut d, &[512, 64, 512, 64], &[0; 4]);
        assert_eq!(d, grey.to_vec());
        // Half: white at α ½ is 64 + 438 = 502 premultiplied; over grey
        // (502): 502 + 438 − 219 = 721, what straight white at ½ gives.
        let mut d = grey.to_vec();
        premul16(&mut d, &[512, 502, 512, 502], &[16384; 4]);
        assert_eq!(d, vec![512, 721, 512, 721]);
        let mut s = grey.to_vec();
        blend16(&mut s, &[512, 940, 512, 940], &[16384; 4]);
        assert_eq!(s, d);
        // A fill brighter than its key allows is clamped, never wraps.
        let mut d = vec![512u16, 1000, 512, 1000];
        premul16(&mut d, &[512, 1000, 512, 1000], &[0; 4]);
        assert_eq!(d, vec![512, 1019, 512, 1019]);
        // Faded to ½ (m ½, alpha = key · m = ½ for an opaque key).
        let mut d = grey.to_vec();
        premul16_m(&mut d, &[512, 940, 512, 940], &[16384; 4], &[16384; 4]);
        assert_eq!(d, vec![512, 721, 512, 721]);
    }

    #[test]
    fn premultiply_planar_by_key() {
        let mut y = vec![940u16, 940, 940, 940];
        let mut cb = vec![800u16, 800];
        let mut cr = vec![300u16, 300];
        premultiply_planar(&mut y, &mut cb, &mut cr, &[940, 64, 502, 502]);
        assert_eq!(y, vec![940, 64, 502, 502]);
        // The pair's mean: ½.
        assert_eq!(cb, vec![656, 656]);
        assert_eq!(cr, vec![406, 406]);
    }

    #[test]
    fn simd_matches_scalar() {
        let mut x = 12345u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let n = 1000;
        let d: Vec<u16> = (0..n).map(|_| (next() % 1024) as u16).collect();
        let s: Vec<u16> = (0..n).map(|_| (next() % 1024) as u16).collect();
        let a: Vec<u16> = (0..n)
            .map(|i| [0, 32768, (next() % 32769) as u16][i % 3])
            .collect();
        let (mut d1, mut d2) = (d.clone(), d.clone());
        blend16(&mut d1, &s, &a);
        blend16_scalar(&mut d2, &s, &a);
        assert_eq!(d1, d2);
        for level in [0u32, 1, 16384, 32767, 32768] {
            let (mut d1, mut d2) = (d.clone(), d.clone());
            mix16(&mut d1, &s, level);
            mix16_scalar(&mut d2, &s, level);
            assert_eq!(d1, d2, "{level}");
        }
        // Premultiplied, also past the legal range (clamped the same way).
        let m: Vec<u16> = (0..n)
            .map(|i| [0, 32768, (next() % 32769) as u16][(i + 1) % 3])
            .collect();
        for start in [0usize, 2, 16] {
            let (mut d1, mut d2) = (d[start..].to_vec(), d[start..].to_vec());
            premul16(&mut d1, &s[start..], &a[start..]);
            premul16_scalar(&mut d2, &s[start..], &a[start..], None);
            assert_eq!(d1, d2, "premul from {start}");
            let (mut d1, mut d2) = (d[start..].to_vec(), d[start..].to_vec());
            premul16_m(&mut d1, &s[start..], &a[start..], &m[start..]);
            premul16_scalar(&mut d2, &s[start..], &a[start..], Some(&m[start..]));
            assert_eq!(d1, d2, "premul m from {start}");
        }
    }
}
