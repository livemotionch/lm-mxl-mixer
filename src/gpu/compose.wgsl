// The GPU compositor's kernels (docs/gpu-backend.md §3): the 10-bit
// renderer's arithmetic (src/compositor/render10.rs, kernels10.rs,
// scale10.rs) on v210 frames in device memory, one thread per v210 word
// (3 samples), so no two threads write the same word.
//
// Each dispatch reads its parameters from `p` at `pc.off` (layout in
// src/gpu/params.rs, the `P_*` constants); tables and key lookup tables are
// in `p` too, at offsets the parameters give.

struct Pc {
    off: u32,
    pad: u32,
}
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read_write> canvas: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<u32>;

const ONE: i32 = 32768;

// Parameter indices (src/gpu/params.rs).
const CANVAS_STRIDE: u32 = 0u;
const Y0: u32 = 1u;
const ROWS: u32 = 2u;
const W0: u32 = 3u;
const WORDS: u32 = 4u;
const S0: u32 = 5u;
const S1: u32 = 6u;
// fill
const COLOR_Y: u32 = 7u;
const COLOR_CB: u32 = 8u;
const COLOR_CR: u32 = 9u;
const COLOR_A: u32 = 10u;
// layer
const PIC_X: u32 = 7u;
const PIC_Y: u32 = 8u;
const SRC_STRIDE: u32 = 9u;
const KEY_OFF: u32 = 10u;
const KEY_STRIDE: u32 = 11u;
const SRC_W: u32 = 12u;
const SRC_H: u32 = 13u;
const CROP_X0: u32 = 14u;
const CROP_Y0: u32 = 15u;
const FLAGS: u32 = 16u;
const OPACITY: u32 = 17u;
const LUT: u32 = 18u;
const MASK_PATTERN: u32 = 19u;
const MASK_PROGRESS: u32 = 20u;
const MASK_SOFT: u32 = 21u;
const CANVAS_W: u32 = 22u;
const CANVAS_H: u32 = 23u;
const J0: u32 = 24u;
const BASE_L: u32 = 25u;
const WL: u32 = 26u;
const BASE_C: u32 = 27u;
const WC: u32 = 28u;
const PLANE_Y: u32 = 29u;
const PLANE_K: u32 = 30u;
const PLANE_CB: u32 = 31u;
const PLANE_CR: u32 = 32u;
const LT_START: u32 = 33u;
const LT_W: u32 = 34u;
const LT_TAPS: u32 = 35u;
const CT_START: u32 = 36u;
const CT_W: u32 = 37u;
const CT_TAPS: u32 = 38u;
const HBOX_K: u32 = 39u;
const HBOX_M: u32 = 40u;
const H_INV: u32 = 41u;
const Y_START: u32 = 42u;
const Y_W: u32 = 43u;
const Y_TAPS: u32 = 44u;
const V_SCALE: u32 = 45u;
const VSTEP: u32 = 46u;
const PHASE: u32 = 47u;
const HBOX_DIV: u32 = 48u;
const H_INV_C: u32 = 49u;

// FLAGS
const F_SCALED: u32 = 1u;
const F_PLAIN: u32 = 2u;
// bits 2-3: keying (0 none, 1 luma, 2 the key plane)
// bits 4-5: blend (0 straight, 1 premultiplied, 2 premultiplied with a mask)
const F_MASK: u32 = 64u;
const F_REVERSE: u32 = 128u;
const F_PREMULTIPLY: u32 = 256u;
const F_KEY_PLANE: u32 = 512u;
const F_BOXED: u32 = 1024u;

fn P(i: u32) -> u32 {
    return p[pc.off + i];
}

fn Pi(i: u32) -> i32 {
    return bitcast<i32>(p[pc.off + i]);
}

fn Pf(i: u32) -> f32 {
    return bitcast<f32>(p[pc.off + i]);
}

fn field(w: u32, f: u32) -> i32 {
    return i32((w >> (10u * f)) & 0x3FFu);
}

fn with_field(w: u32, f: u32, v: i32) -> u32 {
    return (w & ~(0x3FFu << (10u * f))) | ((u32(v) & 0x3FFu) << (10u * f));
}

// `d + (s − d) · a`, Q15, rounded (v210::lerp, kernels10::blend16).
fn lerp(d: i32, s: i32, a: i32) -> i32 {
    return d + (((s - d) * a + 16384) >> 15u);
}

// Q15 product, rounded (kernels10::mul_alpha, scale_alpha).
fn mulq(a: i32, b: i32) -> i32 {
    return (a * b + 16384) >> 15u;
}

// ---- fills: background, colour layers, borders (v210::fill, mix_color) ----

@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P(WORDS) || gid.y >= P(ROWS)) {
        return;
    }
    let row = P(Y0) + gid.y;
    let w = P(W0) + gid.x;
    let idx = row * P(CANVAS_STRIDE) + w;
    let a = Pi(COLOR_A);
    var word = canvas[idx];
    for (var f = 0u; f < 3u; f++) {
        let s = 3u * w + f;
        if (s < P(S0) || s >= P(S1)) {
            continue;
        }
        let m = s % 4u;
        var c = Pi(COLOR_CB);
        if (m == 1u || m == 3u) {
            c = Pi(COLOR_Y);
        } else if (m == 2u) {
            c = Pi(COLOR_CR);
        }
        var v = c;
        if (a < ONE) {
            v = lerp(field(word, f), c, a);
        }
        word = with_field(word, f, v);
    }
    canvas[idx] = word;
}

// ---- sources ----

fn src_sample(row: u32, s: u32) -> i32 {
    let w = src[row * P(SRC_STRIDE) + s / 3u];
    return field(w, s % 3u);
}

fn key_sample(row: u32, x: u32) -> i32 {
    let w = src[P(KEY_OFF) + row * P(KEY_STRIDE) + x / 3u];
    return field(w, x % 3u);
}

// Q15 level of a key sample in video range (kernels10::premultiply_planar).
fn key_level(k: i32) -> i32 {
    let v = clamp(k - 64, 0, 876);
    return min((v * 38305 + 512) >> 10u, ONE);
}

fn premultiply(v: i32, a: i32, black: i32) -> i32 {
    return black + (((v - black) * a + 16384) >> 15u);
}

// ---- scaled layers, pass 1: vertical (render10::filter_span, filter_box) ----
//
// One thread per source sample of the window (luma and key at `BASE_L + i`,
// chroma at `BASE_C + i`) and picture row: the source rows of the row's
// vertical table summed with their weights, normalised to Q5 (or, for whole
// boxes, the plain sums), into `scratch`. Samples past the source's even
// width are 0, as the CPU's zero padding.

@compute @workgroup_size(64)
fn vpass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let jl = gid.y;
    let wl = P(WL);
    let wc = P(WC);
    if (jl >= P(ROWS) || i >= max(wl, wc)) {
        return;
    }
    let j = P(J0) + jl;
    let taps = P(Y_TAPS);
    let start = p[P(Y_START) + j];
    let woff = P(Y_W) + j * taps;
    let flags = P(FLAGS);
    let key_plane = (flags & F_KEY_PLANE) != 0u;
    let prem = (flags & F_PREMULTIPLY) != 0u;
    let boxed = (flags & F_BOXED) != 0u;
    let even_w = P(SRC_W) & ~1u;
    let last = P(SRC_H) - 1u;
    let x = P(BASE_L) + i;
    let c = P(BASE_C) + i;
    var ay = 0u;
    var ak = 0u;
    var acb = 0u;
    var acr = 0u;
    for (var t = 0u; t < taps; t++) {
        let wt = p[woff + t];
        if (wt == 0u) {
            continue;
        }
        let sy = min((start + t) * P(VSTEP) + P(PHASE), last);
        if (i < wl && x < even_w) {
            var yv = src_sample(sy, 2u * x + 1u);
            var kv = 0;
            if (key_plane) {
                kv = key_sample(sy, x);
                if (prem) {
                    yv = premultiply(yv, key_level(kv), 64);
                }
            }
            ay += u32(yv) * wt;
            ak += u32(kv) * wt;
        }
        if (i < wc && 2u * c < even_w) {
            var cb = src_sample(sy, 4u * c);
            var cr = src_sample(sy, 4u * c + 2u);
            if (key_plane && prem) {
                let a = (key_level(key_sample(sy, 2u * c)) + key_level(key_sample(sy, 2u * c + 1u)) + 1) >> 1u;
                cb = premultiply(cb, a, 512);
                cr = premultiply(cr, a, 512);
            }
            acb += u32(cb) * wt;
            acr += u32(cr) * wt;
        }
    }
    if (i < wl) {
        scratch[P(PLANE_Y) + jl * wl + i] = normalize(ay, boxed);
        if (key_plane) {
            scratch[P(PLANE_K) + jl * wl + i] = normalize(ak, boxed);
        }
    }
    if (i < wc) {
        scratch[P(PLANE_CB) + jl * wc + i] = normalize(acb, boxed);
        scratch[P(PLANE_CR) + jl * wc + i] = normalize(acr, boxed);
    }
}

// Vertical sums to Q5: `round(a · 32 / total)` as scale10::normalize does it
// (in f32); box sums stay sums.
fn normalize(a: u32, boxed: bool) -> u32 {
    if (boxed) {
        return a;
    }
    let x = min(f32(i32(a)) * Pf(V_SCALE) + 0.5, 32767.0);
    return u32(i32(x));
}

// ---- scaled layers, pass 2: horizontal (scale10::hfilter, hbox) ----

// Output `j` of a horizontal table over a plane of the scratch.
fn hsample(plane: u32, len: u32, base: u32, start_t: u32, w_t: u32, taps: u32, j: u32, inv: f32) -> i32 {
    let row = plane;
    let s = p[start_t + j];
    let k = P(HBOX_K);
    if (k != 0u) {
        // Box: the k sums of the output's samples, × round(32768 / div).
        var sum = 0u;
        for (var t = 0u; t < k; t++) {
            let idx = s + t - base;
            if (idx < len) {
                sum += scratch[row + idx];
            }
        }
        if (P(HBOX_DIV) <= 1u) {
            return i32(min(sum, 1023u));
        }
        return i32(min((sum * P(HBOX_M) + 16384u) >> 15u, 1023u));
    }
    var sum = 0;
    for (var t = 0u; t < taps; t++) {
        let w = p[w_t + j * taps + t];
        if (w == 0u) {
            continue;
        }
        let idx = s + t - base;
        if (idx < len) {
            sum += i32(scratch[row + idx]) * i32(w);
        }
    }
    return clamp(i32(f32(sum) * inv + 0.5), 0, 1023);
}

fn scaled_luma(jl: u32, ox: u32) -> i32 {
    let wl = P(WL);
    return hsample(P(PLANE_Y) + jl * wl, wl, P(BASE_L), P(LT_START), P(LT_W), P(LT_TAPS), ox, Pf(H_INV));
}

fn scaled_key(jl: u32, ox: u32) -> i32 {
    let wl = P(WL);
    return hsample(P(PLANE_K) + jl * wl, wl, P(BASE_L), P(LT_START), P(LT_W), P(LT_TAPS), ox, Pf(H_INV));
}

fn scaled_chroma(jl: u32, oc: u32, cr: bool) -> i32 {
    let wc = P(WC);
    var plane = P(PLANE_CB);
    if (cr) {
        plane = P(PLANE_CR);
    }
    return hsample(plane + jl * wc, wc, P(BASE_C), P(CT_START), P(CT_W), P(CT_TAPS), oc, Pf(H_INV_C));
}

// ---- wipe masks (render10::WipeMask::row_levels) ----

fn mask_level(x: u32, y: u32) -> i32 {
    let wf = f32(P(CANVAS_W));
    let hf = f32(P(CANVAS_H));
    let iw = 1.0 / wf;
    let ih = 1.0 / hf;
    let v = (f32(y) + 0.5) * ih;
    let aspect = wf * ih;
    let s = max(Pf(MASK_SOFT), 0.0);
    let pr = clamp(Pf(MASK_PROGRESS), 0.0, 1.0);
    let top = pr * (1.0 + s);
    let u = (f32(x) + 0.5) * iw;
    var val = u;
    switch (P(MASK_PATTERN)) {
        case 1u: {
            val = v;
        }
        case 2u: {
            val = abs(u - 0.5) * 2.0;
        }
        case 3u: {
            val = abs(v - 0.5) * 2.0;
        }
        case 4u: {
            val = max(abs(u - 0.5) * 2.0, abs(v - 0.5) * 2.0);
        }
        case 5u: {
            let norm = 1.0 / sqrt(0.25 * aspect * aspect + 0.25);
            let dx = (u - 0.5) * aspect;
            val = sqrt(dx * dx + (v - 0.5) * (v - 0.5)) * norm;
        }
        case 6u: {
            val = (u + v) * 0.5;
        }
        default: {
        }
    }
    if ((P(FLAGS) & F_REVERSE) != 0u) {
        val = 1.0 - val;
    }
    if (s <= 0.0) {
        return select(0, ONE, val < pr);
    }
    let a = clamp((top - val) * (1.0 / s), 0.0, 1.0);
    return i32(a * 32768.0 + 0.5);
}

// ---- layers, pass 2 (render10::draw_span) ----

struct Ctx {
    jl: u32,
    y: u32,
    // source row (unscaled)
    sy: u32,
    // source sample of canvas sample 0 (unscaled): s + shift
    shift: i32,
}

// The layer's sample at canvas sample `s`.
fn layer_sample(c: Ctx, s: u32) -> i32 {
    if ((P(FLAGS) & F_SCALED) == 0u) {
        return src_sample(c.sy, u32(i32(s) + c.shift));
    }
    let ox = s / 2u - u32(Pi(PIC_X));
    if (s % 2u == 1u) {
        return scaled_luma(c.jl, ox);
    }
    return scaled_chroma(c.jl, ox / 2u, s % 4u == 2u);
}

// The layer's level at canvas pixel `x`: key × mask × opacity.
fn pixel_alpha(c: Ctx, x: u32) -> i32 {
    let flags = P(FLAGS);
    let keying = (flags >> 2u) & 3u;
    let scaled = (flags & F_SCALED) != 0u;
    var a = ONE;
    if (keying != 0u) {
        var v = 0;
        if (scaled) {
            let ox = x - u32(Pi(PIC_X));
            if (keying == 1u) {
                v = scaled_luma(c.jl, ox);
            } else {
                v = scaled_key(c.jl, ox);
            }
        } else {
            let sx = u32(i32(x) + c.shift / 2);
            if (keying == 1u) {
                v = src_sample(c.sy, 2u * sx + 1u);
            } else {
                v = key_sample(c.sy, sx);
            }
        }
        a = i32(p[P(LUT) + u32(v & 0x3FF)]);
    }
    if ((flags & F_MASK) != 0u) {
        a = mulq(a, mask_level(x, c.y));
    }
    let op = Pi(OPACITY);
    if (op < ONE) {
        a = mulq(a, op);
    }
    return a;
}

// A premultiplied layer's fill level at pixel `x`: mask × opacity.
fn pixel_m(c: Ctx, x: u32) -> i32 {
    var m = mask_level(x, c.y);
    let op = Pi(OPACITY);
    if (op < ONE) {
        m = mulq(m, op);
    }
    return m;
}

@compute @workgroup_size(64)
fn layer(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P(WORDS) || gid.y >= P(ROWS)) {
        return;
    }
    let row = P(Y0) + gid.y;
    let w = P(W0) + gid.x;
    let idx = row * P(CANVAS_STRIDE) + w;
    let flags = P(FLAGS);
    let scaled = (flags & F_SCALED) != 0u;
    var c: Ctx;
    c.jl = gid.y;
    c.y = row;
    c.sy = 0u;
    c.shift = 0;
    if (!scaled) {
        let sy = P(CROP_Y0) + (row - u32(Pi(PIC_Y)));
        if (sy >= P(SRC_H)) {
            return;
        }
        c.sy = sy;
        c.shift = 2 * (i32(P(CROP_X0)) - Pi(PIC_X));
    }
    let plain = (flags & F_PLAIN) != 0u;
    let blend = (flags >> 4u) & 3u;
    let op = Pi(OPACITY);
    var word = canvas[idx];
    for (var f = 0u; f < 3u; f++) {
        let s = 3u * w + f;
        if (s < P(S0) || s >= P(S1)) {
            continue;
        }
        let d = field(word, f);
        let v = layer_sample(c, s);
        var o = v;
        if (plain) {
            if (op < ONE) {
                o = lerp(d, v, op);
            }
        } else {
            let x = s / 2u;
            let luma = s % 2u == 1u;
            var a = 0;
            if (luma) {
                a = pixel_alpha(c, x);
            } else {
                let x0 = x & ~1u;
                a = (pixel_alpha(c, x0) + pixel_alpha(c, x0 + 1u) + 1) >> 1u;
            }
            if (blend == 0u) {
                o = lerp(d, v, a);
            } else {
                // Premultiplied around the black point, clamped to the legal
                // range (kernels10::premul16, premul16_m).
                let black = select(512, 64, luma);
                var fl = v - black;
                if (blend == 1u) {
                    if (op < ONE) {
                        fl = mulq(fl, op);
                    }
                } else {
                    var m = 0;
                    if (luma) {
                        m = pixel_m(c, x);
                    } else {
                        let x0 = x & ~1u;
                        m = (pixel_m(c, x0) + pixel_m(c, x0 + 1u) + 1) >> 1u;
                    }
                    fl = mulq(fl, m);
                }
                o = clamp(d - mulq(d - black, a) + fl, 4, 1019);
            }
        }
        word = with_field(word, f, o);
    }
    canvas[idx] = word;
}
