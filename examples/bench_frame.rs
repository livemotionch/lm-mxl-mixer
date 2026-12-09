//! A whole output frame of a realistic show, stage by stage, as the engine
//! draws it (`src/engine/mod.rs`): the scenes first (each also an output),
//! the MEs highest first (ME 2 into its buffer for re-entry), ME 1's clean
//! feed, PGM as a copy of the clean feed with the DSKs over it, the
//! previews. What the CPU spends per frame and where it runs out.
//!
//! ```sh
//! cargo run --release --example bench_frame                 # 1080p and 2160p, 1 and 4 threads
//! cargo run --release --example bench_frame -- 100 2160 8   # 100 frames, 2160p, 8 threads only
//! ```
//!
//! The load (16 inputs, two grains each, alternating, so reads come from
//! memory as from an MXL ring; in-15 and in-16 are v210a graphics):
//!
//! - scene 1: quad split, in-5 … in-8 in 1:2 boxes;
//! - scene 2: 1 + 2 + PiP, in-9 at 0.6, in-10 and in-11 at 0.36, in-12 at
//!   0.3 (fractional, borders), a full-frame v210a still over it;
//! - ME 2: in-13, keyer PiP 0.3 of in-14 with border, linear DSK in-15;
//!   PGM into its buffer and its output, PVW in-1;
//! - ME 1, a mix at 0.5 from scene 1 to in-2 (or a soft iris wipe, `wipe`),
//!   keyer 1 a PiP 0.3 of ME 2 (re-entry), keyer 2 a full-screen luma key
//!   (Auto on a source without alpha) of in-3, DSK 1 linear in-16 (lower
//!   third), DSK 2 a v210a still (bug); clean, PGM, PVW (in-2 + the PiP);
//! - 7 video outputs: PGM, PVW, clean, ME 2 PGM and PVW, scene 1 and 2.

use std::time::Instant;

use lm_mxl_mixer::compositor::config::{BorderPosition, CompositionLayer, LayerBorder, LayerFit};
use lm_mxl_mixer::compositor::kernels10::{KeyShape, BLACK10};
use lm_mxl_mixer::compositor::mixer10::{Layer10, Mixer10};
use lm_mxl_mixer::compositor::pool::StripPool;
use lm_mxl_mixer::compositor::render10::{Keying, Source10, WipeMask, WipePattern};
use lm_mxl_mixer::compositor::{kernels, v210};

/// A camera-like frame (gradients with noise); with a key: a lower third
/// (`bug`: a small box top right instead).
fn frame(w: usize, h: usize, seed: u32, key: Option<bool>) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
    let mut bytes = vec![0u8; v210::frame_bytes(w, h, key.is_some())];
    let stride = v210::line_bytes(w);
    let mut row = vec![0u16; 2 * w];
    for y in 0..h {
        for (s, v) in row.iter_mut().enumerate() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (64 + ((s / 2 + y + seed as usize) % 800) as u32 + (x % 64)) as u16;
        }
        v210::pack(&mut bytes[y * stride..(y + 1) * stride], 0, &row);
    }
    if let Some(bug) = key {
        let ks = v210::key_line_bytes(w);
        let base = stride * h;
        let (fx, fy) = (w as f64 / 1920.0, h as f64 / 1080.0);
        let sx = |v: f64| (v * fx) as usize;
        let sy = |v: f64| (v * fy) as usize;
        for y in 0..h {
            let r = &mut bytes[base + y * ks..base + (y + 1) * ks];
            for xx in 0..w {
                let inside = if bug {
                    (sy(60.0)..sy(160.0)).contains(&y) && (sx(1640.0)..sx(1860.0)).contains(&xx)
                } else {
                    (sy(800.0)..sy(1000.0)).contains(&y) && (sx(100.0)..sx(1800.0)).contains(&xx)
                };
                v210::set_sample(r, xx, if inside { 940 } else { 64 });
            }
        }
    }
    bytes
}

fn boxed(src: Source10<'_>, x: f64, y: f64, w: f64, h: f64, border: u32) -> Layer10<'_> {
    let mut l = Layer10::full(src);
    l.layer = CompositionLayer {
        x,
        y,
        w,
        h,
        fit: LayerFit::Stretch,
        border: LayerBorder {
            width: border,
            color: "#ffffff".into(),
            position: BorderPosition::Outside,
        },
        ..Default::default()
    };
    l
}

fn linear(src: Source10<'_>) -> Layer10<'_> {
    let mut l = Layer10::full(src);
    l.keying = Keying::Linear(KeyShape::linear(0.0, 1.0, false));
    l
}

const STAGES: [&str; 10] = [
    "scene 1 (quad 1:2)",
    "scene 2 (4 boxes + graphic)",
    "scene outputs (2 copies)",
    "ME 2 PGM (PiP, DSK)",
    "ME 2 PGM output (copy)",
    "ME 2 PVW",
    "ME 1 clean (mix/wipe, PiP, luma key)",
    "ME 1 PGM (copy clean + 2 DSKs)",
    "ME 1 PVW (in-2 + PiP)",
    "frame total",
];

fn run(
    w: usize,
    h: usize,
    threads: usize,
    frames: usize,
    wipe: bool,
    inputs: &[[Vec<u8>; 2]],
    stills: &[Vec<u8>],
) {
    let fb = v210::frame_bytes(w, h, false);
    let pool = StripPool::new(threads);
    let parallel = threads > 1;
    let mut mixers: Vec<Mixer10> = (0..9).map(|_| Mixer10::new()).collect();
    for m in &mut mixers {
        m.force_parallel = Some(parallel);
    }
    // Buffers (scenes, ME 2) and the output grains (a ring of 2 each).
    let mut scene_buf = [vec![0u8; fb], vec![0u8; fb]];
    let mut me2_buf = vec![0u8; fb];
    let mut grains: Vec<[Vec<u8>; 2]> = (0..7).map(|_| [vec![0u8; fb], vec![0u8; fb]]).collect();
    let mut sums = [0f64; STAGES.len()];
    let mut worst = 0f64;
    let warm = 5;
    let interval = 0.02;
    for f in 0..frames + warm {
        let g = f % 2;
        let inp = |i: usize, key: bool| Source10::new(&inputs[i - 1][g], w, h, key).unwrap();
        let mut t = [0f64; STAGES.len()];
        let start = Instant::now();
        let mut lap = Instant::now();
        let mut stage = |t: &mut [f64; STAGES.len()], i: usize| {
            t[i] += lap.elapsed().as_secs_f64();
            lap = Instant::now();
        };

        // Scene 1: quad split.
        {
            let layers: Vec<Layer10> = (0..4)
                .map(|i| {
                    boxed(
                        inp(5 + i, false),
                        (i % 2) as f64 * 0.5,
                        (i / 2) as f64 * 0.5,
                        0.5,
                        0.5,
                        0,
                    )
                })
                .collect();
            mixers[0].draw(
                &mut scene_buf[0],
                w,
                h,
                &layers,
                Some(BLACK10),
                Some(&pool),
                interval,
            );
        }
        stage(&mut t, 0);
        // Scene 2: 1 + 2 + PiP with a graphic over it.
        {
            let mut layers = vec![
                boxed(inp(9, false), 0.03, 0.2, 0.6, 0.6, 4),
                boxed(inp(10, false), 0.62, 0.1, 0.36, 0.36, 4),
                boxed(inp(11, false), 0.62, 0.54, 0.36, 0.36, 4),
                boxed(inp(12, false), 0.05, 0.05, 0.3, 0.3, 4),
            ];
            layers.push(linear(Source10::new(&stills[0], w, h, true).unwrap()));
            mixers[1].draw(
                &mut scene_buf[1],
                w,
                h,
                &layers,
                Some(BLACK10),
                Some(&pool),
                interval,
            );
        }
        stage(&mut t, 1);
        grains[5][g].copy_from_slice(&scene_buf[0]);
        grains[6][g].copy_from_slice(&scene_buf[1]);
        stage(&mut t, 2);
        // ME 2.
        {
            let layers = vec![
                Layer10::full(inp(13, false)),
                boxed(inp(14, false), 0.65, 0.05, 0.3, 0.3, 4),
                linear(inp(15, true)),
            ];
            mixers[2].draw(
                &mut me2_buf,
                w,
                h,
                &layers,
                Some(BLACK10),
                Some(&pool),
                interval,
            );
        }
        stage(&mut t, 3);
        grains[3][g].copy_from_slice(&me2_buf);
        stage(&mut t, 4);
        {
            let layers = vec![Layer10::full(inp(1, false))];
            mixers[3].draw(
                &mut grains[4][g],
                w,
                h,
                &layers,
                Some(BLACK10),
                Some(&pool),
                interval,
            );
        }
        stage(&mut t, 5);
        // ME 1 clean: background transition, keyers.
        let s1 = Source10::new(&scene_buf[0], w, h, false).unwrap();
        let me2 = Source10::new(&me2_buf, w, h, false).unwrap();
        let pip = boxed(me2, 0.65, 0.05, 0.3, 0.3, 4);
        {
            let mut layers = vec![Layer10::full(s1)];
            if wipe {
                let mut b = Layer10::full(inp(2, false));
                b.mask = Some(WipeMask {
                    pattern: WipePattern::Iris,
                    progress: 0.5,
                    soft: 0.1,
                    reverse: false,
                });
                layers.push(b);
            } else {
                layers.push(Layer10::full(inp(2, false)).opacity(0.5));
            }
            layers.push(pip.clone());
            let mut luma = Layer10::full(inp(3, false));
            luma.keying = Keying::Luma(KeyShape::luma(0.5, 0.1, false));
            layers.push(luma);
            let (clean, _) = grains.split_at_mut(3);
            mixers[4].draw(
                &mut clean[2][g],
                w,
                h,
                &layers,
                Some(BLACK10),
                Some(&pool),
                interval,
            );
        }
        stage(&mut t, 6);
        // PGM: the clean feed with the DSKs over it.
        {
            let (a, b) = grains.split_at_mut(2);
            a[0][g].copy_from_slice(&b[0][g]);
            let layers = vec![
                linear(inp(16, true)),
                linear(Source10::new(&stills[1], w, h, true).unwrap()),
            ];
            mixers[5].draw(&mut a[0][g], w, h, &layers, None, Some(&pool), interval);
        }
        stage(&mut t, 7);
        {
            let layers = vec![Layer10::full(inp(2, false)), pip.clone()];
            mixers[6].draw(
                &mut grains[1][g],
                w,
                h,
                &layers,
                Some(BLACK10),
                Some(&pool),
                interval,
            );
        }
        stage(&mut t, 8);
        let total = start.elapsed().as_secs_f64();
        t[9] = total;
        if f >= warm {
            for (s, v) in sums.iter_mut().zip(t) {
                *s += v;
            }
            worst = worst.max(total);
        }
    }
    let budget = 1e3 / 50.0;
    println!(
        "\n{}p50, {} ({}), {threads} thread{}:",
        h,
        if wipe { "soft iris wipe" } else { "mix" },
        kernels::simd_level(),
        if threads > 1 { "s" } else { "" }
    );
    for (name, s) in STAGES.iter().zip(sums) {
        let ms = s / frames as f64 * 1e3;
        println!(
            "  {name:<40} {ms:>7.2} ms  {:>5.1}% of 20 ms",
            ms / budget * 100.0
        );
    }
    println!("  {:<40} {:>7.2} ms", "worst frame", worst * 1e3);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let frames: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(100);
    let sizes: Vec<usize> = match args.get(2).and_then(|a| a.parse().ok()) {
        Some(h) => vec![h],
        None => vec![1080, 2160],
    };
    let threads: Vec<usize> = match args.get(3).and_then(|a| a.parse().ok()) {
        Some(n) => vec![n],
        None => vec![1, 4],
    };
    println!(
        "{} threads available; 16 inputs × 2 grains, 7 outputs",
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );
    for h in sizes {
        let w = h * 16 / 9;
        let t = Instant::now();
        let inputs: Vec<[Vec<u8>; 2]> = (1..=16u32)
            .map(|i| {
                let key = (i >= 15).then_some(false);
                [frame(w, h, i, key), frame(w, h, 100 + i, key)]
            })
            .collect();
        let stills = vec![frame(w, h, 200, Some(false)), frame(w, h, 201, Some(true))];
        println!("{}p: frames made in {:.1} s", h, t.elapsed().as_secs_f64());
        for &n in &threads {
            for wipe in [false, true] {
                run(w, h, n, frames, wipe, &inputs, &stills);
            }
        }
    }
}
