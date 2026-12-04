# GPU compositor backend

One mixer, two compositors: everything above the pixels (state, API,
topology, scenes and layouts, keyers and DSKs, media pool, transitions,
tally, NMOS, migration) stays shared; only the per-frame drawing has a CPU
and a GPU implementation. Same features, API, state and UI on both.

Status: design (this document), the measurements below, and a spike that
proved the toolchain (§4.3). Nothing of the backend is built yet.

## 1. Where the CPU runs out (measured)

`examples/bench_frame.rs` draws a whole output frame the way the engine
does (`src/engine/mod.rs`): the scenes first (each also an output), ME 2
into its buffer (re-entry) and its output, ME 1's clean feed, PGM as a copy
of the clean feed with the DSKs over it, the previews. The load, 16 inputs
(two grains each, alternating, so reads come from memory as from an MXL
ring), 7 video outputs:

- scene 1: quad split, 4 inputs in 1:2 boxes;
- scene 2: 1 + 2 + PiP, 4 inputs in fractional boxes with borders, a
  full-frame v210a still over it;
- ME 2: an input, a PiP 0.3 keyer, a linear DSK (v210a lower third);
  PGM and PVW;
- ME 1: a mix at 0.5 from scene 1 to an input (or a soft iris wipe),
  keyer 1 a PiP 0.3 of ME 2 (re-entry), keyer 2 a full-screen luma key,
  DSK 1 a v210a lower third, DSK 2 a v210a still; clean, PGM, PVW.

Build VM (AMD EPYC Genoa, 16 vCPU, AVX2 kernels; the README's test VM
class), ms per frame (average over 100 frames, 50 at 2160p), budget 20 ms
at 50p:

| | 1 thread | 4 threads | 8 threads |
| --- | --- | --- | --- |
| 1080p50, mix | 28.8 (worst 33.4) | **10.3** (worst 13.2) | |
| 1080p50, soft iris wipe | 31.7 (worst 41.8) | **10.9** (worst 13.0) | |
| 2160p50, mix | 105 (worst 116) | 34.0 (worst 35.7) | **23.2** (worst 30.6) |
| 2160p50, soft iris wipe | 119 (worst 141) | 36.9 (worst 40.5) | **24.1** (worst 29.5) |

Per stage, 1080p, one thread (the CPU time; on 4 threads each is about a
third):

| Stage | ms | share |
| --- | --- | --- |
| scene 2: 4 fractional boxes + full-frame graphic | 9.2 | 32 % |
| ME 1 clean: mix, PiP of ME 2, full-screen luma key | 4.8 (8.1 with the soft wipe) | 17 % |
| scene 1: quad of 1:2 boxes | 4.2 | 14 % |
| ME 2 PGM: PiP, DSK | 3.8 | 13 % |
| ME 1 PGM: copy of clean + 2 v210a DSKs | 3.0 | 10 % |
| ME 1 PVW: input + PiP | 2.2 | 8 % |
| copies (scene outputs, ME 2 output), ME 2 PVW | 1.7 | 6 % |

What that says:

- **1080p50 fits on the CPU**, with the engine's parallel strips (it goes
  parallel by itself above 70 % of the interval): 10–11 ms of 20 on 4
  threads, about 2 cores of CPU time per frame (~40 ms). A GPU is not
  urgent there; it would give back those cores, and headroom for larger
  shows (more scenes or MEs; every scene and ME is drawn every frame).
- **2160p50 does not fit**, even on 8 threads (23–24 ms average, worst
  30 ms): it is memory bound. Scaling 4→8 threads gives 1.5×, not 2×, and
  the whole-frame copies (22 MB each) don't get faster with threads at all
  (2.5 ms for two). UHD is where the GPU backend is needed.
- **Where the time goes**: scaled layers (DME boxes, scene layers) are
  about half of it, keyed blends (luma and v210a keys, 1.5–3 ms per
  full-frame key at 1080p) about a quarter, soft wipes 3.3 ms extra; copies,
  mixes and fills run at memory speed.
- **Which stages to move first**: scaling and keyed blends, but not alone.
  The drawings feed each other within a frame (inputs → scenes → ME 2 →
  ME 1 by re-entry → clean → PGM), so a GPU that draws only some stages
  would ship intermediates across PCIe and back several times per frame.
  The GPU backend takes **the whole frame**: upload what is shown, draw
  everything on the GPU, download the outputs. The kernels are written in
  the order of their weight (§6).

## 2. The boundary: a frame job

Today the engine calls `Mixer10::draw(out, layers, …)` once per drawing,
with each layer's source as a borrowed `Source10` (bytes in host memory)
and `out` the MXL grain. That is a fine CPU boundary and a bad GPU one:
every drawing would be a round trip.

The new boundary is one call per output frame:

```rust
/// What the engine asks for, once per output frame.
pub struct FrameJob {
    pub index: u64,                 // output grain N
    pub width: usize, pub height: usize,
    pub interval: f64,
    /// In order: scenes (scene_order), MEs highest first, then ME 1
    pub drawings: Vec<Drawing>,
}

pub struct Drawing {
    pub target: Target,             // Scene(k) | MeProgram(m) | Output(idx)
    /// Also written to this output (scene k → VM Scene k; ME 2 → its PGM)
    pub output: Option<usize>,
    /// Start from a copy of another target (PGM = clean + DSKs), else
    /// `background` (or over what the target holds)
    pub base: Option<Target>,
    pub background: Option<[u16; 3]>,
    pub layers: Vec<Layer<SrcRef>>,
}

/// A source by what it is, not by its bytes.
pub enum SrcRef { Input(usize), Still(usize), Player(usize),
                  Clip { clip: usize, frame: usize }, Scene(usize), Me(usize) }

pub trait Compositor: Send {
    fn name(&self) -> &str;
    fn render(&mut self, job: &FrameJob, sources: &dyn Sources,
              sink: &mut dyn OutputSink) -> FrameStats;
}

/// Host bytes of what isn't drawn in the frame. `generation` changes when
/// a still, a player's still or a clip changes, so a GPU keeps them resident.
pub trait Sources {
    fn input(&self, i: usize) -> Option<SourceBytes<'_>>;   // the MXL grain, in place
    fn still(&self, j: usize) -> Option<(SourceBytes<'_>, u64 /*generation*/)>;
    fn player(&self, j: usize) -> Option<(SourceBytes<'_>, u64)>;
    fn clip_frame(&self, c: usize, f: usize) -> Option<(SourceBytes<'_>, u64)>;
}

/// The output grains: `write` opens grain N of output `idx`, hands its
/// bytes, commits (the preview tap is fed from here for PGM and PVW).
pub trait OutputSink {
    fn write(&mut self, idx: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String>;
}
```

- `Layer<S>` is today's `Layer10` made generic over its source handle
  (`Layer10<'a> = Layer<Source10<'a>>`): box, crop, fit, opacity, border,
  fill, clip, keying, wipe mask. The scene builders (`engine/scene.rs`,
  `engine/scenes.rs`) only ask a source its size and whether it has a key,
  so they become generic over a small `SourceInfo` trait and build either
  kind unchanged.
- **The plan and the tables stay on the CPU and are shared**:
  `Mixer10::plan` (visibility, occlusion, borders, even pixels) and the
  filter tables (`Table`, `Prepared10`) are computed once per drawing on
  the CPU for both backends (they are cheap and cached per layer slot).
  The GPU gets the plan's rectangles and the tables' starts and weights
  as buffers. Geometry is therefore identical by construction; only the
  per-pixel arithmetic is implemented twice.
- The **CPU backend** is today's code behind the trait: it resolves each
  `SrcRef` to a `Source10` (scene and ME buffers, the grains) and draws
  straight into the grains, with today's shortcuts (PGM as a copy of the
  clean grain, a cut as a `memcpy`). No behaviour change; `bench_frame`,
  the unit tests and `tests/e2e.py` show the same numbers and pixels.
- What stays outside the compositor on both backends: the control side,
  audio, the 8-bit preview mosaic (it reads the PGM and PVW grains, which
  the GPU downloads anyway, and the input grains in place).

## 3. Pixels on the GPU

- **Working format**: sources are unpacked once per frame on the GPU from
  v210 (and the v210a key plane) into planar 16-bit samples (Y, Cb, Cr,
  key) in device memory; drawings compose there; only targets that are
  outputs are packed to v210 and downloaded. Unpacking and packing are
  bit operations on `u32` words (exact). Scenes and ME programmes stay on
  the GPU as planar buffers (no pack/unpack between drawings).
- **Arithmetic**: the CPU's, in integers: Q15 levels, the blend
  `d + ((s − d)·a + 2¹⁴) >> 15`, opacity and mask multiplied in Q15, key
  levels from the same 1024-entry lookup tables (`KeyShape::table`,
  uploaded), vertical sums of `u32` with the 1/1024 weights normalised to
  Q5, the horizontal filter with the same weights, chroma levels as the
  mean of the pixel pair's. Where the CPU uses `f32` (wipe pattern values,
  the horizontal filter's final scaling) the GPU does the same operations
  in `f32`; differences are an ulp, at most one code after rounding.
- **Premultiplied inside, from the start.** Each layer becomes a
  premultiplied fill relative to black (`(Y − 64)·α`, `(C − 512)·α`) and
  its α, and is composed as `c' = f + (1 − α)·c`. For an unscaled layer
  that is exactly the CPU's straight blend (`(s·a + d·(1 − a) + 2¹⁴) >> 15`
  = `d + ((s − d)·a + 2¹⁴) >> 15` when `f` is kept unrounded in Q15), so
  parity is exact. A scaled keyed layer is premultiplied **before** it is
  filtered (fill × key, then the filter, both planes), which removes the
  fringe at box edges the README lists; that is the parallel
  `premultiplied` work's model (per-input `alpha: straight|premultiplied`
  from the flow tag `urn:x-livemotion:alpha`; a premultiplied input skips
  the multiply). Until that work lands on `main`, the CPU filters straight
  and a scaled keyed layer differs at its key edges: the parity tests
  allow that there (§5) and are tightened when this branch is rebased.
- **Kernels** (compute shaders), per drawing: one dispatch per plan item
  over its visible rectangles. Unscaled layers read their source directly;
  scaled ones run a vertical pass (into a Q5 buffer of picture rows ×
  source window) and a horizontal pass that also makes the key, applies
  mask and opacity and blends. Fills (background, dips, borders, FTB) are a
  colour with a level. Whole-number boxes use the same kernel (weights of
  1); the CPU's box path gives the same sums.
- **Resident sources**: stills, the players' stills and stinger clip
  frames are uploaded once per `generation` and kept; a clip frame on its
  first use (8.3 MB per 1080p frame). Inputs are uploaded every frame, and
  **only inputs some drawing shows** (the engine's `needed`, as now).

## 4. API

### 4.1 Choice: wgpu (Vulkan), compute shaders in WGSL

| | wgpu / Vulkan | CUDA (cudarc) | raw Vulkan (ash) |
| --- | --- | --- | --- |
| Runs and is tested without an NVIDIA GPU | **yes**: Mesa's lavapipe (software Vulkan) in a stock image; parity tests run on the build VM and in CI today | no: nothing runs without an NVIDIA GPU, and we have none to develop on | yes (lavapipe) |
| GPUs | NVIDIA, AMD, Intel (Metal on a Mac for development) | NVIDIA only | all Vulkan |
| Image | `libvulkan1` (the loader, ~1 MB); the driver's ICD comes from the host | the driver's `libcuda` from the host; kernels as PTX built ahead (else NVRTC, ~100 MB) | as wgpu |
| NVIDIA container | `NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility` (`graphics` mounts the Vulkan ICD) | `compute,utility` | as wgpu |
| v210 pack/unpack, 10-bit integer maths | `u32`/`i32` exact (spike: bit-exact) | exact | exact |
| Upload straight from the MXL grain (zero copy) | not in wgpu's API: one `memcpy` into a mapped staging buffer; possible through wgpu-hal + `VK_EXT_external_memory_host` | `cudaHostRegister` on the grain's mapping: DMA from the grain | `VK_EXT_external_memory_host` |
| Overlap of copies and compute | one queue; NVIDIA's copy engines only through a separate transfer queue (wgpu-hal / ash) | streams, natively | transfer queue, natively |
| Safety, code | safe Rust, validation layer, shaders checked at build | `unsafe` FFI, kernels in CUDA C | most code `unsafe`, much more of it |

**Recommendation: wgpu with Vulkan, WGSL compute shaders**, behind the
cargo feature `gpu`. The deciding point is that it can be built and proven
here: the parity suite runs against the CPU on the build VM without a GPU,
and every commit keeps it green. It is portable, needs no CUDA toolkit or
NVRTC in the image, and stays safe Rust.

Its two costs, and how they are met:

1. **One host copy per input and per output** (wgpu cannot wrap the MXL
   grain's memory). At 1080p50 with 16 inputs and 7 outputs that is
   ~6.4 GB/s of `memcpy`, about half a core spread over the strip pool's
   threads. At 2160p it is 4×, and it competes with the copy for memory
   bandwidth: there, import the grains with `VK_EXT_external_memory_host`
   through wgpu-hal (NVIDIA supports it; the grain must be page aligned in
   its mapping, to be checked on MXL's layout).
2. **No separate transfer queue** in wgpu. At 1080p the transfers fit in
   series (below). At 2160p overlap is needed (§4.2): through a Vulkan
   transfer queue via wgpu-hal, or, if that proves awkward, CUDA becomes the
   better tool for that part. Both are measured on real hardware before
   being built.

### 4.2 The PCIe budget

v210 1080p is 5.53 MB a frame, v210a 8.3 MB; 2160p is 4×. Only inputs some
output shows are uploaded; every output is downloaded.

| 50p | up: 8 inputs | up: 16 inputs | down: 7 outputs |
| --- | --- | --- | --- |
| 1080p | 2.2 GB/s | 4.4 GB/s | 1.9 GB/s |
| 2160p | 8.8 GB/s | 17.7 GB/s | 7.7 GB/s |

PCIe 3.0 x16 gives ~12 GB/s each way in practice, 4.0 x16 ~24 GB/s
(full duplex: uploads and downloads don't share).

- **1080p**: easy on anything. In series: 16 uploads ~4 ms (PCIe 4) to
  ~7 ms (PCIe 3), drawing ~1–2 ms, downloads ~2–3 ms: 7–12 ms after
  `t(N)`, as the CPU on 4 threads today, without the 2 cores.
- **2160p**: 16 visible inputs are 14.7 ms of upload alone on PCIe 4.0
  x16: possible only with overlap (each input uploaded as soon as its grain
  is complete, outputs downloaded as each is drawn, scene outputs first),
  and not at all on PCIe 3.0 (an output can't start before its last input
  is there). Realistic UHD shows show fewer different inputs at once
  (8 inputs: 7.4 ms). A host for UHD needs PCIe 4.0 x16 for the GPU.
- With pipelining (`MIXER_GPU_PIPELINE`, §7) a frame has two intervals.

### 4.3 Spike (done)

A v210 in-place mix in WGSL (the 3 fields of each word mixed at a Q15
level with the CPU's formula), on lavapipe in `rust:1.98` with
`mesa-vulkan-drivers` on the build VM: 0 of 1,382,400 words differ from
the CPU's. So the toolchain, the integer maths and the test setup work.
It says nothing of speed (lavapipe is a CPU).

## 5. Proving both backends draw the same frames

- **Random layouts** (`compositor/tests10.rs` already makes them: scaled
  and unscaled sources, crops, moves off the word grid, opacity, luma and
  linear keys, clip rectangles, wipe masks, fills, borders, odd widths):
  each is drawn by the CPU (`Mixer10`) and the GPU, and every sample is
  compared. Unscaled layers: equal, or within ±1 where `f32` is involved
  (wipe masks); scaled: within ±2. Until the CPU is premultiplied (§3), a
  scaled layer with a key may differ more at its key's edges: those samples
  are compared against a premultiplied reference instead, the rest ±2.
- **Whole frames**: the jobs of `bench_frame` (both scenes, both MEs,
  re-entry, clean → PGM, all 7 outputs) and the transitions (every wipe
  pattern, push, slide, dip, stinger frames) through both backends,
  every output compared (±2).
- **Where**: `cargo test --features gpu` on the build VM against lavapipe
  in CI (`.lmjob.yml`), so every commit runs them; and on a GPU host
  (`MIXER_GPU_TEST=1` picks the real adapter) before a release, with
  `tests/e2e.py` and `bench_frame --backend gpu`.
- **At start**: with `auto` or `gpu` the mixer draws a fixed test frame on
  both and compares it before it uses the GPU (a broken driver falls back
  in `auto`, stops in `gpu`).

## 6. Selection, fallback, build

- `MIXER_BACKEND=cpu|gpu|auto` (default `auto`). `auto`: the GPU when a
  hardware Vulkan adapter is there (not lavapipe; `MIXER_GPU` picks one by
  index or name) and the self-test passes, else the CPU, with a log line
  saying why. `gpu`: no GPU is exit 78. `cpu`: no Vulkan is touched.
- **At run time**: the CPU backend always exists. A GPU error (device lost,
  out of memory, a frame not finished in two intervals) switches to the CPU
  between frames, logged, counted (`lm_mixer_backend_fallbacks_total`),
  and `/engine` says so; it doesn't switch back on its own (a restart or
  `POST /api/v1/engine/backend` does).
- **Reported**: `/health` and `/engine`: `backend`, the adapter's name and
  driver; metrics `lm_mixer_backend{backend}`,
  `lm_mixer_gpu_seconds{stage="upload|draw|download"}`,
  `lm_mixer_gpu_bytes_total{dir="up|down"}`.
- **Build**: the feature `gpu` (wgpu with only its Vulkan backend). Without
  it nothing changes (`cargo build` stays CPU only). The image builds with
  it and adds `libvulkan1`; Vulkan is loaded at run time, so the same image
  runs CPU only on a host without a GPU. One image, not two.

## 7. Timing and frame accuracy

Frame accuracy doesn't depend on the backend: what a frame shows is
decided by the control side from the grain index (`Control::frame_all(t_n)`:
transitions in whole frames, T-bar, keyer fades), the job carries grain
`N`, and the GPU writes grain `N`. Only when it is complete moves.

- Default: as today, the engine wakes at `t(N)`, builds the job, the
  backend uploads, draws, downloads and commits grain `N`. Late and missed
  frames count the same (`lm_mixer_frames_late_total`: finished after
  `t(N+1)`).
- Inputs are complete one grain back (`MIXER_READ_OFFSET_GRAINS=1`), so
  uploads start at `t(N)` at once, in the order the drawings need them.
- `MIXER_GPU_PIPELINE=1` (for UHD): frame `N` is uploaded and drawn while
  frame `N−1` downloads; grain `N` is complete by `t(N+1)` plus the
  download. One frame more latency, the same frames.
- The GPU is never waited on past the frame: a frame not done in time is
  skipped like a missed CPU frame, two in a row fall back (§6).

## 8. Build order

1. `Layer<S>`, `FrameJob`, `Compositor`, the CPU backend behind it; the
   engine builds jobs. No behaviour change: unit tests, `bench_frame`,
   `tests/e2e.py`.
2. Feature `gpu`: device, adapter choice, resident sources, staging,
   upload and download, unpack and pack, fills, unscaled copy and mix;
   parity tests on lavapipe.
3. Scaling (vertical and horizontal passes, boxes), keys (luma, linear),
   wipe masks, borders; clean → PGM; whole-frame parity.
4. Selection, self-test, fallback, metrics; the image with `libvulkan1`;
   `.lmjob.yml` runs the parity suite on lavapipe.
5. On an NVIDIA host: `bench_frame --backend gpu`, `tests/e2e.py` with
   `MIXER_BACKEND=gpu`, the budget of §4.2 measured; then the UHD work
   (zero-copy import, transfer queue, pipelining) where it shows to be
   needed.
6. Stack: `catalog/lm-mxl-mixer.yaml` gets `hardware.gpu: optional`,
   `container.gpu_capabilities: compute,graphics,utility` and a
   `MIXER_BACKEND` setting (`auto` default).

## 9. Hardware needed

Neither the dev VM nor the build VM has a GPU. Steps 1–4 are done without
one (lavapipe). Step 5 needs a host with an NVIDIA GPU (Turing or newer,
a driver with Vulkan 1.3, the NVIDIA Container Toolkit), on PCIe 4.0 x16
for UHD, with the mixer's MXL domain on it: e.g. a hetzner GPU server, or
time on a stack host with a GPU (lm-ob1-io1 has one) with nothing on air.
