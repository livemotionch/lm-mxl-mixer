# GPU compositor backend

One mixer, two compositors: everything above the pixels (state, API,
topology, scenes and layouts, keyers and DSKs, media pool, transitions,
tally, NMOS, migration) stays shared; only the per-frame drawing has a CPU
and a GPU implementation. Same features, API, state and UI on both.

Status (2.6.0): inputs from and outputs as GPU copies of flows (§13). 2.4.0: built, with the optimizations of §12 (no CPU copies of
grains, uploads and downloads overlapping the drawing). 2.3.0: The frame job and both compositors, the backend
chosen at start (`MIXER_BACKEND`), parity tests on lavapipe and on an RTX
4000 Ada (0 samples off), e2e at 1080p50 on the GPU passes (63 of 63).
Measured end to end in §10: the drawing is fast, the transfers bound it.
What is not done yet: §11.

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

### 4.1 Measured on lm-ob1-io1 (2026-12-04)

`tools/gpu-bench` (its own crate, not part of the mixer's build) does per
output frame what decides the API: upload N inputs from MXL-like grains (a
shared mapping of a `/dev/shm` file), draw 7 outputs (a v210 mix of two
inputs each, the CPU's formula), download them into grains. Three ways:
**wgpu** (`queue.write_buffer`, read-back buffers mapped and copied),
**raw Vulkan** through `ash` with the grains' mapping imported
(`VK_EXT_external_memory_host`, DMA straight from and into the grains) on
the GPU's transfer-only queue, and the **CUDA** driver (`libcuda`,
loaded at run time) with the mapping registered (`cuMemHostRegister`) and
two streams. In a `debian:trixie-slim` container with `--gpus all` and
`NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility`.

Host: NVIDIA RTX 4000 Ada (20 GB), driver 620.70.10, **PCIe 4.0 x8**
(~12 GB/s each way), Intel i7-14700K. ms per frame, average (p99):

| 1080p50 | wgpu | Vulkan, grains imported | CUDA, grains registered | CUDA, pageable |
| --- | --- | --- | --- | --- |
| upload 16 inputs | 15.0 (20.0) | **7.47** (7.80) | **7.47** (7.82) | 9.07 |
| upload 8 inputs | 7.51 | **3.76** | **3.76** | 4.53 |
| download 7 outputs | 6.79 (7.97) | **3.05** (3.36) | **2.94** (3.29) | 3.78 |
| draw 7 outputs (kernel) | 0.47 | (wgpu's kernel) | 0.26 (device copies, stand-in) | |
| frame in series, 16 inputs | 21.6 (24.6) | **10.5** + draw | **10.6** (11.0) | 13.0 |
| pipelined, 16 inputs (up k, down k−1) | 11.5 | 9.4–9.9 | **8.1** | 12.7 |

| 2160p50 | wgpu | Vulkan, grains imported | CUDA, grains registered |
| --- | --- | --- | --- |
| upload 8 inputs | 28.6 | **14.9** | **14.9** |
| download 7 outputs | 22.9 | **12.1** | **12.0** |
| pipelined, 8 inputs | 29.4 | 22.5–24.6 | **17.2** |
| upload 16 inputs | 55.4 | 29.6 | 29.9 |

- **The kernels are not the question**: the v210 mix of 7 outputs takes
  0.47 ms at 1080p (~250 GB/s of the card's 360) in WGSL through wgpu, and
  is bit-exact against the CPU on the RTX 4000 Ada as on lavapipe. CUDA
  would compile the same arithmetic to the same hardware.
- **Plain wgpu is not as fast: its transfers take twice as long** (each
  goes through its own staging buffer: a CPU copy, then the DMA). A 1080p
  frame with 16 inputs doesn't fit in series (21.6 ms).
- **Vulkan with the grains imported is exactly as fast as CUDA** for
  uploads, downloads and a frame in series. The import works on MXL-like
  grains: a shared tmpfs mapping, 4096-byte aligned (a v210 frame at 1080p
  and 2160p is a whole number of pages), as `HOST_ALLOCATION_EXT`.
- **Overlap**: CUDA's two streams get close to full duplex (2160p, 8
  inputs: 17.2 ms for 14.9 up and 12.0 down); Vulkan gets about half of
  that gain (22.5–24.6 ms, with the downloads on a second transfer queue or
  on the compute queue). That matters only in the pipelined mode, and only
  at UHD.
- **io1's x8 link is the limit at UHD for any API**: 16 UHD inputs are
  30 ms of upload alone. 8 UHD inputs fit pipelined with CUDA (17.2 ms +
  ~2 ms draw: at the budget, not robust), not with Vulkan. A UHD host
  wants the GPU on x16 (half these times).

### 4.2 Choice: Vulkan, with the transfers in raw Vulkan

**Vulkan, with shaders in WGSL**: the kernels as WGSL, compiled to SPIR-V
(naga, at build time), run through `ash` on one `VkDevice` that also does
the transfers: the grains' mappings imported (`VK_EXT_external_memory_host`;
inputs as MXL maps them, outputs the writer's grains), uploads on the
transfer-only queue, drawing and downloads on the compute queue, timeline
semaphores between them. Not wgpu itself: it can't import host memory or
use a second queue, which is what costs it 2× above; mixing wgpu with its
raw `wgpu-hal` buffers gives two object models for one device.

Why not CUDA, which overlaps better:

- At 1080p, our case today, Vulkan is as fast as CUDA where it counts (a
  frame in series: 10.5 ms for 16 inputs and 7 outputs, plus ~0.5 ms
  drawing), with half the frame interval left.
- It is built and proven without an NVIDIA GPU: the parity suite runs
  against the CPU on lavapipe on the build VM, every commit. CUDA runs
  nowhere but on a GPU host.
- Any vendor's GPU; no CUDA toolkit to build with (NVRTC or `nvcc`).
- UHD on io1 is bound by its x8 link for both; on an x16 host both fit 8
  UHD inputs. If UHD with many inputs becomes the case, CUDA's overlap is
  worth another look for the transfers alone (CUDA–Vulkan interop shares
  the buffers).

**Container** (found on io1): the NVIDIA toolkit mounts the Vulkan driver
(`/etc/vulkan/icd.d/nvidia_icd.json`, `libGLX_nvidia`) only with the
capability `graphics`, and that driver loads only with **`libvulkan1`,
`libx11-6`, `libxext6` and `libegl1`** (glvnd's EGL) in the image (~5 MB):
without `libegl1` the loader reports "Could not get 'vkCreateInstance'";
without the X libraries it can't load the driver. Mesa must not be in the
image (`--no-install-recommends`), or an `auto` mixer finds lavapipe and
must refuse it as a GPU.

### 4.3 The PCIe budget

v210 1080p is 5.53 MB a frame, v210a 8.3 MB; 2160p is 4×. Only inputs some
output shows are uploaded; every output is downloaded.

| 50p | up: 8 inputs | up: 16 inputs | down: 7 outputs |
| --- | --- | --- | --- |
| 1080p | 2.2 GB/s | 4.4 GB/s | 1.9 GB/s |
| 2160p | 8.8 GB/s | 17.7 GB/s | 7.7 GB/s |

Measured above: ~11.8 GB/s each way on PCIe 4.0 x8 (io1); x16 doubles it.

- **1080p**: a frame in series is ~11 ms after `t(N)` with 16 inputs on
  io1 (upload 7.5, draw ~0.5–2, download 3), ~7 ms with 8: as the CPU on 4
  threads today (10–11 ms), without the 2 cores.
- **2160p**: needs pipelining and an x16 link for 8 or more different
  visible inputs; 16 are beyond io1's link with any API.

### 4.4 Spike (done)

A v210 in-place mix in WGSL, on lavapipe in `rust:1.98` with
`mesa-vulkan-drivers` on the build VM: 0 of 1,382,400 words differ from
the CPU's; on io1's RTX 4000 Ada likewise (0 of 1,382,400 at 1080p, 0 of
5,529,600 at 2160p).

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
- **Build**: the feature `gpu` (`ash`, the shaders compiled by naga in
  `build.rs`). Without it nothing changes (`cargo build` stays CPU only).
  The image builds with it and adds `libvulkan1 libx11-6 libxext6 libegl1`
  (§4.2); Vulkan is loaded at run time, so the same image runs CPU only on
  a host without a GPU. One image, not two.

## 7. Timing and frame accuracy

Frame accuracy doesn't depend on the backend: what a frame shows is
decided by the control side from the grain index (`Control::frame_all(t_n)`:
transitions in whole frames, T-bar, keyer fades), the job carries grain
`N`, and the GPU writes grain `N`. Only when it is complete moves.

- Default: as today, the engine wakes at `t(N)`, builds the job, the
  backend uploads, draws, downloads and commits grain `N`. Late and missed
  frames count the same (`lm_mixer_frames_late_total`: finished after
  `t(N+1)`).
- Inputs are read one grain back (`MIXER_READ_OFFSET_GRAINS=1`), so
  uploads start at `t(N)` at once, in the order the drawings need them. A
  writer whose grain ends only at `t(N)` (a capture card's latency, a
  writer committing slices over the period) is often not complete then: the
  grain before it is drawn (`late`; 2.7: also when the newest grain is
  still partial, see §13).
- `MIXER_GPU_PIPELINE=1` (for UHD): frame `N` is uploaded and drawn while
  frame `N−1` downloads; grain `N` is complete by `t(N+1)` plus the
  download. One frame more latency, the same frames.
- The GPU is never waited on past the frame: a frame not done in time is
  skipped like a missed CPU frame, two in a row fall back (§6).

## 8. Build order

1. `Layer<S>`, `FrameJob`, `Compositor`, the CPU backend behind it; the
   engine builds jobs. No behaviour change: unit tests, `bench_frame`,
   `tests/e2e.py`.
2. Feature `gpu`: device and queues, adapter choice, the grains imported,
   resident sources, upload and download, unpack and pack, fills, unscaled
   copy and mix; parity tests on lavapipe.
3. Scaling (vertical and horizontal passes, boxes), keys (luma, linear),
   wipe masks, borders; clean → PGM; whole-frame parity.
4. Selection, self-test, fallback, metrics; the image with `libvulkan1`;
   `.lmjob.yml` runs the parity suite on lavapipe.
5. On io1: `bench_frame --backend gpu`, `tests/e2e.py` with
   `MIXER_BACKEND=gpu`; then pipelining for UHD.
6. Stack: `catalog/lm-mxl-mixer.yaml` gets `hardware.gpu: optional`,
   `container.gpu_capabilities: compute,graphics,utility` and a
   `MIXER_BACKEND` setting (`auto` default).

## 9. Hardware needed

Neither the dev VM nor the build VM has a GPU. Steps 1–4 are done without
one (lavapipe). Step 5 runs on lm-ob1-io1 (RTX 4000 Ada, PCIe 4.0 x8),
with nothing on air. UHD with many inputs wants a GPU on PCIe 4.0 x16.

## 10. Measured end to end (2.3.0, lm-ob1-io1, 2026-12-04)

`examples/bench_job` draws `bench_frame`'s show (16 inputs, two of them
v210a, two stills, 2 scenes, 2 MEs, re-entry, 7 outputs) as one frame job
on either compositor, from the job to the outputs' grains written. Host:
Intel i7-14700K, RTX 4000 Ada on PCIe 4.0 x8, driver 620.70.10, in a
`debian:trixie-slim` container. ms per frame, average:

| | CPU, 4 threads | CPU, 8 threads | GPU |
| --- | --- | --- | --- |
| 1080p50, mix | 7.9 | 6.1 | 21.5 |
| 1080p50, soft iris wipe | 8.4 | 6.7 | 20.0 |
| 2160p50, mix | 30.5 | 25.0 | 83.8 |
| 2160p50, soft iris wipe | 32.4 | 25.1 | 79.7 |

Where a GPU frame goes (1080p, mix):

| Stage | ms |
| --- | --- |
| CPU: the 16 inputs' grains copied into the staging buffer (8 threads) | 4.7 |
| GPU: upload over PCIe (16 inputs; the stills stay on the GPU) | 7.6 |
| GPU: **the drawing** (every scene, ME and output) | **1.8** |
| GPU: download of the 7 outputs | 3.0 |
| CPU: the outputs copied into their grains | 3.5 |
| CPU: plan, tables, commands | 0.7 |

At 2160p: copy in 20.8, upload 30.6, drawing 6.0, download 12.0, copy out
13.1.

- **The drawing is what the GPU is for**: 1.8 ms for a frame that costs
  the CPU ~30 ms on one core. Every kernel is bit-exact to the CPU.
- **On io1 the transfers bound it**: 16 inputs over an x8 link are 7.6 ms
  one way at 1080p and 30.6 ms at 2160p (as measured with raw Vulkan and
  CUDA in §4.1), and in series with the drawing and the copies a frame
  takes ~20 ms. With a CPU as fast as io1's, the CPU backend is the better
  choice there for a show this size; a lighter show runs on the GPU
  without a missed frame (the e2e show at 1080p50).
- **Zero copy of the inputs is not possible through MXL's API with
  NVIDIA**: libmxl maps a reader's grains read-only, and NVIDIA's driver
  refuses to import read-only pages (`ERROR_OUT_OF_DEVICE_MEMORY`; the next
  allocation then fails too). It is off (`MIXER_GPU_IMPORT=1` tries it,
  for other drivers).
- At 2160p the inputs alone are beyond io1's link (§4.2), on the CPU's
  side too (25 ms on 8 threads).

## 11. Next

In the order of what they gain on a host like io1:

1. **Pipelining** (`MIXER_GPU_PIPELINE`, §7): frame N's uploads and
   drawing while frame N−1 is read back, the copies on the pool meanwhile;
   a frame takes about the longest stage (the 7.6 ms upload at 1080p)
   instead of their sum, one frame more latency. And the uploads on the
   transfer queue (the copy engine) per input as its grain is there.
2. **Outputs without the copy**: the writer's grains are writable, so they
   can be imported and the GPU writes into them (the output sink then opens
   all grains first and commits them after the GPU): −3.5 ms CPU.
3. **Inputs without the copy**: needs a writable mapping of the grains
   (MXL's reader opens them read-only) or a driver that imports read-only
   pages.
4. A host with the GPU on x16 halves every transfer.

## 12. Optimized (2.4.0)

Two of §11's items, and why the third is not worth building on io1.

- **No CPU copies of grains.**
  - *Outputs*: the sink opens every output grain before the GPU starts
    (`OutputSink::open`, libmxl's open grain), the GPU imports it (a
    writer's grains are mapped writable) and downloads straight into it;
    the grain is committed after the GPU is done, cancelled if the frame
    fails.
  - *Inputs*: libmxl maps a reader's grains read-only, which NVIDIA does
    not import. When the GPU draws, the engine maps an input's grain files a
    second time, writable (`mxlio::GrainFiles`: libmxl's layout,
    `grains/data.<index % grainCount>`, the payload at 8192; the files are
    `0664`, the mixer runs as the writers' user), and the GPU imports that
    view of the same pages and DMAs it into device memory. Nothing is
    written through it. An import lives while its reader's or writer's
    token lives (`Weak`, so a later mapping at the same address is never
    mistaken for it). `MIXER_GPU_IMPORT=0` copies instead.
- **Overlap**: uploads on a copy engine, each input its own submission in
  the order the drawings need them; each drawing its own submission on the
  compute queue, waiting only for its inputs; each output's download on a
  second copy queue as soon as it is drawn; ordered by a timeline semaphore
  per queue (buffers shared by the families, `CONCURRENT`). Without a
  separate copy family (lavapipe) the three are the compute queue in
  submission order. `MIXER_GPU_OVERLAP=0`: one queue.

lm-ob1-io1, `bench_job` (16 inputs, 7 outputs), ms per frame, average:

| | 2.3.0 | no copies | no copies, overlapped | CPU, 4 threads | CPU, 8 threads |
| --- | --- | --- | --- | --- | --- |
| 1080p50 | 20.3 | 13.4 | **10.8** | 7.9 | 6.1 |
| 2160p50 | 84 | 49 | **39.8** | 30.5 | 25.0 |

At 1080p the uploads are done at 8.4 ms, the drawing at 10.0, the
downloads at 10.4: a frame is its uploads plus a short tail. The CPU
spends ~1 ms per frame on it (planning and recording) instead of the CPU
backend's ~2 cores. e2e at 1080p50, GPU and CPU: 63 of 63.

**Pipelining across frames is not built**: it would draw frame N while
N−1 is still going down, one frame more latency, so a frame could take up to
the longest stage instead of their sum. On io1 that changes nothing: at
1080p a frame already fits (10.8 of 20 ms), and at 2160p the uploads alone
are ~35 ms over the x8 link, longer than the interval in any arrangement. It
would matter on a host whose link carries a show's uploads in one interval
but not the uploads, drawing and downloads in series; a GPU on x16 at
2160p with ~8 visible inputs is such a case.

### Only what is read is uploaded (2.5.1)

The GPU plans each drawing before uploading (the same plan as the CPU's:
which part of each layer is visible), marks the source rows each visible
part reads and whether it reads the key plane, and uploads those rows (runs
of rows, one copy command per input). An input under opaque layers is not
uploaded at all; a cropped or partly off-canvas layer sends only the rows
of its visible part; a strong downscale (7.5:1 or more, decimated) only the
rows it reads; a v210a input not keyed with its key plane only its fill.
The device buffer keeps the frame's layout: the kernels are unchanged and
read only the rows that are there (tests: the parity tests with buffers
reused between layouts, and `uploads_only_what_is_read`).

lm-ob1-io1, `bench_job` 1080p50:

| | uploaded per frame | GPU | CPU, 4 threads |
| --- | --- | --- | --- |
| the show (every input visible, scaled boxes read whole) | 94 → 88.5 MB | 10.8 ms | 8.1 ms |
| the same show with what a live show often has besides: scene 1 on standby under a full-frame camera, scene 2's cameras cropped top and bottom by a quarter, a v210a graphic shown without its key | 55.3 MB | **8.0 ms** | 6.8 ms |

A normally scaled box (a PiP, a split-screen tile) still needs every row:
the area filter averages all of them.

## 13. GPU copies of flows (2.6)

With [mxl-gpu](https://github.com/livemotionch/mxl-gpu) (0.3 since mixer 2.7, protocol 1)
a flow can also have a GPU copy: a ring of slots in VRAM (grain `i` in slot
`i % slots`, the host payload's byte layout), shared between processes as a
CUDA VMM allocation exported as a POSIX fd. Core MXL is unchanged: every
flow stays an ordinary host flow. `mxl-gpu-agent` (one per host) fills the
copy of a host flow on a GPU while readers there hold its demand; a
writer that draws on the GPU fills its own copy (`native`). Frames then
cross PCIe once per GPU instead of once per function.

`MIXER_GPU_FLOWS=auto` (default) turns it on when the GPU compositor draws
and `libmxl-gpu.so.0` loads (the image has it; `off`, or without it,
everything is as in 2.5). `engine.gpu_flows` in `/state` says `on` or why
not.

**Where it plugs in.** The GPU is named by its UUID: Vulkan's
`VkPhysicalDeviceIDProperties.deviceUUID`, which is CUDA's on NVIDIA. A
copy's fd is imported into Vulkan as a buffer
(`VK_KHR_external_memory_fd`, `OPAQUE_FD`, `VkExternalMemoryBufferCreateInfo`
on the buffer, a device-local memory type, `allocationSize` the copy's
`allocSize`; Vulkan owns the fd afterwards). `src/gpu/flows.rs` keeps the
readers, imports and writers; `src/gpu/mod.rs` does the copies.

**Inputs.** The engine hands the compositor, per input it read from its
current reader, the flow and grain index (`Sources::flow_grain`; a held
grain of a reader that went away, after a re-created or re-routed flow, is
never taken from a copy). After planning (§12, only the rows that are read),
for each input that is read:

1. its reader (`Reader::new`, holding the demand; it connects to the filler
   in the background) and the copy's memory imported (again after `Stale`:
   a new filler, a new generation);
2. `wait_grain(generation, index)`, as long as who fills the copy makes
   worth it (2.7, mxl-gpu protocol §5.5, `Reader::is_native`):
   - a **native** copy (the flow's writer uploads its frames itself and
     publishes grain `i` no later than its host grain `i`, "in step"): as
     long as for the host grain, i.e. `MIXER_INPUT_WAIT_US` at a read offset
     of 0, not at all at 1 and more (the host grain is there, so is the
     copy);
   - an **agent's** copy (`mxl-gpu-agent` uploads after the host grain is
     committed, and queues behind every other copy it fills: 0.3–1 ms
     after the grain with one input, 5–10 ms with 16 whole-frame commits
     at once): at a read offset of 0 or 1 **not at all** (the grain read is
     the one just committed: its copy is almost never there yet, and a wait
     only delays the upload the mixer then makes anyway); at 2 and more up
     to `MIXER_GPU_FLOWS_WAIT_US` (1 ms, all such inputs together);
   - libmxl-gpu older than 0.3 can't tell: every copy counts as an agent's;
3. the drawings read the input **straight from the copy's slot** (2.7; the
   ring bound as the source buffer at the slot's offset, which is a multiple
   of `minStorageBufferOffsetAlignment`): no copy into a buffer of the
   mixer's, no wait of the CPU before the drawings are submitted (2.6 copied
   the rows into the input's slot buffer, waited for that on the CPU and
   checked before it submitted any drawing; `MIXER_GPU_FLOWS_DIRECT=0` does
   so again, for comparisons);
4. after the frame's GPU work is done and before anything is committed,
   `check_grain` per input: the slot must still hold that grain (and the
   ring be the one imported). If one doesn't (the filler overwrote or left
   it meanwhile), every drawing is recorded again with those inputs uploaded
   from host memory, and the slots read again are checked again (a third
   time all inputs are from host memory); `engine.gpu.redrawn` counts such
   frames. Nothing drawn from a slot that failed its check is committed;
5. an input whose copy failed anywhere (no reader or memory yet, not there
   in time or not waited for, a size other than the host grain's) is
   uploaded from host memory for that frame exactly as before (its staging
   copy is made only then; imported host grains need none).

**An agent's copy no longer asked for (2.7, `MIXER_GPU_FLOWS_AGENT_DROP`).**
At a read offset of 0 or 1 an agent's copy is never waited for, and with
many inputs committed whole at `t(N)` it is mostly not there yet: the agent
uploads every input over the PCIe link while the mixer uploads most of them
again (§ measurements below). So an input whose copy is an agent's judges it
(`auto`: from its second second on, per 50 grains read; dropped below 50 %
there in time; a percentage sets the threshold; `always` drops it at once;
`never` keeps it). A dropped input's reader goes between frames (the GPU
idle), and with it the demand: the agent stops filling the copy and frees it
after its grace time (1 s). The input reads host grains
(`gpu_copy_kind` `agent-dropped`, `counters.gpu_copy_dropped`; not
fallbacks) and every 100 frames probes `D/.mxl-gpu/F/g-<uuid8>/native`
(`flock(LOCK_EX|LOCK_NB)` on an `O_RDONLY` fd, dropped at once; no reader,
no demand): once the flow's writer holds it, a reader is made again and the
copy, now native, is used. An agent's copy is not tried again otherwise
(until the input is not read for 250 frames). Native copies and read offsets
of 2 and more are never dropped; libmxl-gpu before 0.3 counts every copy as
an agent's, so all of them can be dropped there.

An input not read for 250 frames drops its reader (its demand: the agent
stops uploading it). Readers and writers are released on another thread
(releasing joins the library's thread).

**Outputs.** Each video output is the native writer of its flow's copy:
an allocation of 8 slots through the CUDA helper of libmxl-gpu on the CUDA
ordinal of the mixer's GPU (`cuda_ordinal(uuid)`), a native writer (agents
keep out), the fd imported into Vulkan; made on a thread of its own (CUDA's
start and the writer's lock may take a while), the output is published from
the frame it is ready. Per frame: `begin_grain(N)`, the drawn frame copied
into the slot on the download queue next to its download, `commit_grain(N)`
once the GPU finished (after the frame's wait, with the host commit). A frame
that fails leaves the slot unpublished. An output not drawn for 50 frames
closes its copy.

`MIXER_GPU_FLOWS_HOST`: `always` (default) writes every host grain too.
`on-demand` writes the host grain only while a core MXL reader read the
flow within the last second (`HostDemand::wanted`, core MXL's
`lastReadTime`) or the preview tap needs it (ME 1's PGM and PVW when there
is a preview); otherwise the host grain is opened and committed without its
payload, flagged `MXL_GRAIN_FLAG_INVALID`, and its download is not made. A
core reader that starts reading gets valid grains after one invalid one.
The mixer itself never reads its outputs' host grains (scenes and MEs stay
on the GPU), so only the preview needs them.

**Reported.** Per input `counters.gpu_copy` (frames taken from the copy),
`counters.gpu_copy_native` (of those, from a native copy),
`counters.gpu_copy_fallback` (wanted but from host memory),
`counters.gpu_copy_unwaited` (of those, an agent's copy not there and not
waited for), `counters.gpu_copy_dropped` (from host memory, the agent's copy
dropped), `from` (`gpu-copy` or `host`, the last frame) and
`gpu_copy_kind` (`native`, `agent` or `agent-dropped`); per output `gpu_copy` and
`host_skipped`; metrics `lm_mixer_input_frames_gpu_copy_total`,
`lm_mixer_input_frames_gpu_copy_native_total`,
`lm_mixer_input_frames_gpu_copy_fallback_total`,
`lm_mixer_input_frames_gpu_copy_unwaited_total`,
`lm_mixer_input_frames_gpu_copy_dropped_total`,
`lm_mixer_output_gpu_copy_frames_total`, `lm_mixer_output_host_skipped_total`,
`lm_mixer_gpu_flows`, `lm_mixer_gpu_redrawn_total`. For every GPU frame (with
or without copies): `lm_mixer_gpu_frames_total`,
`lm_mixer_gpu_stage_seconds_total{stage}` (when after the frame's start its
uploads, drawing and downloads were done, summed) and
`lm_mixer_gpu_bytes_total{dir="up|device"}` (device: the rows read from GPU
copies); `engine.gpu` in `/state`.

### Measured (lm-ob1-io1, 2026-12-08)

RTX 4000 Ada on PCIe 4.0 x8, driver 620.70.10. Other tests used the same GPU
at times, so the averages are a little high.

`bench_job` (the show of §10, 7 outputs, 1080p50; `BENCH_INPUTS=8` reads 8
different inputs, `GPU_FLOWS=1` takes them from GPU copies in VRAM that
the bench fills once through CUDA), ms per frame, average (p99):

| | from host memory (2.5) | from GPU copies | GPU: uploads done | uploaded / copied on the GPU |
| --- | --- | --- | --- | --- |
| 8 inputs, mix | 8.68 (10.11) | **6.06** (7.29) | 4.46 → 1.02 | 49.8 MB up → 49.8 MB on the GPU |
| 8 inputs, soft iris wipe | 8.37 (8.58) | **5.89** (7.35) | 4.42 → 0.97 | |
| 8 inputs, standby show | 7.66 (8.77) | **5.39** (7.14) | 4.24 → 0.93 | |
| 16 inputs, mix | 10.80 (11.92) | **6.68** (8.12) | 8.45 → 1.75 | 88.5 MB up → 88.5 MB on the GPU |
| 16 inputs, soft iris wipe | 10.59 (11.58) | **6.38** (7.14) | 8.34 → 1.71 | |
| 16 inputs, standby show | 8.26 (11.67) | **5.58** (7.34) | 5.24 → 1.10 | 55.3 MB |

- The inputs' 88.5 MB take 1.75 ms on the GPU instead of 8.45 ms over the
  link; nothing goes over PCIe for them (the agent's upload is once per GPU,
  shared by every reader on it, and overlaps the source's frame).
- A frame is now its drawing and downloads: the drawing waits for the
  CPU's check of the copies (~0.3 ms after they are done; the recording
  shows ~1–1.5 ms more CPU for it, mostly that wait), then 4 ms of drawing
  and 0.4 ms of downloads. Outputs' host grains still go down (7 × 5.5 MB);
  with `on-demand` and no core reader those downloads go too.

`tests/gpu_flows_e2e.py` (in containers on io1): 16 inputs (12
`mxl-gpu-test host-writer` flows, 3 `mxl-pattern`, one v210a
`mxl-pattern --key`), the agent filling their copies; mixer A with
`MIXER_GPU_FLOWS=auto` and mixer B with `off` on the same GPU at the same
time, the same show (scene 1 a 4×4 grid of all 16 on PGM, scene 2 an input
with two boxes and the v210a input keyed, on PVW), read offset 3:

- A: every input from its GPU copy (250 of 250 frames each over 5 s, 0
  fallbacks); every output published as a GPU copy.
- A's outputs are B's bit for bit: PGM, PVW, clean, both scenes, ~900
  grains each over 20 s, 0 different (hashes of whole grains at the same
  index; grains one of them skipped under the load of two mixers are left
  out).
- A's PGM: its GPU copy equals its host grain (`mxl-gpu-test gpu-reader
  --verify host`: 1052 of 1052 the same, 0 different, 0 corrupt).
- The agent killed in the middle of a 30 s capture and started again 10 s
  later: A's inputs come from host memory meanwhile (6914 input frames),
  from the copies again after (a new generation, imported again); PGM and
  scene 2 stay B's bit for bit throughout (1379 of 1379); A missed 42
  output grains in that run, B 47 (both mixers and other tests on the
  host).
- `MIXER_GPU_FLOWS_HOST=on-demand`: with no core reader, 635 of 655 host
  grains of every output skipped; read by `mxl-grab`, 999 of 1000 valid (the
  one before the reader was seen invalid), still B's bit for bit.
- Live GPU time per frame over the run (both mixers on the GPU at once):
  A uploads done at 5.1 ms, all done at 15.4 ms, 13 MB uploaded and 78 MB
  copied on the GPU a frame; B 13.2 and 20.0 ms, 91 MB uploaded.

Parity tests (`gpu::`) unchanged: on the RTX 4000 Ada and on lavapipe.

### 2.7: who fills the copy, drawn from the slot, late inputs (lm-ob1-io1, 2026-12-09)

**The held-frame bug (2.6 and before, CPU and GPU, with or without copies).**
An input grain that wasn't complete at its time was replaced by the writer's
*head*, but only if the head was older than the grain wanted. MXL moves the head
when a grain *starts* being committed (`headIndex` is set on every commit,
partial ones too). So with a writer that commits slices over its period
(`mxl-gpu-test host-writer --commit-batches 16`, a capture card committing
lines), the head at `t(N)` is grain `N−1` itself, still partial. At read
offset 1 the mixer concluded "nothing newer" and drew the last grain again,
frame after frame, until a read happened to land after the last slice.
With 1 input at offset 1, 2.6 (with or without copies) held 70–98 % of the
frames, and the drawn grain was 3.4–5 grains old on average. 2.7 takes the
newest *complete* grain before the one wanted (the head, or the grain before
it when the head is partial), if that grain is newer than the last one drawn
(`late`).

**Measured** (`analysis/mixer/bench.py` in mxl-gpu-spike, results
`p1`/`p2-2026-12-09.jsonl`):

- Inputs: N inputs from `mxl-gpu-test host-writer` (1080p50 v210, whole
  grains or 16 slices, the last at the period's end).
- Copies: filled by an agent (mxl-gpu-agent 0.3), or native (`--gpu-upload`:
  the writer uploads each chunk and publishes the GPU grain before the host
  grain).
- Layout: PGM is input 1 unscaled, so its grains can be identified. "Age" is
  the output index minus the drawn grain's index. PVW and scene 1 show a grid
  of all inputs; 7 outputs.
- Figures: when the PGM grain is complete after `t(N)`, in ms p50 / p99,
  configurations interleaved per group. Each figure is the mean of 1–3 runs,
  all on a quiet host unless noted.

| inputs | writer | read offset | 2.6.0 auto | 2.7 auto | 2.7 auto, copied (`DIRECT=0`) | 2.7 off |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | agent, whole | 1 | 16.2 / 18.6, 31 % copies | 16.4 / 18.4, 27 % copies | 16.6 / 18.8 | **11.7 / 14.2** |
| 16 | agent, whole | 2 | 10.6 / 11.8 | **9.1 / 11.4** | 10.6 / 12.0 | 11.5 / 14.3 |
| 16 | agent, slices | 1 | 9.6 / 13.2, age 2.66, 62 % repeats | **9.1 / 14.1**, age 1.65, 85 % copies | 10.5 / 14.4 (one run 43.7, see below) | 11.7 / 14.6 |
| 16 | agent, slices | 2 | 9.4 / 12.7 | **7.6 / 11.3** | 9.9 / 14.4 | 11.5 / 15.0 |
| 16 | native, slices | 1 | 10.2 / 14.2, 85 % held, age 4.6 | **5.8 / 8.6**, 100 % native, age 1.95 | 7.5 / 10.7 | 14.9 / 18.1 |
| 16 | native, slices | 2 | 7.4 / 10.6 | **5.6 / 8.9** | 7.3 / 10.4 | 15.0 / 18.6 |
| 16 | native, whole | 1 | 14.2 / 18.8 (busy host) | **6.3 / 9.2** | 9.8 / 13.3 | 15.2 / 18.8 |
| 8 | agent, whole | 1 | 8.9 / 10.4 | 9.2 / 10.2 | | **7.1** / 28.7 |
| 8 | agent, slices | 1 | 5.9 / 8.4, age 3.11 | **5.1 / 7.4**, age 1.74 | | 7.1 / 41.7 |
| 8 | native, slices | 1 | 7.4 / 11.3, 91 % held | **4.9 / 7.1** | | 8.0 / 10.4 |
| 1 | agent, slices | 1 | 3.2 / 5.7, 70 % held, age 3.35 | 2.9 / 5.3, age 1.71 | | 3.0 / 9.3 |
| 1 | native, slices | 1 | 3.4 / 6.6, 98 % held, age 5.0 | 3.1 / 6.4, age 1.99 | | 2.9 / 5.7 |

- **Held frames** are gone. With slices at offset 1, 2.7 draws the grain one
  or two back (mean age 1.6–2.0). Repeats remain at 1–20 %: a frame whose
  grain was complete just in time, followed by one whose next grain wasn't.
  2.6 held 60–98 % of the frames and showed grains 2.5–5 frames old. `off`
  at offset 1 improves the same way (1 input: 83 % held, age 4.0 → 10 %,
  age 1.85).
- **Native copies**: every frame comes from the copy (100 %, no fallbacks)
  without waiting. With 16 inputs, PGM is done at 5.6–6.3 ms p50, against
  15 ms when the same flows are uploaded (the writers' uploads and the
  mixer's share the x8 link).
- **Drawing from the slot** instead of copying it first saves 1.5–2 ms a
  frame with 16 inputs. The GPU's uploads are done at ~0 ms instead of
  1.8–2 ms after the frame's start, and the CPU no longer waits before it
  submits the drawings. No frame was redrawn (a slot overwritten while it
  was drawn from) in any run.
- **Agent copies at offset 1 with whole-grain writers** are still worse than
  `off` with 8–16 inputs (16 inputs: 16.4 vs 11.7 ms). With 16 inputs, an
  agent's copy of a grain committed whole at `t(N)` arrives 5–10 ms late.
  73 % of the copies aren't there, so the mixer uploads those inputs itself
  while the agent uploads all 16 over the same link. Not waiting only removes
  the 1 ms wait (2.6: 16.2 ms).
- With 16 slice-committing writers, the agent's upload follows the last
  slice within ~0.6 ms: 85 % of the copies are there, and auto beats off.
  Both uploads still share the link, though. In 1 run of 3 (2.7 with
  `DIRECT=0`) the frame collapsed: agent tail 49 / 161 ms, PGM 43.7 ms,
  17 % copies, as 2.6 did in the analysis runs.
- Hence `MIXER_GPU_FLOWS_AGENT_DROP` (below).

**Agents' copies dropped at offset 1** (results `p3`/`p4-2026-12-09.jsonl`,
same setup, read offset 1, 2 interleaved runs each, quiet host; p3 with an
80 % threshold, p4 with 50 %, the default). PGM p50 / p99 ms, frames from the
copy / dropped:

| inputs | writer | `auto` (50 %) | 80 % | `always` | `never` (2.7.0 before) | off |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | agent, whole | 11.8 / 14.4, 0 / 100 % | 12.1 / 14.7, 0 / 100 % | 12.0 / 14.7 | 16.3–16.8 / 18.4–19.4, 20–28 % / 0 | **11.3–11.6** / 13.7–13.8 |
| 8 | agent, whole | 7.6 / 9.1, 6 / 94 % | 7.7 / 9.5, 0 / 100 % | 7.6 / 26.3 | 9.1–9.3 / 10.4, 28–33 % / 0 | **7.3** / 33.5–41.5 |
| 16 | agent, slices | 8.8 / 11.9, 70 / 22 % | 11.2 / 13.6, 19 / 81 % | 11.9 / 14.6 | **8.5–8.7** / 12.3–12.4, 81–82 % / 0 | 11.2–11.4 / 13.5–13.8 |
| 16 | native, slices | **5.5–5.7** / 8.5–8.7, 100 % / 0 | | 5.5 / 8.4, 0 dropped | 5.5–5.8 / 8.5–8.9 | 15.0 / 18.4–18.5 |

- Whole-frame writers: an agent's copy is there for 20–33 % of the grains;
  every input drops it within ~2 s, the agent stops uploading (no tail
  lines), and auto is within 0.3–0.5 ms of off (16: 11.8 vs 11.3; 8: 7.3–7.9
  vs 7.3) instead of 3.7–5.5 ms behind. The rest is most likely the outputs'
  own GPU copies, which auto publishes and off doesn't. auto's p99 (9.1) is
  better than off's (41.5, 2–4 missed frames per run: seen with 8 inputs and
  off in every series, not investigated).
- Slice-committing writers: their copies are there for ~82 % of the grains,
  close to 80 %: that threshold dropped most of them (81 %) and lost the
  copies' gain (11.2 vs 8.5 ms). At 50 % about a fifth are still dropped (a
  first window with many misses), at no measurable cost (8.8 vs 8.5–8.7).
- Native copies are never dropped, `always` included.
- A dropped input whose writer turns native (`reacquire.sh`: host-writer
  replaced by one with `--gpu-upload` on the same flow, `always`): within the
  next probe the copy is asked for again and every frame drawn from it
  (`native`, 0 fallbacks afterwards).
- An agent's copy, once dropped, is not tried again while the input is read,
  even if the link gets quieter (fewer inputs). Read offset 2 keeps them.
