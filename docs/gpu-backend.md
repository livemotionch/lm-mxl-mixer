# GPU compositor backend

One mixer, two compositors: everything above the pixels (state, API,
topology, scenes and layouts, keyers and DSKs, media pool, transitions,
tally, NMOS, migration) stays shared; only the per-frame drawing has a CPU
and a GPU implementation. Same features, API, state and UI on both.

Status (2.4.0): built, with the optimizations of §12 (no CPU copies of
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
