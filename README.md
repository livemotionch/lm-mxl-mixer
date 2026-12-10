# lm-mxl-mixer

A live vision mixer for [MXL](https://github.com/dmf-mxl/mxl), drawn on the CPU
or (2.3, `MIXER_BACKEND`) on a GPU through Vulkan, with the same features,
API, state and UI and the same frames either way. MXL is the
shared-memory media exchange of the EBU Dynamic Media Facility. It runs as an
MXL media function next to the functions of
[mxl-stack](https://github.com/LeeO86/mxl-stack), with the same conventions (one
container, host network, uid 1000, the `/Volumes/mxl` tmpfs, NMOS IS-04/IS-05
with the MXL transport, a web UI, Prometheus metrics, WebRTC previews through
MediaMTX, TSL tally), and is a drop-in alternative to
[FlowXer](https://github.com/firesh0ot/FlowXer), with or without a GPU.

It mixes at 10 bits straight in v210 (see [How it works](#how-it-works)).

![The mxl-stack multiviewer on the test VM: "VM PGM Video" (test player Out 1, Out 2 as a PiP, a luma-keyed DSK from the browser source) and "VM PVW Video" next to the stack's other flows](docs/images/multiviewer.png)

*The stack's multiviewer on the test VM, with the mixer's programme (bottom
left: Out 1, Out 2 in a box, the browser source's counter as a luma-keyed DSK,
its audio bars from "VM PGM Audio") and preview.*

## What it does

- **MXL in and out at 10 bits.** Video inputs are IS-05 receivers
  (`video/v210`, or `video/v210a`: video with a key, a browser graphic). Outputs: PGM, PVW and
  clean feed of ME 1, PGM and PVW of every further ME, as v210 flows with NMOS
  senders, and programme audio. The house format comes from `MIXER_FORMAT`
  (default 1080p50; 720p, 1080p, 2160p at 23.98–60). Inputs of other sizes and
  rates are scaled and re-timed.
- **TAI-locked.** Output grain N is written at its TAI time, from the input
  grains one frame earlier; a late input is held (or black after
  `MIXER_HOLD_MAX_S`), and the output never waits for an input.
- **MEs** (as many as the host carries): programme and preview buses, cut, auto, T-bar, transitions
  `mix`, `dip`, `wipe` (7 patterns, soft edge, reverse), `push`, `slide`, with a
  duration, and `stinger` (an uploaded clip with alpha over the cut); fade to black; re-entry of higher MEs. Transitions are computed per
  output frame inside the mixer, frame accurate.
- **Keyers**: upstream keyers per ME (luma key, linear key from a v210a source,
  PiP; DME box with position, size, crop and border), tied to the next
  transition or on their own (cut, auto); downstream keyers (luma, linear). Clean
  feed without DSKs and FTB.
- **Scenes**: layers of inputs, stills, media players and other scenes,
  bottom up, each keyed with its alpha (or luma, or opaque) in a box, at an
  opacity, faded on and off; every scene is also an output (`VM Scene n
  Video`) for the multiview, an encoder or another function. A layer shows a
  fixed source or one of the scene's **slots**; **layouts** kept by the mixer
  (2-up, 3-up, PiP, quad, your own) are loaded onto any scene: the slots'
  layers move to their new place, each keeping its source, so one split
  screen switches layouts and a slot's camera from a control surface. 2.0:
  SuperSources are scenes (an older state is made current).
- **Media pool**: stills uploaded over the API (PNG with alpha, JPEG, …),
  kept at the house format; media players `mp-n` show them as sources (key
  with the still's alpha, or a scene's background).
- **Tally**: programme red, preview green (through re-entered MEs, keyers and
  scenes: a scene's inputs light with it), as IS-07 events (per input two
  boolean sources, `In {n} Tally Program` and `In {n} Tally Preview`, and
  the same per scene and re-entered ME output, each tagged
  `urn:x-lm:tally-of` with the receiver or sender it is about, pushed at once over the node's WebSocket with the
  grain of the change as `origin_timestamp`), over TSL UMD 5.0,
  `GET /api/v1/tally` and metrics.
- **Audio**: audio follows video (equal-power through transitions, silent with
  FTB) or one input passed through. A full audio mixer is
  [mxl-audio-mixer](https://github.com/LeeO86/mxl-audio-mixer)'s job.
- **Keys straight from what has alpha**: a key's type is Auto by default (the
  source's alpha when it has one, else its luma), and a key, DSK, scene layer
  or slot takes a still of the media pool straight (`still-<n>`),
  without a media player.
- **Premultiplied fills** (2.2): a v210a flow tagged
  `urn:x-livemotion:alpha` = `premultiplied` (a CG through mxl-decklink's
  fill+key input) is composited as premultiplied, `fill + (1 − α) ·
  background`; fades scale fill and key together. Per input `auto` (the
  flow's tag), `straight` or `premultiplied` (`PATCH /sources/in-n`). A
  straight key that is scaled is premultiplied before the filter: no fringes.
- **Topology at run time**: inputs, MEs (each with its own
  keyers and DSKs), media players and scenes are added and removed
  over the API (`PUT /api/v1/topology`, lists of numbers: any one goes, not
  only the last) while it runs: receivers, senders and sources follow,
  nothing restarts, and nothing on air can be taken away. The media pool has
  no slots: a still or clip is there once uploaded.
- **Control**: a REST API with FlowXer's routes where there is an equivalent,
  a WebSocket state push, a web UI (buses, cut/auto, T-bar, transitions,
  keyers and DME boxes, FTB, inputs and outputs, tally receivers, config export
  and import, a WebRTC preview of PVW and PGM), Prometheus `/metrics`.

Details of every behaviour: [SPECIFICATION.md](SPECIFICATION.md).

## Run it next to mxl-stack

The image is built from this repository (nothing is pushed to a registry):

```bash
docker build -f docker/Dockerfile -t lm-mxl-mixer:dev .
```

[`deploy/compose.single-host.yaml`](deploy/compose.single-host.yaml) adds it to
mxl-stack's `compose/single-host` example (an override file; Compose anchors
don't cross files, so it spells out the NMOS and preview settings):

```bash
cd mxl-stack/compose/single-host
docker compose -f compose.yaml -f /path/to/lm-mxl-mixer/deploy/compose.single-host.yaml up -d vision-mixer
```

Then route sources into `VM In n Video` (and `VM In n Audio`; a graphic with
a key as v210a into any input), and `VM PGM Video` / `VM PGM Audio` onwards, in the NMOS
crosspoint or with IS-05. The UI is on `http://HOST:8180/`.

**Ports** (host network, free in mxl-stack's port plan): web, API and metrics
`8180`, NMOS `3332` (also the IS-07 Events API and WebSocket of the tally,
`/x-nmos/events/…`). TSL tally is sent over UDP to the configured TSL
receivers; no port is opened for it. The preview is published to the shared MediaMTX.

## Settings

The platform's (as every mxl-stack function):

| Variable | Default | |
| --- | --- | --- |
| `NMOS_REGISTRY_ADDRESS`, `NMOS_REGISTRY_PORT` | unset | Static registry (unset: no registration) |
| `NMOS_QUERY_ADDRESS`, `NMOS_QUERY_PORT` | registry, port + 1 | Query API for readiness |
| `NMOS_HOST_ADDRESS` | first routable IPv4 | Announced address (not loopback) |
| `NMOS_SEED` | `lm-mxl-mixer` | All NMOS ids, the output domain id and the flow ids derive from it |
| `NMOS_LABEL` | `Vision mixer` | Node label |
| `NMOS_PORT` | `3332` | Node and Connection APIs |
| `NMOS_DNS_SD` | `false` | mDNS (the `dns-sd` feature of mxl-nmos is not built in) |
| `WEB_PORT` | `8180` | UI, API, metrics |
| `LM_HANDOVER` | unset | `standby`: take over from the mixer writing these flows when told to (2.8, SPECIFICATION §4.1) |
| `MXL_DOMAIN_SCAN_PATH` | `/Volumes/mxl` | Where the domains are |
| `MXL_OUTPUT_DOMAIN_DIR` | `<scan path>/vision-mixer` | Own output domain |
| `MXL_CLEANUP_ON_EXIT` | `false` | Remove the own domain at shutdown |
| `MXL_HISTORY_MS` | `200` | Ring length of the output flows |
| `SHUTDOWN_TIMEOUT_S` | `10` | |
| `PREVIEW_PUBLISH_URL` | unset | MediaMTX RTSP base (unset: no preview) |
| `PREVIEW_PATH_PREFIX` | `vision-mixer` | Path of the mosaic: `<prefix>/mosaic` |
| `PREVIEW_WHEP_URL`, `PREVIEW_HLS_URL` | unset | Base URLs the browser uses |
| `MEDIAMTX_API_URL` | unset | (reported only) |
| `LOG_LEVEL` | `info` | |

The mixer's:

| Variable | Default | |
| --- | --- | --- |
| `MIXER_FORMAT` | `1080p50` | House format |
| `MIXER_INPUTS` | `8` | Video inputs (at least 1)¹ |
| `MIXER_MES` | `1` | MEs (at least 1)¹ |
| `MIXER_KEYERS_PER_ME` | `2` | Upstream keyers per ME¹ |
| `MIXER_DSKS` | `2` | Downstream keyers per ME¹ |
| `MIXER_SCENES` | `1` | Scenes, sources and outputs `scene-1` …, in layout `side`¹ |
| `MIXER_MEDIA_PLAYERS` | `2` | Media players, sources `mp-1` … showing a still with its alpha as key¹ |
| `MIXER_CLEAN_FEED` | `true` | Clean feed output of ME 1 |
| `MIXER_ME_OUTPUTS` | `true` | PGM and PVW outputs of MEs 2 and up |
| `MIXER_LABEL_PREFIX` | `VM` | Prefix of every receiver and sender label |
| `MIXER_AUDIO` | `afv` | `afv`, `passthrough` or `off` |
| `MIXER_AUDIO_CHANNELS` | `2` | Programme audio channels |
| `MIXER_READ_OFFSET_GRAINS` | `1` | Input grains drawn this many grains back (latency) |
| `MIXER_INPUT_WAIT_US` | `5000` | How long to wait for input audio samples, and (with a read offset of 0) for an input grain |
| `MIXER_HOLD_MAX_S` | `10` | How long a late or gone input is held before black |
| `MIXER_THREADS` | half the cores, at most 4 | Drawing threads (strips) |
| `MIXER_PARALLEL` | `auto` | `auto` (strips only when a frame takes > 70% of the interval), `on`, `off` |
| `MIXER_STATE_DIR` | `/config` | `state.json` (operator state), `connections.json` (IS-05) |
| `PREVIEW_FPS`, `PREVIEW_KBPS` | `25`, `1500` | Preview mosaic |
| `TSL_TARGETS` | unset | TSL UMD 5.0 receivers, `host:port,...` (also `PUT /api/v1/tally/receivers`) |
| `TSL_SCREEN` | `0` | TSL screen index |
| `MIXER_DECIMATE` | on | `0`: strong downscales (7.5:1 and more) read every row (comparisons) |
| `MIXER_SIMD` | the CPU's best | `none`, `sse41` or `avx2`: cap the kernels (comparisons) |
| `MIXER_BACKEND` | `auto` | The compositor: `cpu`, `gpu` (exit 78 without a usable GPU) or `auto` (the GPU when there is one and it draws the start-up test frame as the CPU does, else the CPU). See [docs/gpu-backend.md](docs/gpu-backend.md) |
| `MIXER_GPU` | the first hardware GPU | Which GPU: an index or part of its name |
| `MIXER_GPU_IMPORT` | `1` | `0`: grains copied to and from the GPU instead of imported (comparisons) |
| `MIXER_GPU_OVERLAP` | `1` | `0`: uploads, drawing and downloads on one queue instead of overlapping (comparisons) |
| `MIXER_GPU_FLOWS` | `auto` | GPU copies of MXL flows ([mxl-gpu](https://github.com/livemotionch/mxl-gpu), with the GPU compositor): `auto` takes an input from its flow's GPU copy on the mixer's GPU where there is one (the flow's writer or `mxl-gpu-agent` fills it) and publishes every output as a GPU copy too, when libmxl-gpu loads; `off`: host memory only, as 2.5. [docs/gpu-backend.md §13](docs/gpu-backend.md#13-gpu-copies-of-flows-26) |
| `MIXER_GPU_FLOWS_HOST` | `always` | Outputs published as GPU copies: `always` writes the host grain too; `on-demand` only while a core MXL reader reads the flow (and ME 1's PGM and PVW for the preview), otherwise the host grain is committed without payload, flagged invalid |
| `MIXER_GPU_FLOWS_WAIT_US` | `1000` | At a read offset of 2 and more: how long a frame waits in all for its inputs' GPU copies filled by an agent before it takes them from host memory. At 0 and 1 an agent's copy is not waited for (it is always later than the grain just committed); a native copy (filled by the flow's writer, in step with its host grains) is waited for as long as the host grain |
| `MIXER_GPU_FLOWS_AGENT_DROP` | `auto` | At a read offset of 0 or 1: when an input stops asking for its flow's GPU copy filled by an agent and reads host grains instead (the agent then stops uploading it, which frees the PCIe link). `auto`: when fewer than 50 % of its grains were in the copy in time over a second (after its first second); a percentage (1–100): the same with that threshold; `always`: as soon as the copy is known to be an agent's; `never`: kept (2.7.0 before this). A dropped input probes every 2 s for a native writer of its flow and asks for the copy again once there is one. Native copies and read offsets of 2 and more are never dropped |
| `MIXER_GPU_FLOWS_DIRECT` | `1` | `0`: inputs' GPU copies copied into a buffer of the mixer's and checked before drawing, as 2.6, instead of drawn straight from their slots (comparisons) |

¹ Only the first start's topology (no `state.json` yet). After that the
topology is part of the saved state and changes at run time
(`PUT /api/v1/topology`, [SPECIFICATION.md §1.5](SPECIFICATION.md#15-topology)).

## API

`/api/v1` on `WEB_PORT`; FlowXer's routes where there is an equivalent:

```bash
U=http://HOST:8180/api/v1; J='content-type: application/json'
curl -X POST $U/mixer/preview -H "$J" -d '{"me":1,"source":"in-2"}'
curl -X PATCH $U/panels/me-1/transition -H "$J" -d '{"type":"wipe","duration_ms":800,"wipe":{"pattern":"iris","soft":0.1}}'
curl -X POST $U/mixer/auto -H "$J" -d '{"me":1}'
curl -X POST $U/mixer/position -H "$J" -d '{"me":1,"position":0.5}'      # T-bar
curl -X PATCH $U/keyers/me-1-key-1 -H "$J" -d '{"mode":"pip","source":"in-3","dme":{"x":0.625,"y":0.0556,"w":0.3333,"h":0.3333,"border":{"width":4}}}'
curl -X POST $U/keyers/me-1-key-1/auto
curl -X PATCH $U/keyers/me-1-dsk-1 -H "$J" -d '{"mode":"linear","source":"key-1"}'
curl -X POST $U/mixer/fade-to-black -H "$J" -d '{"me":1}'
curl -X PUT "$U/media/stills/1?name=logo.png" --data-binary @logo.png   # media pool
curl -X PATCH $U/media/players/mp-1 -H "$J" -d '{"still":1}'
curl -X POST $U/scenes -H "$J" -d '{"layers":[{"source":"in-1","key":"none"},{"source":"mp-1"}]}'   # camera + graphic
curl -X PATCH $U/scenes/scene-1/layers/2 -H "$J" -d '{"on":false}'   # graphic fades out
curl -X PUT "$U/media/clips/1?name=sting.mov" --data-binary @sting.mov   # a stinger clip
curl -X PUT "$U/media/clips/2?name=sting&fps=25" --data-binary @sting_tga.zip   # TGA frames at 25 fps
curl -X PATCH $U/panels/me-1/transition -H "$J" -d '{"type":"stinger","stinger":{"clip":1}}'
curl -X PATCH $U/topology -H "$J" -d '{"inputs":[1,2,3,4,5,6,7,8,9]}'  # in-9 added, now
curl -X PATCH $U/topology -H "$J" -d '{"inputs":[1,3,4,5,6,7,8,9]}'    # in-2 taken away
curl -X PATCH $U/topology -H "$J" -d '{"mes":[{"keyers":[1,2],"dsks":[1,2]},{"keyers":[1],"dsks":[]}]}'   # a second ME
curl -X POST $U/scenes/scene-1/layout -H "$J" -d '{"layout":"three"}'  # 2-up → 3-up, slots kept
curl -X PUT $U/scenes/scene-1/slots/2 -H "$J" -d '{"source":"in-4"}'  # slot 2 shows In 4
curl -X PATCH $U/sources/scene-1 -H "$J" -d '{"label":"Split"}'       # rename ("" : its own name again)
curl -X PATCH $U/sources/in-5 -H "$J" -d '{"alpha":"premultiplied"}'   # its fill is premultiplied (auto: the flow's tag)
curl -X PUT $U/sources/order -H "$J" -d '{"order":["mp-1","in-1"]}'    # MP 1, In 1 first on the buses
curl $U/state; curl http://HOST:8180/metrics
```

The full list (state, WebSocket, buses, take, cut, auto, T-bar, FTB,
transitions, next-transition ties, keyers, labels and the buttons' order, tally and TSL receivers,
inputs, outputs, preview, config export and import, health) is in
[SPECIFICATION.md §3](SPECIFICATION.md#3-control).

Metrics: `lm_mixer_frames_total`, `lm_mixer_frames_missed_total` (output grains
not written), `lm_mixer_frames_late_total` (finished after the next frame's
time), `lm_mixer_frame_seconds` (histogram, all outputs of a frame),
`lm_mixer_mix_seconds{output}` (histogram, mix time per output frame),
`lm_mixer_parallel{output}`, `lm_mixer_threads`,
`lm_mixer_input_frames_{late,held,missed}_total{input}`, `lm_mixer_input_ok`,
`lm_mixer_tally{source}`, `lm_mixer_audio_*`, `lm_mixer_preview_*`,
`lm_mixer_nmos_registered`, `lm_mixer_backend{backend}` (`cpu` or `gpu`),
`lm_mixer_backend_fallbacks_total` (the GPU failed, the CPU took over).

## How it works

```
 IS-05 routes ──► inputs (VideoReader per receiver: one grain back, late → newest, gone → hold → black)
                      │ only the inputs some output shows are read; grains are used in place (no copy)
 REST/WS ──► control: per ME a state machine (buses, transition, T-bar, keyers, FTB) ──┐
                                                                                        ▼ once per output frame, at TAI t(N)
 engine thread: ME frame(t) → scenes (layers: sources in boxes, clips, masks, keys, fills)
             → compositor plan (visibility, occlusion, borders; even pixels horizontally)
             → 10-bit renderer into the MXL grains: ME n … ME 2 (re-entry), ME 1 clean, PGM = clean + DSK/FTB, PVW
             → programme audio (AFV weights at both ends of the frame) → preview tap (8-bit mosaic → ffmpeg → RTSP)
```

### The compositor

`src/compositor/` is the pixel engine. Per output frame it turns the scene's
layers into a plan (which parts of which layer are visible, occlusion by opaque
layers above, borders in the z-order, clip rectangles, fills), builds the
scaling tables (area filter down, bilinear up, exact boxes for whole-number
ratios, weights in 1/1024) and draws the visible spans row by row, on one
thread while a frame takes under 70% of the frame interval and in parallel
strips only to keep up.

- **10-bit renderer** (`render10.rs`, `mixer10.rs`, `v210.rs`, `kernels10.rs`,
  `simd10.rs`, `scale10.rs`): draws straight into the v210 output grains.
  Scaled layers unpack their source rows into Y, Cb and Cr planes (SSSE3), sum
  rows one after the other into rows that stay in L1, and filter horizontally 8
  outputs at a time (AVX2 gather and `pmaddwd`); whole-number boxes use `u16`
  row sums folded with `phaddw`. Downscales of 7.5:1 or more read every n-th
  row. Tested against a floating-point reference (`tests10.rs`).
- **8-bit engine** (`render.rs`, `kernels.rs`, `formats.rs`, `color.rs`,
  `scale.rs`): draws the preview mosaic (PVW, PGM and source tiles, read
  straight from the v210 grains into I420; thumbnails of 7.5:1 and more read
  every n-th row).
- SIMD kernels are compiled for baseline, SSE4.1 and AVX2 and picked at run
  time (`MIXER_SIMD` caps them).

The control side (`src/vision/`) has the transition maths (transitions as layer
lists per progress, wipe patterns, audio weights) and the ME state machine
(ramps over whole frames, auto, T-bar, cut, FTB, keyer fades, tied keyers,
DSKs, clean feed, tally).

### Two compositors: CPU and GPU

Everything above the pixels is shared; each output frame is one frame job
(every drawing of the frame, layers naming their sources) that a compositor
draws (`src/compositor/job.rs`): the CPU's (`src/compositor/cpu.rs`, the
renderer above) or, with `MIXER_BACKEND=gpu|auto`, the GPU's
(`src/gpu/`, cargo feature `gpu`, in the image): Vulkan compute through
`ash`, the kernels in WGSL (`src/gpu/compose.wgsl`, compiled by naga at
start). The GPU uses the CPU's plan and filter tables and its integer
arithmetic per v210 word, so it draws the same frames: the parity tests
(`src/gpu/tests.rs`) find 0 of 532 800 samples off on an RTX 4000 Ada and on
lavapipe. At start the GPU draws a test frame that must match the CPU's; a
GPU that fails later hands over to the CPU between frames.

In a container the GPU needs the NVIDIA Container Toolkit with
`NVIDIA_DRIVER_CAPABILITIES` including `graphics` (the Vulkan driver); the
image has the libraries that driver needs.

Where it pays: the drawing itself takes 1.8 ms on the GPU for a frame that
costs the CPU ~30 ms of one core (1080p, 16 inputs, 7 outputs). The GPU
reads the input grains and writes the output grains in MXL's memory itself
(2.4: no CPU copies), uploads and downloads on copy engines while it draws:
10.8 ms a frame on lm-ob1-io1 (PCIe 4.0 x8), ~1 ms of it CPU, against the
CPU backend's 7.9 ms on 4 threads (~2 cores). The PCIe link bounds it:
at 2160p the uploads alone outlast the frame interval on x8. Measurements:
[docs/gpu-backend.md](docs/gpu-backend.md).

GPU copies of flows (2.6, `MIXER_GPU_FLOWS`,
[mxl-gpu](https://github.com/livemotionch/mxl-gpu)): where `mxl-gpu-agent`
keeps a copy of an input's flow in the GPU's memory, the GPU copies the
input from there instead of over PCIe (checked after the copy; otherwise
from host memory as before), and every output is published as a GPU copy
too, for functions that read it on the same GPU. 16 inputs at 1080p50:
10.8 → 6.7 ms a frame on lm-ob1-io1, the same output grains bit for bit
([docs/gpu-backend.md §13](docs/gpu-backend.md#13-gpu-copies-of-flows-26)).

### 10 bits: native v210 kernels

Cuts, mixes, fills and hard wipes run on the v210 words without unpacking them;
keys, soft wipes and scaled boxes go through 16-bit samples, per span. See
[docs/v210.md](docs/v210.md) for how and where the time goes per scene.

## Measurements

Test VM: Infomaniak `a16-ram32-disk80-perf1`, 16 vCPU AMD EPYC Genoa (AVX2,
AVX-512), mxl-stack's single-host example running next to it. 1080p50, 5 video
outputs (PGM, PVW, clean, ME 2 PGM/PVW) and programme audio, preview mosaic at
25 fps. `tests/measure.py` (CPU from `/proc`, counters from `/metrics`) over
20 s per run, `tests/bench_live.py` for the scenes. % of one core:

| Routed inputs | cut | show: a mix every 2 s, 2 PiPs (0.35), luma DSK | max: soft iris wipe every 2 s, 4 PiPs (0.35), luma DSK |
| --- | --- | --- | --- |
| 4 | 19.8 % | 45.4 % | 77.1 % |
| 8 | 23.0 % | 48.5 % | 79.5 % |
| 16 | 23.7 % | 46.8 % | 74.5 % |

Every run: 50.0 fps, 0 output grains missed, 0 input grains late or missed.
The ffmpeg preview encoder adds 7 %. The number of inputs hardly matters
(inputs that no output shows aren't read); the cost is in what is visible:
fractional-size PiPs (~1.2 ms each) and soft wipes. The demo scene left on the
VM (PGM with a 1/3 PiP and a luma DSK, PVW, clean, ME 2, audio, preview) takes
33.5 % plus 6.9 % for ffmpeg; 1500 of 1500 PGM grains in 30 s, complete 5.7 ms
(median, p99 8.9 ms) after their TAI time.

Per-scene costs on one thread are in [docs/v210.md](docs/v210.md).

## Tests

```bash
cargo test --release                       # unit tests: kernels vs reference, transitions, state machine, API, NMOS ids, TSL, IS-07 tally, premultiplied keys; tests/is07.rs
cargo run --release --example bench10      # renderer benchmarks (scenes, grids of 4/8/16 sources, preview mosaic)
cargo run --release --example bench_frame  # a whole frame of a realistic show, stage by stage (1080p, 2160p)
MIXER_GPU_TEST=require cargo test --release --features gpu gpu::   # the GPU against the CPU (a GPU, or lavapipe)
cargo run --release --features gpu --example bench_job -- 100 1080 gpu   # the same show end to end on the GPU
BIN=target/release LD_LIBRARY_PATH=/opt/mxl/lib python3 tests/e2e.py /Volumes/mxl/e2e
BIN=target/release LD_LIBRARY_PATH=/opt/mxl/lib python3 tests/handover_e2e.py /Volumes/mxl/ho   # an update without interruption
BENCH_INPUTS=8 GPU_FLOWS=1 cargo run --release --features gpu --example bench_job -- 300 1080 gpu   # inputs from GPU copies
python3 tests/gpu_flows_e2e.py --image <mixer image>   # GPU copies of flows against a mixer without (NVIDIA host, docker)
```

- **Unit**: the 10-bit renderer against a floating-point reference over random
  layouts (`tests10.rs`), the v210 and SIMD kernels against scalar twins,
  the 8-bit engine's tests, the transition maths and the ME state machine
  (ties, DSKs, clean feed), control (re-entry tally,
  audio weights, saved state), TSL packets, flow definitions, the IS-07 tally
  of each input (cut, transition, keyer, re-entry, preview).
- **IS-07** (`tests/is07.rs`): the mixer's NMOS node on a real port, its
  tally senders and their IS-05 `active`; an nmos-events client (as the
  orchestrator) subscribes over the WebSocket, gets the state on joining and
  sees a cut with the cut's grain as `origin_timestamp`.
- **End to end** (`tests/e2e.py`): `mxl-pattern` sources (v210, v210a, audio)
  and the mixer on a tmpfs; routing over the mixer's IS-05 API; pixel and level
  checks on PGM, PVW, clean and programme audio with `mxl-grab` through a cut,
  T-bar mix (and its equal-power audio), hard wipe, auto mix, linear DSK (not on
  the clean feed), a premultiplied fill+key source (its tag, the state, the
  override), PiP, re-entry and its tally, FTB (black and silent); no
  missing PGM grains; metrics; config export and import; SIGTERM (exit 143) and
  a restart that restores state and routes. 26 checks, all passing on the VM.
- **Handover** (`tests/handover_e2e.py`): a second mixer takes over a
  running one's flows at a grain (SPECIFICATION §4.1): no programme grain
  missing or invalid, its first 100 grains bit-identical to what the first
  drew, programme, preview and a keyer on air carried over, control refused
  while standby or frozen, no freeze during a fade. 19 checks, all passing
  on the build VM (libmxl built there, flows on disk).
- **Tools** in the image: `mxl-pattern` (TAI-locked v210/v210a/audio test
  flows) and `mxl-grab` (pixels, PPM frames, grain timing, audio levels and
  per-grain hashes of any flow).

## Build

```bash
scripts/build-mxl.sh /opt/mxl            # libmxl at the platform pin (vcpkg; needs sudo for /opt)
cargo build --release                    # needs libclang (bindgen) and git (the mxl and mxl-nmos crates)
cargo build --release --features gpu     # with the GPU compositor (Vulkan loaded at run time)
LD_LIBRARY_PATH=/opt/mxl/lib target/release/lm-mxl-mixer
```

The UI is one file, `web/index.html`, embedded at build time (no Node build).

## Licence

© 2026 Livemotion, released under the [MIT licence](LICENSE).

## Origin of the code

- `src/mxlio/domain.rs` and `scripts/build-mxl.sh`: from
  [LeeO86/mxl-audio-mixer](https://github.com/LeeO86/mxl-audio-mixer) (MIT,
  Copyright (c) 2026 Adrian Hilber),
  commit `f575066`.
- Libraries: the MXL SDK's Rust bindings (`mxl`, `mxl-sys`, Apache-2.0) at the
  platform pin `218ddaa`, [mxl-nmos](https://github.com/LeeO86/mxl-nmos) in
  Livemotion's fork with IS-07 ([livemotionch/mxl-nmos](https://github.com/livemotionch/mxl-nmos)
  `v0.2.0-lm.1`, feature `events`; MIT or Apache-2.0), axum, tokio. The image contains libmxl and
  Ubuntu's ffmpeg (x264) for the preview.

## Not done yet

- Media players play stills only (clips are for stingers), frame grabs, snapshots, keyframed DME moves and drop
  shadows (FlowXer has them).
- Wipe patterns: 7 instead of SMPTE's 23; no wipe border.
- Scaled linear keys are filtered straight, not premultiplied (fringes at box
  edges are possible).
- Fractional DME sizes take the filter with weights (~1.2 ms per 1080p box);
  whole-number sizes the box path (~0.65 ms).
- Interlaced formats.
- The preview mosaic's PVW and PGM tiles (3:1) still read whole 1080p
  frames (~2.3 ms per preview frame); only thumbnails of 7.5:1 and more are
  decimated.
- Keyers come back off air after a restart.
- Inputs added at run time have no audio receiver until a restart, and the
  preview mosaic shows the sources of the start.
