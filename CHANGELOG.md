# Changelog

Earlier versions (up to 2.0.0) are described in their commit messages.

## 2.5.1

- **The GPU uploads only what is read**: an input hidden under opaque
  layers not at all, a cropped or partly off-screen layer only the rows of
  its visible part, a strong downscale only the rows it reads, a v210a input
  shown without its key without its key plane. A show with a scene on
  standby, cropped cameras and an unkeyed graphic on lm-ob1-io1: 88.5 →
  55.3 MB a frame, 10.8 → 8.0 ms. Same frames (docs/gpu-backend.md §12).

## 2.5.0

- **One rule for tally: each tally names the resource it is about.** Every
  IS-07 tally source, flow and sender carries the tag `urn:x-lm:tally-of`,
  the id of the NMOS resource whose picture it is the tally of: an input's
  video receiver, or an output's sender. The stack (lm-mxl-stack
  0.3.0-dev.170 and later) lights the Source connected to that receiver or
  the Source that carries that sender, with no label patterns.
- Tally sources for every source that has an output: inputs, scenes (as in
  2.3.1) and, with ME outputs, re-entered MEs' programmes (`<label> ME{n}
  PGM Tally Program`/`Preview`). Media players have none.
- `GET /api/v1/tally` adds `tally_of` per source (the same id), so the
  stack's poll while the IS-07 links are down lights the same Sources.

## 2.4.0

- **The GPU compositor without CPU copies, overlapping.** The GPU reads an
  input's grains where MXL has them (the flow's grain files mapped a second
  time, writable, since NVIDIA imports only writable pages; nothing is
  written through it) and writes each output straight into its open grain,
  committed when the GPU is done. Uploads run on a copy engine, one input
  after the other in the order the drawings need them; a drawing starts as
  soon as its inputs are there; an output goes down on a second copy queue
  as soon as it is drawn. lm-ob1-io1 (PCIe 4.0 x8), 1080p50 with 16 inputs
  and 7 outputs: 20.3 → 10.8 ms a frame, ~1 ms of it on the CPU (the CPU
  backend: 7.9 ms on 4 threads); 2160p 84 → 39.8 ms (bound by the x8
  link). `MIXER_GPU_IMPORT=0` and `MIXER_GPU_OVERLAP=0` turn either off
  (comparisons). docs/gpu-backend.md §12.

## 2.3.1

- **Scenes on preview light their inputs**: preview tally (green) now follows
  what the preview of ME 1 shows, as programme tally already did: a scene's
  visible layers and a re-entered ME's programme, all the way down. Before,
  only the preview bus source itself was green.
- **A scene's own tally over IS-07**: per scene `n` two boolean IS-07 sources,
  `<MIXER_LABEL> Scene {n} Tally Program` and `… Preview`, labelled after the
  scene's output (`<MIXER_LABEL> Scene {n} Video`), registered and taken away
  with the scene. The stack (lm-mxl-stack 0.3.0-dev.169 and later, descriptor
  `api.tally_senders.output_program`) lights the scene's Source with them, so
  a multiview tile showing the scene goes red or green too.

## 2.3.0

- **A GPU compositor** (`MIXER_BACKEND=auto|cpu|gpu`, `MIXER_GPU`): every
  output frame is one frame job, drawn by the CPU's renderer or with Vulkan
  compute on a GPU, with the CPU's plan, tables and arithmetic, so both draw
  the same frames. At start the GPU draws a test frame that must match the
  CPU's; a GPU that fails hands over to the CPU. docs/gpu-backend.md.

## 2.1.0

- **Tally over IS-07** (lm-mxl-stack `docs/tally-is07.md` §4.2.1, phase 5): per
  mixer input `n` two boolean IS-07 sources with WebSocket senders labelled
  `In {n} Tally Program` and `In {n} Tally Preview`, registered and taken away
  with the input (also at run time). Program and preview are those of
  `GET /api/v1/tally` (cut, during a transition, a keyer's or DSK's source
  while it is up, through re-entry and scenes; the preview of ME 1). Set at
  once when the engine's tally changes, `origin_timestamp` the TAI time of the
  grain the change is on. The senders' IS-05 `active` carries `connection_uri`,
  `connection_authorization`, `ext_is_07_source_id` and
  `ext_is_07_rest_api_url`; the NMOS port serves the Events API and WebSocket.
- mxl-nmos: Livemotion's fork `livemotionch/mxl-nmos` `v0.2.0-lm.1` with the
  `events` feature (was LeeO86 `v0.1.1`).
- A topology change keeps the tally of the sources that stay until the next
  frame (no frame of all-off tally).
- `GET /api/v1/tally` and TSL UMD 5.0 out unchanged (standalone use).
