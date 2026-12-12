# Changelog

Earlier versions (up to 2.0.0) are described in their commit messages.

## 2.9.2

- **Inputs opened off the engine thread**: making an MXL instance, opening
  an input's reader (video or audio) and closing it run on a thread of
  their own (`mxl-opener`); the engine asks and takes the reader at a later
  frame, holding the last grain meanwhile. Why: when a player re-created
  its flows (a restart), the engine reopened three inputs within one frame
  and took 80 ms on the dev VM: 4 grains skipped, 3 missing in the
  programme.

## 2.9.1

- **Real-time drawing threads** (`MIXER_RT_PRIORITY`, off by default, 1–49):
  the engine thread and the compositor's strip workers run `SCHED_FIFO` at
  that priority, so other work on the host can't hold a frame back past its
  grain. The image gives the binary `CAP_SYS_NICE` as a permitted file
  capability (`setcap cap_sys_nice+p`); with `SYS_NICE` granted to the
  container the mixer raises it at start (logged: `effective capabilities:
  sys_nice`, `engine thread: SCHED_FIFO <p>`), without it it runs
  `SCHED_OTHER` as before. `/api/v1/health` `realtime: {priority, engine,
  compositor_threads}`; metrics `lm_mixer_realtime`,
  `lm_mixer_realtime_compositor_threads`. Why: on the dev VM (1080p50 on 4
  CPU threads, load ~20 on 16 cores, no reserved cores) 0.5 % of frames ran
  past 20 ms and a container stopping or starting (also the old mixer's
  at a handover) pushed one past 40 ms: the engine skipped 2 grains.

## 2.9.0

- **No TSL out**: the mixer's tally goes out only over IS-07 (its tally
  senders on the NMOS node) and `GET /api/v1/tally`; the stack lights its
  tally from those and speaks TSL to the outside itself. Gone: the TSL UMD
  5.0 sender (UDP), `TSL_TARGETS`, `TSL_SCREEN`, `PUT /api/v1/tally/receivers`
  (404 now), `tally_targets` in the saved state, the config export and
  `GET /api/v1/state`, the TSL receivers in the UI's settings.
- **Compatible with 2.8**: a `state.json`, a config export or a handover
  snapshot with `tally_targets` loads as before (the field is ignored, no
  warning); a handover from 2.8.3 to 2.9.0 works. `TSL_TARGETS` or
  `TSL_SCREEN` still set: one info line at start, nothing else.

## 2.8.3

- **The standby check by presence** (mxl-handover v0.3.0): every mixer
  holds a shared lock on `.mxl-handover.lock` in `MIXER_STATE_DIR`; one
  started with `LM_HANDOVER=standby` is a standby when another holds it (or
  writes any flow in the output domain), no longer by the programme flow
  alone. Taken before any flow is opened, held for the whole run.

## 2.8.2

- **The handover from mxl-handover** (github.com/livemotionch/mxl-handover
  v0.1.0): the state machine, the start-up check, the routes and the control
  guard are that crate's now, shared with the functions that follow;
  `src/handover.rs` keeps only what is the mixer's (`mxl_handover::Function`:
  its snapshot, loading it, the media pool read again, when something
  moves). The same API and behaviour; refusals say "function" instead of
  "mixer". `tests/handover_e2e.py`: 19 checks pass.

## 2.8.1

- **A warm standby**: once it has the state, a standby draws every frame
  it doesn't write, into a scratch grain (no grain opened, no GPU copy
  published), so its threads, caches and GPU are warm when it takes over.
  Cold, its first frames on the dev VM's show (1080p50, 8 inputs, scenes)
  came late: 4 of 1250 programme grains around a handover were missing;
  `threading` also learns the frame's cost before the switch.

## 2.8.0

- **Updates without interruption** (`src/handover.rs`, lm-mxl-stack
  docs/function-handover.md). A mixer started with `LM_HANDOVER=standby`
  next to a running one (same `NMOS_SEED`, output domain and state
  directory, its own ports) opens the same output flows (libmxl lets
  several writers hold a flow), reads its inputs, but writes no grain, does
  not register in NMOS, does not save its state and refuses control (503).
  `/api/v1/handover`: `freeze` the running mixer (control refused, its
  saved state, what is on air (keyers, DSKs, FTB, where the T-bar rests)
  and its IS-05 connections answered; 409 `busy` while a transition, fade
  or scene animation runs), `load` that into the standby (the media pool
  read again from disk), `release` the running one at grain `at` (it
  writes the grains below) and `activate` the standby there (it writes
  from `at`), `register` the new one in NMOS once the old one stopped;
  `abort` undoes either side. A mixer that handed over leaves the state
  and the output domain alone when it stops. A standby with nobody else
  writing its programme flow (after a reboot or a crash) starts active.
  End to end (`tests/handover_e2e.py`): no programme grain missing or
  invalid across the switch, the new mixer's grains bit-identical to what
  the old one drew, about 1.1 s from freeze to register.

## 2.7.0

- **Late inputs: the newest complete grain, never a partial head** (CPU and
  GPU, with or without GPU copies). MXL moves a flow's head when a grain is
  begun, so with a writer committing slices (16 batches a frame, a capture
  card committing lines) the head at read offset 1 was the wanted grain
  itself, still partial, and 2.6 drew the last grain again instead: on
  lm-ob1-io1 70–98 % of the frames held, the drawn grain 3–5 frames old.
  Now the grain before a partial head is drawn (`late`): mean age 1.6–2.0,
  repeats 1–20 %.
- **GPU copies by who fills them** (mxl-gpu 0.3, `Reader::is_native`,
  protocol §5.5): a native copy (the flow's writer uploads itself and
  publishes the GPU grain no later than the host grain) is waited for as
  long as the host grain (`MIXER_INPUT_WAIT_US` at read offset 0, else not
  at all); an agent's copy is not waited for at read offset 0 or 1 (it is
  always later than the grain just committed: taken when there, else the
  host grain is uploaded at once), up to `MIXER_GPU_FLOWS_WAIT_US` at 2 and
  more. libmxl-gpu before 0.3: every copy counts as an agent's.
  `MIXER_READ_OFFSET_GRAINS` stays 1.
- **Drawn straight from the copy's slot**: the imported ring is bound as the
  drawings' source at the slot's offset, with no copy into a buffer of the
  mixer's and no CPU wait before the drawings. Once the GPU is done (before
  any commit) every slot is checked (`check_grain`); if one changed, the
  frame is drawn again with those inputs from host memory
  (`engine.gpu.redrawn`, `lm_mixer_gpu_redrawn_total`).
  `MIXER_GPU_FLOWS_DIRECT=0` copies first, as 2.6 did (comparisons).
- **Agents' copies dropped at read offset ≤ 1** (`MIXER_GPU_FLOWS_AGENT_DROP`,
  default `auto`): an input whose copy is an agent's and was there for fewer
  than 50 % of its grains over a second (after its first) stops asking for
  it: its reader and demand go (the agent stops uploading it, which frees
  the PCIe link for the mixer's own uploads), it reads host grains, and every
  2 s it probes whether its flow's writer holds `native` (protocol §1), asking
  for the copy again once it does. A percentage sets another threshold;
  `always` drops an agent's copy at once, `never` keeps it. Native copies and
  read offsets of 2 and more are never dropped. Reported: `gpu_copy_kind`
  `agent-dropped`, `counters.gpu_copy_dropped` (not counted as fallbacks),
  `lm_mixer_input_frames_gpu_copy_dropped_total`; `/config`
  `gpu_flows_agent_drop`. lm-ob1-io1, read offset 1, PGM p50: 16 whole-frame
  agent inputs 16.3–16.8 → 11.8 ms (off: 11.3), 8 inputs 9.1–9.3 → 7.6 (off
  7.3); 16 slice-committing ones unchanged (8.8, off 11.2: their copies are
  there for ~82 %, an 80 % threshold dropped most of them); 16 native
  unchanged (5.7, off 15.0).
- lm-ob1-io1, 1080p50, 7 outputs, PGM done after `t(N)` p50: 16 native
  copies 10.2 → 5.8 ms at offset 1 (uploaded: 14.9), 7.4 → 5.6 at offset 2;
  16 agent copies at offset 2 10.6 → 9.1 (whole grains), 9.4 → 7.6 (slices).
  Agent copies of 8–16 whole-grain writers at offset 1 were slower than
  `off` (16.4 vs 11.7 ms) until they were dropped (above): docs/gpu-backend.md §13.
- Reported per input: `counters.gpu_copy_native`, `counters.gpu_copy_unwaited`,
  `gpu_copy_kind` (`native` or `agent`); metrics
  `lm_mixer_input_frames_gpu_copy_native_total`,
  `lm_mixer_input_frames_gpu_copy_unwaited_total`, `lm_mixer_gpu_redrawn_total`;
  `lm_mixer_gpu_bytes_total{dir="device"}` now counts the rows read from copies.
- mxl-gpu 0.3 (crate and the image's libmxl-gpu: livemotionch/mxl-gpu main
  ac24f3c until v0.3.0 is tagged); the Dockerfile's `MXL_GPU_REF` takes a tag
  or a commit.

## 2.6.0

- **GPU copies of flows** ([mxl-gpu](https://github.com/livemotionch/mxl-gpu)
  v0.1.0, `MIXER_GPU_FLOWS=auto|off`, default `auto`; with the GPU
  compositor and libmxl-gpu, which the image now has). An input whose
  flow has a GPU copy on the mixer's GPU (`mxl-gpu-agent` fills it while
  the mixer holds its demand) is copied from there on the GPU instead of
  uploaded over PCIe; no drawing starts before the copy is done and checked
  (the slot still held that grain), and any failure (no copy, not there
  within `MIXER_GPU_FLOWS_WAIT_US`, overwritten, filler gone or replaced)
  takes that input from host memory for that frame as before. Every video
  output is also published as a GPU copy (8 slots, allocated through CUDA
  on the same GPU), committed when the GPU is done.
  `MIXER_GPU_FLOWS_HOST=always|on-demand` (default `always`): `on-demand`
  writes an output's host grain only while a core MXL reader reads it (or
  the preview needs it), else commits it flagged invalid.
- lm-ob1-io1, `bench_job` 1080p50, 7 outputs: 16 inputs 10.8 → 6.7 ms a
  frame, 8 inputs 8.7 → 6.1 ms (inputs on the GPU in 1.75 ms instead of
  8.45 ms over the x8 link). End to end against a mixer with `off`: the
  same output grains bit for bit, also while the agent is killed and
  started again; the outputs' GPU copies equal their host grains
  (docs/gpu-backend.md §13).
- Per input `counters.gpu_copy`, `counters.gpu_copy_fallback` and `from`;
  per output `gpu_copy`, `host_skipped`; `engine.gpu_flows` and `engine.gpu`
  (GPU stage times and bytes); metrics `lm_mixer_input_frames_gpu_copy_total`,
  `lm_mixer_input_frames_gpu_copy_fallback_total`,
  `lm_mixer_output_gpu_copy_frames_total`, `lm_mixer_output_host_skipped_total`,
  `lm_mixer_gpu_flows`, `lm_mixer_gpu_frames_total`,
  `lm_mixer_gpu_stage_seconds_total`, `lm_mixer_gpu_bytes_total`.
- `mxl-grab --sums <s>`: a hash of every grain (compares runs);
  `tests/gpu_flows_e2e.py`; `bench_job` with `BENCH_INPUTS` and `GPU_FLOWS=1`.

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
