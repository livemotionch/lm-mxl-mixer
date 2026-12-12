# lm-mxl-mixer specification

What the mixer does, exactly. The README has the overview, the settings and the
measurements.

## 1. Media

### 1.1 House format

`MIXER_FORMAT`: `720p`, `1080p` or `2160p` at 23.98, 24, 25, 29.97, 30, 50,
59.94 or 60 (default `1080p50`). Progressive only. Every output has the house
format. Inputs may have other sizes and rates (§1.3).

### 1.2 Outputs

All outputs are v210 flows in the mixer's own MXL domain
(`MXL_OUTPUT_DOMAIN_DIR`), each with an NMOS sender that is always active:

| Key | Label (`MIXER_LABEL_PREFIX` = `VM`) | What |
| --- | --- | --- |
| `pgm` | `VM PGM Video` | Programme of ME 1: background, upstream keyers, DSKs, FTB |
| `pvw` | `VM PVW Video` | Preview of ME 1: the preview bus source |
| `clean` | `VM Clean Video` | Clean feed of ME 1: background and upstream keyers, no DSK, no FTB (`MIXER_CLEAN_FEED`) |
| `me<n>-pgm`, `me<n>-pvw` | `VM ME<n> PGM Video`, … | Programme and preview of ME n ≥ 2 (`MIXER_ME_OUTPUTS`) |
| `scene-<n>` | `VM Scene <n> Video` | Scene n (§2.3c): every scene is an output, drawn every frame |
| `pgm-audio` | `VM PGM Audio` | Programme audio, float32 48 kHz, `MIXER_AUDIO_CHANNELS` channels (unless `MIXER_AUDIO=off`) |

Flow ids are UUIDv5 of `NMOS_SEED` and the key, so they stay across restarts.

### 1.3 Inputs

- Video receivers `in-1` … (`VM In n Video`), as many as the topology has
  (§1.5). Each accepts `video/v210` and `video/v210a` (video with a key: a
  browser graphic, a playout with alpha, …); a key on a v210a input uses its
  alpha (§2.3). A v210a flow whose definition has the tag
  `urn:x-livemotion:alpha` = `["premultiplied"]` (2.2; mxl-decklink writes it
  on fill+key inputs) carries a premultiplied fill; without the tag, or with
  `["straight"]`, the fill is straight. The tag is read from the MXL flow
  definition the mixer opens (the same flow as the IS-04 flow of the
  sender), so it follows every IS-05 activation. `PATCH /sources/{id}`
  `alpha` overrides it per input (§2.3). 1.2: there are no key inputs of their own (`key-n`, `VM Key n
  Video`): a saved state, its saved IS-05 connections and a config import of
  an older mixer turn each key input into the next input (after the highest),
  with every reference to it and its route.
- With `MIXER_AUDIO=afv` an audio receiver per video input (`VM In n Audio`);
  with `passthrough` one (`VM Audio In`). The audio receivers are those of the
  inputs at start: inputs added later have no audio until a restart.
- An IS-05 activation (single, bulk, scheduled, restored) is accepted at once and
  never waits for media: a flow that doesn't exist yet is waited for.
- Inputs of another size are scaled to the house size; another rate is read at
  the input grain whose time is the output grain's time (a 25p source repeats
  every grain into 50p).
- Interlaced flows and flows that aren't v210/v210a are refused (state
  `unsupported`).

### 1.4 Timing

- The engine writes output grain `N` at its TAI time `t(N)`: it wakes at
  `t(N)`, draws every output and commits. Measured on the test VM: a PGM grain
  is complete 0.9–4.4 ms (median, depending on the scene) after its TAI time.
- For grain `N` it draws the input grains at the time of output grain
  `N − MIXER_READ_OFFSET_GRAINS` (default 1: one frame of latency; a writer
  whose grain ends at that time, e.g. one committing slices over the period
  or a capture card, may not be complete yet). With 0 it waits up to
  `MIXER_INPUT_WAIT_US` for the grain of the same time.
- **Late input** (not complete yet: the writer is behind, or still
  committing slices of it): the newest complete grain before it is drawn,
  if newer than the last one drawn (counted as `late`; 2.7: a partial head
  grain is skipped, not taken for "nothing newer").
  **No new grain**: the last one is held (`held`), for up to
  `MIXER_HOLD_MAX_S` (default 10 s), also when the writer stopped or its flow
  went away (the reader of the held grain stays open until a new grain comes).
  After that, or with nothing ever read: black (`missed`). A flow re-created by
  its writer (new inode) is opened again. Inputs (video and audio) are
  opened and closed on a thread of their own (`mxl-opener`, 2.9.2), never on
  the engine's: the last grain is held until the new reader is there.
- The output never waits for an input. A frame the engine could not start in
  time (more than a grain late) is skipped (`lm_mixer_frames_missed_total`).

### 1.5 Topology

Which inputs, MEs (each with its own upstream keyers and DSKs), media
players and scenes the mixer has. It is
part of the saved state (§3.2) and changes at run time (`PUT /topology`, §3.1):
between two frames the engine opens and closes the readers and the output
flows, the NMOS node registers and removes the receivers and senders, and the
sources list follows. Nothing restarts and nothing else on air moves.

- Each kind is a list of the numbers it has (1.0): `{"inputs": [1, 2, 5],
  "mes": [{"keyers": [1, 3], "dsks": []}],
  "media_players": [1, 2], "scenes": [1]}` has `in-1`, `in-2`,
  `in-5`, ME 1's keys `me-1-key-1` and `me-1-key-3`, … Any one is taken away,
  not only the last; one added is the next number after the highest (`in-6`),
  at the end of its list. Each list is ascending, each number once (1–9999).
  Ids never move: what stays keeps its id, settings, name, order on the buses
  and what it shows; a bus, a keyer or a scene layer keeps showing its
  source when others come or go. A count where a list goes (`"inputs": 8`,
  0.9 and older) is 1…n.
- The MEs are a list in order (ME n is the n-th: the cascade, an ME shows
  only those after it, and its outputs' names): one is added at the end and
  the last is taken away.
- No limits of the mixer's own: at least one input and one ME, each count at
  most 999 (a guard against a malformed request, `limits`). Nothing is sized
  for a count; an input no output shows is not read; each ME is drawn every
  frame, so how many MEs and keys a host carries is its CPU's to say (missed
  grains in the engine's numbers). The preview mosaic shows the first 32
  sources.
- Taking away something on air is refused (409): a source on the programme of
  ME 1 (through re-entry, keyers and scenes: its tally), a keyer or DSK
  that is on, a source of a running transition. With `?force=true` it goes:
  black, off.
- What referred to something that went is cleared and reported in
  `warnings`: a bus (black), a keyer's source, a scene layer's or slot's
  source, a layout's fixed source, what a media player shows.
- An ME's outputs (`me<n>-pgm`, `me<n>-pvw`) come and go with it; a removed
  output's flow stays in the output domain until the domain is removed.
- The `MIXER_INPUTS`, `MIXER_MES`, `MIXER_KEYERS_PER_ME`,
  `MIXER_DSKS`, `MIXER_SCENES` (default 1) and `MIXER_MEDIA_PLAYERS` of the
  environment give only the first start's topology (no saved state). A saved
  state of 0.6.0 or older (no topology in it) gives it from what it holds: an
  input per `in-n` label, the MEs with their keyers and DSKs, the scenes
  and players; a count the environment sets wins there. The media pool is no
  part of it (§2.3b): `stills` and `clips` of a 0.9 topology are left out.

## 2. Mixing

### 2.1 MEs, buses, sources

The topology's MEs (§1.5). Each has a programme and a preview bus. The sources are
the inputs (`in-n`), `black`, the programmes of
higher MEs (`me-n`): ME m can take ME n for n > m (re-entry; drawn the same
frame, the highest ME first), the media players (`mp-n`, §2.3b) and the
scenes (`scene-n`, §2.3c).

### 2.2 Transitions

Kinds: `cut`, `mix`, `dip` (through `dip_color`), `wipe`, `push`, `slide`,
`stinger` (`stinger.clip`, below);
`duration_ms`; `direction` for push and slide; for wipes `pattern`
(`horizontal`, `vertical`, `barn-door-vertical`, `barn-door-horizontal`, `box`,
`iris`, `diagonal`), `soft` (edge width, a fraction of the travel) and
`reverse`.

- **Cut** swaps programme and preview now.
- **Auto** runs the transition over whole frames: the k-th frame after the
  command shows progress k/frames, the last frame exactly the end; then the
  buses swap. An auto of kind `cut` (or 0 ms) cuts.
- **T-bar** (`position` 0–1): away from its rest end it holds the transition at
  that progress; at the other end the transition completes and that end becomes
  the rest (ping-pong); back at rest it is cancelled. Auto from a held position
  runs the rest in the remaining share of the duration.
- The preview bus is locked while a transition runs.
- **Next transition**: `background` (the buses swap) and `ties` (upstream
  keyers taken along: on → off, off → on, faded or wiped with the transition;
  cut with a cut). Background off is a key-only transition; with nothing in it,
  cut and auto are refused.
- **Stinger** (`type: stinger`, `stinger: {clip: n}`, a clip of the
  media pool, §2.3b): the clip plays over the ME, one clip frame per output
  frame (frame k of the transition shows clip frame k − 1; the transition is
  the clip's length plus one frame, `duration_ms` is not used), keyed with
  its alpha, above the background and the upstream keyers, below the DSKs
  (also on the clean feed). The background and the tied keyers cut on the
  clip's `cut_frame`, or mix over its `mix_frames` from there. The T-bar
  scrubs through the clip. A stinger on a number without a clip cuts. The clip's cut
  frame and mix are the clip's (`PATCH /media/clips/{n}`), so every ME using
  it takes a change at once.
- **FTB** fades the whole programme to black (over `ftb.rate_ms`) and back;
  the clean feed stays.

Transitions are computed per output frame inside the engine (`vision::me`),
from TAI time counted in whole frames, so they are frame accurate and jitter of
the wake-up doesn't change them.

### 2.3 Keyers

Upstream keyers (`MIXER_KEYERS_PER_ME`, ids `me-<m>-key-<k>`) are over the
background, under the DSKs. Downstream keyers (`MIXER_DSKS`,
`me-<m>-dsk-<k>`) are over the upstream keyers, under FTB. Each has:

- `mode`: `auto` (1.2, the default of a new keyer or DSK: the source's alpha
  as it is when it has one, a still, a browser graphic or another v210a input,
  else its luma with `clip` and `soft`), `luma` (a self key: transparent below
  `clip`, opaque `soft` above it, fractions of the video range), `linear` (the
  key plane of a v210a source, video range 64 → transparent, 940 → opaque;
  `clip` lifts the start, `gain` steepens it; a source without one is opaque),
  `pip` (upstream only: the source opaque in a box); `invert`;
- `source`: a source id, or a still of the media pool straight (`still-<n>`,
  1.2, §2.3b: no media player needed);
- `dme` (upstream only; always used by `pip`): `enabled`, the box `x`, `y`, `w`,
  `h` (canvas fractions), `crop` (`left`, `right`, `top`, `bottom`, source
  fractions) and an outside `border` (`width` px, `color`);
- `rate_ms`: the time of AUTO; ON/OFF (cut) is immediate.

**Straight and premultiplied** (2.2). A v210a fill is straight unless its
flow says it is premultiplied (§1.3). Each input has an `alpha` setting:
`auto` (default: as the flow says), `straight` or `premultiplied`
(`PATCH /sources/{id}`, saved with the state). The state shows the setting
in `sources[].alpha` and what is drawn in `engine.inputs[].alpha`
(`straight` or `premultiplied`; `flow.alpha` is what the flow says; no flow:
straight). Stills, clips and media players are straight.

- A straight key: `out = d + (fill − d) · α`, per sample.
- A premultiplied key: `out = fill' + (1 − α) · d` around the black point,
  `Y = Y' + (1 − α)(d − 64)`, `Cb/Cr = C' + (1 − α)(d − 512)`, clamped to
  4–1019. An opacity, a fade (AUTO, ties, scene layer fades) and a wipe
  scale fill' and α together. Where α is 0 nothing is added (a
  premultiplied fill is black there).
- Every key that uses the key plane (`auto` and `linear` keyers and DSKs,
  scene layers keyed `alpha`, upstream keyers with a DME box) takes the
  source's kind into account. A premultiplied source is keyed with its key
  as it is: `clip`, `gain` and `invert` are not used (they would not match how
  the fill is shaped, as on a hardware switcher's premultiplied key).
- Scaled (a scene layer's box, a DME): a premultiplied source is filtered as
  it is. A straight source keyed with its key as it is (`auto`, or `linear`
  without clip, gain or invert) is premultiplied before the filter and
  blended as premultiplied, so a scaled key has no fringe of the fill
  outside it. With clip, gain or invert a scaled straight key is filtered
  straight, as before 2.1.
- A luma key, and a source on a bus or keyed `none`, take the fill as it
  is: a premultiplied fill is darker where it is transparent, so a luma key
  keys those parts out with the dark, and a bus shows the graphic over
  black.

A chroma sample takes the mean level of its two pixels.

### 2.3a SuperSource (until 1.2)

Gone in 2.0: a SuperSource is a scene (§2.3c) with slots and a layout. A
saved state or config import of an older mixer is made current at start or
import (`src/migrate.rs`): each SuperSource `ssrc-<n>` becomes the next scene
`scene-<m>` (after the highest) with every reference to it (buses, keyers,
DSKs, scene layers, labels, the buttons' order); its `background` colour is the
scene's; background art a fixed layer at the bottom (full frame, opaque);
the boxes layers showing slots 1–4 (box n: slot n, its source in the slot;
bigger boxes under smaller ones, else box 1 on top; a box that is off a
layer that is off); foreground art a fixed layer on top (`luma`: key `luma`;
`linear`: key `alpha`); its `layout` the scene's. The SuperSource layouts
are layouts (§2.3c) of slot layers (boxes that are off left out), with
`full` added. Its own name (`SuperSource 1`) goes; one it was given stays.
`MIXER_SUPERSOURCES` is not used (a warning).

### 2.3c Scenes

Scenes (1.1) are sources `scene-<n>` after the media players, labelled
`Scene <n>`, made of layers, and each is also an output (`VM Scene <n>
Video`, §1.2), so the multiview, an encoder or another function takes it
without anything set up. A scene is drawn every frame (an output), before
the MEs, a scene shown in another before it; any ME bus and any keyer can
take it. A state of 1.0 has none (`"scenes": []`); `POST /scenes` adds one; a
first start has `MIXER_SCENES` (default 1), in layout `side`.

A scene has a `background` (`#RRGGBB`, default black) and `layers` (at most
32), bottom first. Each layer:

- `id`: its own number in the scene, given by the mixer (a new layer: the
  next after the highest); a reordered or changed list keeps each layer's
  fade and move by it;
- `name`: a label ("Guest", "Frame"; at most 40 characters);
- `source`: a fixed source: an input, a still (`still-<n>`), a media player
  or another scene (2.0; not an ME, not the scene itself nor one that shows
  it at any depth: 400); none: nothing;
- `slot` (2.0): `null`, or 1–16: the layer shows what the scene has in that
  slot (its `source` is not used);
- `on` (default true) and `opacity` (0–1, default 1);
- `key`: `alpha` (default: the source's key plane, a still's or clip's
  transparency, a v210a input; a source without one is opaque; `clip`
  lifts its start, `gain` 1–100 steepens it), `luma` (`clip`, `soft`) or
  `none` (opaque); `invert`;
- the box `x`, `y`, `w`, `h` (canvas fractions, default full frame), `crop`
  (source fractions), `fit` (`letterbox`, default, or `stretch`) and an
  outside `border` (`width` px ≤ 64, `color`);
- `rate_ms` (0–10000, default 500): turned on or off, the layer fades over
  it; a box or crop change moves there over it (eased). 0 cuts. `jump: true`
  in a patch does it at once.

A layer taken away fades out over its `rate_ms` (drawn under the others
meanwhile). A scene in another is opaque (key `alpha` keeps it opaque, `luma`
keys it).

**Slots** (2.0): `slots`, what each slot shows (slot 1 first; a source as a
layer's, or `null`). They are the scene's: loading a layout keeps them, so
one split-screen scene goes from 2-up to 3-up or PiP and each slot keeps its
camera. `PUT /scenes/{id}/slots/{n}` puts a source in a slot (a cut); the list
grows to `n`, and to the highest slot a layer uses.

**Layouts** (2.0; were the SuperSource's): the mixer keeps a list of layouts
(at most 64) for every scene. A layout has an `id` (letters, digits, `-`,
`_`), a `name`, a `background` (`#RRGGBB`, or `null`: the scene keeps its own)
and `layers`, each a layer as above with a `slot` (dynamic) or a fixed
`source` (a frame graphic, a logo); its numbers are not used. Loading a layout
onto a scene (`POST /scenes/{id}/layout`): the scene's layers become the
layout's; a layout layer with a slot takes the number of the scene's layer
of that slot, one with a fixed source that of the layer with the same fixed
source (each once): those move to their new box over their `rate_ms`; the
others fade in, the scene's layers not in the layout fade out (`jump`: at
once). The slots stay, the background is the layout's if it has one. The
scene's `layout` is then that id; `layout_changed` (state) says its layers
were changed since (anything but numbers and the slots' sources). Saving a
scene into a layout (`from`) puts the scene in it. A changed or removed
layout changes no scene; one in a removed layout is in none. A first start
has the presets `full`, `side` (2-up), `side-crop` (2-up tall), `three`
(3-up), `quad`, `big` (1 + 2) and `pip` (slot 2 small on top of slot 1),
each slot layer opaque, letterboxed. The layouts are saved with the state and
in the config export.

A scene on the programme of ME 1 puts its visible layers' sources on air
(tally), through the scenes it shows. A scene on air is not taken away
without `?force=true` (409). A source that goes (topology) is cleared from
the layers and slots showing it and from the layouts.

### 2.3b Media pool and media players

The media pool holds pictures and clips uploaded to the mixer. It has no size
(1.0; no slots): a still is there once uploaded, under a number (1–9999; the
UI takes the lowest without one), and gone when deleted; `GET /media` lists
only what is there (`index`: its number, `pool: true`). Deleting one clears
what used it: a media player shows nothing, a stinger has no clip (a mix
where it was the next transition). At start every still and clip on disk is
loaded. An upload (PNG, JPEG, TIFF, WebP,
anything ffmpeg reads as a picture; at most 64 MB) is scaled to the house
format keeping its shape (centred; transparent around it; Lanczos) and turned
into a v210a frame: the fill in BT.709 video range (chroma averaged over each
pixel pair, weighted by alpha) and the picture's alpha as the key plane (0 →
64, 255 → 940). It replaces a still of the same number. The upload, its frame, a PNG
thumbnail (at most 320 × 180) and `{name, width, height, alpha, bytes,
uploaded}` are kept in `MIXER_STATE_DIR/media` (`still-<n>.*`) and loaded at
start-up (a frame of another format is made again from the upload).

`MIXER_MEDIA_PLAYERS` (default 2) media players, sources `mp-<n>` labelled
`MP <n>`. Each shows one still (`still`: its number, or `null`); a number
without a still (yet: the pool loads after the state) shows nothing (no picture: a bus shows black, a keyer nothing). A media player
is a v210a source: a linear keyer keys it with the still's alpha, a bus shows
its fill. A keyer, a DSK and a scene layer or slot take a
still straight too (`still-<n>`, 1.2; with its alpha, key type `auto` or
`linear`): a media player is what puts a still on the buses. A still that is
deleted, or not uploaded yet, shows nothing; the reference stays. It can be on any bus, any keyer's source, a scene layer or slot. What each player shows is saved (§3.2); the stills are not part of
the state or the config export.

**Clips** (numbered as the stills, no slots): a video with or without
alpha (ProRes 4444, QuickTime Animation, VP9 WebM with alpha, animated PNG or
GIF, anything ffmpeg reads; at most 4 GB, streamed to disk) or an **image
sequence** (a ZIP or TAR of numbered frames: TGA, PNG, TIFF, DPX, EXR, JPEG,
BMP, WebP, SGI; all of one type; taken in natural name order, `f_2` before
`f_10`; folders, hidden files and `__MACOSX` ignored; played at `?fps=`, e.g.
`25` in a 50p show, default the house rate) is decoded at the
house rate (frames dropped or repeated) and size (shape kept, transparent
around it) into v210a frames, at most 10 s, kept as
`MIXER_STATE_DIR/media/clip-<n>.v210a` and mapped into memory (read ahead:
the frames are in the page cache, 8.3 MB per 1080p frame). `{name, frames,
width, height, alpha, bytes, uploaded, cut_frame, mix_frames, sequence?:
{files, format, fps}}`; the cut frame
starts at the middle, the mix at 0. A clip is played by a stinger (§2.2);
media players show stills only.

### 2.4 Pixels

The 10-bit renderer (`src/compositor/render10.rs`):

- Layers are placed on even pixels horizontally (4:2:2 chroma lines up).
- Scaling: tables (area filter for 2:1 and more, bilinear above),
  fractional weights in 1/1024, vertical then horizontal, chroma at chroma
  resolution, exact boxes for whole-number ratios. Vertical downscales of
  7.5:1 or more read every n-th source row (n = ⌊(ratio + 0.5) / 4⌋, the
  middle row of each block);
  `MIXER_DECIMATE=0` reads every row.
- Blends: `d + (s − d)·a` per sample in Q15, rounded; within ±1 of a float
  reference for unscaled layers, ±2 scaled (tests `tests10.rs`).
  Premultiplied (2.2): `d − (d − black)·a + (s − black)[·m]` in Q15. The
  same graphic straight and premultiplied gives the same picture within 1
  (unscaled), 2 (scaled), 6 on chroma at a soft wipe's edge over a key that
  changes within a pixel pair.
- Fills (background, dips, borders, FTB) are BT.709 video-range colours.
- **Compositors** (2.3): the frame is drawn by the CPU or a GPU
  (`MIXER_BACKEND`, §4). Both take the same frame job (the drawings of the
  frame, in order) and the same plan and filter tables; the GPU's kernels
  (Vulkan compute) do the arithmetic above per v210 word, so the frames are
  the same (tests: within one code, 0 samples off measured; wipe masks may
  differ by one where the GPU rounds `f32` differently).

### 2.5 Tally

Per source: `program` (on the programme of ME 1, through any re-entered ME, as
background, during a transition, as a keyer's source while it is up, and
what a scene on air shows) and `preview` (the preview bus of ME 1 and what it
shows: a re-entered ME's programme, a scene's visible layers, all the way
down). `GET /api/v1/tally`, `lm_mixer_tally`, the WebSocket state and the
IS-07 senders below. There is no TSL out (2.9; before: TSL UMD 5.0 over UDP to
`TSL_TARGETS` / `PUT /api/v1/tally/receivers`): the stack lights its tally from
the IS-07 senders and speaks TSL to the outside itself. `TSL_TARGETS` and
`TSL_SCREEN` are ignored (one info line at start), `tally_targets` in a state,
export or handover snapshot of 2.8 is ignored without a warning.

**IS-07** (lm-mxl-stack `docs/tally-is07.md` §4.2.1): per mixer input `n`
(`in-<n>`, also inputs added at run time; taken away with the input) two
boolean IS-07 sources on the NMOS node, each an IS-04 Source
(`urn:x-nmos:format:data`, `event_type: boolean`), Flow (`application/json`)
and Sender (`urn:x-nmos:transport:websocket`), labelled `In {n} Tally Program`
and `In {n} Tally Preview` (keys `in-<n>-tally-program`, `-preview`), the
`program` and `preview` above; the same two for every other source that has
an output: each scene (`<MIXER_LABEL> Scene {n} Tally Program`/`Preview`,
keys `scene-<n>-tally-…`) and, with ME outputs, each re-entered ME's
programme (`<MIXER_LABEL> ME{n} PGM Tally …`, keys `me-<n>-tally-…`),
registered and taken away with the output. Media players have none. Every
tally source, flow and sender has the tag `urn:x-lm:tally-of` = the id of the
NMOS resource it is the tally of: an input's video receiver, or the output's
sender. That is the stack's one rule: it lights the Source connected to that
receiver, or the Source that carries that sender; the labels are for people. The senders' IS-05 `active`:
`master_enable: true`, `connection_uri` `ws://<host>:<NMOS_PORT>/x-nmos/events/ws`,
`connection_authorization: false`, `ext_is_07_source_id`,
`ext_is_07_rest_api_url` (`http://<host>:<NMOS_PORT>/x-nmos/events/v1.0/sources/<id>/`).
The node serves the Events API and the WebSocket (the current state on each
subscription, health answers). The engine computes the tally with every
frame; when it changes, the sources are set at once (no timer), with
`origin_timestamp` the TAI time of the grain the change is on (a cut's first
frame, a keyer's first frame up). Only sources whose value changed are pushed.
A topology change keeps each remaining source's tally until the next frame.

### 2.6 Audio

`MIXER_AUDIO=afv`: each input's audio weighted by how much of it the programme
of ME 1 carries (1 on air, equal-power curves through transitions, a dip through silence, × (1 − FTB),
through re-entered MEs), the weights computed at both ends of each frame and
ramped over its samples. `passthrough`: the one audio input copied untouched.
Channel `c` of the output is channel `c` of each input; missing channels are
silent. The samples of output frame `N` are `[t(N), t(N+1))`, read from the
inputs one read offset earlier (the video's latency). An input without samples
in time is silent for that frame (`lm_mixer_audio_input_gaps_total`).

## 3. Control

### 3.1 REST API (`/api/v1`, port `WEB_PORT`)

Bodies are JSON. ME by `me` (1-based) or `panel_id` (`me-1`); ME 1 by default.
Every command answers the whole state (as `GET /state`) or `{error}` with 400
(invalid), 404 (no such source/ME/keyer) or 409 (refused now, e.g. the preview
during a transition).

| Method, path | Body | What |
| --- | --- | --- |
| `GET /state` (`/console`) | | `topology` and `limits` (§1.5), sources in the buses' order (`ordered`: true) with label, own `name` and tally, MEs (buses, transition, T-bar `tbar` and the end it rests at `tbar_rest`, keyers, DSKs, FTB), `super_sources`, engine numbers, inputs, preview, audio |
| `GET /topology` | | `{topology: {inputs, mes: [{keyers, dsks}], super_sources, media_players, scenes}, limits}`, each a list of numbers (§1.5) |
| `PUT /topology?force=` | the topology (`PATCH`: some of its fields; `mes` whole) | Change the topology at once (§1.5): `{topology, warnings}`; 400 beyond the guard (999 of each, numbers 1–9999, ascending), 409 when it takes away something on air (unless `force=true`) |
| `GET /api/v1/ws` (WebSocket) | | The state on every change, at least once a second |
| `POST /mixer/preview` | `{me, source}` | Preview bus (`source`: an id or `black`) |
| `POST /mixer/program` | `{me, source}` | Programme bus (a cut from the programme bus) |
| `POST /mixer/take` | `{me, source, transition?, duration_ms?}` | FlowXer's take: without `transition` (or `cut`) like `program`; else source to preview and that transition |
| `POST /mixer/cut`, `/mixer/auto` | `{me}` | Cut, auto |
| `POST /mixer/position` | `{me, position}` | T-bar 0–1 |
| `POST /mixer/fade-to-black` | `{me, on?, cut?}` | FTB on/off (toggle without `on`), faded or cut |
| `PATCH /panels/{me-n}/transition` | partial `{type, duration_ms, direction, wipe: {pattern, soft, reverse}, dip_color}` | Next transition |
| `PATCH /panels/{me-n}/next` | `{background?, ties?}` | Elements of the next transition |
| `PATCH /panels/{me-n}/ftb` | `{rate_ms}` | FTB time |
| `GET /keyers` | | All keyers |
| `PATCH /keyers/{id}` | partial keyer settings (§2.3), `enabled` (FlowXer: on/off) | Keyer settings |
| `POST /keyers/{id}/auto`, `/keyers/{id}/cut` | `{on?}` | Fade or cut on/off (toggle without `on`) |
| `PATCH /sources/{id}` | `{label?, alpha?}` | Button and tally label; empty: its own name again (`In 3`, `MP 1`, the state's `name`). `alpha` (2.2, inputs only, else 400): `auto`, `straight` or `premultiplied` (§2.3) |
| `PUT /sources/order` | `{order: [id, …]}` | The order of the buses' buttons: these first, the rest after in the order they had; an id that is no source is left out, one given twice is refused (400). The engine's own order (ids) does not move |
| `GET /layouts` | | The layouts: `[{id, name, background, layers}]` (also `layouts` in the state) |
| `POST /layouts` | `{id?, name, background?, layers?}` or `{id?, name, from: scene-n}` | Add a layout (`id` default `layout-<n>`; `from`: that scene's layers and background, it is then in the layout); answers the state with `layout`, the id |
| `GET`, `PUT /layouts/{id}` | `PUT`: the layout | One layout; replace it (or add it with that id) |
| `PATCH /layouts/{id}` | `{name?, background?, layers?}` or `{from: scene-n, name?}` | Change a layout, or save a scene into it |
| `DELETE /layouts/{id}` | | Remove a layout |
| `GET /scenes` | | Scenes: `[{id, config: {background, layers, slots, layout}, levels: [0–1 per layer], busy, layout_changed}]` (also `scenes` in the state) |
| `POST /scenes` | `{background?, layers?, slots?, layout?}` or nothing | Add a scene (the next number; its output and sender with it; `layout`: loaded into it); answers the scene |
| `GET /scenes/{scene-n}` | | One scene |
| `PATCH /scenes/{scene-n}` | partial settings (§2.3c); `layers` whole; `jump?` | A scene's settings; answers the scene |
| `DELETE /scenes/{scene-n}?force=` | | Take a scene away (409 when on air) |
| `PUT /scenes/{scene-n}/layers` | `[layer, …]` | The whole list, bottom first; a layer with an `id` keeps what it doesn't give |
| `POST /scenes/{scene-n}/layers` | layer fields, `index?` (0-based from the bottom) | A new layer, on top by default |
| `PATCH /scenes/{scene-n}/layers/{id}` | partial layer, `jump?` | One layer by its `id` (`{"on": false}` fades it out) |
| `DELETE /scenes/{scene-n}/layers/{id}` | | Remove a layer (it fades out) |
| `POST /scenes/{scene-n}/layout` | `{layout, jump?}` | Load a layout (§2.3c): slot layers move, the others fade in or out; the slots stay |
| `PUT /scenes/{scene-n}/slots/{n}` | `{source: id \| null}` | What slot n (1–16) shows; a cut |
| `GET /media` | | `{stills: [{index, still: {name, width, height, alpha, bytes, uploaded} \| null}], clips: [{index, clip: {…} \| null}], players: [{id, config: {still}}]}` |
| `PUT /media/stills/{n}?name=` | the picture (any content type) | Upload a still as number n (1–9999; a new one, or replacing it) (§2.3b); 422 if it isn't a picture |
| `PATCH /media/stills/{n}` | `{name}` | Rename a still |
| `DELETE /media/stills/{n}` | | Delete a still (players showing it show nothing) |
| `GET /media/stills/{n}/thumb` | | The still's thumbnail (PNG) |
| `PUT /media/clips/{n}?name=&fps=` | the video, or a ZIP or TAR of frames (any content type) | Upload a clip as number n (§2.3b); `fps`: a sequence's rate; 422 if it isn't a video or frames, or is longer than 10 s |
| `PATCH /media/clips/{n}` | `{name?, cut_frame?, mix_frames?}` | A clip's name and stinger cut |
| `DELETE /media/clips/{n}`, `GET /media/clips/{n}/thumb` | | Delete a clip (a stinger on it has none); its thumbnail (the cut frame, PNG) |
| `GET /media/clips/{n}/strip` | | Its filmstrip: 10 frames evenly through it, 160 × 90 each, side by side (PNG with alpha), to set the cut on |
| `PATCH /media/players/{mp-n}` | `{still: n \| null}` | What a media player shows |
| `GET /tally` | | Tally (`[{id, label, program, preview, tally_of}]`, `tally_of` the NMOS resource as the IS-07 tag) |
| `GET /inputs`, `/outputs`, `/engine` | | Reader states and counters (an input: `flow` with its `alpha`, `alpha` drawn, `alpha_setting`), output counters and mix times |
| `GET /preview` | | WHEP/HLS URLs of the mosaic and where each picture is in it |
| `GET /config`, `/config/export`, `POST /config/import` | | Settings in force; the operator state as one JSON document (with the topology: an import changes it, on air or not) |
| `GET /health` | | Status, version, frames, NMOS registration, TAI offset, compositor (`backend`, `adapter`) |

`/livez` (process), `/readyz` (engine running and, with a registry, registered)
and `/metrics` (Prometheus) are at the root. The UI is at `/`.

### 3.2 Saved state

`MIXER_STATE_DIR/state.json` (written within a second of a change, and at
shutdown): the topology (§1.5), source labels and their order, the inputs'
`alpha` settings that aren't `auto` (2.2), per ME the buses, transition, ties, FTB time and the
keyer settings, the scenes, the layouts, what each media player shows (2.8 and older:
also the TSL receivers, `tally_targets`, ignored since 2.9). The stills are in `MIXER_STATE_DIR/media` (§2.3b). Keyers come back off air.
`connections.json`: the IS-05 connections, re-applied at start.

### 3.3 NMOS

mxl-nmos (IS-04 v1.3 Node API, IS-05 v1.2, BCP-007-03) on `NMOS_PORT`: one
Device, the receivers of §1.3, a Source, Flow and Sender per output, the IS-07
tally sources and senders of §2.5 (the Device lists the
`urn:x-nmos:control:events/v1.0` control); those of
inputs and ME outputs added or removed at run time are registered or deleted at
once (§1.5). BCP-002-01
group hints from the labels: `VM PGM:Video` and `VM PGM:Audio`, `VM PVW:Video`,
`VM In 1:Video` and `VM In 1:Audio`, … (one group per output and per input). Settings
from `NMOS_*` (README). Shutdown deletes every resource, the Node last.

## 4. Process

- One container, host network, uid 1000, the MXL root mounted at
  `/Volumes/mxl`.
- Exit codes: 0, 75 (a port can't be bound, libmxl can't be loaded), 78
  (invalid configuration), 143 (SIGTERM).
- Start: configuration, TAI offset check (logged as an error when the kernel
  offset isn't 37 s), scan path, state dir, libmxl, ports, output domain
  (created once, never overwritten), saved state, output flows, NMOS node,
  saved connections, the compositor, web, engine, registration.
- **Compositor** (2.3, `MIXER_BACKEND`): `cpu`; `gpu`, a Vulkan GPU
  (`MIXER_GPU`: an index or part of its name; else the first hardware one;
  never a software device) that draws a test frame at the house format
  within one code of the CPU's, else exit 78; `auto` (default): the GPU
  when that works, else the CPU (logged). A GPU that fails while running (a
  frame it can't draw) hands over to the CPU between frames, for good
  until a restart (`lm_mixer_backend_fallbacks_total`). `/health`,
  `/state` (`engine`) and `GET /config` say which (`backend`, `adapter`).
  2.4: the GPU reads an input's grains in MXL's memory (a second, writable
  mapping of the flow's grain files, never written through) and writes each
  output into its open grain, committed when the GPU is done (cancelled if
  the frame fails); uploads, drawing and downloads overlap on the GPU's
  queues. `MIXER_GPU_IMPORT=0` copies the grains, `MIXER_GPU_OVERLAP=0`
  uses one queue.
- **GPU copies of flows** (2.6, `MIXER_GPU_FLOWS`, default `auto`; only
  with the GPU compositor and when libmxl-gpu loads, else as 2.5;
  docs/gpu-backend.md §13; [mxl-gpu](https://github.com/livemotionch/mxl-gpu)
  protocol 1). *Inputs*: an input read from its current reader holds the
  demand for its flow's GPU copy on the mixer's GPU (by the Vulkan device
  UUID); while the copy has the grain drawn (`wait_grain`; 2.7: a native
  copy, filled by the flow's writer in step with its host grains, as long as
  the host grain (`MIXER_INPUT_WAIT_US` at read offset 0, else not); an
  agent's copy not at all at read offset 0 or 1, up to
  `MIXER_GPU_FLOWS_WAIT_US` for all inputs together at 2 and more), the
  drawings read it straight from its slot on the GPU instead of an upload;
  once the GPU is done and before anything is committed, `check_grain`
  must confirm each slot still held that grain, else the frame is drawn
  again with those inputs from host memory (`engine.gpu.redrawn`);
  otherwise (no copy yet, not there in time or not waited for, its filler
  gone, a new filler: imported again) that input is uploaded from host
  memory for that frame, as without copies. At read offset 0 or 1 an input
  whose copy is an agent's stops asking for it (`MIXER_GPU_FLOWS_AGENT_DROP`:
  `auto`, below 50 % of its grains there in time over a second; a
  percentage; `always`; `never`): its reader and demand go, it reads host
  grains (`gpu_copy_kind` `agent-dropped`, `counters.gpu_copy_dropped`, not
  counted as fallbacks) and probes every 2 s whether its flow's writer holds
  `native` (protocol §1), asking for the copy again once it does. An input not
  read for 250 frames drops its demand. A held grain of a reader that went
  away (re-created or re-routed flow) is always uploaded. *Outputs*: each
  video output is also the native writer of its flow's GPU copy (8 slots,
  allocated through CUDA on the same GPU, imported into Vulkan): the drawn
  frame is copied into grain N's slot on the GPU, committed after the GPU
  finished. `MIXER_GPU_FLOWS_HOST`: `always` (default) writes every host
  grain too; `on-demand` writes it only while a core MXL reader read the
  flow within the last second (`lastReadTime`) or the preview tap needs it
  (ME 1's PGM and PVW), and otherwise commits the host grain without
  payload, flagged `MXL_GRAIN_FLAG_INVALID` (a reader that starts gets
  valid grains after one invalid one). Reported: `engine.gpu_flows` (`on`
  or why not) in `/state`, per input `counters.gpu_copy`,
  `counters.gpu_copy_native`, `counters.gpu_copy_fallback`,
  `counters.gpu_copy_unwaited`, `counters.gpu_copy_dropped`, `from`
  (`gpu-copy` or `host`) and `gpu_copy_kind` (`native`, `agent` or
  `agent-dropped`), per
  output `gpu_copy` and `host_skipped`; metrics
  `lm_mixer_input_frames_gpu_copy_total`,
  `lm_mixer_input_frames_gpu_copy_native_total`,
  `lm_mixer_input_frames_gpu_copy_fallback_total`,
  `lm_mixer_input_frames_gpu_copy_unwaited_total`,
  `lm_mixer_input_frames_gpu_copy_dropped_total`,
  `lm_mixer_output_gpu_copy_frames_total`, `lm_mixer_gpu_redrawn_total`,
  `lm_mixer_output_host_skipped_total`, `lm_mixer_gpu_flows`, and for any
  GPU frame `lm_mixer_gpu_frames_total`,
  `lm_mixer_gpu_stage_seconds_total{stage}`, `lm_mixer_gpu_bytes_total{dir}`.
- Shutdown (SIGTERM, within `SHUTDOWN_TIMEOUT_S`): engine stopped (writers and
  readers released), NMOS resources deleted, state saved, own output domain
  removed with `MXL_CLEANUP_ON_EXIT`.

- **Real time** (2.9.1, `MIXER_RT_PRIORITY`): the engine thread and the
  strip workers run `SCHED_FIFO` at that priority (1–49; off by default)
  when the container grants `SYS_NICE` (the binary's permitted file
  capability is raised to effective at start); refused or not granted:
  `SCHED_OTHER`, logged. `/api/v1/health` `realtime`, metric
  `lm_mixer_realtime`.

### 4.1 Updates without interruption (2.8)

lm-mxl-stack docs/function-handover.md is the contract; the crate
[mxl-handover](https://github.com/livemotionch/mxl-handover) (2.8.2) does the
state machine, routes and guard, `src/handover.rs` the mixer's part.

- `LM_HANDOVER=standby`: started next to the running mixer (same
  `NMOS_SEED`, `MXL_OUTPUT_DOMAIN_DIR` and state directory, its own
  `WEB_PORT` and `NMOS_PORT`). Only when another process holds the shared
  lock libmxl's writers take on the programme flow's `data` file; else it
  starts active (logged). A standby opens its outputs (the same flows: MXL
  allows several writers), keeps its inputs open, writes no grain (2.8.1:
  once loaded, it draws every frame into a scratch grain, to be warm when
  it takes over), does not register, save `state.json` or remove the output domain, and answers 503
  to every request that isn't a GET or under `/api/v1/handover`.
- `GET /api/v1/handover`: `phase` (`standby`, `activating`, `active`,
  `releasing`, `released`), `index` (the engine's grain), `grain_rate`,
  `write_from`, `write_until`, `last_written`, `loaded`, `ready` (loaded and
  every output open), `frozen`, `busy` (something moves), `registered`.
- `POST …/freeze {timeout_ms?}` (running mixer; default 60 s): control is
  refused from then on (until `abort`, or the timeout without a release);
  answers `{snapshot: {saved, live, connections, version}, index}`: the
  saved state (§3.2), per ME FTB, keyers and DSKs on air and where the
  T-bar rests, the IS-05 connections. 409 `busy` while a transition, a fade
  or a scene layer's fade or move runs.
- `POST …/load <snapshot>` (standby): the media pool read again from disk
  (what changed since it started), the state applied (topology and NMOS
  resources as a config import), what is on air cut on, the connections
  restored.
- `POST …/release {at}` (frozen running mixer) and `POST …/activate {at}`
  (loaded standby): the first writes grains below `at`, the second from
  `at`; each grain is written by exactly one. 409 `too_late` when `at` is
  less than two grains ahead of the engine.
- `POST …/register`: the activated mixer registers in NMOS (the same ids;
  after the old one deregistered).
- `POST …/abort`: a releasing or released mixer writes again (its writers
  are still open) and takes control; an activated standby that has not
  written yet waits again, unloaded.
- A mixer that released leaves `state.json` and the output domain alone
  when it stops (they are the new mixer's), and deregisters as usual.
