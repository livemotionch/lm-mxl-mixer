# Changelog

Earlier versions (up to 2.0.0) are described in their commit messages.

## 2.3.1

- **Scenes on preview light their inputs**: preview tally (green) now follows
  what the preview of ME 1 shows, as programme tally already did: a scene's
  visible layers and a re-entered ME's programme, all the way down. Before,
  only the preview bus source itself was green.
- **A scene's own tally over IS-07**: per scene `n` two boolean IS-07 sources,
  `<MIXER_LABEL> Scene {n} Tally Program` and `… Preview`, labelled after the
  scene's output (`<MIXER_LABEL> Scene {n} Video`), registered and taken away
  with the scene. The stack (lm-mxl-stack 0.3.0-dev.168 and later, descriptor
  `api.tally_senders.output_program`) lights the scene's Source with them, so
  a multiview tile showing the scene goes red or green too.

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
