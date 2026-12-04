# Control panel (MC-6.2)

**Status (2026-12-04): built, awaiting review.** Every page works against the MC-6.1 service
(`uv run python -m maxcine.app --mock`) and against the in-memory mock. Glow and edge-extension
settings (`config.layers`) are not in the config schema yet, so the service refuses them with a 422
and the Effects page says so. The panel has not yet driven a real wall; that needs the live
pipeline (MC-1.5, 1.6, 1.9).

The panel is how the member configures and calibrates Max Cine without a terminal. It is static
files in `maxcine/app/panel/`, served by the control service at `/`. Vanilla ES modules and CSS,
with no build step, no framework, no CDN and no web font: it works offline.

## Run it

Against the real service (MC-6.1), with the mock backend (no renderer, no capture):

```
uv run python -m maxcine.app --mock          # http://127.0.0.1:8770/
```

The service keeps its state under `%APPDATA%/MaxCine/`. Set `MAXCINE_HOME` to a scratch folder to
leave that alone while you experiment.

Against the panel's own stdlib mock, which needs nothing installed:

```
python tools/panel_mock_server.py            # http://127.0.0.1:8770/
python tools/panel_mock_server.py --port 8771 --with-layers --mode-unavailable
```

`--with-layers` makes the mock accept `config.layers`, as the service will once a later slice adds
it to the schema. `--mode-unavailable` answers 503 to live and calibrate, as the service does while
the live pipeline is missing.

## Pages

| Page | What it does | Writes |
|---|---|---|
| Status | Now playing (title, artist, app, progress), wall fps, capture fps, p99 frame time, dropped frames, live over the WebSocket | none |
| Displays | A map of the outputs; pick the TV and the projector. Saves once both roles point at different outputs. Flags a saved role whose display is not connected | `PUT /api/config/display_roles` |
| Placement | The projector frame to scale, with the TV quad (corners and whole-TV drag) and the wall corners as handles; centre lines with snapping; numeric centre, size and rotation in px or %; arrow-key nudges; the calibrate switch | `PATCH /api/room-profile`, `POST /api/mode` |
| Mask | Dark margin (dilation) and soft edge (feather), with a close-up preview | `PATCH /api/room-profile` |
| Effects | Overall strength; glow and edge extension on or off, intensity and smoothing | `PATCH /api/config` |
| Sync | Wall delay in frames (with the time it adds at the projector's refresh rate) and the sound delay | `PATCH /api/config` |
| Presets | Save, apply and delete. A preset holds the config, never the placement | `POST /api/presets`, `POST /api/presets/{name}/apply`, `DELETE /api/presets/{name}` |

The top bar shows the mode, the wall fps and what is playing, with the Start live / Stop and
Calibrate controls. A 503 from `POST /api/mode` shows one calm line under them and changes nothing.

## How it writes

- `js/sender.js` sends one request at a time, at most one every 50 ms (about 20 a second). Values
  pushed meanwhile are merged, and `flush()` sends the last one at once, so the release of a drag
  always reaches the wall.
- `js/store.js` holds a section (`room_profile` or `config`) while the member edits it. State echoes
  from the WebSocket do not move a handle mid-drag. When the writes settle, the server's answer
  wins again.
- Placement sends `tv_quad` for a corner drag and `tv_rect` for the numbers and rotation, never
  both. A whole-TV drag keeps whichever form the profile has. All coordinates are projector output
  pixels.
- `js/wire.js` is the only module that knows the wire shapes (`width` / `height` in the room
  profile, `w` / `h` in display bounds, `playback_rate` in now playing). Reads are lenient.
- The WebSocket reconnects by itself (0.5 s, 1 s, 2 s, then every 4 s). While it is down the panel
  polls `GET /api/state` every 3 s.

## Tests

```
uv run pytest tests/test_panel_files.py tests/test_panel_mock_server.py
python -m pytest tests/test_panel_smoke.py        # needs Playwright and Chromium
```

- `test_panel_files.py`: every file exists, `index.html` references each one, imports resolve, and
  nothing reaches the network.
- `test_panel_mock_server.py`: the mock's shapes, errors and WebSocket.
- `test_panel_smoke.py`: headless Chromium against the mock at 1280 px and 390 px. It covers every
  page, the corner drag and its PATCH, the throttle, keyboard nudges, the 503 note, a WebSocket
  reconnect, and that the panel's rect maths matches `maxcine.profile.tv_rect_to_quad`. Playwright
  is not a project dependency, so the file skips under `uv run pytest`. To run it:
  `python -m pip install playwright pytest && python -m playwright install chromium`. Set
  `MAXCINE_PANEL_SHOTS=<folder>` to keep the screenshots.

## Not built here

- A tray icon (plan L.1).
- Reaching the panel from a phone on the network. The service binds to loopback only, so "phone"
  means a narrow window on this PC until someone decides how to expose it safely.
