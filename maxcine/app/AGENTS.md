# maxcine/app

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- The state store: config, room profile and presets under `%APPDATA%/MaxCine/` (override: `MAXCINE_HOME`).
- The control server: FastAPI on `127.0.0.1:8770`, the REST and WebSocket API the GUI, tray and phone use.
- `AppBackend` (protocol), `MockBackend` and `LiveBackend`.
- Serving the static panel from `maxcine/app/panel/` (MC-6.2 owns the files in that folder).

## API (pinned; MC-6.2 builds against it)

- `GET /api/state`: `{mode, stats, now_playing, displays, config, room_profile, presets, version}`.
- `GET /api/displays`; `PUT /api/config/display_roles`; `PATCH /api/config` (deep merge).
- `GET|PUT|PATCH /api/room-profile` (PATCH takes `tv_rect`, `tv_quad`, `wall_warp_quad`, `mask`).
- `POST /api/mode` `{mode: idle|live|calibrate}`.
- `GET|POST /api/presets`, `POST /api/presets/{name}/apply`, `DELETE /api/presets/{name}`.
- `WS /api/events`: `{"type":"state",...}` on change, `{"type":"stats",...}` at 2 Hz.
- Errors: `{"error": code, "detail": str}`; 422 validation, 409 `If-Match` version conflict, 503 live pipeline missing.
- A preset is a snapshot of the config only. It never holds the room profile.

## Must not

- Bind to a non-loopback host, or add a CORS wildcard. Reject a state-changing request whose `Origin` is not the panel's.
- Save a config or room profile that fails its schema. Writes are atomic (temp file then replace).
- Import renderer, capture, layers or calibration at module top level. `LiveBackend` imports them lazily.
- Touch the renderer from a request thread. Commands go through the backend queue and run in the renderer's `on_frame`.
- Add a dependency whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Run

`uv run python -m maxcine.app --mock` serves on the mock backend.

## Status

MC-6.1 built: store, server, mock and live backends. `LiveBackend` is written against the pinned
renderer, capture and layer contracts and is untested until MC-1.5, 1.6, 1.8 and 1.9 merge.
