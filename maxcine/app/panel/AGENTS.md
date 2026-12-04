# maxcine/app/panel

Parent: [maxcine/app/AGENTS.md](../AGENTS.md). Guide: [docs/panel.md](../../../docs/panel.md).

## Owns

- The control panel: static HTML, CSS and ES modules served by the control service at `/`.
- `js/wire.js`: the only place that knows the API's wire shapes.
- `js/sender.js` and `js/store.js`: the throttled, ordered write path and the live state.
- `js/layers.js`: the effect layers and their controls, kept in step with
  `schemas/config.schema.json` by `tests/test_panel_layers.py`. A new layer in the schema needs an
  entry here.

## Must not

- Need a build step, a framework, a CDN, a web font or any absolute URL. It must work offline.
- Hard-code the service's host or port. Use relative `/api/...` paths and `location.host`.
- Send `tv_rect` and `tv_quad` in one PATCH, or send PATCHes faster than about 20 a second.
- Put two effect layers in one PATCH. Each layer saves alone, so an unknown one fails alone.
- Store anything itself. The service owns config, room profile and presets.

## Check

`uv run pytest tests/test_panel_files.py tests/test_panel_mock_server.py tests/test_panel_layers.py`, and
`python -m pytest tests/test_panel_smoke.py` where Playwright is installed.
