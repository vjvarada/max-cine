# maxcine/render/layers

Parent: [maxcine/render/AGENTS.md](../AGENTS.md). Plan: [docs/project-plan.md](../../../docs/project-plan.md) (R1.7).

## Owns

- Content layers for the renderer's layer stack (the first pipeline stage). Each layer implements the
  pinned `Layer` protocol of `maxcine.render.core.layer`: `name`, `setup(ctx, size)`,
  `render(ctx, inputs, t, dt) -> texture`, `release()`.
- `glow/`: soft light from the colours just inside the TV edge, as a blurred ring around the TV.
- `edge_extend/`: the TV picture mirrored outward from each edge, heavily blurred, fading with distance.
- `shared/`: letterbox detection (numpy), smoothing over time, sRGB, TV-quad geometry, layer settings
  (`layers.glow` / `layers.edge_extend` in the config), and the per-frame `TvAnalyser`.

## Rules

- A layer returns a premultiplied RGBA8 texture of exactly the render size, GL-native (top row at
  v = 1), in display-encoded (sRGB) values. Inputs follow the same orientation; `tv_quad_wall` is in
  y-down pixels, corners TL, TR, BR, BL.
- Smoothing over time is an exponential blend scaled by `dt`, starting from black, in linear light.
  Keep everything after it linear in the smoothed state, and apply any falloff in linear light. That
  bounds the per-frame change of the light on the wall. The shader maths is exactly linear; the
  half-size upscale and the stack's "over" blend work on display-encoded values, so they are close
  to linear, not exactly. The GL cut tests (flat and structured pictures) check the bound.
- Intensity 0 draws transparent black.
- The config's top-level `intensity` is not applied here: the renderer's intensity stage applies it.
- Share one `TvAnalyser` between layers (`wall_light_layers()` does), so `tv_small` is read back once
  per frame.

## Must not

- Mask the TV, warp, delay or limit flashes: later pipeline stages do that.
- Add motion-driven effects (Rung 2, R3.5).
- Import `maxcine.render.core` internals or another module's internals. `shared/gl.py` and
  `shared/geometry.py` duplicate a few core helpers until the core is merged.

## Status

Built (MC-1.9): glow and edge-extension layers, letterbox detection, smoothing 0-150 ms, per-layer
intensity, CPU and GL tests (GL tests skip without an OpenGL 3.3 context), `tools/glow_preview.py`.
Pending integration with MC-1.5 (renderer core) and MC-1.6 (capture): `tools/live_glow.py` is
written against the pinned APIs but unverified, and 60 fps with capture running is not yet measured.
