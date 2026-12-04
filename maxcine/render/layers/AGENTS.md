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
- `__init__.py`: the public names of the glow and edge layers, and `wall_light_layers(config)`.
- Also in this folder, owned by MC-2.5 and not covered by this file: `motion_grid/` and `particles/`
  (see [maxcine/render/particles/AGENTS.md](../particles/AGENTS.md)).

The rules and must-nots below are for `glow/`, `edge_extend/` and `shared/`.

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
- Inputs beyond the core's keys: `"capture_frame"`, the newest `maxcine.capture.CaptureFrame`. The
  `TvAnalyser` reads its `.small` array (no GPU readback) and analyses each `frame_index` once. Without
  it, the analyser reads the `tv_small` texture back (tests, the preview). The edge extension always
  samples the `tv_medium` texture.
- Share one `TvAnalyser` between layers (`wall_light_layers()` does): one analysis per frame and one
  letterbox state.

## Must not

- Mask the TV, warp, delay or limit flashes: later pipeline stages do that.
- Add motion-driven effects to the glow or the edge extension (motion lives in MC-2.5's layers).
- Import another module's internals. `shared/gl.py` and `shared/geometry.py` duplicate a few
  `maxcine.render.core` helpers: the core's `apply_h` takes N x 2 points only, and the CPU reference
  maths here passes H x W x 2 grids. Switch when that is convenient.

## Status

Built (MC-1.9): glow and edge-extension layers, letterbox detection, smoothing 0-150 ms, per-layer
intensity, the `capture_frame` input, CPU and GL tests (GL tests skip without an OpenGL 3.3
context), `tools/glow_preview.py`.

- **Done-when 2 (cut, no hard flash)** is met in linear light (coordinator ruling): the wall light
  moves at most alpha of a step per frame, alpha = 1 - exp(-dt / smoothing). No limiter judges
  display-encoded values yet.
- **Done-when 3 (intensity 0 is black)** is met.
- **Done-when 1 (60 fps on the projector with capture) is met on the stand-in** (2026-12-05):
  `uv run python tools/live_glow.py --seconds 125 --json`, TV = `\\.\DISPLAY1` (laptop panel, moving
  full-screen test content), projector = the BenQ (`\\.\DISPLAY2`, 1920x1080 at 60 Hz), all on the Intel
  iGPU, two runs of 124 s after warm-up:

  | Run | Render | Dropped (strict) | Frame time p50 / p99 | Capture |
  |---|---|---|---|---|
  | 1 | 59.9999 Hz, 7441 frames | 0 (0) | 1.33 / 2.40 ms | 29.8 fps |
  | 2 | 59.9999 Hz, 7441 frames | 0 (1) | 8.17 / 10.44 ms | 56.9 fps |

  - Capture fps depends on the content's GPU load: capture alone on the same content
    (`tools/capture_probe.py`) gave 32.3 fps; with a light pattern it gave 58 fps.
  - Run 2's frame time is GPU time shared with capture's 4K downscale and the 4K content window on
    the one iGPU. Headless, the layers take 1-2 ms.
  - The wall output (read through Desktop Duplication; GDI screenshots miss the GL window) shows
    the TV picture's colours on the matching sides, the TV area masked black, and no flip.
- **Layer cost, measured headless on the Intel iGPU** (RaptorLake-S, the stand-in; other agents'
  jobs were running), both layers, `tools/glow_preview.py --bench 600`, median / p99 ms:

  | Size | Path | Wall-clock, waited to finish | GPU timer |
  |---|---|---|---|
  | 1280x720 | `capture_frame` (live) | 2.36 / 3.47 | 0.98 / 1.00 |
  | 1920x1080 | `capture_frame` (live) | 3.42 / 4.19 | 1.97 / 1.98 |
  | 1920x1080 | `tv_small` readback | 3.93 / 4.80 | 3.59 / 4.42 |

  The 3 ms target is met at 720p. At 1080p the GPU work is under 2 ms, but the wall-clock, which
  waits for the GPU each frame, is about 3.4 ms. Accepted for now (coordinator): the real hardware
  is the NVIDIA GPU, not measured yet. Re-measure there.
