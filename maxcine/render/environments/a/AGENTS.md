# maxcine/render/environments/a

Parent: [maxcine/render/AGENTS.md](../../AGENTS.md). Root: [AGENTS.md](../../../../AGENTS.md).
Contract: [../base.py](../base.py) (`EnvParams`), pinned by the coordinator; do not change it from here.

## Owns

Environments A (MC-3.4): weather layers on the wall around the TV. `ENVIRONMENTS` maps `rain`, `snow`, `fog`,
`dust`, `leaves` to layer classes, each built with no arguments.

## Must not

- Choose which environment to show (MC-3.6).
- Hold files of environments B (MC-3.5).
- Create a GL context or a window. The caller passes `ctx`; `None` sets up the CPU path only.
- Paint the TV: elements fade out near and inside `"tv_quad_wall"` and at the wall border.

## Design

- `common.EnvLayer`: eased parameters (two cascaded low-passes, tau 0.15 s: a step takes about 0.6 s to reach
  90 %, no jump), `CameraFlow` from the `"motion"` input, TV quad, premultiplied RGBA f16 texture. Params set
  before the first frame snap. The palette from the `"palette"` input overrides `EnvParams.palette` and eases too.
- `particle_env.ParticleEnv`: rain, snow, dust, leaves on the MC-2.5 engine (`ParticleSystem`, `BoxEmitter`,
  `Turbulence`, `CameraWind`, wrap bounds). Density is a smooth per-particle visibility over `seed`. Camera pan
  carries the particles through `CameraWind.parallax` scaled by `camera_coupling`. Drawing is `sprites.py`
  (oriented quads: disc, streak, leaf) because the engine draws discs only. `render_cpu` is the NumPy twin.
- `fog.FogLayer`: full-screen value-noise shader at 1/6 resolution, upsampled; integer hash, same in NumPy.
- Look is dim: default intensity 0.2 and a per-environment `GAIN` cap peak alpha.

## Flash safety (limiter shelved; measurable restatement, at intensity 1.0)

- No frame-to-frame jump of global mean luminance above 1e-3 of white.
- No element oscillates faster than 3 Hz (dust glints at most 0.6 Hz; leaves flip at most about 1.1 Hz).
- Parameter changes ease in over at least 0.5 s.

Tests: `tests/test_env_a.py` (CPU twins), `tests/test_env_a_gl.py` (skips without GL 3.3).
Tools: `tools/env_bench_a.py` (GPU p95 budget 2 ms at 1080p), `tools/env_gallery_a.py` (mp4 clips).

## Status

Built (MC-3.4). Not wired into the renderer layer stack (core not merged); no chooser (MC-3.6).
