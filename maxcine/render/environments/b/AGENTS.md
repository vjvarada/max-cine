# maxcine/render/environments/b

Parent: [maxcine/render/AGENTS.md](../../AGENTS.md). Root: [AGENTS.md](../../../../AGENTS.md). Contract: `../base.py`.

## Owns

- The MC-3.5 wall environments `embers`, `sparks`, `stars` and `underwater`, exported as `ENVIRONMENTS`.
- `common.py`: the eased parameters (`EnvLayer`), the particle layer base, and the shading hook (`ShadedSystem`).

## Must not

- Choose which environment is shown (MC-3.6), or touch environments A (`../a`, MC-3.4) or `../base.py`.
- Change the MC-2.5 engine in `maxcine/render/particles`. Colour over life, flicker and streaks are added on
  the instance rows in `shade`, so the GL and CPU paths agree.
- Create a GL context or a window. The caller passes `ctx`.

## Rules (the flash restatement, tested in `tests/test_env_b*.py`)

- At intensity 1.0 the global mean luminance moves at most 1e-3 per frame; no 32x32 px region oscillates above
  3 Hz; flicker and twinkle are smooth sinusoids at 1 Hz or less, capped at +-30 %.
- Sparks and embers fade in over at least 100 ms. `set_params` ramps density, intensity, coupling and wind with a
  0.8 s smoothstep. A particle shows once the eased density passes its seed, over a wide band.
- Budget: 2 ms GPU p95 each at 1080p (`tools/env_bench_b.py`).

## Status

Built (MC-3.5): the four environments, CPU twins (`render_cpu`), `tools/env_bench_b.py`, `tools/env_gallery_b.py`.
`EnvParams.palette` tints an environment only when it differs from the default; the `"palette"` input wins.
The seed applies at `setup`. Not wired into the renderer's layer stack (MC-1.5 / MC-3.6).
