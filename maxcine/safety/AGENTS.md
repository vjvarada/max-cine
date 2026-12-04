# maxcine/safety

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- The flash-safety limiter: a GLSL stage and a NumPy reference model.
- The safety settings, such as the flashes per second ceiling and damping when the TV flashes.

## Must not

- Be bypassed, disabled by a flag, or moved off the last render stage.
- Rely on the small-area exemption: the wall fills peripheral vision.
- Take the limit above 3 flashes in any 1 s, or below 334 ms between flash leading edges.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
