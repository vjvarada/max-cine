# maxcine/render

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- The moderngl renderer and the frame pipeline: layers, then intensity, then mask, then warp, then the flash limiter (from `safety`) LAST, then the delay, then present.
- The projector output window.

## Must not

- Present a frame that has not passed the flash limiter.
- Re-order the pipeline stages, or move the limiter off the last stage.
- Run perception or generation. It consumes their results.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
