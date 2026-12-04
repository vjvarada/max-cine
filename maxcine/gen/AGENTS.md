# maxcine/gen

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Image generation for the periphery: the live texture (StreamDiffusion) and one extension per shot.
- Low-resolution generation, upscaled and blurred on the GPU.

## Must not

- Promise real-time video generation; only still images fit the GPU.
- Load a model that is not in `models.yaml` with an allowed licence.
- Output frames straight to the projector. They go through `render`.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
