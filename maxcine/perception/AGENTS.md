# maxcine/perception

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Scene understanding of the TV content: detection, depth, motion, shot cuts, setting and mood labels, captions.
- Perception signals as plain data for `gen` and `render`.

## Must not

- Render or generate pixels.
- Use Ultralytics YOLO, Essentia or any other AGPL model or library.
- Use Depth Anything V2 Base or Large (non-commercial); Small only.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
