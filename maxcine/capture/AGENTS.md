# maxcine/capture

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Getting frames from the TV source: Windows.Graphics.Capture or a capture card, with timestamps.
- The capture-side delay estimate handed to the pipeline.

## Must not

- Render, calibrate or decide anything. It only produces frames.
- Download or record protected or YouTube content.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
