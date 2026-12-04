# maxcine/calib

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Camera-based calibration: the TV quad, the wall warp, the mask, and the room profile that stores them.
- Latency calibration data (TV and projector lag).

## Must not

- Draw to the projector. It produces data for `render`.
- Store a room profile that fails `schemas/room-profile.schema.json`.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
