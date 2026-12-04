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

- `manual/` (MC-1.8, built): `PlacementEditor` (TV rect numeric, TV corners, wall corners; keys and mouse), the overlay Layer, numpy geometry (rect/quad, percent, clamp, corner-pin homography, TV mask with dilation, feather and ramp), and atomic room-profile save/load. CLI: `tools/tv_placement.py`. Starting profile: `config/room-standin.json`.
- Not wired to a real Renderer yet: it is built against the pinned MC-1.5 API and tested with a `FakeRenderer`. The mask and warp shaders are MC-1.5's; `manual/geometry.py` is their CPU reference.
- Open: the dark-room photo (done-when 1) needs the member, real hardware and MC-1.5 merged.
- Camera-based calibration: not started.
