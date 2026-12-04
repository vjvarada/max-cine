# ADR 001: Architecture

Status: accepted, 2026-12-04. Sources: `docs/project-plan.md`, `docs/research/2026-12-prior-art.md`.

## Decision

1. **Two modes.** Live mode reacts to the TV as it plays. Prepared mode analyses a local file ahead of time and also uses the film's own pixels from neighbouring frames of the same shot. Prepared mode takes local files only; YouTube's terms forbid downloading.
2. **One process.** One Python 3.12 process on the NVIDIA GPU, with one CUDA context. Perception, generation and rendering share it, so frames are not copied between processes.
3. **Render pipeline.** In this order: layers, then intensity, then mask, then warp, then the **flash-safety limiter LAST**, then a delay, then present. No stage may follow the limiter except the delay.
4. **Custom renderer.** A custom Python renderer on moderngl (MIT), with SpoutGL for debugging and interop. Mask, mesh warp, feathering and the limiter are shaders. TouchDesigner is for prototypes only (free tier capped at 1280 px).
5. **Product-safe licences.** No AGPL, plain GPL or non-commercial dependency or model weight. `LICENSES-POLICY.md` states the rules, `models.yaml` records each model, and CI runs `tools/check_licenses.py`.

## Why

- The limiter is last so nothing can bring back a flash after it. It does not rely on the small-area exemption, because the wall fills peripheral vision (WCAG 2.3.1: at most 3 flashes in any 1 s; ITU-R BT.1702-3: leading edges at least 334 ms apart).
- One process on one GPU avoids copies. The 12 GB budget is about 6-7 GB for perception and 5 GB for rendering and generation.
- A licence guard from the first commit is cheaper than replacing a model later if this becomes a product.

## Consequences

- Modules live in `maxcine/`: `capture`, `render`, `calib`, `perception`, `audio`, `gen`, `player`, `safety`. Each has an `AGENTS.md` that says what it owns and must not do.
- A change to the stage order needs a new ADR.
- Real-time video generation does not fit the GPU; `gen` makes still images only.
