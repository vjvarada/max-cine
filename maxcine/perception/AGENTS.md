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

- `motion/` (MC-2.3) built: `MotionAnalyzer.update(frame_rgb, timestamp_ns) -> MotionState` (camera pan/tilt/zoom/roll as
  frame widths/s, 1/s, rad/s; confidence; 5x8 residual periphery grid; `on_update` callbacks). Default backend is OpenCV DIS
  (FAST) on the CPU, about 3.4 ms at 256x144. Approved deviation: NVIDIA hardware flow and NeuFlow v2 are not wired in; the
  `FlowBackend` protocol is the seam. Validated on synthetic clips only; real-clip validation is at the Rung 2 demo.
  Bus publishing arrives with MC-3.2 (callbacks only now). Bench: `uv run python -m tools.motion_bench`.
- Everything else here: not started.
