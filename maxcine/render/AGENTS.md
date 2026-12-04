# maxcine/render

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- The moderngl renderer and the frame pipeline, in `core/`. The order is fixed by `core.pipeline.STAGE_ORDER`: layers, then intensity, then warp, then mask, then the overlay slot, then the **final-stage slot**, then present.
- The final-stage slot always runs last. The flash limiter (MC-1.4, from `safety`) goes into it with `Renderer.set_final_stage`. Until then it is a no-op pass-through. This is the member's decision of 2026-12-04: MC-1.4 is deprioritized because the wall projector is low power.
- The mask runs after the warp, in output space, because the TV is a fixed object in projector pixels. This follows the coordinator's correction of 2026-12-04.
- The projector output window (`core.Renderer`), the warp and mask stages, the frame-time overlay, the debug test-pattern layer and the optional Spout sender.

## Must not

- Present a frame that has not passed the final-stage slot. Nothing draws after it: the overlay draws before it, Spout sends its output, and present only resamples.
- Re-order the pipeline stages, or add a slot after the final-stage slot.
- Run perception or generation. It consumes their results.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Conventions (`core/`)

- **Coordinates.** All coordinates are pixels with the origin top-left and y down, the same as the room profile.
  - **Wall space** is the render target: `projector_resolution`. This is where layers draw.
  - **Output space** is projector pixels, also `projector_resolution`. `Renderer.output_size` is NOT the monitor's mode: present stretches the final frame to the monitor's native mode, for example 1280×720 onto a 1920×1080 stand-in monitor.
  - `wall_warp_quad` corner-pins the wall's corners to output pixels. `tv_quad` is in output pixels.
- **Textures** are GL-native: the top row is at v = 1. `textures.upload_rgb` flips numpy frames to match. Layers return premultiplied RGBA at exactly the size they were set up with.
- **Inputs.** Before each frame, layers get these keys:
  - `tv_quad_out`: the TV in output pixels.
  - `tv_quad_wall`: the TV mapped into wall space through the inverse warp.
  - `render_size` and `output_size`.
  - `room_profile`.
  - Anything set with `Renderer.set_input`, such as `tv_small` and `tv_medium`.
- **Threads.** The thread that creates the `Renderer` pumps window events. During `run()`, a render thread owns the GL context and calls, in order: queued GL calls, the input callbacks, `on_frame`, the pipeline, and the swap. GL-touching calls made from other threads mid-run are queued to the next frame.

## Status

MC-1.5 built `core/`:
- the window (borderless, never exclusive full-screen) on a monitor selector;
- the pipeline and its stages;
- the numpy geometry helpers;
- frame stats and the frame-time overlay;
- the test pattern and Spout;
- `tools/render_test_pattern.py`.

Tests:
- `tests/test_render_core_*.py`. GL tests skip without an OpenGL 3.3 context.
- The window tests are opt-in: `MAXCINE_WINDOW_TESTS=<monitor> uv run pytest tests/test_render_core_window.py`.

Measured on 2026-12-04 on the BenQ stand-in (1920×1080 at 60 Hz, Intel iGPU), with `tools/render_test_pattern.py`:

| Run | Frames | Dropped | Strict | vblank deficit | Frame time p99 |
|---|---|---|---|---|---|
| Test pattern and overlay, 600 s | 35,941 | 0 | 2 | 0 | 4.937 ms |
| Empty stack, 60 s | 3,541 | 0 | 1 | 0 | 1.048 ms |

- In the 600 s run, the 2 strict counts are 29.6 ms and 26.5 ms hitches that the swap queue absorbed.
- See `core/stats.py` for the definitions.
- Earlier runs dropped frames while other slices loaded the same iGPU.

Not built: the delay stage, and choosing the NVIDIA GPU. On the stand-in laptop, GL on the BenQ runs on the Intel iGPU. `Renderer(require_gpu="NVIDIA")` refuses any other GPU.
