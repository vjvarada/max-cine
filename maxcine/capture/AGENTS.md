# maxcine/capture

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md). Design and measurements: [docs/capture.md](../../docs/capture.md).

## Owns

- Getting frames from the TV source, with timestamps:
  - DXGI Desktop Duplication (primary);
  - Windows.Graphics.Capture (fallback);
  - later, a capture card.
- The GPU downscale to the two analysis images (640x360 and 256x144, uint8 sRGB) handed to the renderer.
- The capture-side delay estimate handed to the pipeline: `stats()["latency"]`, present-to-available.

## Must not

- Render, calibrate or decide anything. It only produces frames.
- Analyse frame content. That belongs to perception.
- Download or record protected or YouTube content, or work around DRM. `ProtectedContentMaskedOut` is counted, nothing more.
- Write captured frames to disk. The capture is the member's real screen. Tests use synthetic images.
- Read full-size frames back to the CPU. Downscale on the GPU first.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Layout

| File | Role |
|---|---|
| `frame.py` | `CaptureFrame`, `CaptureConfig`, the `CaptureSource` protocol (pure) |
| `timebase.py` | QPC to `perf_counter_ns` conversion, fixed-memory delay histogram (pure) |
| `downscale.py` | HLSL compute shaders, the NumPy reference they must match, readback packing (pure) |
| `_win.py` | ctypes DXGI / D3D11 / WinRT layer; vtable indices from the SDK 10.0.22621 headers |
| `_gpu.py` | `GpuDownscaler`: three compute passes, staging, `Map` |
| `_loop.py` | Capture thread: publish newest frame, recover, stats |
| `duplication.py` | Desktop Duplication on the output's own adapter |
| `wgc.py` | Windows.Graphics.Capture fallback, cursor and border off |

Public names: `open_capture`, `list_outputs`, `CaptureConfig`, `CaptureFrame`, `CaptureSource`,
`CaptureUnavailable`, `MEDIUM_SIZE` and `SMALL_SIZE`, plus the pure helpers. The backends load
Windows DLLs, and only when used.

## Status

**MC-1.6 built. All three done-when checks were measured on the stand-in display** (2026-12-04).
The stand-in is `\\.\DISPLAY1`, the laptop panel, 3840x2400 at 60 Hz on the Intel UHD. The real
TV, on the NVIDIA GPU in Discrete mode, is not yet tested.

1. **10 minutes at the refresh rate.** Desktop Duplication with `--animate`: 34 804 frames, 58.0 fps
   average against 60 Hz.
   - The per-minute windows ranged from 53.1 to 60.0 fps.
   - The lower windows coincide with GPU downscale-plus-readback p99 rising to about 17 ms (one
     frame period) on this iGPU. The cause was not isolated.
   - Memory from warm-up (t=60 s) to the end: RSS 107.9 → 110.8 MB, private 836.8 → 838.3 MB, GPU
     local 67.1 → 67.1 MB.
   - 40 `ACCESS_LOST` events, each recovered in place: 0 errors and 0 reopens. The cause is not
     identified.
2. **Delay logged.** Present-to-available over the same run: p50 4.82 ms, p99 22.0 ms. GPU
   downscale plus readback alone: p50 4.64 ms.
3. **Forced fallback.** WGC with `--fallback --animate`: 58.7 fps over 120 s, cursor off, border
   off.
   - Over 300 s, memory from warm to end: RSS 113.2 → 115.8 MB, GPU local 102.3 → 102.3 MB.
   - WGC's frame time runs about 10 ms ahead of our acquire, so present-to-available reads negative
     (p50 about -4 ms). Treat it as a frame label, not a delay.

On a static screen, `latest()` repeats the same frame object: same index, same timestamp. A 60 s
run without animation gave 152 images, 461 true timeouts, 2 pointer-only acquires and 6 829 repeat
polls, with 0 invariant violations.

**Not exercised live:** an HDR (float16) desktop, because the panel is SDR. That path is covered on
WARP in `tests/test_capture_gpu.py`.

**Later:**

- Zero-copy D3D11-to-OpenGL sharing (`WGL_NV_DX_interop`).
- Rotated outputs.
- A probe re-run on the real TV.
