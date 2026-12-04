# TV capture (MC-1.6)

`maxcine/capture/` captures one display output on the GPU, downscales it on the GPU, and hands the
renderer two small sRGB images per frame with timestamps. This page records the route chosen, the
interface, the measured behaviour on the stand-in hardware, and what is left for later.

## Route

**ctypes straight onto DXGI, D3D11 and the WinRT ABI.** No capture library; the only new dependency
is numpy (BSD-3).

- DXcam and windows-capture (both MIT) were the alternatives. They were not installed or evaluated
  in code. Their documented Python APIs return full-resolution CPU arrays (DXcam's `grab()` and
  windows-capture's `Frame.frame_buffer`), but this was not checked against their source. The
  contract requires the downscale to happen on the GPU before any readback, and only direct access
  to the `ID3D11Texture2D` guarantees that. That decided the route.
- The vtable indices and IIDs in `_win.py` come from the Windows SDK 10.0.22621 headers. Each index
  is named after its method, so it can be checked against the header's `...Vtbl` struct.
- Windows.Graphics.Capture is driven through its ABI too (`RoGetActivationFactory`,
  `IGraphicsCaptureItemInterop::CreateForMonitor`, a free-threaded frame pool polled with
  `TryGetNextFrame`). There is no delegate, so there is no COM callback into Python.

## Interface

```python
from maxcine.capture import CaptureConfig, open_capture

src = open_capture(CaptureConfig(device=r"\\.\DISPLAY1"))  # running CaptureSource
frame = src.latest()   # CaptureFrame | None, never blocks
src.stats()            # dict: backend, fps, delay p50/p99, memory, counters
src.stop()
```

`CaptureFrame` (frozen):

| Field | Meaning |
|---|---|
| `small` | 144x256x3 uint8 sRGB, RGB order, read-only |
| `medium` | 360x640x3 uint8 sRGB, RGB order, read-only |
| `timestamp_ns` | `time.perf_counter_ns()` when the frame became available to us, after the GPU downscale and the readback |
| `present_ns` | The backend's frame time in the same clock, or None (see Timestamps) |
| `source_size` | Captured desktop as **(width, height)** in physical pixels, for example (3840, 2400) |
| `frame_index` | 1, 2, 3, ... per new image; unchanged while the screen is static |
| `hdr` | The desktop arrived as 16-bit float scRGB |

The `CaptureSource` protocol is `start()`, `stop()`, `latest()` and `stats()`. "Shared with the
renderer" is met by these two small CPU arrays, about 0.75 MB per frame together.

**Output selection.** `CaptureConfig(device=...)` takes a GDI name. `\\.\DISPLAY1` and `DISPLAY1`
both match, because shells often eat the backslashes. `adapter_index` with `output_index` selects
by DXGI enumeration order. With neither, the display at desktop origin (0, 0) is used.
`list_outputs()` lists the outputs, and so does `tools/capture_probe.py --list`. When MC-1.2's
`resolve_role` lands, the caller can pass its device name here. Capture does not depend on it.

## Desktop Duplication (primary)

- The D3D11 device is created **on the adapter that owns the output**. The output is found by
  enumerating every adapter's outputs. On the hybrid laptop, `\\.\DISPLAY1` belongs to the Intel UHD,
  so the device is created there and the NVIDIA GPU is not involved.
- The capture thread is made per-monitor DPI aware (v2). `IDXGIOutput5::DuplicateOutput1` is then
  called with `[R16G16B16A16_FLOAT, B8G8R8A8_UNORM]`, so an HDR desktop comes back as 16-bit float.
  If that interface or call fails, `IDXGIOutput1::DuplicateOutput` gives 8-bit BGRA (the 8-bit
  fallback). `CaptureConfig(allow_hdr=False)` asks for 8-bit only.
- A frame with `LastPresentTime == 0` (only the pointer moved) is released and not published. The
  cursor is never drawn: duplication delivers the pointer separately and it is ignored.
- `ProtectedContentMaskedOut` is counted in `stats()["protected"]`. This reports DRM masking and
  does not work around it.

## GPU downscale

`downscale.py` defines the filter, and its NumPy `reference_downscale` is the specification the
shader is tested against:

1. Decode to linear light. 8-bit is sRGB-decoded. HDR scRGB is clamped at 0 and multiplied by
   80 / SDR-white-nits. SDR white is read from the display's Windows "SDR content brightness", or
   set with `CaptureConfig(hdr_white_nits=...)`. SDR white then lands on 1.0, and brighter values
   clip.
2. Area-average to 640x360. Each output pixel is the coverage-weighted mean of the source pixels
   under it. This runs as two compute passes: along x into a float16 (640 x source-height) texture,
   then along y into float32.
3. Area-average the float32 640x360 to 256x144.
4. Clamp, sRGB-encode, and write RGBA8. Copy the two small textures to staging, `Map`, and pack to
   (h, w, 3).

A 16:10 source, such as the laptop stand-in, is **stretched** into the 16:9 outputs. Every source
pixel counts and nothing is cropped, so the edges of the picture stay at the edges of the analysis
images. The full-size frame never leaves the GPU. On WARP the shader matches the reference within
1 LSB, for 8-bit and float16 sources (`tests/test_capture_gpu.py`).

**Cost on the Intel UHD at 3840x2400:**

| Step | Time |
|---|---|
| One 2-D pass | 6.3 ms |
| Separable passes | ~3.5 ms GPU |
| Acquire to available, including readback | ~4.3 ms p50 |

The RTX 4000 Ada that will drive the real TV is much faster.

## Windows.Graphics.Capture (fallback)

- Used when `CaptureConfig(force_fallback=True)` is set, or automatically when Desktop Duplication
  fails to start (`allow_fallback=True`, the default). `stats()["fallback_reason"]` says why. The
  likely real case is a TV on a different GPU than the capture device: WGC handles that with a
  cross-adapter copy.
- `IsCursorCaptureEnabled = false` and `IsBorderRequired = false` are both set.
  `stats()["cursor_off"]` and `stats()["border_off"]` report `yes`, or the HRESULT if the OS
  refused. On this Windows 11 build both read `yes`.
- The frame surface goes through `IDirect3DDxgiInterfaceAccess` to an `ID3D11Texture2D`. It is then
  downscaled by the same GPU code, using the frame's `ContentSize`. The pool is re-created when the
  display changes size.
- The pool is polled with a 1 ms sleep, which bounds the added delay.

## Timestamps

- `time.perf_counter_ns()` on Windows is QueryPerformanceCounter scaled to ns. `QpcClock` converts
  QPC ticks with integer maths and adds an offset measured at start-up. The offset is the median of
  9 bracketed reads, and is about 0 on CPython 3.12.
- **Desktop Duplication:** `present_ns` = `LastPresentTime`, when the compositor presented the
  frame. Scan-out follows at the next vblank.
- **WGC:** `present_ns` = `SystemRelativeTime`.
  - Measured here, it is about 10 ms *after* we acquire the frame, so present-to-available is
    **negative** for WGC (p50 between -4 and -6 ms).
  - A lead of about 10 ms fits the compositor's target display time. That is an inference from
    the measurement, not documented behaviour.
  - Treat the WGC value as a frame label, not a present-to-available delay.
  - The histogram keeps negative values. `stats()["present_time"]` states what each backend's time
    means.
- The first image after a (re)start is not counted as a delay sample, because it was presented
  before capture began.
- `stats()["latency"]` gives present-to-available as p50, p99, mean, min and max over the run, and
  `recent_*` over the last 1024 frames. `stats()["process"]` gives acquire-to-available (our GPU
  and readback cost), and `stats()["interval"]` gives frame-to-frame spacing. The histogram has a
  fixed size of 15 000 bins at 20 µs, so a long run does not grow memory. An INFO line is logged on
  `maxcine.capture` every `log_interval_s` (10 s by default).

## Static screen

Both APIs deliver a frame only when the desktop changes. When nothing changes:

- `AcquireNextFrame` times out (DD), or `TryGetNextFrame` stays empty (WGC), every `timeout_ms`
  (100 ms by default). Each such wait counts in `stats()["timeouts"]`.
- A DD acquire where only the pointer moved counts in `pointer_only`.
- `no_new_image` counts every wait that published nothing: timeouts, pointer-only acquires and
  `ACCESS_LOST` returns.
- `latest()` keeps returning **the same `CaptureFrame` object**, with the same `frame_index` and
  the same `timestamp_ns`. A consumer detects a new image by a changed `frame_index`, and its age as
  `perf_counter_ns() - timestamp_ns`.
- The first frame after a start is always delivered, even on a static screen, so `latest()` is
  never None for long.

The probe checks this invariant on every poll (`repeat_invariant_violations`).

## Recovery

- `DXGI_ERROR_ACCESS_LOST` can come from a mode change, a secure desktop, a full-screen app, and
  similar events. On it, the duplication alone is re-created at once, counted in
  `stats()["access_lost"]`.
- On this laptop it came every few seconds in some runs (40 in the 10-minute run, 2 in 12 s runs),
  and not at all in others (the 60 s static runs).
- **The cause is not identified.** Other agents were running GPU and display work on the machine
  at the time, but no link was shown.
- The cost per event was not measured directly. The per-minute fps of the 10-minute run stayed
  between 53 and 60.
- Any other error closes everything and reopens: first at once, then every 0.5 s. This is counted
  in `errors` and `reopens`. `latest()` keeps the last frame in the meantime.

## Probe

```
uv run python tools/capture_probe.py --list
uv run python tools/capture_probe.py --device "\\.\DISPLAY1" --seconds 600 --interval 60 --animate
uv run python tools/capture_probe.py --device "\\.\DISPLAY1" --seconds 60 --animate --fallback
```

The probe prints:

- the backend and its settings, plus memory at start;
- a progress line every `--interval`: fps, delay p50 and p99, counters, RSS, private bytes, the
  GPU's local and non-local use by this process (`IDXGIAdapter3::QueryVideoMemoryInfo` on the
  capture adapter), and the small frame's mean and spread, which catch a black or frozen capture;
- a one-line JSON summary with memory at start, at the first progress line (warm), and at the end.

`--animate` opens a 240x135 window on the captured display and changes its colour every 10 ms, so
the compositor presents at the refresh rate. The probe also asks Windows to keep the display on for
the length of the run.

## Privacy

The capture is the member's real screen. Frames are never written to disk. The probe prints only
statistics, and the tests use synthetic images. The live tests in `tests/test_capture_live.py` are
opt-in (`MAXCINE_LIVE_CAPTURE=1`) and check only shapes and timestamps.

## Measured on the stand-in

The stand-in display is `\\.\DISPLAY1`: the laptop panel, 3840x2400 at 60 Hz, on the Intel UHD.
The runs were on 2026-12-04, with other agents running GPU work in parallel.

| Run | Frames / fps | Present-to-available | Acquire-to-available | Memory, warm → end |
|---|---|---|---|---|
| DD, 600 s, `--animate` | 34 804 / 58.0 avg | p50 4.82 ms, p99 22.0 ms, max 199 ms | p50 4.64, p99 16.6 ms | RSS 107.9 → 110.8 MB; private 836.8 → 838.3 MB; GPU local 67.1 → 67.1 MB |
| WGC forced, 120 s, `--animate` | 7 049 / 58.7 avg | p50 -3.84 ms, p99 18.0 ms (see Timestamps) | p50 5.48, p99 17.8 ms | RSS 112.3 → 116.4 MB; private 837.7 → 839.3 MB; GPU local 102.3 → 102.3 MB |
| WGC forced, 300 s, `--animate` | 15 238 / 50.8 avg | p50 -4.42 ms, p99 2.6 ms | p50 5.14, p99 11.0 ms | RSS 113.2 → 115.8 MB (flat at ~114.6 from 60 s to 270 s); private 836.9 → 838.3 MB; GPU local 102.3 → 102.3 MB |
| DD, 60 s, no animation | 152 / 2.5 avg | p50 6.8 ms, p99 12.5 ms | p50 6.68 ms | RSS 91.0 → 94.2 MB; private 830.3 → 831.8 MB; GPU local 67.1 → 67.1 MB |

**DD 600 s run (done-when 1).**

- **fps.** 58.0 average against 60 Hz. The per-minute windows read 59.7, 59.9, 60.0, 60.0, 59.3,
  55.9, 59.0, 54.7, 58.5 and 53.1.
- **Capture-side cost.** The lower windows coincide with acquire-to-available p99 rising from about
  9 ms to about 17 ms, which is one frame period. So part of the shortfall is capture-side cost on
  this iGPU, not only the stimulus. The cause of that rise (other GPU work on the shared Intel GPU,
  or something else) was not isolated.
- **Recovery.** 40 `ACCESS_LOST` events, each recovered in place: 0 errors and 0 reopens.
- **Missed frames.** `missed` (AccumulatedFrames - 1, summed) rose from 11 to 2 576 after the
  4-minute mark. The poller saw 34 442 distinct frames.
- **No new image.** The probe build used in this run counted every wait without a new image as
  `timeouts`: timeouts, pointer-only acquires and access-lost returns together. Its 3 282 is the
  `no_new_image` figure of the current code, not true timeouts.

**WGC runs.** Cursor off: yes. Border off: yes.

- The 300 s run held 59-60 fps until about 200 s.
- After that, the screen content changed (small-frame mean 35 → 216) and fps dropped to 17-39 for
  about a minute, with 277 empty waits. The cause was not identified. There were no errors.

**DD 60 s run without animation.** This shows the static-screen behaviour, measured with the
current counters.

- The screen was nearly idle: 152 new images, 461 true timeouts (about 46 s of nothing changing)
  and 2 pointer-only acquires.
- The poller made 6 829 repeat polls. Each returned the same object with the same timestamp, so
  there were 0 invariant violations.
- An earlier 60 s run, with more screen activity, gave 647 images and 0 violations.

"Start" memory in the probe output is taken before the first frame. The GPU textures (the 12 MB
float16 row texture, the duplication surfaces) and the GPU driver's own memory arrive with the
first frames, so leak checks compare the first progress line ("warm") with the end.

## Later

- **Zero-copy to the renderer.** Share the D3D11 analysis texture with OpenGL through
  `WGL_NV_DX_interop` instead of the CPU arrays. Out of scope here.
- **Rotated outputs.** `DXGI_OUTDUPL_DESC.Rotation` is reported but not applied.
- **HDR on real hardware.** The float16 path is tested on WARP only, because the laptop panel is
  SDR. Check it on the TV in HDR mode.
- **The real TV.** Run on the NVIDIA GPU in BIOS Discrete mode. Re-run the probe there: there should
  be no fallback, and the GPU cost should be lower.
- **WGC FrameArrived.** A delegate in place of 1 ms polling, if the fallback becomes the main path.
