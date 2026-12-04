"""The capture output interface: `CaptureFrame`, `CaptureConfig` and the `CaptureSource` protocol.

Pure Python: no Windows imports here, so the renderer and tests can import it anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

#: (width, height) of the two analysis images every source produces. Both are 16:9; a source with
#: another aspect (the 16:10 laptop stand-in) is stretched to fill them, never cropped.
SMALL_SIZE = (256, 144)
MEDIUM_SIZE = (640, 360)


class CaptureUnavailable(RuntimeError):
    """The requested backend cannot capture this output (no desktop, wrong adapter, access denied...)."""


@dataclass(frozen=True, slots=True)
class CaptureFrame:
    """One captured desktop image, already downscaled on the GPU.

    `small` and `medium` are read-only uint8 sRGB arrays shaped (height, width, 3), RGB order.
    `timestamp_ns` is `time.perf_counter_ns()` when the frame became available to us (after the GPU
    downscale and the readback finished). `present_ns` is when the desktop compositor presented the
    frame, in the same clock domain, or None if the backend did not report it.
    `source_size` is the captured desktop image as (width, height) in physical pixels.
    """

    small: np.ndarray
    medium: np.ndarray
    timestamp_ns: int
    present_ns: int | None
    source_size: tuple[int, int]
    frame_index: int
    hdr: bool

    @property
    def delay_ns(self) -> int | None:
        """Present-to-available delay of this frame, or None if the present time is unknown."""
        return None if self.present_ns is None else self.timestamp_ns - self.present_ns


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    """Which output to capture, and how.

    Select the output by `device` name (for example `\\\\.\\DISPLAY1`), or by `adapter_index` plus
    `output_index` (DXGI enumeration order). With neither, the output whose desktop origin is (0, 0)
    (the primary display) is used.
    """

    device: str | None = None
    adapter_index: int | None = None
    output_index: int | None = None
    #: Use Windows.Graphics.Capture even if Desktop Duplication would work.
    force_fallback: bool = False
    #: Let `open_capture` fall back to Windows.Graphics.Capture when Desktop Duplication fails.
    allow_fallback: bool = True
    #: Accept a 16-bit float (scRGB) desktop when the display is in HDR mode. False forces 8-bit.
    allow_hdr: bool = True
    #: SDR white in nits used to map an HDR (scRGB) desktop to sRGB. None reads the Windows
    #: "SDR content brightness" of the display (80 nits if it cannot be read).
    hdr_white_nits: float | None = None
    #: How long one wait for a new frame may block, in ms. Bounds how fast `stop()` returns.
    timeout_ms: int = 100
    #: Seconds between the INFO log lines with fps and the present-to-available p50 / p99. 0 = off.
    log_interval_s: float = 10.0


@runtime_checkable
class CaptureSource(Protocol):
    """A running capture. `latest()` never blocks; it returns the newest frame or None before the first.

    When the screen is static the backends deliver no new frames, so `latest()` keeps returning the
    same `CaptureFrame` object (same `frame_index`, same `timestamp_ns`). Consumers detect a new image
    by a changed `frame_index`.
    """

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def latest(self) -> CaptureFrame | None: ...

    def stats(self) -> dict[str, Any]: ...
