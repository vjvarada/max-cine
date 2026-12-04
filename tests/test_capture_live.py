"""Live desktop capture. Opt-in: set MAXCINE_LIVE_CAPTURE=1 (it reads the real screen into memory).

Skipped in CI and wherever capture is unavailable. Nothing is written to disk; only shapes, counts and
timestamps are checked.
"""

import os
import sys
import time

import pytest

from maxcine.capture import MEDIUM_SIZE, SMALL_SIZE, CaptureConfig, CaptureUnavailable, open_capture

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="Windows only"),
    pytest.mark.skipif(os.environ.get("MAXCINE_LIVE_CAPTURE") != "1", reason="set MAXCINE_LIVE_CAPTURE=1"),
]


@pytest.mark.parametrize("force_fallback", [False, True], ids=["duplication", "wgc"])
def test_live_capture(force_fallback):
    device = os.environ.get("MAXCINE_CAPTURE_DEVICE")  # default: the primary display
    try:
        src = open_capture(CaptureConfig(device=device, force_fallback=force_fallback, log_interval_s=0))
    except CaptureUnavailable as e:
        pytest.skip(f"capture unavailable: {e}")
    try:
        deadline = time.monotonic() + 5
        while src.latest() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        f = src.latest()
        assert f is not None
        assert f.small.shape == (SMALL_SIZE[1], SMALL_SIZE[0], 3)
        assert f.medium.shape == (MEDIUM_SIZE[1], MEDIUM_SIZE[0], 3)
        assert f.source_size[0] >= 640 and f.source_size[1] >= 360
        assert abs(time.perf_counter_ns() - f.timestamp_ns) < 10_000_000_000
        s = src.stats()
        want = "windows_graphics_capture" if force_fallback else "desktop_duplication"
        assert s["backend"] == want
    finally:
        src.stop()
