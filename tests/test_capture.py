"""Pure parts of maxcine.capture: clock conversion, delay stats, packing, the reference downscale and the
capture thread's static-screen behaviour. Synthetic data only; no GPU and no screen."""

import sys
import threading
import time
from fractions import Fraction

import numpy as np
import pytest

from maxcine.capture import (
    MEDIUM_SIZE,
    SMALL_SIZE,
    CaptureConfig,
    CaptureFrame,
    CaptureSource,
    CaptureUnavailable,
    LatencyHistogram,
    QpcClock,
    hns_to_ns,
    pack_rgba_rows,
    qpc_ticks_to_ns,
    reference_downscale,
)
from maxcine.capture._loop import Grab, ThreadedSource
from maxcine.capture.downscale import area_weights, linear_to_srgb, srgb_to_linear, to_u8
from maxcine.capture.timebase import measure_offset_ns

# ---- clock conversion ----------------------------------------------------------------------------------


@pytest.mark.parametrize("freq", [10_000_000, 3_579_545, 24_000_000, 1])
@pytest.mark.parametrize("ticks", [0, 1, 9_999_999, 123_456_789_012, 2**62 + 17])
def test_qpc_ticks_to_ns_is_exact_floor(freq, ticks):
    assert qpc_ticks_to_ns(ticks, freq) == int(Fraction(ticks * 1_000_000_000, freq))


def test_qpc_at_10mhz_is_100ns_per_tick():
    assert qpc_ticks_to_ns(81_798_269_915, 10_000_000) == 8_179_826_991_500


def test_qpc_rejects_bad_frequency():
    with pytest.raises(ValueError):
        qpc_ticks_to_ns(5, 0)


def test_hns_to_ns():
    assert hns_to_ns(81_798_269_915) == 8_179_826_991_500


def test_measure_offset_recovers_a_known_offset():
    t = [1_000_000]

    def ticks():  # 10 MHz QPC that advances 3 ticks per read
        t[0] += 3
        return t[0]

    def perf():
        return t[0] * 100 + 12_345

    off = measure_offset_ns(ticks, perf, 10_000_000)
    assert abs(off - 12_345) <= 300  # within the bracketing reads


def test_clock_applies_offset():
    c = QpcClock(10_000_000, offset_ns=-50)
    assert c.ticks_to_perf_ns(10) == 950
    assert c.hns_to_perf_ns(10) == 950


@pytest.mark.skipif(sys.platform != "win32", reason="QPC is Windows only")
def test_calibrated_clock_lands_in_perf_counter_domain():
    from maxcine.capture import _win

    clock = QpcClock.calibrated()
    assert abs(clock.offset_ns) < 1_000_000  # CPython's perf_counter is QPC: expect ~0
    before = time.perf_counter_ns()
    converted = clock.ticks_to_perf_ns(_win.qpc_ticks())
    after = time.perf_counter_ns()
    assert before - 50_000 <= converted <= after + 50_000


# ---- latency histogram ------------------------------------------------------------------------------


def test_histogram_percentiles():
    h = LatencyHistogram(bin_ns=10_000)
    for ms in range(1, 101):  # 1..100 ms
        h.add(ms * 1_000_000)
    assert abs(h.percentile_ns(50) - 50_000_000) <= 10_000
    assert abs(h.percentile_ns(99) - 99_000_000) <= 10_000
    s = h.summary_ms()
    assert s["count"] == 100 and s["min_ms"] == 1.0 and s["max_ms"] == 100.0


def test_histogram_memory_is_fixed():
    h = LatencyHistogram(recent=64)
    n_bins = h.bins.size
    for i in range(20_000):
        h.add(i * 1_000)
    assert h.bins.size == n_bins and len(h.recent) == 64 and h.count == 20_000


def test_histogram_overflow_underflow_and_negative():
    h = LatencyHistogram(bin_ns=1_000, lo_ns=-10_000, hi_ns=1_000_000)
    h.add(-5_000)
    h.add(-50_000)
    h.add(5_000_000)
    assert h.negative == 2 and h.underflow == 1 and h.overflow == 1
    assert h.percentile_ns(1) == -50_000  # underflow reports the true min
    assert h.percentile_ns(50) == -4_000  # the bin holding -5000
    assert h.percentile_ns(99) == 5_000_000  # overflow reports the true max


def test_histogram_negative_delays():
    h = LatencyHistogram()
    for us in range(-7000, -5000, 10):  # frames stamped with a future display time
        h.add(us * 1_000)
    assert -6_100_000 <= h.percentile_ns(50) <= -5_900_000


def test_empty_histogram():
    h = LatencyHistogram()
    assert h.percentile_ns(50) is None and h.summary_ms()["p99_ms"] is None


# ---- readback packing -------------------------------------------------------------------------------


@pytest.mark.parametrize("pad", [0, 4, 256])
def test_pack_rgba_rows_honours_row_pitch(pad):
    h, w = 5, 7
    pitch = w * 4 + pad
    rgba = np.arange(h * w * 4, dtype=np.uint32).reshape(h, w, 4).astype(np.uint8)
    buf = np.full((h, pitch), 0xEE, dtype=np.uint8)  # padding filled with junk
    buf[:, : w * 4] = rgba.reshape(h, w * 4)
    out = pack_rgba_rows(buf.tobytes(), w, h, pitch)
    assert out.shape == (h, w, 3) and out.dtype == np.uint8 and out.flags.c_contiguous
    np.testing.assert_array_equal(out, rgba[..., :3])


def test_pack_rgba_rows_rejects_short_pitch():
    with pytest.raises(ValueError):
        pack_rgba_rows(bytes(100), 10, 2, 39)


def test_pack_copies_out_of_the_buffer():
    buf = bytearray(range(16)) * 2
    out = pack_rgba_rows(buf, 2, 2, 8)
    buf[0] = 99
    assert out[0, 0, 0] == 0


# ---- reference downscale ---------------------------------------------------------------------------


def test_area_weights_fractional():
    w = area_weights(3, 2)  # each output covers 1.5 source pixels
    np.testing.assert_allclose(w, [[2 / 3, 1 / 3, 0], [0, 1 / 3, 2 / 3]])


@pytest.mark.parametrize("n_src,n_dst", [(3840, 640), (2400, 360), (640, 256), (360, 144), (100, 256)])
def test_area_weights_rows_sum_to_one(n_src, n_dst):
    w = area_weights(n_src, n_dst)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    np.testing.assert_allclose(w.sum(axis=0) * n_src / n_dst, 1.0, atol=1e-9)  # every pixel counts equally


def test_srgb_round_trip_is_lossless_at_8_bit():
    codes = np.arange(256)
    np.testing.assert_array_equal(to_u8(linear_to_srgb(srgb_to_linear(codes / 255.0))), codes)


def test_reference_shapes_and_constant_colour():
    src = np.zeros((300, 480, 3), dtype=np.uint8)
    src[...] = (10, 128, 250)
    medium, small = reference_downscale(src)
    assert medium.shape == (MEDIUM_SIZE[1], MEDIUM_SIZE[0], 3)
    assert small.shape == (SMALL_SIZE[1], SMALL_SIZE[0], 3)
    assert (medium == (10, 128, 250)).all() and (small == (10, 128, 250)).all()


def test_reference_averages_in_linear_light():
    src = np.zeros((720, 1280, 3), dtype=np.uint8)  # exactly 2x the medium size
    src[::2, ::2] = 255
    src[1::2, 1::2] = 255  # checkerboard: half the light in every 2x2 block
    medium, small = reference_downscale(src)
    # sRGB of linear 0.5 is 187.5; averaging the encoded values would give 128
    assert medium.min() >= 187 and medium.max() <= 188
    assert small.min() >= 187 and small.max() <= 188


def test_reference_stretches_16_10_without_cropping():
    src = np.zeros((2400, 3840, 3), dtype=np.uint8)[:240, :384]  # 16:10
    src[:12, :] = 255  # top 5% white
    medium, _ = reference_downscale(src)
    assert medium[0].min() == 255 and medium[-1].max() == 0  # top edge kept, nothing cropped


def test_reference_hdr_scales_sdr_white_to_one_and_clamps():
    src = np.full((90, 160, 3), 2.5, dtype=np.float16)  # SDR white at 200 nits in scRGB
    src[:, :80] = -0.3  # out-of-gamut negatives clamp to black
    medium, _ = reference_downscale(src, hdr=True, hdr_scale=80 / 200)
    assert medium[:, -1].min() == 255 and medium[:, 0].max() == 0


# ---- the frame ----------------------------------------------------------------------------------------


def test_frame_delay():
    a = np.zeros((1, 1, 3), np.uint8)
    f = CaptureFrame(a, a, timestamp_ns=1_000, present_ns=400, source_size=(1, 1), frame_index=1, hdr=False)
    assert f.delay_ns == 600
    assert CaptureFrame(a, a, 1, None, (1, 1), 1, False).delay_ns is None
    with pytest.raises(AttributeError):
        f.frame_index = 2  # frozen


# ---- the capture thread, with a fake backend --------------------------------------------------------


class FakeSource(ThreadedSource):
    """Delivers `images` frames, then nothing (a static screen). Can fail once on demand."""

    backend = "fake"

    def __init__(self, images=3, fail_open=False, fail_grab_at=None):
        super().__init__(CaptureConfig(timeout_ms=5, log_interval_s=0))
        self.images = images
        self.fail_open = fail_open
        self.fail_grab_at = fail_grab_at
        self.grabs = 0
        self.opens = 0
        self.closes = 0
        self.fresh = True

    def _open(self):
        self.opens += 1
        if self.fail_open:
            raise CaptureUnavailable("no desktop here")
        self.fresh = True

    def _grab(self, timeout_ms):
        self.grabs += 1
        if self.fail_grab_at is not None and self.grabs == self.fail_grab_at:
            raise OSError("access lost")
        if self.images <= 0:
            time.sleep(timeout_ms / 1000)
            self._count("timeouts")
            return None
        self.images -= 1
        now = time.perf_counter_ns()
        img_m = np.zeros((MEDIUM_SIZE[1], MEDIUM_SIZE[0], 3), np.uint8)
        img_s = np.zeros((SMALL_SIZE[1], SMALL_SIZE[0], 3), np.uint8)
        initial, self.fresh = self.fresh, False
        return Grab(img_m, img_s, present_ns=now - 2_000_000, source_size=(3840, 2160), hdr=False,
                    acquired_ns=now, initial=initial)

    def _close(self):
        self.closes += 1


def _wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_static_screen_repeats_the_last_frame():
    src = FakeSource(images=3)
    assert isinstance(src, CaptureSource)
    assert src.latest() is None
    src.start()
    try:
        assert _wait_for(lambda: src.stats()["timeouts"] >= 5)
        assert src.stats()["no_new_image"] >= src.stats()["timeouts"]
        f1 = src.latest()
        time.sleep(0.05)
        f2 = src.latest()
        assert f1 is f2 and f1.frame_index == 3 and f1.timestamp_ns == f2.timestamp_ns
        s = src.stats()
        assert s["frames"] == 3 and s["running"]
        assert s["latency_kind"] == "present_to_available"
        assert s["latency"]["count"] == 2  # the first frame after start is not a delay sample
    finally:
        src.stop()
    assert src.closes == 1 and not src.stats()["running"]


def test_grab_error_reopens_and_keeps_the_last_frame():
    src = FakeSource(images=5, fail_grab_at=3)
    src.start()
    try:
        assert _wait_for(lambda: src.stats()["frames"] == 5)
        s = src.stats()
        assert s["errors"] == 1 and s["reopens"] == 1 and src.opens == 2
        assert "access lost" in s["last_error"]
    finally:
        src.stop()


def test_failed_open_raises_capture_unavailable():
    src = FakeSource(fail_open=True)
    with pytest.raises(CaptureUnavailable, match="no desktop"):
        src.start()
    assert src.closes == 1 and not src.stats()["running"]


def test_latest_is_safe_from_another_thread():
    src = FakeSource(images=200)
    src.start()
    seen = []
    t = threading.Thread(target=lambda: [seen.append(src.latest()) for _ in range(2000)])
    t.start()
    t.join()
    src.stop()
    idx = [f.frame_index for f in seen if f is not None]
    assert idx == sorted(idx)  # never goes backwards


# ---- backend selection -----------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="the backends load Windows DLLs")
def test_open_capture_falls_back_when_duplication_fails(monkeypatch):
    import maxcine.capture as cap
    import maxcine.capture.duplication as dup
    import maxcine.capture.wgc as wgc

    class NoDup(FakeSource):
        def __init__(self, config):
            super().__init__(fail_open=True)

    made = {}

    class FakeWgc(FakeSource):
        backend = "windows_graphics_capture"

        def __init__(self, config, fallback_reason=None):
            super().__init__()
            made["reason"] = fallback_reason

    monkeypatch.setattr(dup, "DuplicationSource", NoDup)
    monkeypatch.setattr(wgc, "WgcSource", FakeWgc)
    src = cap.open_capture(CaptureConfig())
    src.stop()
    assert src.backend == "windows_graphics_capture" and "no desktop" in made["reason"]

    with pytest.raises(CaptureUnavailable):
        cap.open_capture(CaptureConfig(allow_fallback=False))

    src = cap.open_capture(CaptureConfig(force_fallback=True))
    src.stop()
    assert made["reason"].startswith("forced")
