"""TvAnalyser on the capture_frame path: no GL needed, so these run on CI."""

from types import SimpleNamespace

import numpy as np
import pytest

from maxcine.render.layers import TvAnalyser
from maxcine.render.layers.shared.letterbox import Bars, LetterboxTracker


def _frame(index, top_bar=0, level=180, timestamp_ns=None):
    small = np.full((144, 256, 3), level, np.uint8)
    small[:top_bar] = 0
    small.setflags(write=False)  # CaptureFrame arrays are read-only
    return SimpleNamespace(
        small=small,
        medium=np.zeros((360, 640, 3), np.uint8),
        frame_index=index,
        timestamp_ns=1000 * index if timestamp_ns is None else timestamp_ns,
    )


def test_no_picture_gives_none():
    assert TvAnalyser().analyse(object(), {}) is None


def test_capture_frame_is_analysed_without_a_readback():
    a = TvAnalyser()
    frame = a.analyse(object(), {"capture_frame": _frame(1, top_bar=18)})
    assert frame.bars == Bars(18, 0, 0, 0)
    assert frame.area == pytest.approx((0.0, 18 / 144, 1.0, 1.0))
    assert a.reads == 0 and a.analyses == 1


def test_same_frame_index_is_not_analysed_again_by_any_consumer():
    a = TvAnalyser()
    still = {"capture_frame": _frame(5)}
    first = a.analyse("glow", still)
    for consumer in ("edge", "glow", "edge", "glow"):
        assert a.analyse(consumer, still) is first
    assert a.analyses == 1


def test_a_new_frame_index_is_analysed():
    a = TvAnalyser()
    a.analyse("glow", {"capture_frame": _frame(5)})
    a.analyse("glow", {"capture_frame": _frame(6)})
    assert a.analyses == 2


def test_a_restarted_source_with_a_reused_index_is_analysed():
    a = TvAnalyser()
    a.analyse("glow", {"capture_frame": _frame(0, timestamp_ns=10)})
    a.analyse("glow", {"capture_frame": _frame(0, timestamp_ns=99)})
    assert a.analyses == 2


def test_a_still_screen_does_not_advance_the_letterbox_hold():
    a = TvAnalyser(LetterboxTracker(hold_frames=3))
    a.analyse("glow", {"capture_frame": _frame(1)})
    boxed = {"capture_frame": _frame(2, top_bar=18)}
    for _ in range(10):  # one new frame, rendered 10 times: still one measurement
        bars = a.analyse("glow", boxed).bars
    assert bars == Bars()
    for i in range(3, 5):  # two more new frames make 3 in a row
        bars = a.analyse("glow", {"capture_frame": _frame(i, top_bar=18)}).bars
    assert bars == Bars(18, 0, 0, 0)


def test_capture_frame_wins_over_tv_small():
    class Boom:
        glo = 1

        def read(self, *a, **k):  # pragma: no cover - must not be called
            raise AssertionError("tv_small must not be read back when capture_frame is present")

    a = TvAnalyser()
    a.analyse("glow", {"capture_frame": _frame(1), "tv_small": Boom()})
    assert a.reads == 0


def test_a_bad_array_is_rejected():
    bad = SimpleNamespace(small=np.zeros((144, 256), np.uint8), frame_index=1, timestamp_ns=1)
    with pytest.raises(ValueError):
        TvAnalyser().analyse("glow", {"capture_frame": bad})
