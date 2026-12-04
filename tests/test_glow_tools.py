import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools import glow_preview, live_glow

# --- live_glow --------------------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["maxcine.render.core", "maxcine.capture"])
def test_live_glow_says_what_it_needs_and_exits_0(monkeypatch, capsys, missing):
    monkeypatch.setitem(sys.modules, missing, None)  # stays a true test after MC-1.5 / MC-1.6 merge
    assert live_glow.main([]) == 0
    assert "needs MC-1.5 (renderer core) and MC-1.6 (capture) merged" in capsys.readouterr().out


class FakeCapture:
    def __init__(self):
        self.frame = None

    def latest(self):
        return self.frame


def _frame(index):
    return SimpleNamespace(
        frame_index=index,
        small=np.zeros((144, 256, 3), np.uint8),
        medium=np.zeros((360, 640, 3), np.uint8),
    )


def test_frame_feeder_uploads_only_new_frames_and_reuses_textures():
    calls = []

    def upload(ctx, array, texture=None):
        calls.append((array.shape, texture))
        return texture or object()

    capture = FakeCapture()
    feeder = live_glow.FrameFeeder("ctx", upload, capture)
    assert feeder.inputs() is None  # nothing captured yet
    capture.frame = _frame(1)
    first = feeder.inputs()
    assert set(first) == {"tv_small", "tv_medium"} and feeder.uploads == 1
    assert [c[0] for c in calls] == [(144, 256, 3), (360, 640, 3)]
    assert feeder.inputs() == first and feeder.uploads == 1  # still screen: no upload
    capture.frame = _frame(2)
    assert feeder.inputs() == first and feeder.uploads == 2  # same textures, written again
    assert calls[-1][1] is first["tv_medium"]


# --- glow_preview ------------------------------------------------------------------------------------


def test_synthetic_picture_has_different_colours_on_every_side():
    img = glow_preview.synthetic_picture(320, 180)
    assert img.shape == (180, 320, 3) and img.dtype == np.uint8
    top, bottom = img[:20].mean(axis=(0, 1)), img[-20:].mean(axis=(0, 1))
    left, right = img[:, :20].mean(axis=(0, 1)), img[:, -20:].mean(axis=(0, 1))
    assert np.abs(top - bottom).max() > 40 and np.abs(left - right).max() > 40


def test_letterboxed_picture_has_black_bars():
    img = glow_preview.letterboxed(glow_preview.synthetic_picture(320, 180))
    assert img.shape == (180, 320, 3)
    assert img[:20].max() == 0 and img[-20:].max() == 0 and img[90].max() > 0


def test_preview_needs_out_or_bench():
    with pytest.raises(SystemExit):
        glow_preview.main([])


def test_preview_writes_a_png(tmp_path):
    out = tmp_path / "preview.png"
    code = glow_preview.main(["--out", str(out), "--size", "320x180", "--letterbox"])
    if code == 2:
        pytest.skip("no OpenGL 3.3 context")
    assert code == 0 and out.stat().st_size > 1000
