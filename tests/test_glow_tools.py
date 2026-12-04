import sys
from types import SimpleNamespace

import numpy as np
import pytest

from maxcine.capture import CaptureFrame
from tools import glow_preview, live_glow

# --- live_glow --------------------------------------------------------------------------------------


def test_live_glow_says_what_it_needs_and_exits_0(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "maxcine.render.core", None)  # still true after MC-1.5 merges
    opened = []
    monkeypatch.setattr(live_glow, "open_capture", lambda *a: opened.append(a))
    assert live_glow.main([]) == 0
    assert "live_glow needs MC-1.5 merged" in capsys.readouterr().out
    assert opened == []  # it stops before capturing anything


class FakeCapture:
    def __init__(self, frame=None):
        self.frame, self.calls = frame, []

    def latest(self):
        return self.frame

    def stats(self):
        return {"backend": "fake", "device": "\\.\DISPLAY1"}

    def stop(self):
        self.calls.append("stop")


def _frame(index):
    return CaptureFrame(
        small=np.zeros((144, 256, 3), np.uint8),
        medium=np.zeros((360, 640, 3), np.uint8),
        timestamp_ns=1000 * index,
        present_ns=None,
        source_size=(3840, 2400),
        frame_index=index,
        hdr=False,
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
    assert set(first) == {"capture_frame", "tv_small", "tv_medium"} and feeder.uploads == 1
    assert first["capture_frame"] is capture.frame
    assert [c[0] for c in calls] == [(144, 256, 3), (360, 640, 3)]
    assert feeder.inputs() == first and feeder.uploads == 1  # still screen: no upload
    capture.frame = _frame(2)
    second = feeder.inputs()
    assert second["tv_small"] is first["tv_small"] and feeder.uploads == 2  # same textures, written again
    assert calls[-1][1] is first["tv_medium"]


class FakeRenderer:
    """Records the calls live_glow makes on maxcine.render.core.Renderer. Opens no window."""

    log: list = []

    def __init__(self, monitor, room_profile, *, require_gpu=None):
        self.log.append(("Renderer", monitor.device_name, room_profile["projector_resolution"], require_gpu))
        self.ctx = "ctx"
        self.gl_info = {"renderer": "fake GL"}
        self.render_size = (1280, 720)
        self.monitor = SimpleNamespace(describe=lambda: "fake monitor")
        self.inputs = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.log.append(("close",))

    @property
    def intensity(self):
        return None

    @intensity.setter
    def intensity(self, value):
        self.log.append(("intensity", value))

    def add_layer(self, layer):
        self.log.append(("add_layer", layer.name))

    def set_stats_overlay(self, enabled):
        self.log.append(("set_stats_overlay", enabled))

    def set_input(self, key, value):
        self.inputs[key] = value

    def run(self, seconds=None, on_frame=None):
        self.log.append(("run", seconds))
        for i in range(3):
            on_frame(i / 60, 1 / 60)
        return {"measured_hz": 60.0, "seconds": 3.0, "frames": 180, "dropped": 0, "frame_ms": {}}


def test_live_glow_call_sequence_with_fakes(monkeypatch, capsys):
    from maxcine.displays import Output

    def out(device):
        return Output(
            device,
            "",
            "X",
            "hdmi",
            "0:1",
            "GPU",
            (0, 0, 1280, 720),
            (1280, 720),
            60.0,
            0,
            1.0,
            (0, 0, 1280, 720),
        )

    FakeRenderer.log = []
    capture = FakeCapture(_frame(1))
    opened = []
    uploads = []
    monkeypatch.setattr(
        live_glow,
        "_render_core",
        lambda: (FakeRenderer, lambda ctx, a, t=None: uploads.append(a.shape) or (t or object())),
    )
    monkeypatch.setattr(live_glow, "resolve_role", lambda cfg, role: out("TV" if role == "tv" else "PROJ"))
    monkeypatch.setattr(live_glow, "open_capture", lambda config: opened.append(config) or capture)
    assert live_glow.main(["--seconds", "3", "--overlay"]) == 0
    assert opened[0].device == "TV"
    assert FakeRenderer.log == [
        ("Renderer", "PROJ", {"width": 1280, "height": 720}, None),
        ("intensity", 0.5),  # config/standin.json
        ("add_layer", "glow"),
        ("add_layer", "edge_extend"),
        ("set_stats_overlay", True),
        ("run", 3.0),
        ("close",),
    ]
    assert capture.calls == ["stop"]
    assert uploads == [(144, 256, 3), (360, 640, 3)]  # one new frame over 3 rendered frames
    assert "60.0 Hz measured" in capsys.readouterr().out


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
