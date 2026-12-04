"""LiveBackend and pipeline.WallLight on fakes: no window, no capture, no GL."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from maxcine.app import StateStore
from maxcine.app.backend import BackendUnavailable, LiveBackend
from maxcine.app.pipeline import WallLight


class FakeCapture:
    def __init__(self):
        self.stopped = False
        self.frame = None

    def latest(self):
        return self.frame

    def stats(self):
        return {"fps_recent": 29.5}

    def stop(self):
        self.stopped = True


class FakeRenderer:
    instances: list[FakeRenderer] = []

    def __init__(self, monitor, profile, *, vsync=True):
        self.thread = threading.get_ident()
        self.profile, self.vsync = profile, vsync
        self.ctx = "ctx"
        self.output_size = (1280, 720)
        self.intensity = 0.0
        self.layers, self.inputs, self.profiles = [], {}, []
        self.overlay, self.keys = None, []
        self.run_thread = self.close_thread = None
        self.closed = False
        self._stop = threading.Event()
        FakeRenderer.instances.append(self)

    def add_layer(self, layer):
        self.layers.append(layer)

    def set_input(self, key, value):
        self.inputs[key] = value

    def set_room_profile(self, profile):
        self.profiles.append(profile)

    def set_overlay(self, layer):
        self.overlay = layer

    def on_key(self, cb):
        self.keys.append(cb)

    on_mouse_button = on_cursor = on_key

    def run(self, on_frame=None):
        self.run_thread = threading.get_ident()
        t = 0.0
        while not self._stop.is_set():
            t += 0.001
            if on_frame is not None and on_frame(t, 0.001) is False:
                break
            time.sleep(0.001)

    def stop(self):
        self._stop.set()

    def close(self):
        self.close_thread, self.closed = threading.get_ident(), True


def fake_layers(config):
    return SimpleNamespace(settings=None), SimpleNamespace(settings=None)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    FakeRenderer.instances.clear()
    capture = FakeCapture()
    opened = []

    def open_capture(cfg):
        opened.append(cfg)
        return capture

    class FakeWall(WallLight):
        def __init__(self, renderer, config, cap):
            super().__init__(
                renderer, config, cap, upload_rgb=lambda ctx, a, t=None: (a.shape, t), layers=fake_layers
            )

        def apply_config(self, config):  # the real one imports the layer settings
            self.renderer.intensity = float(config["intensity"])
            self.applied = config

    from maxcine.calib.manual import PlacementEditor

    pipe = SimpleNamespace(
        Renderer=FakeRenderer, WallLight=FakeWall, PlacementEditor=PlacementEditor,
        CaptureConfig=lambda device: SimpleNamespace(device=device), open_capture=open_capture,
    )  # fmt: skip
    out = lambda name: SimpleNamespace(device_name=name)  # noqa: E731
    monkeypatch.setattr(
        "maxcine.displays.resolve_role", lambda cfg, role: out("TV" if role == "tv" else "PROJ")
    )
    store = StateStore(tmp_path)
    live = LiveBackend(loader=lambda: pipe)
    live.bind(lambda: store.config, lambda: store.room_profile)
    yield SimpleNamespace(live=live, capture=capture, opened=opened, store=store)
    live.close()


def _wait(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_live_wires_capture_layers_and_intensity_on_one_thread(rig):
    rig.live.set_mode("live")
    r = FakeRenderer.instances[0]
    assert rig.opened[0].device == "TV" and r.intensity == rig.store.config["intensity"]
    assert len(r.layers) == 3  # the mirror at the bottom, then the glow, then the edge extension
    assert r.layers[0].name == "mirror"
    frame = SimpleNamespace(frame_index=1, small=np.zeros((2, 2, 3)), medium=np.zeros((4, 4, 3)))
    rig.capture.frame = frame
    assert _wait(lambda: r.inputs.get("capture_frame") is frame)
    assert {"tv_small", "tv_medium"} <= set(r.inputs)
    assert r.run_thread == r.thread  # created and run on the same thread
    assert rig.live.stats()["capture_fps"] == 29.5


def test_commands_apply_live_and_a_bad_one_does_not_stop_the_wall(rig):
    rig.live.set_mode("live")
    r = FakeRenderer.instances[0]
    prof = rig.store.room_profile
    rig.live.submit("set_room_profile", prof)
    rig.live.submit("set_config", {**rig.store.config, "intensity": 0.9})
    assert _wait(lambda: r.profiles == [prof] and r.intensity == 0.9)
    r.set_room_profile = lambda p: (_ for _ in ()).throw(ValueError("resolution differs"))
    rig.live.submit("set_room_profile", prof)
    assert _wait(lambda: rig.live.last_error is not None and "resolution" in rig.live.last_error)
    assert rig.live._thread.is_alive()


def test_idle_stops_capture_and_closes_renderer_on_the_creating_thread(rig):
    rig.live.set_mode("live")
    r = FakeRenderer.instances[0]
    rig.live.set_mode("idle")
    assert rig.capture.stopped and r.closed and r.close_thread == r.thread
    assert rig.live.mode == "idle" and rig.live._thread is None


def test_calibrate_shows_the_placement_overlay_and_no_capture(rig):
    rig.live.set_mode("calibrate")
    r = FakeRenderer.instances[0]
    assert r.overlay is not None and not rig.opened and r.keys
    new = {**rig.store.room_profile}
    rig.live.submit("set_room_profile", new)
    assert _wait(lambda: new in r.profiles)
    rig.live.close()
    assert r.closed


def test_start_failure_is_503_and_cleans_up(rig, monkeypatch):
    monkeypatch.setattr(
        FakeRenderer, "__init__", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no GL"))
    )
    with pytest.raises(BackendUnavailable, match="no GL"):
        rig.live.set_mode("live")
    assert rig.capture.stopped and rig.live.mode == "idle"


def test_window_closed_by_user_returns_to_idle(rig):
    rig.live.set_mode("live")
    FakeRenderer.instances[0].stop()  # as if Escape closed the window
    assert _wait(lambda: rig.live.mode == "idle")
    rig.live.set_mode("live")  # and it can start again
    assert len(FakeRenderer.instances) == 2
