"""Control API tests on the mock backend."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from maxcine.app import MockBackend, StateStore, create_app
from maxcine.app.__main__ import main
from maxcine.app.backend import LiveBackend
from maxcine.context.now_playing import NowPlaying

ORIGIN = {"Origin": "http://127.0.0.1:8770"}


@pytest.fixture
def backend():
    b = MockBackend(frame_interval=None)
    yield b
    b.close()


@pytest.fixture
def client(tmp_path, backend):
    with TestClient(create_app(backend, StateStore(tmp_path))) as c:
        c.tmp = tmp_path
        yield c


def test_state_shape(client, backend):
    backend._now_playing = NowPlaying(app_id="x", title="T")
    s = client.get("/api/state").json()
    assert set(s) == {
        "mode",
        "stats",
        "now_playing",
        "displays",
        "config",
        "room_profile",
        "presets",
        "version",
    }
    assert s["mode"] == "idle" and s["presets"] == [] and s["version"] == 0
    assert set(s["stats"]) == {"render_fps", "capture_fps", "frame_ms_p99", "dropped"}
    assert s["now_playing"]["title"] == "T"
    d = s["displays"][0]
    assert set(d) == {"device_name", "edid_name", "manufacturer", "connector", "adapter_name", "bounds",
                      "native", "rotation", "dpi_scale", "role_hint"}  # fmt: skip
    assert set(d["bounds"]) == {"x", "y", "w", "h"} and set(d["native"]) == {"w", "h", "hz"}
    assert s["room_profile"]["projector_resolution"] == {"width": 1280, "height": 720}
    assert len(s["room_profile"]["tv_quad"]) == 4


def test_seed_persisted_and_displays(client):
    assert (client.tmp / "config.json").exists() and (client.tmp / "room-profile.json").exists()
    assert client.get("/api/displays").json() == client.get("/api/state").json()["displays"]


def test_config_patch_and_persist(client):
    r = client.patch(
        "/api/config", json={"intensity": 0.8, "safety": {"damp_on_tv_flash": False}}, headers=ORIGIN
    )
    assert r.status_code == 200
    assert r.json()["intensity"] == 0.8 and r.json()["safety"]["max_flashes_per_second"] == 3
    assert json.loads((client.tmp / "config.json").read_text())["intensity"] == 0.8
    assert not list(client.tmp.glob("*.tmp"))
    assert client.get("/api/state").json()["version"] == 1


@pytest.mark.parametrize("body", [{"intensity": 2}, {"safety": {"max_flashes_per_second": 9}}, {"bogus": 1}])
def test_config_patch_invalid(client, body):
    r = client.patch("/api/config", json=body)
    assert r.status_code == 422 and r.json()["error"] == "validation" and r.json()["detail"]
    assert client.get("/api/config" if False else "/api/state").json()["config"]["intensity"] == 0.5


def test_display_roles_put(client):
    roles = {"tv": {"connector": "hdmi"}, "projector": {"device_name": "\\\\.\\DISPLAY9"}}
    r = client.put("/api/config/display_roles", json=roles)
    assert r.status_code == 200 and r.json()["display_roles"] == roles
    assert client.put("/api/config/display_roles", json={"tv": {}, "projector": {}}).status_code == 422
    assert client.put("/api/config/display_roles", json=[1]).status_code == 422


def test_room_profile_get_put(client):
    p = client.get("/api/room-profile").json()
    p["mask"] = {"dilation_px": 1, "feather_px": 2}
    r = client.put("/api/room-profile", json=p)
    assert r.status_code == 200 and r.json()["mask"]["feather_px"] == 2
    bad = dict(p)
    del bad["mask"]
    assert client.put("/api/room-profile", json=bad).status_code == 422


def test_room_profile_patch_recomputes_quad(client):
    rect = {"cx": 100, "cy": 200, "width": 40, "height": 20, "rotation_deg": 0}
    r = client.patch("/api/room-profile", json={"tv_rect": rect})
    assert r.status_code == 200
    assert r.json()["tv_quad"] == [[80, 190], [120, 190], [120, 210], [80, 210]]
    quad = [[0, 0], [10, 0], [10, 10], [0, 10]]
    r = client.patch("/api/room-profile", json={"tv_quad": quad, "mask": {"dilation_px": 0, "feather_px": 0}})
    assert r.status_code == 200 and "tv_rect" not in r.json() and r.json()["tv_quad"] == quad
    for bad in ({}, {"projector_resolution": {"width": 1, "height": 1}}, {"tv_quad": [[0, 0]]}):
        assert client.patch("/api/room-profile", json=bad).status_code == 422


def test_room_profile_patch_reaches_backend_within_one_frame(client, backend):
    rect = {"cx": 300, "cy": 300, "width": 100, "height": 50, "rotation_deg": 10}
    r = client.patch("/api/room-profile", json={"tv_rect": rect})
    assert backend.room_profile is None  # queued, not yet on the render thread
    backend.frame()
    assert backend.room_profile == r.json()
    assert backend.calls[-1][1] == "set_room_profile"


def test_patch_reaches_running_frame_thread(tmp_path):
    b = MockBackend(frame_interval=1 / 60)
    try:
        with TestClient(create_app(b, StateStore(tmp_path))) as c:
            r = c.patch("/api/room-profile", json={"mask": {"dilation_px": 3, "feather_px": 3}})
            with b.applied:
                assert b.applied.wait_for(lambda: b.room_profile is not None, timeout=1.0)
            assert b.room_profile == r.json()
    finally:
        b.close()


def test_mode(client, backend):
    for mode in ("live", "calibrate", "idle"):
        assert client.post("/api/mode", json={"mode": mode}).json() == {"mode": mode}
        assert backend.mode == mode and client.get("/api/state").json()["mode"] == mode
    assert client.post("/api/mode", json={"mode": "nope"}).status_code == 422


def test_presets_round_trip(client, backend):
    client.patch("/api/config", json={"intensity": 0.9})
    r = client.post("/api/presets", json={"name": "Movie night"})
    assert r.status_code == 201 and r.json()["config"]["intensity"] == 0.9
    client.patch("/api/config", json={"intensity": 0.1})
    assert client.get("/api/presets").json() == ["Movie night"]
    assert client.get("/api/state").json()["presets"] == ["Movie night"]
    r = client.post("/api/presets/Movie night/apply")
    assert r.status_code == 200 and r.json()["intensity"] == 0.9
    assert client.get("/api/state").json()["config"]["intensity"] == 0.9
    backend.frame()
    assert backend.config["intensity"] == 0.9
    assert client.delete("/api/presets/Movie night").json() == {"deleted": "Movie night"}
    assert client.get("/api/presets").json() == []


def test_preset_errors(client):
    assert client.post("/api/presets", json={"name": "../evil"}).status_code == 422
    assert client.post("/api/presets", json={}).status_code == 422
    assert client.post("/api/presets", json={"name": "x", "config": {"intensity": 1}}).status_code == 422
    r = client.post("/api/presets/ghost/apply")
    assert r.status_code == 404 and r.json()["error"] == "not_found"
    assert client.delete("/api/presets/ghost").status_code == 404


def test_if_match_conflict(client):
    v = client.get("/api/state").json()["version"]
    assert (
        client.patch("/api/config", json={"intensity": 0.2}, headers={"If-Match": str(v)}).status_code == 200
    )
    r = client.patch("/api/config", json={"intensity": 0.3}, headers={"If-Match": str(v)})
    assert r.status_code == 409 and r.json()["error"] == "version_conflict"


def test_origin_guard(client):
    for bad in ("http://evil.example", "http://127.0.0.1:9999", "null"):
        r = client.patch("/api/config", json={"intensity": 0.2}, headers={"Origin": bad})
        assert r.status_code == 403 and r.json()["error"] == "forbidden_origin"
    ok = client.patch("/api/config", json={"intensity": 0.2}, headers={"Origin": "http://localhost:8770"})
    assert ok.status_code == 200
    assert "access-control-allow-origin" not in client.get("/api/state", headers=ORIGIN).headers
    with pytest.raises(Exception):  # noqa: B017
        with client.websocket_connect("/api/events", headers={"Origin": "http://evil.example"}) as ws:
            ws.receive_json()


def test_websocket_state_and_stats(client):
    with client.websocket_connect("/api/events", headers=ORIGIN) as ws:
        first = ws.receive_json()
        assert first["type"] == "state" and first["version"] == 0
        client.patch("/api/config", json={"intensity": 0.7})
        # the next message is the state change (stats may interleave)
        for _ in range(5):
            msg = ws.receive_json()
            if msg["type"] == "state":
                break
        assert msg["config"]["intensity"] == 0.7 and msg["version"] == 1
        t0 = time.monotonic()
        stats = []
        while len(stats) < 3:
            m = ws.receive_json()
            if m["type"] == "stats":
                stats.append(m)
        assert set(stats[0]) == {"type", "render_fps", "capture_fps", "frame_ms_p99", "dropped"}
        assert 0.7 < time.monotonic() - t0 < 2.0  # ~2 Hz: three messages take about a second


def test_state_persists_across_restart(tmp_path):
    s = StateStore(tmp_path)
    s.patch_config({"intensity": 0.33})
    s.save_preset("a")
    s2 = StateStore(tmp_path)
    assert s2.config["intensity"] == 0.33 and s2.preset_names() == ["a"]


def test_live_backend_503_when_pipeline_missing(tmp_path):
    def missing():
        raise ImportError("no renderer here")

    live = LiveBackend(loader=missing)  # never touches a real window or capture
    with TestClient(create_app(live, StateStore(tmp_path))) as c:
        r = c.post("/api/mode", json={"mode": "live"})
        assert r.status_code == 503
        assert r.json()["error"] == "unavailable" and "not available" in r.json()["detail"]
        assert c.get("/api/state").json()["mode"] == "idle"
        assert c.post("/api/mode", json={"mode": "idle"}).status_code == 200


def test_main_refuses_non_loopback(capsys):
    assert main(["--mock", "--host", "0.0.0.0"]) == 2
    assert "non-loopback" in capsys.readouterr().err
