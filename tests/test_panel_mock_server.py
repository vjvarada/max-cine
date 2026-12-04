"""The panel's mock server (tools/panel_mock_server.py) speaks the MC-6.1 API: shapes, errors and
the WebSocket. Stdlib only, so it runs under `uv run pytest` and any other interpreter."""

import base64
import json
import os
import socket
import struct
import threading
import urllib.error
import urllib.request

import pytest

from maxcine.profile import tv_rect_to_quad
from tools.panel_mock_server import ApiError, make_server, read_frame, rect_to_quad


@pytest.fixture
def mock():
    servers = []

    def start(**kw):
        srv = make_server(port=0, quiet=True, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv, f"http://127.0.0.1:{srv.server_port}"

    yield start
    for srv in servers:
        srv.close()


def call(base, method, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            return r.status, (json.loads(raw) if "json" in ctype else raw), ctype
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers.get("Content-Type", "")


def test_serves_the_panel_with_module_mime_types(mock):
    _, base = mock()
    status, body, ctype = call(base, "GET", "/")
    assert status == 200 and b"Max Cine" in body and ctype.startswith("text/html")
    status, _, ctype = call(base, "GET", "/js/main.js")
    assert status == 200 and ctype.startswith("text/javascript")
    assert call(base, "GET", "/../pyproject.toml")[0] == 404


def test_state_has_the_pinned_shape(mock):
    _, base = mock()
    status, s, _ = call(base, "GET", "/api/state")
    assert status == 200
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
    assert set(s["stats"]) == {"render_fps", "capture_fps", "frame_ms_p99", "dropped"}
    d = s["displays"][0]
    assert set(d["bounds"]) == {"x", "y", "w", "h"} and set(d["native"]) == {"w", "h", "hz"}
    p = s["room_profile"]
    assert set(p["projector_resolution"]) == {"width", "height"}
    assert set(p["tv_rect"]) == {"cx", "cy", "width", "height", "rotation_deg"}
    assert "playback_rate" in s["now_playing"]


def test_mock_quad_matches_the_repo_maths():
    rect = {"cx": 640.0, "cy": 360.0, "width": 640.0, "height": 360.0, "rotation_deg": 7.5}
    for got, want in zip(rect_to_quad(rect), tv_rect_to_quad(rect), strict=True):
        assert got == pytest.approx(list(want))


def test_room_profile_patch_rules(mock):
    _, base = mock()
    rect = {"cx": 600, "cy": 350, "width": 500, "height": 280, "rotation_deg": 0}
    status, p, _ = call(base, "PATCH", "/api/room-profile", {"tv_rect": rect})
    assert status == 200 and p["tv_quad"][0] == [350, 210]
    quad = [[300, 200], [900, 190], [910, 520], [310, 530]]
    status, p, _ = call(base, "PATCH", "/api/room-profile", {"tv_quad": quad})
    assert status == 200 and p["tv_quad"] == quad and "tv_rect" not in p
    for bad in (
        {},
        {"nope": 1},
        {"mask": {"dilation_px": 3}},
        {"tv_rect": {"cx": 1, "cy": 1, "w": 2, "h": 2, "rotation_deg": 0}},
    ):
        status, err, _ = call(base, "PATCH", "/api/room-profile", bad)
        assert status == 422 and err["error"] == "validation", bad


def test_config_follows_the_repo_schema_and_names_unknown_layers(mock):
    _, base = mock()
    status, err, _ = call(base, "PATCH", "/api/config", {"layers": {"aurora": {"enabled": True}}})
    assert status == 422
    assert err["detail"] == "layers: Additional properties are not allowed ('aurora' was unexpected)"
    status, cfg, _ = call(base, "PATCH", "/api/config", {"layers": {"motion_grid": {"intensity": 0.3}}})
    assert status == 200 and cfg["layers"] == {"motion_grid": {"intensity": 0.3}}
    status, cfg, _ = call(base, "PATCH", "/api/config", {"layers": {"motion_grid": {"style": "dots"}}})
    assert status == 200 and cfg["layers"]["motion_grid"] == {"intensity": 0.3, "style": "dots"}, "deep merge"
    assert call(base, "PATCH", "/api/config", {"layers": {"motion_grid": {"style": "stars"}}})[0] == 422
    assert call(base, "PATCH", "/api/config", {"layers": {"particles": {"count": 1.5}}})[0] == 422
    status, cfg, _ = call(base, "PATCH", "/api/config", {"intensity": 0.25, "delay_frames": 4})
    assert status == 200 and cfg["intensity"] == 0.25 and cfg["delay_frames"] == 4
    status, cfg, _ = call(base, "PATCH", "/api/config", {"audio": {"delay_ms": 80}})
    assert status == 200 and cfg["audio"] == {"delay_ms": 80}
    assert call(base, "PATCH", "/api/config", {"audio": {"delay_ms": 6000}})[0] == 422
    assert call(base, "PATCH", "/api/config", {"nope": 1})[1]["detail"].startswith("<root>: Additional")
    status, cfg, _ = call(base, "PATCH", "/api/config", {"layers": {"glow": {"enabled": False}}})
    assert status == 200 and cfg["layers"]["glow"] == {"enabled": False}, (
        "glow is in the repo schema (MC-1.9)"
    )


def test_mock_422_matches_the_real_store():
    from maxcine.app.store import ValidationFailure, deep_merge, validate_config
    from tools.panel_mock_server import MockApi

    api = MockApi()
    for patch in ({"layers": {"aurora": {}}}, {"layers": {"motion_grid": {"bogus": 1}}}):
        with pytest.raises(ValidationFailure) as real:
            validate_config(deep_merge(api.config, patch))
        with pytest.raises(ApiError) as mocked:
            api.patch_config(patch)
        assert mocked.value.detail == str(real.value)


def test_with_glow_accepts_the_mc19_layers(mock):
    _, base = mock(with_glow=True)
    status, cfg, _ = call(base, "PATCH", "/api/config", {"layers": {"glow": {"enabled": False}}})
    assert status == 200 and cfg["layers"]["glow"] == {
        "enabled": False,
        "intensity": 0.7,
        "smoothing_ms": 250,
    }
    status, cfg, _ = call(base, "PATCH", "/api/config", {"layers": {"motion_grid": {"enabled": False}}})
    assert status == 200 and cfg["layers"]["motion_grid"] == {"enabled": False}


def test_presets_flow(mock):
    _, base = mock()
    status, body, _ = call(base, "POST", "/api/presets", {"name": "Movie night"})
    assert status == 201 and body["name"] == "Movie night" and "intensity" in body["config"]
    assert call(base, "GET", "/api/presets")[1] == ["Movie night"]
    call(base, "PATCH", "/api/config", {"intensity": 0.1})
    status, cfg, _ = call(base, "POST", "/api/presets/Movie%20night/apply")
    assert status == 200 and cfg["intensity"] == 0.6
    assert call(base, "DELETE", "/api/presets/Movie%20night")[1] == {"deleted": "Movie night"}
    status, err, _ = call(base, "POST", "/api/presets/Movie%20night/apply")
    assert status == 404 and err["error"] == "not_found"
    assert call(base, "POST", "/api/presets", {"name": "-bad"})[0] == 422


def test_mode_and_the_503_when_the_pipeline_is_missing(mock):
    _, base = mock()
    assert call(base, "POST", "/api/mode", {"mode": "live"})[1] == {"mode": "live"}
    assert call(base, "POST", "/api/mode", {"mode": "warp"})[0] == 422
    _, base2 = mock(mode_unavailable=True)
    status, err, _ = call(base2, "POST", "/api/mode", {"mode": "calibrate"})
    assert status == 503 and err["error"] == "unavailable"


def test_display_roles_and_origin_guard(mock):
    _, base = mock()
    roles = {"tv": {"device_name": "\\\\.\\DISPLAY1"}, "projector": {"edid_name": "BenQ W2700"}}
    status, cfg, _ = call(base, "PUT", "/api/config/display_roles", roles)
    assert status == 200 and cfg["display_roles"] == roles
    assert (
        call(base, "PUT", "/api/config/display_roles", {"tv": {"edid_name": ""}, "projector": {}})[0] == 422
    )
    status, err, _ = call(base, "PATCH", "/api/config", {"intensity": 0.5}, {"Origin": "http://evil.example"})
    assert status == 403 and err["error"] == "forbidden_origin"


def _ws_connect(port):
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(
        (
            f"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).encode()
    )
    f = s.makefile("rb")
    assert f.readline().startswith(b"HTTP/1.1 101")
    while f.readline() not in (b"\r\n", b""):
        pass
    return s, f


def _next_json(f):
    while True:
        opcode, data = read_frame(f)
        if opcode == 0x1:
            return json.loads(data)


def test_websocket_sends_state_then_changes_and_flat_stats(mock):
    srv, base = mock()
    s, f = _ws_connect(srv.server_port)
    try:
        first = _next_json(f)
        assert first["type"] == "state" and "room_profile" in first
        call(base, "POST", "/api/mode", {"mode": "live"})
        seen_state = seen_stats = None
        for _ in range(10):
            msg = _next_json(f)
            if msg["type"] == "state" and msg["version"] > first["version"]:
                seen_state = msg
            if msg["type"] == "stats":
                seen_stats = msg
            if seen_state and seen_stats:
                break
        assert seen_state and seen_state["mode"] == "live"
        assert seen_stats and set(seen_stats) == {
            "type",
            "render_fps",
            "capture_fps",
            "frame_ms_p99",
            "dropped",
        }
        s.sendall(struct.pack("!BB", 0x88, 0x80) + b"\0\0\0\0")  # masked close
    finally:
        s.close()
