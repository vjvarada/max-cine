"""In-memory mock of the MC-6.1 control API, for developing and testing the panel.

Stdlib only. It serves maxcine/app/panel/ at `/`, the MC-6.1 REST API under `/api/`, and a minimal
WebSocket at `/api/events`. Nothing touches a display, a file on disk or the network.

    python tools/panel_mock_server.py                    # http://127.0.0.1:8770/
    python tools/panel_mock_server.py --port 8771 --with-layers --mode-unavailable

It mirrors the wire shapes and errors of maxcine/app/server.py (MC-6.1):

- room profile: `projector_resolution {width, height}`, `tv_rect {cx, cy, width, height,
  rotation_deg}`, `tv_quad`, `wall_warp_quad`, `mask {dilation_px, feather_px}`. PATCH replaces
  whole top-level keys; `tv_rect` recomputes `tv_quad`; `tv_quad` alone drops `tv_rect`.
- displays: `bounds {x, y, w, h}` and `native {w, h, hz}`.
- config: the schema on main (`display_roles`, `delay_frames`, `intensity`, `safety`, `audio`).
  Any other key is a 422, as on the real server, until `--with-layers` admits `layers`
  (a later slice adds it to the schema).
- presets: a snapshot of the config, never the room profile. Names match NAME_RE.
- errors: `{"error": code, "detail": text}` with 422 `validation`, 404 `not_found`,
  503 `unavailable` (`--mode-unavailable`, for live and calibrate) and 403 `forbidden_origin`.
- WebSocket: `{"type": "state", ...}` on connect and on each change, and a flat
  `{"type": "stats", render_fps, capture_fps, frame_ms_p99, dropped}` every 0.5 s.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import queue
import random
import re
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

PANEL_DIR = Path(__file__).resolve().parents[1] / "maxcine" / "app" / "panel"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MODES = ("idle", "live", "calibrate")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,63}$")
PROFILE_PATCH_KEYS = {"tv_rect", "tv_quad", "wall_warp_quad", "mask"}
CONFIG_KEYS = {"$schema", "display_roles", "delay_frames", "intensity", "safety", "audio"}
FUTURE_CONFIG_KEYS = {"layers"}
MATCH_KEYS = {"edid_name", "connector", "device_name"}
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class ApiError(Exception):
    def __init__(self, status: int, error: str, detail: str):
        super().__init__(detail)
        self.status, self.error, self.detail = status, error, detail


def _invalid(detail: str) -> ApiError:
    return ApiError(422, "validation", detail)


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def rect_to_quad(rect: dict[str, float]) -> list[list[float]]:
    """Same maths as maxcine.profile.tv_rect_to_quad: TL, TR, BR, BL, clockwise rotation, y down."""
    a = math.radians(rect["rotation_deg"])
    cos_a, sin_a = math.cos(a), math.sin(a)
    hw, hh = rect["width"] / 2, rect["height"] / 2
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    return [
        [rect["cx"] + dx * cos_a - dy * sin_a, rect["cy"] + dx * sin_a + dy * cos_a] for dx, dy in corners
    ]


def _check_quad(name: str, quad: Any) -> None:
    if not (isinstance(quad, list) and len(quad) == 4):
        raise _invalid(f"{name}: must be 4 points")
    for p in quad:
        if not (isinstance(p, list) and len(p) == 2 and all(_is_num(c) for c in p)):
            raise _invalid(f"{name}: each point must be [x, y] numbers")


def _check_rect(rect: Any) -> None:
    want = {"cx", "cy", "width", "height", "rotation_deg"}
    if not isinstance(rect, dict) or set(rect) != want:
        raise _invalid(f"tv_rect: must have exactly the keys {sorted(want)}")
    if not all(_is_num(v) for v in rect.values()):
        raise _invalid("tv_rect: values must be numbers")
    if rect["width"] <= 0 or rect["height"] <= 0:
        raise _invalid("tv_rect: width and height must be above 0")


def _check_mask(mask: Any) -> None:
    if not isinstance(mask, dict) or set(mask) != {"dilation_px", "feather_px"}:
        raise _invalid("mask: must have exactly dilation_px and feather_px")
    for k, v in mask.items():
        if not (_is_num(v) and v >= 0):
            raise _invalid(f"mask/{k}: must be a number of 0 or more")


def _check_match(role: str, match: Any) -> None:
    if not isinstance(match, dict) or not match:
        raise _invalid(f"display_roles/{role}: must be a non-empty match")
    for k, v in match.items():
        if k not in MATCH_KEYS:
            raise _invalid(
                f"display_roles/{role}: Additional properties are not allowed ({k!r} was unexpected)"
            )
        if not isinstance(v, str) or not v:
            raise _invalid(f"display_roles/{role}/{k}: must be a non-empty string")


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        out[k] = (
            _deep_merge(out[k], v)
            if isinstance(v, dict) and isinstance(out.get(k), dict)
            else copy.deepcopy(v)
        )
    return out


def _sample_displays() -> list[dict[str, Any]]:
    raw = [
        ("\\\\.\\DISPLAY1", "", "SDC", "internal", (0, 0, 2560, 1600), 60.0, 1.5),
        ("\\\\.\\DISPLAY2", "LG TV SSCR2", "GSM", "hdmi", (2560, 0, 3840, 2160), 60.0, 2.0),
        ("\\\\.\\DISPLAY3", "BenQ W2700", "BNQ", "displayport", (6400, 0, 1920, 1080), 60.0, 1.0),
    ]
    return [
        {
            "device_name": device,
            "edid_name": edid,
            "manufacturer": mfr,
            "connector": conn,
            "adapter_name": "NVIDIA GeForce RTX 4070 Laptop GPU",
            "bounds": {"x": x, "y": y, "w": w, "h": h},
            "native": {"w": w, "h": h, "hz": hz},
            "rotation": 0,
            "dpi_scale": scale,
            "role_hint": (
                "internal panel: likely the TV stand-in"
                if conn == "internal"
                else "external output: likely the projector"
            ),
        }
        for device, edid, mfr, conn, (x, y, w, h), hz, scale in raw
    ]


class MockApi:
    """The whole service state, in memory. Thread-safe behind one lock."""

    def __init__(self, with_layers: bool = False, mode_unavailable: bool = False):
        self.with_layers = with_layers
        self.mode_unavailable = mode_unavailable
        self.lock = threading.RLock()
        self.log: list[tuple[str, str, Any]] = []  # (method, path, body) of every API write and read
        self.clients: set[WsClient] = set()
        self.version = 0
        self.mode = "idle"
        self.displays = _sample_displays()
        self.config: dict[str, Any] = {
            "display_roles": {"tv": {"edid_name": "LG TV SSCR2"}, "projector": {"edid_name": "BenQ W2700"}},
            "delay_frames": 3,
            "intensity": 0.6,
            "safety": {"max_flashes_per_second": 3, "min_flash_interval_ms": 334, "damp_on_tv_flash": True},
        }
        if with_layers:
            self.config["layers"] = {
                "glow": {"enabled": True, "intensity": 0.7, "smoothing_ms": 250},
                "edge_extend": {"enabled": False, "intensity": 0.5, "smoothing_ms": 120},
            }
        rect = {"cx": 640.0, "cy": 372.0, "width": 560.0, "height": 315.0, "rotation_deg": 0.0}
        self.profile: dict[str, Any] = {
            "projector_resolution": {"width": 1280, "height": 720},
            "tv_rect": rect,
            "tv_quad": rect_to_quad(rect),
            "wall_warp_quad": [[24.0, 18.0], [1258.0, 12.0], [1264.0, 706.0], [18.0, 700.0]],
            "mask": {"dilation_px": 4.0, "feather_px": 8.0},
        }
        self.presets: dict[str, dict[str, Any]] = {}
        self.now_playing: dict[str, Any] | None = {
            "app_id": "Chrome",
            "title": "The Lighthouse at Night (Official Trailer)",
            "artist": "Northwind Films",
            "position_s": 42.0,
            "duration_s": 157.0,
            "playback_rate": 1.0,
            "status": "playing",
            "updated_at": time.time(),
            "youtube_id": "nwf-lighthouse",
            "metadata": None,
        }
        self.dropped = 0

    # -- reads ----------------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        jitter = random.uniform(-0.4, 0.2)
        if self.mode == "live":
            return {
                "render_fps": round(59.9 + jitter, 1),
                "capture_fps": round(29.97 + jitter / 2, 2),
                "frame_ms_p99": round(11.8 + random.uniform(-1.2, 1.6), 2),
                "dropped": self.dropped,
            }
        if self.mode == "calibrate":
            return {"render_fps": 60.0, "capture_fps": 0.0, "frame_ms_p99": 2.1, "dropped": self.dropped}
        return {"render_fps": 0.0, "capture_fps": 0.0, "frame_ms_p99": 0.0, "dropped": self.dropped}

    def state(self) -> dict[str, Any]:
        with self.lock:
            return copy.deepcopy(
                {
                    "mode": self.mode,
                    "stats": self.stats(),
                    "now_playing": self.now_playing,
                    "displays": self.displays,
                    "config": self.config,
                    "room_profile": self.profile,
                    "presets": sorted(self.presets),
                    "version": self.version,
                }
            )

    # -- writes ---------------------------------------------------------------------------------

    def _changed(self) -> None:
        self.version += 1
        self.broadcast({"type": "state", **self.state()})

    def _validate_config(self, cfg: Any) -> None:
        if not isinstance(cfg, dict):
            raise _invalid("<root>: must be an object")
        allowed = CONFIG_KEYS | (FUTURE_CONFIG_KEYS if self.with_layers else set())
        extra = sorted(set(cfg) - allowed)
        if extra:
            listed = ", ".join(repr(k) for k in extra)
            raise _invalid(f"<root>: Additional properties are not allowed ({listed} was unexpected)")
        for k in ("display_roles", "delay_frames", "intensity", "safety"):
            if k not in cfg:
                raise _invalid(f"<root>: {k!r} is a required property")
        roles = cfg["display_roles"]
        if not isinstance(roles, dict) or set(roles) != {"tv", "projector"}:
            raise _invalid("display_roles: must have exactly tv and projector")
        for role, match in roles.items():
            _check_match(role, match)
        d = cfg["delay_frames"]
        if not (isinstance(d, int) and not isinstance(d, bool) and d >= 0):
            raise _invalid("delay_frames: must be a whole number of 0 or more")
        if not (_is_num(cfg["intensity"]) and 0 <= cfg["intensity"] <= 1):
            raise _invalid("intensity: must be a number from 0 to 1")
        if "audio" in cfg:
            a = cfg["audio"]
            if not isinstance(a, dict) or set(a) - {"delay_ms", "output"}:
                raise _invalid("audio: Additional properties are not allowed")
            if "delay_ms" in a and not (_is_num(a["delay_ms"]) and 0 <= a["delay_ms"] <= 5000):
                raise _invalid("audio/delay_ms: must be a number from 0 to 5000")
        for name, layer in (cfg.get("layers") or {}).items():
            if not isinstance(layer, dict) or set(layer) - {"enabled", "intensity", "smoothing_ms"}:
                raise _invalid(f"layers/{name}: takes enabled, intensity and smoothing_ms")
            if "enabled" in layer and not isinstance(layer["enabled"], bool):
                raise _invalid(f"layers/{name}/enabled: must be true or false")
            if "intensity" in layer and not (_is_num(layer["intensity"]) and 0 <= layer["intensity"] <= 1):
                raise _invalid(f"layers/{name}/intensity: must be a number from 0 to 1")
            if "smoothing_ms" in layer and not (
                _is_num(layer["smoothing_ms"]) and layer["smoothing_ms"] >= 0
            ):
                raise _invalid(f"layers/{name}/smoothing_ms: must be 0 or more")

    def put_roles(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise _invalid("<root>: must be an object")
        with self.lock:
            cfg = {**copy.deepcopy(self.config), "display_roles": copy.deepcopy(body)}
            self._validate_config(cfg)
            self.config = cfg
            self._changed()
            return copy.deepcopy(self.config)

    def patch_config(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise _invalid("<root>: must be an object")
        with self.lock:
            cfg = _deep_merge(self.config, body)
            self._validate_config(cfg)
            self.config = cfg
            self._changed()
            return copy.deepcopy(self.config)

    def patch_profile(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise _invalid("<root>: must be an object")
        unknown = set(body) - PROFILE_PATCH_KEYS
        if unknown or not body:
            got = sorted(unknown) or "nothing"
            raise _invalid(f"PATCH accepts one or more of {sorted(PROFILE_PATCH_KEYS)}; got {got}")
        with self.lock:
            merged = copy.deepcopy(self.profile)
            merged.update(copy.deepcopy(body))
            if "tv_rect" in body:
                merged.pop("tv_quad", None)
            elif "tv_quad" in body:
                merged.pop("tv_rect", None)
            self.profile = self._normalize_profile(merged)
            self._changed()
            return copy.deepcopy(self.profile)

    def put_profile(self, body: Any) -> dict[str, Any]:
        with self.lock:
            self.profile = self._normalize_profile(copy.deepcopy(body))
            self._changed()
            return copy.deepcopy(self.profile)

    @staticmethod
    def _normalize_profile(p: Any) -> dict[str, Any]:
        if not isinstance(p, dict):
            raise _invalid("<root>: must be an object")
        res = p.get("projector_resolution")
        if not (
            isinstance(res, dict)
            and set(res) == {"width", "height"}
            and all(isinstance(v, int) and v >= 1 for v in res.values())
        ):
            raise _invalid("projector_resolution: must be {width, height} whole numbers")
        if "tv_rect" not in p and "tv_quad" not in p:
            raise _invalid("<root>: needs tv_rect or tv_quad")
        if "tv_rect" in p:
            _check_rect(p["tv_rect"])
        if "tv_quad" in p:
            _check_quad("tv_quad", p["tv_quad"])
        _check_quad("wall_warp_quad", p.get("wall_warp_quad"))
        _check_mask(p.get("mask"))
        if "tv_rect" in p:
            derived = rect_to_quad(p["tv_rect"])
            if "tv_quad" not in p:
                p["tv_quad"] = derived
            elif any(math.dist(a, b) > 0.5 for a, b in zip(p["tv_quad"], derived, strict=True)):
                raise _invalid("tv_quad and tv_rect disagree")
        return p

    def set_mode(self, body: Any) -> dict[str, Any]:
        mode = body.get("mode") if isinstance(body, dict) else None
        if mode not in MODES:
            raise _invalid("body/mode: Input should be 'idle', 'live' or 'calibrate'")
        if self.mode_unavailable and mode != "idle":
            raise ApiError(
                503, "unavailable", "live pipeline not merged yet (No module named 'maxcine.capture')"
            )
        with self.lock:
            self.mode = mode
            self._changed()
            return {"mode": self.mode}

    def _check_name(self, name: str) -> None:
        if not NAME_RE.match(name):
            raise _invalid("preset name must be 1-64 letters, digits, space, _ or -")

    def save_preset(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise _invalid("<root>: must be an object")
        name = body.get("name")
        if not isinstance(name, str):
            raise _invalid("name: a string is required")
        if set(body) - {"name", "config"}:
            raise _invalid("body takes only name and optionally config")
        with self.lock:
            snap = copy.deepcopy(body["config"] if body.get("config") is not None else self.config)
            self._validate_config(snap)
            self._check_name(name)
            self.presets[name] = snap
            self._changed()
            return {"name": name, "config": copy.deepcopy(snap)}

    def apply_preset(self, name: str) -> dict[str, Any]:
        with self.lock:
            self._check_name(name)
            if name not in self.presets:
                raise ApiError(404, "not_found", f"no preset named {name!r}")
            cfg = copy.deepcopy(self.presets[name])
            self._validate_config(cfg)
            self.config = cfg
            self._changed()
            return copy.deepcopy(self.config)

    def delete_preset(self, name: str) -> dict[str, Any]:
        with self.lock:
            self._check_name(name)
            if name not in self.presets:
                raise ApiError(404, "not_found", f"no preset named {name!r}")
            del self.presets[name]
            self._changed()
            return {"deleted": name}

    # -- events ---------------------------------------------------------------------------------

    def broadcast(self, msg: dict[str, Any]) -> None:
        data = json.dumps(msg)
        for c in list(self.clients):
            c.send_text(data)

    def tick(self) -> None:
        """Advance the fake playback and push a flat stats message. Called at 2 Hz."""
        with self.lock:
            np = self.now_playing
            if np and np["status"] == "playing" and np.get("duration_s"):
                np["position_s"] = round((np["position_s"] + 0.5 * np["playback_rate"]) % np["duration_s"], 2)
                np["updated_at"] = time.time()
            if self.mode == "live" and random.random() < 0.02:
                self.dropped += 1
            msg = {"type": "stats", **self.stats()}
        self.broadcast(msg)


class WsClient:
    """One WebSocket connection: server frames out, client frames read for close and ping."""

    def __init__(self) -> None:
        self.out: queue.Queue[bytes | None] = queue.Queue()
        self.closed = False

    @staticmethod
    def frame(opcode: int, payload: bytes) -> bytes:
        n = len(payload)
        if n < 126:
            head = struct.pack("!BB", 0x80 | opcode, n)
        elif n < 65536:
            head = struct.pack("!BBH", 0x80 | opcode, 126, n)
        else:
            head = struct.pack("!BBQ", 0x80 | opcode, 127, n)
        return head + payload

    def send_text(self, text: str) -> None:
        if not self.closed:
            self.out.put(self.frame(0x1, text.encode("utf-8")))

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.out.put(None)


def read_frame(rfile: Any) -> tuple[int, bytes] | None:
    """Read one WebSocket frame (masked or not). None at end of stream."""
    head = rfile.read(2)
    if len(head) < 2:
        return None
    b0, b1 = head
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", rfile.read(2))[0]
    elif n == 127:
        n = struct.unpack("!Q", rfile.read(8))[0]
    mask = rfile.read(4) if b1 & 0x80 else b""
    data = rfile.read(n)
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return b0 & 0x0F, data


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MaxCineMock/1"
    api: MockApi  # set on the bound subclass by make_server
    panel_dir: Path
    quiet = False

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        if not self.quiet:
            super().log_message(format, *args)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

    def _drain(self) -> bytes:
        """Read the whole request body first, so an early error never leaves bytes on the socket.

        (On Windows, closing a socket with unread input sends a reset, which can lose the reply.)
        """
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    @staticmethod
    def _parse(raw: bytes) -> Any:
        if not raw:
            raise _invalid("body: Field required")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise _invalid(f"body: JSON decode error ({e.msg})") from e

    def _dispatch(self) -> None:
        path = unquote(urlsplit(self.path).path)
        raw = b"" if path == "/api/events" else self._drain()
        try:
            if path.startswith("/api/"):
                if path == "/api/events" and self.command == "GET":
                    return self._websocket()
                write = self.command in ("POST", "PUT", "PATCH", "DELETE")
                origin = self.headers.get("Origin")
                if write and origin is not None and origin != f"http://{self.headers.get('Host')}":
                    raise ApiError(403, "forbidden_origin", f"origin {origin!r} is not the panel's")
                body = (
                    self._parse(raw)
                    if self.command in ("PUT", "PATCH")
                    or (self.command == "POST" and path in ("/api/mode", "/api/presets"))
                    else None
                )
                with self.api.lock:
                    self.api.log.append((self.command, path, copy.deepcopy(body)))
                status, result = self._route(path, body)
                return self._json(status, result)
            if self.command not in ("GET", "HEAD"):
                raise ApiError(405, "method_not_allowed", f"{self.command} is not allowed here")
            return self._static(path)
        except ApiError as e:
            return self._json(e.status, {"error": e.error, "detail": e.detail})

    def _route(self, path: str, body: Any) -> tuple[int, Any]:
        api, m = self.api, self.command
        if path == "/api/state" and m == "GET":
            return 200, api.state()
        if path == "/api/displays" and m == "GET":
            return 200, copy.deepcopy(api.displays)
        if path == "/api/config/display_roles" and m == "PUT":
            return 200, api.put_roles(body)
        if path == "/api/config" and m == "PATCH":
            return 200, api.patch_config(body)
        if path == "/api/room-profile":
            if m == "GET":
                return 200, copy.deepcopy(api.profile)
            if m == "PATCH":
                return 200, api.patch_profile(body)
            if m == "PUT":
                return 200, api.put_profile(body)
        if path == "/api/mode" and m == "POST":
            return 200, api.set_mode(body)
        if path == "/api/presets":
            if m == "GET":
                return 200, sorted(api.presets)
            if m == "POST":
                return 201, api.save_preset(body)
        if path.startswith("/api/presets/"):
            rest = path[len("/api/presets/") :]
            if rest.endswith("/apply") and m == "POST":
                return 200, api.apply_preset(rest[: -len("/apply")])
            if m == "DELETE" and "/" not in rest:
                return 200, api.delete_preset(rest)
        raise ApiError(404, "not_found", f"no route for {m} {path}")

    def _static(self, path: str) -> None:
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        root = self.panel_dir.resolve()
        target = (root / rel).resolve()
        if root not in target.parents or not target.is_file():
            raise ApiError(404, "not_found", f"no file {path}")
        ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    def _websocket(self) -> None:
        key = self.headers.get("Sec-WebSocket-Key")
        if self.headers.get("Upgrade", "").lower() != "websocket" or not key:
            raise ApiError(426, "upgrade_required", "connect with a WebSocket")
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        client = WsClient()
        client.send_text(json.dumps({"type": "state", **self.api.state()}))
        with self.api.lock:
            self.api.clients.add(client)

        def reader() -> None:
            try:
                while not client.closed:
                    fr = read_frame(self.rfile)
                    if fr is None or fr[0] == 0x8:
                        break
                    if fr[0] == 0x9:
                        client.out.put(WsClient.frame(0xA, fr[1]))
            except (OSError, ValueError, struct.error):
                pass
            client.close()

        threading.Thread(target=reader, daemon=True).start()
        try:
            while True:
                data = client.out.get()
                if data is None:
                    break
                self.connection.sendall(data)
        except OSError:
            pass
        finally:
            client.closed = True
            with self.api.lock:
                self.api.clients.discard(client)
            try:
                self.connection.sendall(WsClient.frame(0x8, b""))
            except OSError:
                pass

    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = _dispatch


class MockServer(ThreadingHTTPServer):
    daemon_threads = True
    api: MockApi

    def start_ticker(self) -> None:
        self._stop_ticker = threading.Event()

        def run() -> None:
            while not self._stop_ticker.wait(0.5):
                self.api.tick()

        threading.Thread(target=run, daemon=True).start()

    def close(self) -> None:
        """Stop serving, drop every WebSocket and free the port."""
        self._stop_ticker.set()
        for c in list(self.api.clients):
            c.close()
        self.shutdown()
        self.server_close()


def make_server(
    host: str = "127.0.0.1",
    port: int = 8770,
    *,
    with_layers: bool = False,
    mode_unavailable: bool = False,
    panel_dir: Path = PANEL_DIR,
    quiet: bool = False,
) -> MockServer:
    """Build a mock server; call serve_forever() on it. Port 0 picks a free port (server.server_port)."""
    api = MockApi(with_layers=with_layers, mode_unavailable=mode_unavailable)
    handler = type("BoundHandler", (Handler,), {"api": api, "panel_dir": Path(panel_dir), "quiet": quiet})
    server = MockServer((host, port), handler)
    server.api = api
    server.start_ticker()
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Mock of the Max Cine control API (MC-6.1), serving the panel.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--with-layers", action="store_true", help="admit config.layers (a later slice)")
    p.add_argument("--mode-unavailable", action="store_true", help="answer 503 to live and calibrate")
    p.add_argument("--quiet", action="store_true", help="do not log each request")
    args = p.parse_args(argv)
    server = make_server(
        args.host,
        args.port,
        with_layers=args.with_layers,
        mode_unavailable=args.mode_unavailable,
        quiet=args.quiet,
    )
    print(f"Max Cine panel mock on http://{args.host}:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
