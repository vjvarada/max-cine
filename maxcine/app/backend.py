"""AppBackend: what the control server drives. MockBackend for dev and tests, LiveBackend for the app.

Commands from request threads go through a thread-safe queue. The render thread drains it in
`on_frame`, so the renderer is only ever touched from its own thread.
"""

from __future__ import annotations

import dataclasses
import queue
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from maxcine.context.now_playing import NowPlaying
from maxcine.displays import Output

MODES = ("idle", "live", "calibrate")
STAT_KEYS = ("render_fps", "capture_fps", "frame_ms_p99", "dropped")


class BackendUnavailable(RuntimeError):
    """The pipeline the request needs is not available (HTTP 503)."""


@runtime_checkable
class AppBackend(Protocol):
    def set_mode(self, mode: str) -> None:
        """Switch mode. Raises BackendUnavailable when the pipeline cannot start."""

    def submit(self, command: str, payload: Any = None) -> None:
        """Queue a command (`set_config`, `set_room_profile`) for the render thread. Never blocks."""

    def stats(self) -> dict[str, float]: ...

    def now_playing(self) -> NowPlaying | None: ...

    def displays(self) -> list[Output]: ...

    def close(self) -> None: ...


def output_to_json(o: Output) -> dict[str, Any]:
    x, y, w, h = o.bounds
    nw, nh = o.native_resolution
    return {
        "device_name": o.device_name,
        "edid_name": o.edid_name,
        "manufacturer": o.manufacturer,
        "connector": o.connector,
        "adapter_name": o.adapter_name,
        "bounds": {"x": x, "y": y, "w": w, "h": h},
        "native": {"w": nw, "h": nh, "hz": o.refresh_hz},
        "rotation": o.rotation,
        "dpi_scale": o.dpi_scale,
        "role_hint": o.role_hint,
    }


def now_playing_to_json(n: NowPlaying | None) -> dict[str, Any] | None:
    return None if n is None else dataclasses.asdict(n)


class _CommandQueue:
    def __init__(self) -> None:
        self._q: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()

    def put(self, command: str, payload: Any) -> None:
        self._q.put((command, payload))

    def drain(self, handler: Callable[[str, Any], None]) -> int:
        n = 0
        while True:
            try:
                command, payload = self._q.get_nowait()
            except queue.Empty:
                return n
            handler(command, payload)
            n += 1


def _stand_in_outputs() -> list[Output]:
    return [
        Output("\\\\.\\DISPLAY1", "Mock TV", "MCK", "internal", "0:1", "Mock GPU", (0, 0, 1920, 1080),
               (1920, 1080), 60.0, 0, 1.0, (0, 0, 1920, 1080)),
        Output("\\\\.\\DISPLAY2", "Mock Projector", "MCK", "hdmi", "0:1", "Mock GPU", (1920, 0, 1280, 720),
               (1280, 720), 60.0, 0, 1.0, (1920, 0, 1280, 720)),
    ]  # fmt: skip


class MockBackend:
    """Fully functional stand-in. A frame thread drains the queue like the renderer's `on_frame`.

    `calls` records `(frame_number, command, payload)` for each command applied. Pass
    `frame_interval=None` to drive frames by hand with `frame()` in a test.
    """

    def __init__(
        self,
        outputs: list[Output] | None = None,
        *,
        frame_interval: float | None = 1 / 60,
        now_playing: NowPlaying | None = None,
    ) -> None:
        self._outputs = outputs if outputs is not None else _stand_in_outputs()
        self._now_playing = now_playing
        self._queue = _CommandQueue()
        self.mode = "idle"
        self.frames = 0
        self.config: dict[str, Any] | None = None
        self.room_profile: dict[str, Any] | None = None
        self.calls: list[tuple[int, str, Any]] = []
        self.applied = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if frame_interval is not None:
            self._thread = threading.Thread(
                target=self._run, args=(frame_interval,), name="mock-frames", daemon=True
            )
            self._thread.start()

    def _run(self, interval: float) -> None:
        while not self._stop.wait(interval):
            self.frame()

    def frame(self) -> None:
        """One frame: drain the command queue on this (the "render") thread."""
        self.frames += 1
        self._queue.drain(self._apply)

    def _apply(self, command: str, payload: Any) -> None:
        with self.applied:
            self.calls.append((self.frames, command, payload))
            if command == "set_room_profile":
                self.set_room_profile(payload)
            elif command == "set_config":
                self.set_config(payload)
            self.applied.notify_all()

    def set_room_profile(self, profile: dict[str, Any]) -> None:
        self.room_profile = profile

    def set_config(self, config: dict[str, Any]) -> None:
        self.config = config

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def submit(self, command: str, payload: Any = None) -> None:
        self._queue.put(command, payload)

    def stats(self) -> dict[str, float]:
        return {"render_fps": 60.0 if self.mode != "idle" else 0.0, "capture_fps": 0.0,
                "frame_ms_p99": 0.0, "dropped": 0}  # fmt: skip

    def now_playing(self) -> NowPlaying | None:
        return self._now_playing

    def displays(self) -> list[Output]:
        return list(self._outputs)

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


class LiveBackend:
    """Real pipeline: capture -> layers -> renderer on the projector. Imports are lazy.

    Written against the pinned contracts of MC-1.5 (renderer), MC-1.6 (capture), MC-1.9 (layers)
    and MC-1.8 (PlacementOverlay). Missing modules give BackendUnavailable (HTTP 503).
    """

    MISSING = "live pipeline not merged yet"

    def __init__(self, get_config: Callable[[], dict[str, Any]] | None = None,
                 get_room_profile: Callable[[], dict[str, Any]] | None = None) -> None:  # fmt: skip
        self._get_config = get_config
        self._get_profile = get_room_profile
        self._queue = _CommandQueue()
        self.mode = "idle"
        self._renderer: Any = None
        self._capture: Any = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._dropped = 0
        self._frame_ms: list[float] = []
        self._config: dict[str, Any] | None = None
        self._profile: dict[str, Any] | None = None

    def bind(self, get_config: Callable[[], dict[str, Any]], get_room_profile: Callable[[], dict[str, Any]]):
        """Give the backend the store's accessors (called by `create_app`)."""
        self._get_config, self._get_profile = get_config, get_room_profile

    # --- control surface ----------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        with self._lock:
            if mode == self.mode:
                return
            if mode == "idle":
                self._teardown()
                self.mode = "idle"
                return
            self._teardown()
            self._start(mode)
            self.mode = mode

    def submit(self, command: str, payload: Any = None) -> None:
        self._queue.put(command, payload)

    def stats(self) -> dict[str, float]:
        cap = self._capture.stats() if self._capture is not None else {}
        times = sorted(self._frame_ms[-120:])
        p99 = times[min(len(times) - 1, int(len(times) * 0.99))] if times else 0.0
        fps = 1000.0 / (sum(times) / len(times)) if times and sum(times) else 0.0
        return {
            "render_fps": round(fps, 1),
            "capture_fps": float(cap.get("fps", 0.0)) if isinstance(cap, dict) else 0.0,
            "frame_ms_p99": round(p99, 2),
            "dropped": self._dropped,
        }

    def now_playing(self) -> NowPlaying | None:
        return None  # wired to the tracker by the app shell when MC-3.2 lands

    def displays(self) -> list[Output]:
        from maxcine.displays import enumerate_outputs

        return enumerate_outputs()

    def close(self) -> None:
        with self._lock:
            self._teardown()
            self.mode = "idle"

    # --- pipeline -----------------------------------------------------------------------------

    def _start(self, mode: str) -> None:
        try:
            from maxcine.capture import CaptureSource
            from maxcine.render.core.renderer import Renderer
            from maxcine.render.layers.edge_extend import EdgeExtendLayer
            from maxcine.render.layers.glow import GlowLayer

            overlay_cls = None
            if mode == "calibrate":
                from maxcine.calib.manual import PlacementOverlay as overlay_cls
        except ImportError as exc:
            raise BackendUnavailable(f"{self.MISSING} ({exc})") from exc
        if self._get_config is None or self._get_profile is None:
            raise BackendUnavailable("live backend is not bound to the state store")
        from maxcine.displays import DisplayError, resolve_role

        self._config, self._profile = self._get_config(), self._get_profile()
        try:
            projector = resolve_role(self._config, "projector")
            tv = resolve_role(self._config, "tv")
        except DisplayError as exc:
            raise BackendUnavailable(str(exc)) from exc
        capture = CaptureSource(tv) if mode == "live" else None
        ready = threading.Event()
        failure: list[BaseException] = []

        def run() -> None:
            try:
                renderer = Renderer(projector, self._profile, vsync=True)
                if mode == "live":
                    renderer.add_layer(GlowLayer())
                    renderer.add_layer(EdgeExtendLayer())
                    capture.start()
                else:
                    renderer.set_overlay(overlay_cls(self._profile))
                self._renderer, self._capture = renderer, capture
            except BaseException as exc:  # noqa: BLE001  report to the caller, then stop the thread
                failure.append(exc)
                ready.set()
                return
            ready.set()
            last = time.perf_counter()

            def on_frame(*_args: Any) -> bool:
                nonlocal last
                now = time.perf_counter()
                self._frame_ms.append((now - last) * 1000)
                del self._frame_ms[:-240]
                last = now
                self._queue.drain(self._apply)
                if capture is not None:
                    frame = capture.latest()
                    if frame is not None:
                        renderer.set_input(frame)
                return not self._stopping

            renderer.run(on_frame=on_frame)

        self._stopping = False
        self._thread = threading.Thread(target=run, name="render", daemon=True)
        self._thread.start()
        ready.wait(timeout=30)
        if failure:
            self._thread = None
            raise BackendUnavailable(f"live pipeline failed to start: {failure[0]}") from failure[0]

    _stopping = False

    def _apply(self, command: str, payload: Any) -> None:
        if command == "set_room_profile" and self._renderer is not None:
            self._renderer.set_room_profile(payload)
        elif command == "set_config":
            self._config = payload  # layers read intensity and delay from here on the next frame

    def _teardown(self) -> None:
        self._stopping = True
        if self._renderer is not None:
            try:
                self._renderer.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._capture is not None:
            try:
                self._capture.stop()
            except Exception:  # noqa: BLE001
                pass
        self._renderer = self._capture = self._thread = None
