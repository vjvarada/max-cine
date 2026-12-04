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


class _Pipeline:
    """The real pieces the live thread needs, imported lazily. Tests pass a fake with the same names."""

    def __init__(self) -> None:
        from maxcine.app.pipeline import WallLight
        from maxcine.calib.manual import PlacementEditor
        from maxcine.capture import CaptureConfig, open_capture
        from maxcine.render.core import Renderer

        self.Renderer, self.WallLight, self.PlacementEditor = Renderer, WallLight, PlacementEditor
        self.CaptureConfig, self.open_capture = CaptureConfig, open_capture


class LiveBackend:
    """Real pipeline: capture -> glow and edge extension -> renderer on the projector. Imports are lazy.

    Threads. One "render" thread creates the Renderer, owns its window and pumps its events, and calls
    `renderer.run()`, so the Renderer's own render thread owns GL. Commands from request threads go
    through the queue and are applied in `on_frame`, on the Renderer's render thread. `live` wires
    capture and layers through `pipeline.WallLight`; `calibrate` shows the placement overlay with
    no capture. Missing modules give BackendUnavailable (HTTP 503).
    """

    MISSING = "live pipeline not available"
    JOIN_S = 10.0

    def __init__(self, get_config: Callable[[], dict[str, Any]] | None = None,
                 get_room_profile: Callable[[], dict[str, Any]] | None = None,
                 *, loader: Callable[[], Any] = _Pipeline) -> None:  # fmt: skip
        self._get_config = get_config
        self._get_profile = get_room_profile
        self._loader = loader
        self._queue = _CommandQueue()
        self.mode = "idle"
        self._renderer: Any = None
        self._capture: Any = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._dropped = 0
        self._frame_ms: list[float] = []
        self._stopping = threading.Event()
        self.last_error: str | None = None

    def bind(self, get_config: Callable[[], dict[str, Any]], get_room_profile: Callable[[], dict[str, Any]]):
        """Give the backend the store's accessors (called by `create_app`)."""
        self._get_config, self._get_profile = get_config, get_room_profile

    # --- control surface ----------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            if mode == self.mode and (running or mode == "idle"):
                return
            self._teardown()
            self.mode = "idle"
            if mode != "idle":
                self._start(mode)
                self.mode = mode

    def submit(self, command: str, payload: Any = None) -> None:
        self._queue.put(command, payload)

    def stats(self) -> dict[str, float]:
        cap: Any = {}
        if self._capture is not None:
            try:
                cap = self._capture.stats()
            except Exception:  # noqa: BLE001
                cap = {}
        times = sorted(self._frame_ms[-120:])
        p99 = times[min(len(times) - 1, int(len(times) * 0.99))] if times else 0.0
        fps = 1000.0 / (sum(times) / len(times)) if times and sum(times) else 0.0
        return {
            "render_fps": round(fps, 1) if self.mode != "idle" else 0.0,
            "capture_fps": float(cap.get("fps_recent") or 0.0) if isinstance(cap, dict) else 0.0,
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
            pipe = self._loader()
        except ImportError as exc:
            raise BackendUnavailable(f"{self.MISSING} ({exc})") from exc
        if self._get_config is None or self._get_profile is None:
            raise BackendUnavailable("live backend is not bound to the state store")
        from maxcine.displays import DisplayError, resolve_role

        config, profile = self._get_config(), self._get_profile()
        try:
            projector = resolve_role(config, "projector")
            tv = resolve_role(config, "tv")
        except DisplayError as exc:
            raise BackendUnavailable(str(exc)) from exc
        ready = threading.Event()
        failure: list[BaseException] = []
        self._stopping = stopping = threading.Event()
        self._frame_ms.clear()
        self.last_error = None

        def run() -> None:
            renderer = capture = None
            try:
                try:
                    if mode == "live":
                        capture = pipe.open_capture(pipe.CaptureConfig(device=tv.device_name))
                    renderer = pipe.Renderer(projector, profile, vsync=True)
                    wall = editor = None
                    if mode == "live":
                        wall = pipe.WallLight(renderer, config, capture)
                    else:
                        editor = pipe.PlacementEditor(renderer, profile)
                        editor.attach()
                except BaseException as exc:  # noqa: BLE001  report to the caller, then stop the thread
                    failure.append(exc)
                    return
                finally:
                    self._capture = capture
                    if not failure:
                        self._renderer = renderer
                    ready.set()

                last = time.perf_counter()

                def apply(command: str, payload: Any) -> None:
                    try:
                        if command == "set_room_profile":
                            if editor is not None:  # keep the editor's working copy in step
                                editor._load(payload)
                                editor.version += 1
                            renderer.set_room_profile(payload)
                        elif command == "set_config" and wall is not None:
                            wall.apply_config(payload)
                    except Exception as exc:  # noqa: BLE001  a bad command must not stop the wall
                        self.last_error = f"{command}: {exc}"

                def on_frame(t: float, dt: float) -> bool | None:
                    nonlocal last
                    now = time.perf_counter()
                    self._frame_ms.append((now - last) * 1000)
                    del self._frame_ms[:-240]
                    last = now
                    self._queue.drain(apply)
                    if wall is not None:
                        wall.on_frame(t, dt)
                    if stopping.is_set() or (editor is not None and editor.done):
                        return False
                    return None

                try:
                    renderer.run(on_frame=on_frame)
                except BaseException as exc:  # noqa: BLE001
                    self.last_error = f"render loop: {exc}"
            finally:
                if capture is not None:
                    try:
                        capture.stop()
                    except Exception:  # noqa: BLE001
                        pass
                if renderer is not None:
                    try:
                        renderer.close()  # on the creating thread, outside run()
                    except Exception:  # noqa: BLE001
                        pass
                self._renderer = None
                if not stopping.is_set():
                    self.mode = "idle"  # the window was closed (Esc) or the loop failed
                ready.set()

        self._thread = threading.Thread(target=run, name="maxcine-live", daemon=True)
        self._thread.start()
        ready.wait(timeout=30)
        if failure:
            self._thread.join(timeout=self.JOIN_S)
            self._thread = None
            raise BackendUnavailable(f"live pipeline failed to start: {failure[0]}") from failure[0]

    def _teardown(self) -> None:
        self._stopping.set()
        renderer = self._renderer
        if renderer is not None:
            try:
                renderer.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._thread is not None:
            self._thread.join(timeout=self.JOIN_S)
        self._renderer = self._capture = self._thread = None
