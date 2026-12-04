"""The projector window and the frame loop.

The window is borderless and covers the chosen monitor exactly. It never asks for exclusive
full-screen, so it never changes a display mode. The render target is the room profile's
`projector_resolution`; present stretches the final frame to the monitor's native mode.
"""

from __future__ import annotations

import ctypes
import re
import sys
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import glfw
import moderngl

from maxcine.render.core import geometry
from maxcine.render.core.glutil import FullscreenPass, plain_state
from maxcine.render.core.layer import Layer
from maxcine.render.core.overlay import FrameTimeOverlay
from maxcine.render.core.pipeline import GLPipeline, profile_tv_quad
from maxcine.render.core.spout import SpoutSender
from maxcine.render.core.stages import Stage
from maxcine.render.core.stats import FrameStats

PRESENT_FS = """
#version 330
uniform sampler2D u_src;
uniform int u_flip;  // 1: rotate 180 degrees, for a projector mounted upside down
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec2 uv = u_flip == 1 ? vec2(1.0) - v_uv : v_uv;
    f_color = vec4(texture(u_src, uv).rgb, 1.0);
}
"""

_DPI_AWARENESS_PER_MONITOR_V2 = -4
_RECT = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*$")


class MonitorError(LookupError):
    """The monitor selector matched no monitor, or more than one."""


@dataclass(frozen=True)
class MonitorInfo:
    index: int
    name: str  # glfw name, e.g. "Generic PnP Monitor" (often not unique)
    adapter: str  # Windows device name from glfw, e.g. \\.\DISPLAY2
    x: int
    y: int
    width: int
    height: int
    refresh_hz: float
    handle: Any = None

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def describe(self) -> str:
        return f"[{self.index}] {self.adapter or '?'} {self.name!r} at {self.rect} {self.refresh_hz:g} Hz"


def set_dpi_awareness() -> bool:
    """Make the process per-monitor-v2 DPI aware, so positions and sizes are physical pixels.

    Call it before any window exists. A second call is harmless. Returns False off Windows.
    """
    if sys.platform != "win32":
        return False
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(_DPI_AWARENESS_PER_MONITOR_V2)):
            return True
        return bool(
            ctypes.windll.user32.AreDpiAwarenessContextsEqual(
                ctypes.windll.user32.GetThreadDpiAwarenessContext(),
                ctypes.c_void_p(_DPI_AWARENESS_PER_MONITOR_V2),
            )
        )
    except (AttributeError, OSError):
        try:
            return ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0
        except (AttributeError, OSError):
            return False


def list_monitors() -> list[MonitorInfo]:
    """The monitors glfw sees (glfw must be initialised)."""
    out = []
    for i, handle in enumerate(glfw.get_monitors()):
        mode = glfw.get_video_mode(handle)
        x, y = glfw.get_monitor_pos(handle)
        name = glfw.get_monitor_name(handle)
        adapter = glfw.get_win32_adapter(handle) if sys.platform == "win32" else ""
        out.append(
            MonitorInfo(
                index=i,
                name=name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name or ""),
                adapter=adapter or "",
                x=x,
                y=y,
                width=mode.size.width,
                height=mode.size.height,
                refresh_hz=float(mode.refresh_rate),
                handle=handle,
            )
        )
    return out


def _norm_device(name: str) -> str:
    """DISPLAY2 from the device name, tolerant of the backslashes a shell may add or eat."""
    return re.sub(r"^[\\/.]+", "", name.strip()).upper()


def select_monitor(selector: Any, monitors: Sequence[MonitorInfo]) -> MonitorInfo:
    """Find the monitor a selector names.

    A selector is one of:
    - an int, or a string of digits: the glfw monitor index;
    - a Windows device name such as \\\\.\\DISPLAY2 (or just DISPLAY2);
    - (x, y, width, height), or the string "x,y,w,h": the desktop rectangle in physical pixels;
    - an object with `device_name` (and optionally `bounds`), such as `maxcine.displays.Output`;
    - a glfw monitor name. It must match exactly one monitor: names are often all the same.
    """

    def fail(why: str) -> MonitorError:
        listing = "; ".join(m.describe() for m in monitors) or "none"
        return MonitorError(f"{why}. Monitors: {listing}")

    def by_rect(rect: Sequence[int]) -> MonitorInfo:
        want = tuple(int(v) for v in rect)
        hits = [m for m in monitors if m.rect == want]
        if not hits:
            raise fail(f"no single monitor has the rectangle {want}")
        # Mirrored ("Duplicate") displays share one desktop rectangle, so every hit is the same
        # surface: a window there shows on all of them. Take the first.
        return hits[0]

    def by_device(name: str) -> MonitorInfo | None:
        hits = [m for m in monitors if m.adapter and _norm_device(m.adapter) == _norm_device(name)]
        return hits[0] if len(hits) == 1 else None

    if isinstance(selector, bool):
        raise fail(f"bad monitor selector {selector!r}")
    if isinstance(selector, int):
        if 0 <= selector < len(monitors):
            return monitors[selector]
        raise fail(f"no monitor with index {selector}")
    device_name = getattr(selector, "device_name", None)
    if isinstance(device_name, str):
        hit = by_device(device_name)
        if hit is not None:
            return hit
        bounds = getattr(selector, "bounds", None)
        if bounds is not None:
            return by_rect(bounds)
        raise fail(f"no monitor has the device name {device_name!r}")
    if isinstance(selector, Sequence) and not isinstance(selector, str) and len(selector) == 4:
        return by_rect(selector)
    if isinstance(selector, str):
        text = selector.strip()
        if text.isdigit():
            return select_monitor(int(text), monitors)
        rect = _RECT.match(text)
        if rect:
            return by_rect([int(g) for g in rect.groups()])
        hit = by_device(text)
        if hit is not None:
            return hit
        named = [m for m in monitors if m.name.lower() == text.lower()]
        if len(named) == 1:
            return named[0]
        if len(named) > 1:
            raise fail(f"the name {text!r} matches {len(named)} monitors; use a device name or an index")
        raise fail(f"no monitor matches {text!r}")
    raise fail(f"bad monitor selector {selector!r}")


def default_room_profile(width: int = 1280, height: int = 720) -> dict[str, Any]:
    """A stand-in room profile: no warp, and a TV of 40% size in the centre."""
    tw, th = 0.4 * width, 0.4 * height
    x0, y0 = (width - tw) / 2, (height - th) / 2
    return {
        "projector_resolution": {"width": width, "height": height},
        "tv_quad": [[x0, y0], [x0 + tw, y0], [x0 + tw, y0 + th], [x0, y0 + th]],
        "wall_warp_quad": geometry.rect_quad(width, height).tolist(),
        "mask": {"dilation_px": 6, "feather_px": 24},
    }


def output_flip(profile: dict[str, Any]) -> bool:
    """True when the room profile asks for the output rotated 180 degrees (projector upside down)."""
    deg = int(profile.get("output_rotation_deg", 0) or 0)
    if deg not in (0, 180):
        raise ValueError(f"output_rotation_deg must be 0 or 180, not {deg}")
    return deg == 180


class Presenter:
    """Stretches the final frame onto a framebuffer. It only resamples: it adds no content."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self._pass = FullscreenPass(ctx, PRESENT_FS)
        self.flip = False  # rotate the presented frame 180 degrees (room profile output_rotation_deg)

    def present(self, texture: moderngl.Texture, target: moderngl.Framebuffer, size: tuple[int, int]) -> None:
        target.use()
        self.ctx.viewport = (0, 0, size[0], size[1])
        plain_state(self.ctx)
        texture.use(0)
        self._pass.set("u_flip", 1 if self.flip else 0)
        self._pass.draw()

    def release(self) -> None:
        self._pass.release()


class Renderer:
    """A borderless full-screen window on one monitor, running the fixed pipeline every vsync.

    Threads. The thread that creates the Renderer owns the window and, during `run()`, only pumps
    its events. A render thread owns the GL context and does everything else, in this order each
    frame: queued GL calls, the input callbacks (on_key, on_mouse_button, on_cursor), on_frame, the
    pipeline, present, swap. So all user code runs on one thread with the GL context current, and a
    slow window message (activation, IME, accessibility) never delays a frame.

    Calls that touch GL (add_layer, set_overlay, set_stats_overlay, set_final_stage, enable_spout,
    disable_spout, set_room_profile) made from another thread during `run()` are queued and applied
    at the start of the next frame. Outside `run()` they apply at once.
    """

    def __init__(
        self,
        monitor: Any,
        room_profile: dict[str, Any],
        *,
        vsync: bool = True,
        require_gpu: str | None = None,
        warmup_s: float = 1.0,
        gpu_timing: bool = True,
        title: str = "Max Cine projector",
    ):
        set_dpi_awareness()
        if not glfw.init():
            raise RuntimeError("glfw could not initialise")
        self._window = None
        try:
            self.monitor = select_monitor(monitor, list_monitors())
            self.refresh_hz = float(getattr(monitor, "refresh_hz", 0) or self.monitor.refresh_hz or 60.0)
            self._window = self._open_window(title, vsync)
            self.ctx = moderngl.create_context(require=330)
            info = self.ctx.info
            self.gl_info = {
                k: str(info.get(f"GL_{k.upper()}", "")) for k in ("renderer", "vendor", "version")
            }
            gpu = f"{self.gl_info['vendor']} {self.gl_info['renderer']}"
            if require_gpu and require_gpu.lower() not in gpu.lower():
                raise RuntimeError(f"GL runs on {gpu!r}, not on a {require_gpu!r} GPU")
            self.pipeline = GLPipeline(self.ctx, room_profile)
        except BaseException:
            self._teardown_window()
            raise
        self.presenter = Presenter(self.ctx)
        self.warmup_s = warmup_s
        self.gpu_timing = gpu_timing
        self._vsync = vsync
        self._queries = [self.ctx.query(time=True) for _ in range(3)] if gpu_timing else []
        self._inputs: dict[str, Any] = {}
        self._apply_profile_inputs(room_profile)
        self._key_cbs: list[Callable] = []
        self._button_cbs: list[Callable] = []
        self._cursor_cbs: list[Callable] = []
        self._stats: FrameStats | None = None
        self._spout: SpoutSender | None = None
        self._owner = threading.get_ident()
        self._render_thread: int | None = None
        self._running = False
        self._ops: deque[Callable[[], None]] = deque()
        self._events: deque[tuple] = deque()
        self._stop = threading.Event()
        self._done = threading.Event()
        self._error: BaseException | None = None
        self._win_size = tuple(glfw.get_window_size(self._window))
        self._fb_size = tuple(glfw.get_framebuffer_size(self._window))
        glfw.set_key_callback(self._window, self._glfw_key)
        glfw.set_mouse_button_callback(self._window, self._glfw_button)
        glfw.set_cursor_pos_callback(self._window, self._glfw_cursor)

    # --- window ----------------------------------------------------------------------------------

    def _open_window(self, title: str, vsync: bool):
        m = self.monitor
        hints = {
            glfw.CONTEXT_VERSION_MAJOR: 3,
            glfw.CONTEXT_VERSION_MINOR: 3,
            glfw.OPENGL_PROFILE: glfw.OPENGL_CORE_PROFILE,
            glfw.OPENGL_FORWARD_COMPAT: True,
            glfw.DECORATED: False,
            glfw.FLOATING: True,
            glfw.RESIZABLE: False,
            glfw.AUTO_ICONIFY: False,
            glfw.FOCUSED: False,
            glfw.FOCUS_ON_SHOW: False,
            glfw.VISIBLE: False,
            glfw.SCALE_TO_MONITOR: False,
            glfw.DOUBLEBUFFER: True,
        }
        glfw.default_window_hints()
        for hint, value in hints.items():
            glfw.window_hint(hint, value)
        # No monitor argument: exclusive full-screen could change the display mode.
        window = glfw.create_window(m.width, m.height, title, None, None)
        if not window:
            raise RuntimeError("glfw could not create the window (no OpenGL 3.3?)")
        glfw.set_window_pos(window, m.x, m.y)
        glfw.set_window_size(window, m.width, m.height)
        glfw.show_window(window)
        glfw.make_context_current(window)
        glfw.swap_interval(1 if vsync else 0)
        fb = glfw.get_framebuffer_size(window)
        if tuple(fb) != (m.width, m.height):
            warnings.warn(
                f"framebuffer is {fb}, monitor is {(m.width, m.height)}: is DPI awareness off?", stacklevel=3
            )
        return window

    def _teardown_window(self) -> None:
        if self._window is not None:
            glfw.destroy_window(self._window)
            self._window = None
        glfw.terminate()

    @property
    def output_size(self) -> tuple[int, int]:
        """Output space: projector pixels (the room profile's projector_resolution)."""
        return self.pipeline.output_size

    @property
    def render_size(self) -> tuple[int, int]:
        """The render target (wall space), where the layers draw."""
        return self.pipeline.render_size

    @property
    def framebuffer_size(self) -> tuple[int, int]:
        """The window's framebuffer: the monitor's native mode, in pixels."""
        return self._fb_size

    # --- pipeline --------------------------------------------------------------------------------

    def _gl(self, fn: Callable[[], None]) -> None:
        """Run a GL-touching call now if this thread may, else queue it for the next frame."""
        if self._running and threading.get_ident() != self._render_thread:
            self._ops.append(fn)
        else:
            fn()

    def _run_ops(self) -> None:
        while self._ops:
            self._ops.popleft()()

    def add_layer(self, layer: Layer) -> None:
        self._gl(lambda: self.pipeline.add_layer(layer))

    def set_input(self, key: str, value: Any) -> None:
        self._inputs[key] = value

    def set_room_profile(self, profile: dict[str, Any]) -> None:
        """Check the profile now (raises if it is unusable); apply the warp and mask on the next frame."""
        res = profile["projector_resolution"]
        if (int(res["width"]), int(res["height"])) != self.render_size:
            raise ValueError(
                f"projector_resolution {res} differs from {self.render_size}; restart the renderer"
            )
        geometry.edge_planes(
            geometry.dilate_quad(profile_tv_quad(profile), float(profile["mask"]["dilation_px"]))
        )
        geometry.homography(geometry.rect_quad(*self.render_size), profile["wall_warp_quad"])
        output_flip(profile)
        self._ops.append(lambda: self._apply_profile(profile))
        if not self._running:
            self._run_ops()

    def _apply_profile(self, profile: dict[str, Any]) -> None:
        self.pipeline.set_room_profile(profile)
        self._flip = output_flip(profile)
        self.presenter.flip = self._flip
        self._apply_profile_inputs(profile)

    def _apply_profile_inputs(self, profile: dict[str, Any]) -> None:
        self._inputs.update(
            tv_quad_out=self.pipeline.tv_quad_out,
            tv_quad_wall=self.pipeline.tv_quad_wall,
            render_size=self.render_size,
            output_size=self.output_size,
            room_profile=profile,
        )

    def set_overlay(self, layer: Layer | None) -> None:
        """An overlay drawn in output space at `output_size`, after the mask, before the final slot."""
        self._gl(lambda: self.pipeline.set_overlay(layer))

    def set_stats_overlay(self, enabled: bool) -> None:
        """Show or hide the built-in frame-time overlay (also in the overlay slot)."""
        self._gl(
            lambda: self.pipeline.set_stats_overlay(
                FrameTimeOverlay(lambda: self._stats) if enabled else None
            )
        )

    def set_final_stage(self, stage: Stage) -> None:
        """Fill the final-stage slot (default: pass-through). It always runs last."""
        self._gl(lambda: self.pipeline.set_final_stage(stage))

    @property
    def intensity(self) -> float:
        return self.pipeline.intensity

    @intensity.setter
    def intensity(self, value: float) -> None:
        self.pipeline.intensity = value

    def enable_spout(self, name: str = "maxcine") -> None:
        """Send every final frame to Spout receivers under this name (debugging)."""

        def enable() -> None:
            self._disable_spout_now()
            self._spout = SpoutSender(name)

        self._gl(enable)

    def disable_spout(self) -> None:
        self._gl(self._disable_spout_now)

    def _disable_spout_now(self) -> None:
        if self._spout is not None:
            self._spout.release()
            self._spout = None

    @property
    def stats(self) -> FrameStats | None:
        """The live stats of the current or last run."""
        return self._stats

    # --- input -----------------------------------------------------------------------------------
    # glfw calls these on the window thread; they only queue. The render thread calls the user's
    # callbacks at the top of each frame.

    def on_key(self, cb: Callable[[int, int, int], None]) -> None:
        """cb(key, action, mods), glfw codes. Escape always closes the window."""
        self._key_cbs.append(cb)

    def on_mouse_button(self, cb: Callable[[int, int, float, float], None]) -> None:
        """cb(button, action, x_out, y_out), the cursor in output pixels."""
        self._button_cbs.append(cb)

    def on_cursor(self, cb: Callable[[float, float], None]) -> None:
        """cb(x_out, y_out), in output pixels."""
        self._cursor_cbs.append(cb)

    def _to_output(self, x: float, y: float) -> tuple[float, float]:
        w, h = self._win_size
        ow, oh = self.output_size
        xo, yo = x * ow / max(w, 1), y * oh / max(h, 1)
        if getattr(self, "_flip", False):  # the window shows the frame rotated 180 degrees
            xo, yo = ow - xo, oh - yo
        return (xo, yo)

    def _glfw_key(self, window, key, scancode, action, mods) -> None:
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(window, True)
        self._events.append((self._key_cbs, (key, action, mods)))

    def _glfw_button(self, window, button, action, mods) -> None:
        x, y = self._to_output(*glfw.get_cursor_pos(window))
        self._events.append((self._button_cbs, (button, action, x, y)))

    def _glfw_cursor(self, window, x, y) -> None:
        self._events.append((self._cursor_cbs, self._to_output(x, y)))

    def _dispatch_events(self) -> None:
        while self._events:
            callbacks, args = self._events.popleft()
            for cb in callbacks:
                cb(*args)

    # --- loop ------------------------------------------------------------------------------------

    def stop(self) -> None:
        """Ask the running loop to exit after the current frame. Safe from any thread."""
        self._stop.set()
        if self._running:
            glfw.post_empty_event()

    def run(
        self, seconds: float | None = None, on_frame: Callable[[float, float], bool | None] | None = None
    ) -> dict:
        """Render until the window closes, `seconds` pass, `stop()` is called, or on_frame returns
        False. Returns the frame stats summary. Call it on the thread that created the Renderer.

        on_frame(t, dt) runs on the render thread before each render; t is seconds since this run
        started. If it returns exactly False, that frame is still rendered and presented, then the
        loop ends. An exception in on_frame, a callback or a layer stops the loop and is re-raised.
        """
        if threading.get_ident() != self._owner:
            raise RuntimeError("Renderer.run() must be called on the thread that created the Renderer")
        if self._running:
            raise RuntimeError("Renderer.run() is already running")
        self._stop.clear()
        self._done.clear()
        self._error = None
        self._stats = FrameStats(self.refresh_hz, warmup_s=self.warmup_s)
        self._run_ops()
        glfw.make_context_current(None)
        self._running = True
        worker = threading.Thread(
            target=self._render_thread_main, args=(seconds, on_frame), name="maxcine-render", daemon=True
        )
        worker.start()
        try:
            while not self._done.is_set():
                glfw.wait_events_timeout(0.1)
                if glfw.window_should_close(self._window):
                    self._stop.set()
        finally:
            self._stop.set()
            worker.join()
            self._running = False
            self._render_thread = None
            glfw.make_context_current(self._window)
            self._run_ops()
        if self._error is not None:
            err, self._error = self._error, None
            raise err
        return self._stats.summary()

    def _render_thread_main(self, seconds: float | None, on_frame) -> None:
        try:
            self._render_thread = threading.get_ident()
            glfw.make_context_current(self._window)
            glfw.swap_interval(1 if self._vsync else 0)
            self._frame_loop(seconds, on_frame)
            # Deliver input that arrived as the loop ended, such as the Escape press that closed it.
            self._dispatch_events()
        except BaseException as err:  # re-raised by run() on the window thread
            self._error = err
        finally:
            try:
                glfw.make_context_current(None)
            finally:
                self._done.set()
                glfw.post_empty_event()

    def _frame_loop(self, seconds: float | None, on_frame) -> None:
        stats, ctx, window = self._stats, self.ctx, self._window
        queries, fb_size = self._queries, self._fb_size
        clock = time.perf_counter
        start = prev = clock()
        frame = 0
        last_frame = False
        while not last_frame and not self._stop.is_set():
            top = clock()
            t = top - start
            if seconds is not None and t >= seconds:
                break
            dt, prev = top - prev, top
            self._run_ops()
            self._dispatch_events()
            if on_frame is not None and on_frame(t, dt) is False:
                last_frame = True
            if queries:
                with queries[frame % 3]:
                    self._draw(ctx, t, dt, fb_size)
            else:
                self._draw(ctx, t, dt, fb_size)
            cpu_ms = (clock() - top) * 1000.0
            glfw.swap_buffers(window)
            index = stats.record(clock(), cpu_ms)
            if queries and frame >= 2:
                stats.set_gpu_ms(index - 2, queries[(frame - 2) % 3].elapsed / 1e6)
            frame += 1

    def _draw(self, ctx: moderngl.Context, t: float, dt: float, fb_size: tuple[int, int]) -> None:
        frame = self.pipeline.render(self._inputs, t, dt)
        if self._spout is not None:
            self._spout.send(ctx, frame)
        self.presenter.present(frame, ctx.screen, fb_size)

    def close(self) -> None:
        """Release GL objects and the window. Call it on the creating thread, outside run()."""
        if self._window is None:
            return
        if self._running:
            raise RuntimeError("stop the run before closing the Renderer")
        try:
            self._disable_spout_now()
            self.presenter.release()
            self.pipeline.release()
            self._queries = []  # moderngl queries have no release; the context frees them
        finally:
            self._teardown_window()

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
