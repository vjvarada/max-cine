"""The frame-time overlay: a small panel with the frame-cost graph and the live stats.

It is a `Layer` drawn in output space by the overlay slot, before the final-stage slot. The panel
is drawn in numpy a few times a second and uploaded; each frame only draws one textured quad.
"""

from __future__ import annotations

from typing import Any

import moderngl
import numpy as np

from maxcine.render.core.glutil import GLSL_COORDS, FullscreenPass, RenderTarget, plain_state
from maxcine.render.core.stats import FrameStats

# 5x7 glyphs, one string of 7 rows of 5 bits each. Only what the panel prints.
_GLYPHS = {
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
}
_FONT = {
    ch: np.array([[c == "1" for c in row] for row in rows.split()], dtype=bool)
    for ch, rows in _GLYPHS.items()
}

PANEL_W, PANEL_H = 360, 132
GRAPH_H = 60
SCALE = 2
MARGIN = 8

OVERLAY_FS = (
    """
#version 330
uniform sampler2D u_panel;
uniform vec2 u_size;
uniform vec4 u_rect;  // x, y, w, h in y-down output pixels
out vec4 f_color;
"""
    + GLSL_COORDS
    + """
void main() {
    vec2 p = ydown(gl_FragCoord.xy, u_size);
    vec2 q = (p - u_rect.xy) / u_rect.zw;
    if (q.x < 0.0 || q.y < 0.0 || q.x > 1.0 || q.y > 1.0) { f_color = vec4(0.0); return; }
    f_color = texture(u_panel, vec2(q.x, 1.0 - q.y));
}
"""
)


_SCALED: dict[tuple[str, int], np.ndarray] = {}


def _glyph(ch: str, scale: int) -> np.ndarray:
    key = (ch, scale)
    if key not in _SCALED:
        _SCALED[key] = np.kron(_FONT.get(ch, _FONT[" "]), np.ones((scale, scale), dtype=bool))
    return _SCALED[key]


def draw_text(img: np.ndarray, x: int, y: int, text: str, color, scale: int = SCALE) -> None:
    """Draw text into an H x W x 4 float image (premultiplied), top-left at (x, y)."""
    for ch in text.upper():
        if ch != " ":
            big = _glyph(ch, scale)
            region = img[y : y + big.shape[0], x : x + big.shape[1]]
            region[big[: region.shape[0], : region.shape[1]]] = color
        x += (5 + 1) * scale


def _fmt(v: float | None) -> str:
    return "-" if v is None or np.isnan(v) else f"{v:5.2f}"


class FrameTimeOverlay:
    """Top-left panel: fps, late intervals, frame-time p50/p99 and a bar graph of recent frames."""

    name = "frame_time_overlay"

    def __init__(self, stats_source, budget_ms: float = 8.0, history: int = 170, update_hz: float = 4.0):
        self._stats_source = stats_source  # callable returning the live FrameStats, or None
        self.budget_ms = budget_ms
        self.history = history
        self.update_s = 1.0 / update_hz
        self._last_update = -1e9
        self.ctx: moderngl.Context | None = None

    def setup(self, ctx: moderngl.Context, size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.size = size
        self._target = RenderTarget.create(ctx, size)
        self._panel = ctx.texture((PANEL_W, PANEL_H), 4, dtype="f1")
        self._panel.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._pass = FullscreenPass(ctx, OVERLAY_FS)
        self._pass.set("u_size", (float(size[0]), float(size[1])))
        self._pass.set("u_rect", (float(MARGIN), float(MARGIN), float(PANEL_W), float(PANEL_H)))

    def panel_image(self, stats: FrameStats | None) -> np.ndarray:
        """The panel as an H x W x 4 uint8 premultiplied image, top row first."""
        img = np.zeros((PANEL_H, PANEL_W, 4), dtype=np.float32)
        img[...] = (0.0, 0.0, 0.0, 0.7)
        white = (1.0, 1.0, 1.0, 1.0)
        if stats is not None and stats.count > 2:
            recent = stats.recent_frame_ms(self.history)
            iv = np.diff(np.asarray(stats.swap_times[-self.history :])) * 1000
            fps = 1000.0 / float(np.mean(iv)) if iv.size else 0.0
            p50, p99 = (float(np.percentile(recent, q)) for q in (50, 99))
            draw_text(img, 6, 6, f"FPS {fps:5.1f}  LATE {stats.live_late}", white)
            draw_text(img, 6, 24, f"FRAME P50 {_fmt(p50)} MS", white)
            draw_text(img, 6, 42, f"FRAME P99 {_fmt(p99)} MS", white)
            self._graph(img, recent, stats.period_s * 1000)
        else:
            draw_text(img, 6, 6, "FRAME --", white)
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)

    def _graph(self, img: np.ndarray, recent: np.ndarray, period_ms: float) -> None:
        top, left, bar = PANEL_H - GRAPH_H - 4, 6, 2
        full_ms = max(period_ms, self.budget_ms) * 1.25
        n = min(recent.size, (PANEL_W - 2 * left) // bar)
        values = recent[-n:]
        heights = np.clip(values / full_ms * GRAPH_H, 1, GRAPH_H).astype(int)
        colors = np.where(
            (values > self.budget_ms)[:, None],
            np.array([[1.0, 0.3, 0.2, 1.0]]),
            np.array([[0.2, 0.9, 0.3, 1.0]]),
        )
        heights, colors = np.repeat(heights, bar), np.repeat(colors, bar, axis=0)
        filled = np.arange(GRAPH_H)[:, None] >= (GRAPH_H - heights)[None, :]
        region = img[top : top + GRAPH_H, left : left + n * bar]
        np.copyto(region, colors[None, :, :], where=filled[:, :, None])
        for ms, color in ((self.budget_ms, (1.0, 0.8, 0.1, 1.0)), (period_ms, (0.4, 0.6, 1.0, 1.0))):
            y = top + GRAPH_H - int(min(ms / full_ms, 1.0) * GRAPH_H)
            img[min(y, top + GRAPH_H - 1), left : PANEL_W - left] = color

    def render(self, ctx: moderngl.Context, inputs: dict[str, Any], t: float, dt: float) -> moderngl.Texture:
        if t - self._last_update >= self.update_s or t < self._last_update:
            self._last_update = t
            data = self.panel_image(self._stats_source())
            self._panel.write(np.ascontiguousarray(data[::-1]).tobytes())
        self._target.fbo.use()
        self._target.fbo.clear(0.0, 0.0, 0.0, 0.0)
        plain_state(ctx)
        self._panel.use(0)
        self._pass.draw()
        return self._target.texture

    def release(self) -> None:
        if self.ctx is None:
            return
        self._pass.release()
        self._panel.release()
        self._target.release()
        self.ctx = None
