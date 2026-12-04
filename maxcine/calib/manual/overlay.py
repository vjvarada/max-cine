"""The editor's overlay Layer: TV outline, handles, wall outline, optional grid and a text HUD.

Drawn at output size in OUTPUT space (the renderer composites it after the mask). The picture is made in
numpy as premultiplied RGBA (`render_rgba`) and uploaded as a texture by `render`.
"""

from __future__ import annotations

import numpy as np

from .font import draw_text, text_size

TV_COLOR = (255, 60, 60, 255)
WALL_COLOR = (60, 200, 255, 255)
GRID_COLOR = (120, 120, 120, 255)
HANDLE_COLOR = (255, 255, 0, 255)
SELECTED_COLOR = (255, 255, 255, 255)
HUD_BG = (0, 0, 0, 255)
HUD_FG = (255, 255, 255, 255)
GRID_STEP_PX = 80
HANDLE_HALF = 8


def draw_line(img: np.ndarray, p0, p1, color, thickness: int = 2) -> None:
    """Stamp a line onto an HxWx4 image in place, clipped to the image."""
    h, w = img.shape[:2]
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    n = int(max(np.abs(p1 - p0).max(), 1)) + 1
    pts = np.rint(np.linspace(p0, p1, n)).astype(int)
    lo, hi = -(thickness // 2), thickness - thickness // 2
    for dx in range(lo, hi):
        for dy in range(lo, hi):
            x, y = pts[:, 0] + dx, pts[:, 1] + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            img[y[ok], x[ok]] = color


def fill_square(img: np.ndarray, centre, half: int, color) -> None:
    h, w = img.shape[:2]
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    x0, x1, y0, y1 = max(cx - half, 0), min(cx + half + 1, w), max(cy - half, 0), min(cy + half + 1, h)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color


def draw_quad(img: np.ndarray, quad, color, thickness: int = 2) -> None:
    for i in range(4):
        draw_line(img, quad[i], quad[(i + 1) % 4], color, thickness)


class PlacementOverlay:
    """Layer protocol: setup(ctx, size), render(ctx, inputs, t, dt) -> texture, release()."""

    def __init__(self, editor):
        self.editor = editor
        self._ctx = None
        self._size = editor.size
        self._texture = None
        self._drawn_version = -1

    def render_rgba(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """The overlay as an HxWx4 uint8 premultiplied-RGBA array (all colours are opaque or clear)."""
        ed = self.editor
        w, h = size or self._size
        img = np.zeros((h, w, 4), dtype=np.uint8)
        if ed.show_grid:
            for x in range(0, w, GRID_STEP_PX):
                draw_line(img, (x, 0), (x, h - 1), GRID_COLOR, 1)
            for y in range(0, h, GRID_STEP_PX):
                draw_line(img, (0, y), (w - 1, y), GRID_COLOR, 1)
        draw_quad(img, ed.wall, WALL_COLOR, 2)
        draw_quad(img, ed.tv, TV_COLOR, 2)
        active = ed.handles()
        for i, p in enumerate(active):
            on = ed.mode != "tv_rect" and i == ed.selected
            fill_square(img, p, HANDLE_HALF, SELECTED_COLOR if on else HANDLE_COLOR)
        lines = ed.hud_lines()
        scale = 2
        tw = max(text_size(line, scale)[0] for line in lines)
        line_h = text_size("A", scale)[1] + 4
        img[4 : 4 + len(lines) * line_h + 8, 4 : 4 + tw + 12] = HUD_BG
        for i, line in enumerate(lines):
            draw_text(img, 10, 8 + i * line_h, line, HUD_FG, scale)
        return img

    # Layer protocol -----------------------------------------------------------------------------

    def setup(self, ctx, size) -> None:
        self._ctx, self._size = ctx, tuple(size)
        self._drawn_version = -1

    def render(self, ctx, inputs, t, dt):
        if self._texture is None or self._drawn_version != self.editor.version:
            data = np.ascontiguousarray(self.render_rgba(self._size))
            if self._texture is None:
                self._texture = (self._ctx or ctx).texture(self._size, 4, data.tobytes())
            else:
                self._texture.write(data.tobytes())
            self._drawn_version = self.editor.version
        return self._texture

    def release(self) -> None:
        if self._texture is not None:
            self._texture.release()
            self._texture = None
