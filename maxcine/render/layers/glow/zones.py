"""Glow maths in numpy: edge-zone colours, and a CPU reference of the glow shader.

The zone grid averages the active picture (inside any letterbox bars) into GRID cells, in linear
light. The glow only ever samples the outer ring of cells: the shader clamps TV uv onto the TV
edge, and the texture's bilinear filter then blends neighbouring edge zones, and the two corner
zones at each corner. The coarse grid is a blurred copy, used further from the TV.
"""

from __future__ import annotations

import numpy as np

from maxcine.render.layers.shared.colour import SRGB8_TO_LINEAR, linear_to_srgb
from maxcine.render.layers.shared.geometry import apply_h, distance_outside, tv_height, wall_to_tv_uv
from maxcine.render.layers.shared.settings import GlowSettings

GRID = (16, 9)  # (columns, rows) of zones
FALLOFF_K = 3.0  # exp(-3) = 5%: the light is at 5% at `reach`
COARSE_PASSES = 3


def edge_zones(
    frame: np.ndarray, area: tuple[float, float, float, float], grid: tuple[int, int] = GRID
) -> np.ndarray:
    """Average an H x W x 3 uint8 sRGB frame (row 0 at the top) into rows x cols zones, linear light.

    `area` is the active picture as (x0, y0, x1, y1) in 0..1, y down. Returns (rows, cols, 3) float32,
    row 0 at the top.
    """
    cols, rows = grid
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = area
    px0, px1 = int(round(x0 * w)), int(round(x1 * w))
    py0, py1 = int(round(y0 * h)), int(round(y1 * h))
    if px1 - px0 < cols or py1 - py0 < rows:  # degenerate area: use the whole frame
        px0, py0, px1, py1 = 0, 0, w, h
    lin = SRGB8_TO_LINEAR[frame[py0:py1, px0:px1]]
    ys = np.linspace(0, py1 - py0, rows + 1).round().astype(int)
    xs = np.linspace(0, px1 - px0, cols + 1).round().astype(int)
    sums = np.add.reduceat(np.add.reduceat(lin, ys[:-1], axis=0), xs[:-1], axis=1)
    counts = (np.diff(ys)[:, None] * np.diff(xs)[None, :]).astype(np.float32)
    return (sums / counts[..., None]).astype(np.float32)


def coarse_zones(zones: np.ndarray, passes: int = COARSE_PASSES) -> np.ndarray:
    """A blurred copy of the zone grid: `passes` rounds of a [1, 2, 1] / 4 filter, edges clamped."""
    z = zones.astype(np.float32)
    for _ in range(passes):
        p = np.pad(z, ((1, 1), (0, 0), (0, 0)), mode="edge")
        z = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        p = np.pad(z, ((0, 0), (1, 1), (0, 0)), mode="edge")
        z = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return z


def sample_bilinear(grid: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """GL-style bilinear sample with clamp-to-edge. grid is (rows, cols, C), row 0 at the top;
    uv is ... x 2 in 0..1 with v down."""
    rows, cols = grid.shape[:2]
    x = np.clip(uv[..., 0] * cols - 0.5, 0, cols - 1)
    y = np.clip(uv[..., 1] * rows - 0.5, 0, rows - 1)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    xj, yj = np.minimum(xi + 1, cols - 1), np.minimum(yi + 1, rows - 1)
    fx, fy = (x - xi)[..., None], (y - yi)[..., None]
    top = grid[yi, xi] * (1 - fx) + grid[yi, xj] * fx
    bottom = grid[yj, xi] * (1 - fx) + grid[yj, xj] * fx
    return top * (1 - fy) + bottom * fy


def falloff(d: np.ndarray, reach: float) -> np.ndarray:
    """Light weight at distance d (TV heights) from the TV edge: 1 at the edge, 5% at `reach`."""
    return np.exp(-FALLOFF_K * (d / reach) ** 2)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def glow_image(
    fine: np.ndarray,
    coarse: np.ndarray,
    quad: np.ndarray,
    size: tuple[int, int],
    settings: GlowSettings,
    pixels: np.ndarray | None = None,
) -> np.ndarray:
    """CPU reference of the glow shader: premultiplied, display-encoded RGBA, rows y down.

    The weight w (falloff times intensity) is applied in linear light, so the light on the wall,
    decode(rgb), is exactly colour * w: linear in the smoothed colour at every pixel. Alpha is
    encode(w), which keeps rgb <= alpha (valid premultiplied) and is 0 where w is 0.
    With `pixels` (N x 2 pixel indices (x, y), y down) it evaluates only those pixels, as N x 4.
    """
    w, h = size
    if pixels is None:
        ys, xs = np.mgrid[0:h, 0:w]
        p = np.stack([xs + 0.5, ys + 0.5], axis=-1).astype(np.float64)
    else:
        p = np.asarray(pixels, dtype=np.float64) + 0.5
    uvc = np.clip(apply_h(wall_to_tv_uv(quad), p), 0.0, 1.0)
    d = distance_outside(quad, p) / tv_height(quad)
    s = smoothstep(0.0, settings.reach, d)[..., None]
    colour = sample_bilinear(fine, uvc) * (1 - s) + sample_bilinear(coarse, uvc) * s
    w = (falloff(d, settings.reach) * settings.intensity)[..., None]
    return np.concatenate([linear_to_srgb(colour * w), linear_to_srgb(w)], axis=-1)
