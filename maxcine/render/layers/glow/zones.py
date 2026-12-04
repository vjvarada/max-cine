"""Glow maths in numpy: edge colours, the blurred ring around the TV, and a CPU reference of the shader.

1. `edge_zones` averages the active picture (inside any letterbox bars) into a 16 x 9 grid, in
   linear light. Only its outer cells matter.
2. `edge_ring` walks the TV perimeter (TL -> TR -> BR -> BL, by arc length) and samples the edge
   cells at RING evenly spaced points.
3. `ring_levels` blurs that ring around the loop at ROWS widths, sigma = 2**(row / 2) - 1 texels
   (0, 0.41, 1, 1.8, 3 ... 63). Steps of sqrt(2) keep the blend between levels free of visible
   slope breaks.

A wall pixel takes the ring colour at its nearest point on the TV edge, blurred more the further it
is from the TV. In a corner the nearest point is the corner itself, and the blur there spans both
edges, so the corners blend smoothly. Far out, the glow tends to the average edge colour.
"""

from __future__ import annotations

import functools

import numpy as np

from maxcine.render.layers.shared.colour import SRGB8_TO_LINEAR, linear_to_srgb
from maxcine.render.layers.shared.geometry import (
    apply_h,
    as_quad,
    distance_outside,
    falloff,
    tv_height,
    wall_to_tv_uv,
)
from maxcine.render.layers.shared.settings import GlowSettings

GRID = (16, 9)  # (columns, rows) of zones
RING = 64  # samples around the TV perimeter
ROWS = 13  # blur levels of the ring: sigma = 2**(row / 2) - 1 ring texels
SIGMA0 = 0.75  # ring blur at the TV edge, in ring texels (about one zone)
SPREAD = 0.8  # extra ring blur, in TV heights, per TV height of distance from the edge

GLSL_RING = f"""
uniform sampler2D u_ring;   // x: around the TV edge (repeats), y: blur level
uniform float u_aspect;     // TV width / height on the wall
uniform float u_spread;     // ring texels of blur per TV height of distance

float perimeter_fraction(vec2 uv) {{
    vec2 c = clamp(uv, 0.0, 1.0);
    float a = u_aspect;
    float dt = c.y, dr = (1.0 - c.x) * a, db = 1.0 - c.y, dl = c.x * a;
    float m = min(min(dt, dr), min(db, dl));
    float s;
    if (m == dt) s = c.x * a;
    else if (m == dr) s = a + c.y;
    else if (m == db) s = a + 1.0 + (1.0 - c.x) * a;
    else s = 2.0 * a + 1.0 + (1.0 - c.y);
    return s / (2.0 * (a + 1.0));
}}

vec3 ring_colour(vec2 uv, float d) {{
    float sigma = {SIGMA0:.4f} + u_spread * d;
    float row = clamp(2.0 * log2(1.0 + sigma), 0.0, {ROWS - 1:.1f});
    return texture(u_ring, vec2(perimeter_fraction(uv), (row + 0.5) / {ROWS:.1f})).rgb;
}}
"""


def edge_zones(
    frame: np.ndarray, area: tuple[float, float, float, float], grid: tuple[int, int] = GRID
) -> np.ndarray:
    """Average an H x W x 3 uint8 sRGB frame (row 0 at the top) into rows x cols zones, linear light.

    `area` is the active picture as (x0, y0, x1, y1) in 0..1, y down. Returns (rows, cols, 3) float32,
    row 0 at the top. Only the outer ring of cells is computed (the glow samples nothing else); the
    interior cells are 0.
    """
    cols, rows = grid
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = area
    px0, px1 = int(round(x0 * w)), int(round(x1 * w))
    py0, py1 = int(round(y0 * h)), int(round(y1 * h))
    if px1 - px0 < cols or py1 - py0 < rows:  # degenerate area: use the whole frame
        px0, py0, px1, py1 = 0, 0, w, h
    pic = frame[py0:py1, px0:px1]
    ys = np.linspace(0, py1 - py0, rows + 1).round().astype(int)
    xs = np.linspace(0, px1 - px0, cols + 1).round().astype(int)
    zones = np.zeros((rows, cols, 3), np.float32)

    def cells_along_x(band: np.ndarray) -> np.ndarray:  # a horizontal band -> (cols, 3)
        sums = np.add.reduceat(SRGB8_TO_LINEAR[band].sum(axis=0), xs[:-1], axis=0)
        return sums / (np.diff(xs)[:, None] * band.shape[0])

    def cells_along_y(band: np.ndarray) -> np.ndarray:  # a vertical band -> (rows, 3)
        sums = np.add.reduceat(SRGB8_TO_LINEAR[band].sum(axis=1), ys[:-1], axis=0)
        return sums / (np.diff(ys)[:, None] * band.shape[1])

    zones[0] = cells_along_x(pic[: ys[1]])
    zones[-1] = cells_along_x(pic[ys[-2] :])
    zones[:, 0] = cells_along_y(pic[:, : xs[1]])
    zones[:, -1] = cells_along_y(pic[:, xs[-2] :])
    return zones


def sample_bilinear(grid: np.ndarray, uv: np.ndarray, wrap_x: bool = False) -> np.ndarray:
    """GL-style bilinear sample. grid is (rows, cols, C), row 0 at v = 0; uv is ... x 2 in 0..1.

    Clamp to edge in y, and in x unless `wrap_x` (GL_REPEAT).
    """
    rows, cols = grid.shape[:2]
    x = uv[..., 0] * cols - 0.5
    y = np.clip(uv[..., 1] * rows - 0.5, 0, rows - 1)
    yi = np.floor(y).astype(int)
    yj = np.minimum(yi + 1, rows - 1)
    if wrap_x:
        xf = np.floor(x)
        xi = xf.astype(int) % cols
        xj = (xi + 1) % cols
        fx = (x - xf)[..., None]
    else:
        x = np.clip(x, 0, cols - 1)
        xi = np.floor(x).astype(int)
        xj = np.minimum(xi + 1, cols - 1)
        fx = (x - xi)[..., None]
    fy = (y - yi)[..., None]
    top = grid[yi, xi] * (1 - fx) + grid[yi, xj] * fx
    bottom = grid[yj, xi] * (1 - fx) + grid[yj, xj] * fx
    return top * (1 - fy) + bottom * fy


def tv_aspect(quad: np.ndarray) -> float:
    """The TV's width / height on the wall: mean top and bottom length over mean left and right."""
    q = as_quad(quad)
    width = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
    return float(width / tv_height(q))


def ring_uv(aspect: float, n: int = RING) -> np.ndarray:
    """TV uv (y down) of the n ring texel centres, clockwise from the top-left corner by arc length."""
    a = aspect
    s = (np.arange(n) + 0.5) / n * 2.0 * (a + 1.0)
    uv = np.empty((n, 2))
    top, right, bottom = s < a, (s >= a) & (s < a + 1), (s >= a + 1) & (s < 2 * a + 1)
    left = s >= 2 * a + 1
    uv[top] = np.stack([s[top] / a, np.zeros(top.sum())], axis=-1)
    uv[right] = np.stack([np.ones(right.sum()), s[right] - a], axis=-1)
    uv[bottom] = np.stack([1 - (s[bottom] - a - 1) / a, np.ones(bottom.sum())], axis=-1)
    uv[left] = np.stack([np.zeros(left.sum()), 1 - (s[left] - 2 * a - 1)], axis=-1)
    return uv


def edge_ring(zones: np.ndarray, aspect: float) -> np.ndarray:
    """The edge colour at RING points around the TV: (RING, 3), linear light."""
    return sample_bilinear(zones, ring_uv(aspect)).astype(np.float32)


def _ring_blur_matrices(n: int = RING, rows: int = ROWS) -> np.ndarray:
    """(rows, n, n): row r blurs a ring of n texels with a wrapped Gaussian of sigma 2**(r/2) - 1."""
    offset = (np.arange(n)[:, None] - np.arange(n)[None, :] + n // 2) % n - n // 2
    mats = []
    for r in range(rows):
        sigma = 2 ** (r / 2) - 1
        if sigma == 0:
            mats.append(np.eye(n))
            continue
        k = sum(np.exp(-0.5 * ((offset + j * n) / sigma) ** 2) for j in range(-3, 4))  # wrap the tails
        mats.append(k / k.sum(axis=1, keepdims=True))
    return np.stack(mats).astype(np.float32)


_RING_BLUR = _ring_blur_matrices()


def ring_levels(ring: np.ndarray) -> np.ndarray:
    """The ring blurred around the loop at sigma = 2**(row / 2) - 1 texels: (ROWS, RING, 3)."""
    n = ring.shape[0]
    return (_RING_BLUR.reshape(-1, n) @ ring.astype(np.float32)).reshape(ROWS, n, -1)


@functools.lru_cache(maxsize=8)
def _zones_to_levels(aspect: float, grid: tuple[int, int] = GRID) -> np.ndarray:
    """The linear map zones -> ring -> levels for one TV aspect, as one (ROWS*RING, rows*cols) matrix."""
    cols, rows = grid
    basis = np.eye(rows * cols, dtype=np.float32).reshape(rows, cols, rows * cols)
    sample = sample_bilinear(basis, ring_uv(aspect))  # (RING, rows*cols)
    return (_RING_BLUR.reshape(-1, RING) @ sample).astype(np.float32)


def zones_to_levels(zones: np.ndarray, aspect: float) -> np.ndarray:
    """`ring_levels(edge_ring(zones, aspect))` as one cached matrix product: the per-frame path."""
    rows, cols = zones.shape[:2]
    m = _zones_to_levels(float(aspect), (cols, rows))
    return (m @ zones.reshape(rows * cols, -1)).reshape(ROWS, RING, -1)


def spread_texels(aspect: float, n: int = RING) -> float:
    """SPREAD in ring texels per TV height of distance."""
    return SPREAD * n / (2.0 * (aspect + 1.0))


def perimeter_fraction(uv: np.ndarray, aspect: float) -> np.ndarray:
    """Position of the nearest TV-edge point, as a fraction of the perimeter from the TL corner."""
    c = np.clip(uv, 0.0, 1.0)
    a = aspect
    dist = np.stack([c[..., 1], (1 - c[..., 0]) * a, 1 - c[..., 1], c[..., 0] * a], axis=-1)
    side = np.argmin(dist, axis=-1)
    s = np.choose(
        side,
        [c[..., 0] * a, a + c[..., 1], a + 1 + (1 - c[..., 0]) * a, 2 * a + 1 + (1 - c[..., 1])],
    )
    return s / (2 * (a + 1))


def glow_image(
    levels: np.ndarray,
    quad: np.ndarray,
    size: tuple[int, int],
    settings: GlowSettings,
    pixels: np.ndarray | None = None,
    points: np.ndarray | None = None,
) -> np.ndarray:
    """CPU reference of the glow shader: premultiplied, display-encoded RGBA, rows y down.

    The weight w (falloff times intensity) is applied in linear light, so the light on the wall,
    decode(rgb), is exactly colour * w: linear in the smoothed colour at every pixel. Alpha is
    encode(w), which keeps rgb <= alpha (valid premultiplied) and is 0 where w is 0.
    With `pixels` (N x 2 pixel indices (x, y), y down) it evaluates only those pixels, as N x 4;
    with `points` (... x 2 wall coordinates) it evaluates exactly those points.
    """
    w, h = size
    if points is not None:
        p = np.asarray(points, dtype=np.float64)
    elif pixels is None:
        ys, xs = np.mgrid[0:h, 0:w]
        p = np.stack([xs + 0.5, ys + 0.5], axis=-1).astype(np.float64)
    else:
        p = np.asarray(pixels, dtype=np.float64) + 0.5
    aspect = tv_aspect(quad)
    uv = apply_h(wall_to_tv_uv(quad), p)
    d = distance_outside(quad, p) / tv_height(quad)
    rows = levels.shape[0]
    row = np.clip(2.0 * np.log2(1.0 + SIGMA0 + spread_texels(aspect) * d), 0.0, rows - 1)
    st = np.stack([perimeter_fraction(uv, aspect), (row + 0.5) / rows], axis=-1)
    colour = sample_bilinear(levels, st, wrap_x=True)
    weight = (falloff(d, settings.reach) * settings.intensity)[..., None]
    return np.concatenate([linear_to_srgb(colour * weight), linear_to_srgb(weight)], axis=-1)
