"""TV-quad geometry for the layers, in numpy and as GLSL with the same maths.

Conventions (the same as the renderer core): points are (x, y) pixels, origin top-left, y down; a
quad is TL, TR, BR, BL. TV uv is (0, 0) at the TV's top-left corner and (1, 1) at its bottom-right.

The core has its own homography helpers; these stay local until the layers can import the core.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
FALLOFF_K = 3.0  # exp(-3) = 5%: the light is at 5% at `reach`


def falloff(d: np.ndarray, reach: float) -> np.ndarray:
    """Light weight (linear) at distance d, in TV heights, from the TV edge: 1 at the edge, 5% at reach."""
    return np.exp(-FALLOFF_K * (np.asarray(d) / reach) ** 2)


def as_quad(quad: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    q = np.asarray(quad, dtype=np.float64)
    if q.shape != (4, 2):
        raise ValueError(f"a quad needs 4 points of (x, y), got shape {q.shape}")
    return q


def homography(src4: np.ndarray, dst4: np.ndarray) -> np.ndarray:
    """The 3x3 H with dst ~ H @ [x, y, 1], from 4 point pairs."""
    a = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(as_quad(src4), as_quad(dst4), strict=True)):
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    try:
        h = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as err:
        raise ValueError("degenerate quad: 3 of the 4 points are collinear") from err
    return np.append(h, 1.0).reshape(3, 3)


def wall_to_tv_uv(quad: np.ndarray) -> np.ndarray:
    """The homography that maps a wall pixel to TV uv."""
    return homography(as_quad(quad), UNIT_SQUARE)


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map N x 2 points (or any ... x 2 array) through h."""
    p = np.asarray(pts, dtype=np.float64)
    flat = p.reshape(-1, 2)
    homog = flat @ h[:, :2].T + h[:, 2]
    return (homog[:, :2] / homog[:, 2:3]).reshape(p.shape)


def tv_height(quad: np.ndarray) -> float:
    """The TV's height on the wall in pixels: the mean length of its left and right edges."""
    q = as_quad(quad)
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0)


def orientation(quad: np.ndarray) -> float:
    """+1 if the quad runs clockwise on screen (y down), -1 if counter-clockwise."""
    q = as_quad(quad)
    x, y = q[:, 0], q[:, 1]
    return 1.0 if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) >= 0 else -1.0


def distance_outside(quad: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point to a convex quad, 0 inside. Rounded at the corners."""
    q = as_quad(quad)
    p = np.asarray(pts, dtype=np.float64)
    sign = orientation(q)
    inside = np.ones(p.shape[:-1], dtype=bool)
    best = np.full(p.shape[:-1], np.inf)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        ab = b - a
        ap = p - a
        cross = ab[0] * ap[..., 1] - ab[1] * ap[..., 0]
        inside &= cross * sign >= 0
        t = np.clip((ap @ ab) / (ab @ ab), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(ap - t[..., None] * ab, axis=-1))
    return np.where(inside, 0.0, best)


def mat3_bytes(h: np.ndarray) -> bytes:
    """A row-major numpy 3x3 as bytes for a GLSL mat3 uniform (column-major)."""
    return np.ascontiguousarray(np.asarray(h, dtype=np.float64).T, dtype="f4").tobytes()


GLSL_GEOMETRY = """
uniform mat3 u_wall_to_uv;   // wall pixel (y down) -> TV uv
uniform vec2 u_quad[4];      // TV corners in wall pixels: TL, TR, BR, BL
uniform float u_orient;      // +1 clockwise on screen, -1 counter-clockwise
uniform float u_tv_h;        // TV height on the wall, in pixels
uniform vec2 u_size;         // the layer's output size in pixels (wall space)
uniform vec2 u_px_scale;     // output pixels per pixel of the target being drawn (2 at half res)

vec2 wall_pixel() {
    vec2 f = gl_FragCoord.xy * u_px_scale;
    return vec2(f.x, u_size.y - f.y);
}

vec2 tv_uv(vec2 p) {
    vec3 h = u_wall_to_uv * vec3(p, 1.0);
    return h.xy / h.z;
}

float distance_outside(vec2 p) {
    bool inside = true;
    float best = 1e20;
    for (int i = 0; i < 4; i++) {
        vec2 a = u_quad[i];
        vec2 ab = u_quad[(i + 1) % 4] - a;
        vec2 ap = p - a;
        inside = inside && (ab.x * ap.y - ab.y * ap.x) * u_orient >= 0.0;
        float t = clamp(dot(ap, ab) / dot(ab, ab), 0.0, 1.0);
        best = min(best, length(ap - t * ab));
    }
    return inside ? 0.0 : best;
}
"""
