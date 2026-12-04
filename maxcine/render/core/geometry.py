"""Pure numpy geometry for the warp and mask stages. No GL, so it is testable anywhere.

Conventions, shared with the shaders:
- Points are (x, y) pixels with the origin at the top-left and y pointing down, the same as the
  room profile. A pixel's centre is at (i + 0.5, j + 0.5).
- A quad is 4 points in the order top-left, top-right, bottom-right, bottom-left.
- `homography(src4, dst4)` returns the 3x3 matrix H with dst ~ H @ [x, y, 1].
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

QuadLike = Sequence[Sequence[float]] | np.ndarray


def _quad(quad: QuadLike) -> np.ndarray:
    q = np.asarray(quad, dtype=np.float64)
    if q.shape != (4, 2):
        raise ValueError(f"a quad needs 4 points of (x, y), got shape {q.shape}")
    return q


def rect_quad(width: float, height: float) -> np.ndarray:
    """The quad of a width x height rectangle at the origin: TL, TR, BR, BL."""
    return np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]])


def homography(src4: QuadLike, dst4: QuadLike) -> np.ndarray:
    """The 3x3 homography that maps the 4 points src4 onto the 4 points dst4 (H[2, 2] == 1)."""
    src, dst = _quad(src4), _quad(dst4)
    a = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst, strict=True)):
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    try:
        h = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as err:
        raise ValueError("degenerate quad: 3 of the 4 points are collinear") from err
    out = np.append(h, 1.0).reshape(3, 3)
    if not np.all(np.isfinite(out)) or np.linalg.cond(out) > 1e12:
        raise ValueError("degenerate quad: 3 of the 4 points are collinear")
    return out


def invert_h(h: np.ndarray) -> np.ndarray:
    """The inverse homography, normalised so that [2, 2] == 1 when it is not 0."""
    inv = np.linalg.inv(np.asarray(h, dtype=np.float64))
    return inv / inv[2, 2] if abs(inv[2, 2]) > 1e-12 else inv


def apply_h(h: np.ndarray, pts: QuadLike) -> np.ndarray:
    """Map points (N x 2, or one point of 2) through the homography h."""
    p = np.asarray(pts, dtype=np.float64)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    homog = np.column_stack([p, np.ones(len(p))]) @ np.asarray(h, dtype=np.float64).T
    out = homog[:, :2] / homog[:, 2:3]
    return out[0] if single else out


def signed_area(quad: QuadLike) -> float:
    """Shoelace area in y-down pixels. Positive means clockwise on screen (TL, TR, BR, BL)."""
    q = _quad(quad)
    x, y = q[:, 0], q[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_convex(quad: QuadLike) -> bool:
    """True if the quad is strictly convex (every turn has the same sign)."""
    q = _quad(quad)
    edges = np.roll(q, -1, axis=0) - q
    turns = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    return bool(np.all(turns > 0) or np.all(turns < 0))


def edge_planes(quad: QuadLike) -> np.ndarray:
    """4 rows of (nx, ny, c): n is the unit outward normal of each edge, so n . p + c is the
    signed distance of p from that edge's line, positive outside. Either winding is accepted.

    The edge order is TL->TR, TR->BR, BR->BL, BL->TL.
    """
    q = _quad(quad)
    if not is_convex(q):
        raise ValueError(f"the quad must be convex: {q.tolist()}")
    orient = 1.0 if signed_area(q) > 0 else -1.0
    planes = np.zeros((4, 3))
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        dx, dy = b - a
        length = float(np.hypot(dx, dy))
        # For a clockwise quad on a y-down screen, the outward normal of edge a->b is (dy, -dx).
        n = orient * np.array([dy, -dx]) / length
        planes[i] = [n[0], n[1], -float(n @ a)]
    return planes


def dilate_quad(quad: QuadLike, px: float) -> np.ndarray:
    """Move each edge of a convex quad outward by px and return the 4 new corners.

    The corners are the intersections of adjacent moved edges, so the result is mitred, and the
    signed distance to it equals the distance to the original quad minus px.
    """
    planes = edge_planes(quad)
    planes[:, 2] -= px
    corners = np.zeros((4, 2))
    for i in range(4):
        # Corner i sits between edge i-1 (into it) and edge i (out of it).
        p1, p2 = planes[i - 1], planes[i]
        m = np.array([p1[:2], p2[:2]])
        corners[i] = np.linalg.solve(m, -np.array([p1[2], p2[2]]))
    return corners


def quad_distance(points: QuadLike, quad: QuadLike) -> np.ndarray:
    """Max over the 4 edge planes of the signed distance: <= 0 inside the quad, > 0 outside."""
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    planes = edge_planes(quad)
    return np.max(p @ planes[:, :2].T + planes[:, 2], axis=1)


def mask_alpha(points: QuadLike, tv_quad: QuadLike, dilation_px: float, feather_px: float) -> np.ndarray:
    """Reference model of the mask stage: the factor each output pixel is multiplied by.

    0 inside the TV quad dilated by dilation_px; a linear ramp outward over feather_px; 1 beyond.
    The feather only goes outward, so nothing inside the dilated quad is lit.
    """
    d = quad_distance(points, dilate_quad(tv_quad, dilation_px))
    if feather_px > 0:
        return np.clip(d / feather_px, 0.0, 1.0)
    return (d > 0).astype(np.float64)
