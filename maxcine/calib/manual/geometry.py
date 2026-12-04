"""Pure-numpy placement geometry: rect <-> quad, percent <-> pixels, clamping, corner-pin, TV mask.

All coordinates are projector OUTPUT pixels, x right, y down. Quads are ordered
top-left, top-right, bottom-right, bottom-left. Rotation is clockwise on screen, about the centre.
"""

from __future__ import annotations

import math

import numpy as np

Rect = dict[str, float]  # cx, cy, width, height, rotation_deg
MIN_SIZE_PX = 1.0


def rect_to_quad(rect: Rect) -> np.ndarray:
    """The 4 corners (4x2 float) of a rotated rectangle."""
    half_w, half_h = rect["width"] / 2.0, rect["height"] / 2.0
    angle = math.radians(rect["rotation_deg"])
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    corners = np.array([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]])
    rot = np.array([[cos_a, sin_a], [-sin_a, cos_a]])  # row vectors: (dx cos - dy sin, dx sin + dy cos)
    return corners @ rot + np.array([rect["cx"], rect["cy"]])


def quad_to_rect(quad) -> Rect:
    """Best-fit rotated rectangle of a quad (exact when the quad is itself a rectangle)."""
    q = np.asarray(quad, dtype=float)
    top, bottom = q[1] - q[0], q[2] - q[3]
    left, right = q[3] - q[0], q[2] - q[1]
    edge_x = top + bottom
    return {
        "cx": float(q[:, 0].mean()),
        "cy": float(q[:, 1].mean()),
        "width": float((np.hypot(*top) + np.hypot(*bottom)) / 2.0),
        "height": float((np.hypot(*left) + np.hypot(*right)) / 2.0),
        "rotation_deg": float(math.degrees(math.atan2(edge_x[1], edge_x[0]))),
    }


def rect_to_percent(rect: Rect, size: tuple[int, int]) -> Rect:
    """cx and width as % of the output width, cy and height as % of the output height."""
    w, h = size
    return {
        "cx": rect["cx"] / w * 100.0,
        "cy": rect["cy"] / h * 100.0,
        "width": rect["width"] / w * 100.0,
        "height": rect["height"] / h * 100.0,
        "rotation_deg": rect["rotation_deg"],
    }


def percent_to_rect(pct: Rect, size: tuple[int, int]) -> Rect:
    """Inverse of rect_to_percent."""
    w, h = size
    return {
        "cx": pct["cx"] / 100.0 * w,
        "cy": pct["cy"] / 100.0 * h,
        "width": pct["width"] / 100.0 * w,
        "height": pct["height"] / 100.0 * h,
        "rotation_deg": pct["rotation_deg"],
    }


def clamp_rect(rect: Rect, size: tuple[int, int]) -> Rect:
    """Fit a rect inside the output: shrink if its bounding box is too big, then shift the centre."""
    w, h = size
    out = dict(rect)
    out["width"] = max(float(out["width"]), MIN_SIZE_PX)
    out["height"] = max(float(out["height"]), MIN_SIZE_PX)

    def extents(r: Rect) -> tuple[float, float]:
        a = math.radians(r["rotation_deg"])
        c, s = abs(math.cos(a)), abs(math.sin(a))
        return (r["width"] * c + r["height"] * s) / 2.0, (r["width"] * s + r["height"] * c) / 2.0

    ex, ey = extents(out)
    shrink = min(1.0, w / (2 * ex), h / (2 * ey))
    if shrink < 1.0:
        out["width"] = max(out["width"] * shrink, MIN_SIZE_PX)
        out["height"] = max(out["height"] * shrink, MIN_SIZE_PX)
        ex, ey = extents(out)
    out["cx"] = float(min(max(out["cx"], ex), w - ex))
    out["cy"] = float(min(max(out["cy"], ey), h - ey))
    return out


def clamp_points(points, size: tuple[int, int]) -> np.ndarray:
    """Clamp each point into [0, width] x [0, height]."""
    p = np.asarray(points, dtype=float).copy()
    p[..., 0] = np.clip(p[..., 0], 0, size[0])
    p[..., 1] = np.clip(p[..., 1], 0, size[1])
    return p


def transform_about_centroid(quad, *, scale: float = 1.0, rotate_deg: float = 0.0) -> np.ndarray:
    """Scale and rotate (clockwise on screen) a point set about its centroid."""
    q = np.asarray(quad, dtype=float)
    c = q.mean(axis=0)
    a = math.radians(rotate_deg)
    cos_a, sin_a = math.cos(a), math.sin(a)
    rot = np.array([[cos_a, sin_a], [-sin_a, cos_a]])
    return (q - c) * scale @ rot + c


# ---- corner-pin warp -------------------------------------------------------------------------


def homography(src, dst) -> np.ndarray:
    """The 3x3 matrix H with dst ~ H @ src, from 4 point pairs (direct linear transform)."""
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.extend([u, v])
    h = np.linalg.solve(np.array(rows), np.array(rhs))
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(h: np.ndarray, points) -> np.ndarray:
    """Map Nx2 points through a homography."""
    p = np.asarray(points, dtype=float)
    q = np.column_stack([p, np.ones(len(p))]) @ h.T
    return q[:, :2] / q[:, 2:3]


def corner_pin_matrix(render_size: tuple[int, int], wall_quad) -> np.ndarray:
    """Homography from render-target pixels to output pixels: the render corners land on wall_quad."""
    w, h = render_size
    return homography([[0, 0], [w, 0], [w, h], [0, h]], wall_quad)


# ---- TV mask ---------------------------------------------------------------------------------


def signed_distance_to_quad(points, quad) -> np.ndarray:
    """Distance in px from each Nx2 point to a convex quad: negative inside, positive outside."""
    p = np.asarray(points, dtype=float)
    q = np.asarray(quad, dtype=float)
    nxt = np.roll(q, -1, axis=0)
    edge = nxt - q
    rel = p[:, None, :] - q[None, :, :]
    length_sq = np.maximum((edge**2).sum(axis=1), 1e-12)
    t = np.clip((rel * edge).sum(axis=2) / length_sq, 0.0, 1.0)
    nearest = q[None, :, :] + t[..., None] * edge[None, :, :]
    dist = np.linalg.norm(p[:, None, :] - nearest, axis=2).min(axis=1)
    cross = edge[None, :, 0] * rel[:, :, 1] - edge[None, :, 1] * rel[:, :, 0]
    inside = (cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)
    return np.where(inside, -dist, dist)


def tv_mask(
    points,
    quad,
    *,
    dilation_px: float,
    feather_px: float,
    ramp_px: float = 0.0,
    ramp_floor: float = 0.5,
) -> np.ndarray:
    """Light factor in 0..1 for each Nx2 output pixel: 0 on the TV, 1 on the open wall.

    The TV quad grows by `dilation_px`. Over the next `feather_px` the factor rises smoothly from 0
    to `ramp_floor` when a ramp is on (else to 1), then over `ramp_px` more it eases up to 1: the dimming
    ramp near the TV edge. ramp_px=0 turns the ramp off.
    """
    d = signed_distance_to_quad(points, quad) - dilation_px
    feather = max(feather_px, 1e-6)
    t = np.clip(d / feather, 0.0, 1.0)
    edge = t * t * (3 - 2 * t)
    if ramp_px <= 0:
        return np.where(d <= 0, 0.0, edge)
    floor = min(max(ramp_floor, 0.0), 1.0)
    r = np.clip((d - feather_px) / ramp_px, 0.0, 1.0)
    ramp = r * r * (3 - 2 * r)
    return np.where(d <= 0, 0.0, edge * (floor + (1 - floor) * ramp))
