"""Robust global camera-motion fit from a dense flow field.

Conventions (camera, not content): pan > 0 camera turns right (content moves left);
tilt > 0 camera tilts up (content moves down); zoom > 0 zooming in; roll > 0 camera
rolls clockwise as seen on screen. Pan and tilt are fractions of the frame width per
second, zoom is a fractional scale rate (1/s), roll is rad/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraFit:
    pan: float
    tilt: float
    zoom: float
    roll: float
    confidence: float
    # Content-flow model parameters (centred pixel coords): p1 = A @ p0 + t
    matrix: np.ndarray
    translation: np.ndarray


def fit_camera_motion(
    flow: np.ndarray, dt: float, step: int = 6, thresh_px: float = 0.4
) -> CameraFit | None:
    """RANSAC similarity fit on subsampled flow. Returns None if it cannot be fitted."""
    h, w = flow.shape[:2]
    ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    p0 = np.stack([xs.ravel() - w / 2.0, ys.ravel() - h / 2.0], axis=1).astype(np.float32)
    p1 = p0 + flow[ys.ravel(), xs.ravel()]
    m, inliers = cv2.estimateAffinePartial2D(
        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=thresh_px, maxIters=200, confidence=0.99
    )
    if m is None or inliers is None:
        return None
    a, b = float(m[0, 0]), float(m[1, 0])  # s*cos, s*sin (content rotation, y down)
    scale = float(np.hypot(a, b))
    angle = float(np.arctan2(b, a))
    t = m[:, 2].astype(np.float64)
    return CameraFit(
        pan=-t[0] / w / dt,
        tilt=t[1] / w / dt,
        zoom=(scale - 1.0) / dt,
        roll=-angle / dt,
        confidence=float(inliers.mean()),
        matrix=m[:, :2].astype(np.float64),
        translation=t,
    )


def residual_grid(flow: np.ndarray, fit: CameraFit, cols: int, rows: int) -> np.ndarray:
    """Mean flow minus fitted global motion on a coarse (rows, cols, 2) grid, pixels per frame.

    The model is linear, so the cell mean of the model equals the model at the cell centre.
    """
    h, w = flow.shape[:2]
    mean = cv2.resize(flow, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float64)
    cx = (np.arange(cols) + 0.5) * w / cols - w / 2.0
    cy = (np.arange(rows) + 0.5) * h / rows - h / 2.0
    p = np.stack(np.meshgrid(cx, cy), axis=-1)
    model = p @ fit.matrix.T + fit.translation - p
    return (mean - model).astype(np.float32)
