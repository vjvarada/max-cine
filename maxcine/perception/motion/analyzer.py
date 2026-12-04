"""MotionAnalyzer: flow -> global camera motion + coarse peripheral residual field."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import fit_camera_motion, residual_grid
from .flow import DISFlowBackend, FlowBackend

GRID_COLS = 8
GRID_ROWS = 5


@dataclass(frozen=True)
class MotionState:
    timestamp_ns: int
    pan_w_s: float = 0.0  # frame widths / s, camera convention (see camera.py)
    tilt_w_s: float = 0.0
    zoom_rate: float = 0.0  # 1/s, > 0 zoom in
    roll_rad_s: float = 0.0  # rad/s, > 0 camera clockwise
    confidence: float = 0.0  # RANSAC inlier ratio, 0..1
    # (GRID_ROWS, GRID_COLS, 2) mean residual flow, frame widths / s, content direction (x right, y down)
    periphery: np.ndarray = field(default_factory=lambda: np.zeros((GRID_ROWS, GRID_COLS, 2), np.float32))
    backend: str = ""


class MotionAnalyzer:
    def __init__(self, backend: FlowBackend | None = None, smoothing: float = 0.5) -> None:
        self.backend = backend or DISFlowBackend()
        self.alpha = smoothing  # EMA weight of the new sample
        self.on_update: list[Callable[[MotionState], None]] = []
        self._prev_gray: np.ndarray | None = None
        self._prev_ts = 0
        self._ema: np.ndarray | None = None  # pan, tilt, zoom, roll
        self.state: MotionState | None = None

    def reset(self) -> None:
        """Forget history (call at a shot cut: flow across a cut is meaningless)."""
        self._prev_gray = None
        self._ema = None

    def update(self, frame_rgb: np.ndarray, timestamp_ns: int) -> MotionState:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        prev, prev_ts = self._prev_gray, self._prev_ts
        self._prev_gray, self._prev_ts = gray, timestamp_ns
        state = MotionState(timestamp_ns=timestamp_ns, backend=self.backend.name)
        dt = (timestamp_ns - prev_ts) / 1e9
        if prev is not None and prev.shape == gray.shape and dt > 0:
            flow = self.backend.compute(prev, gray)
            fit = fit_camera_motion(flow, dt)
            if fit is not None:
                w = gray.shape[1]
                raw = np.array([fit.pan, fit.tilt, fit.zoom, fit.roll])
                self._ema = raw if self._ema is None else self.alpha * raw + (1 - self.alpha) * self._ema
                grid = residual_grid(flow, fit, GRID_COLS, GRID_ROWS) / (w * dt)
                p, t, z, r = (float(v) for v in self._ema)
                state = MotionState(
                    timestamp_ns, p, t, z, r, fit.confidence, grid.astype(np.float32), self.backend.name
                )
        self.state = state
        for cb in list(self.on_update):
            cb(state)
        return state
