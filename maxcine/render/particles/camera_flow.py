"""The film's camera motion as a flow field on the wall.

`MotionState` (MC-2.3) uses the camera convention: pan > 0 is the camera turning right, tilt > 0
is the camera tilting up, zoom > 0 is zooming in, roll > 0 is the camera rolling clockwise. Pan
and tilt are both in TV frame WIDTHS per second.

The wall shows the film's world, so it moves the way the content moves, which is opposite the
camera: pan right slides the world left, tilt up slides it down, zoom in expands it from the TV
centre, and roll clockwise turns it counter-clockwise. The flow is expressed in render-target
pixels per second along the TV's own axes, so a tilted TV quad still gets the right direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .wall import TvFrame


def confidence_gate(confidence: float, min_confidence: float, ramp: float) -> float:
    """1 at or above `min_confidence`, 0 at or below `min_confidence - ramp`, linear between."""
    if not math.isfinite(confidence):
        return 0.0
    if ramp <= 0:
        return 1.0 if confidence >= min_confidence else 0.0
    return float(np.clip((confidence - (min_confidence - ramp)) / ramp, 0.0, 1.0))


@dataclass
class CameraFlow:
    """Gated, eased camera motion, and the wall flow field it implies.

    Call `update(motion, dt, tv)` once per rendered frame. Low confidence eases the motion toward
    zero instead of following a bad fit; `response_s` is the easing time constant.
    """

    response_s: float = 0.12
    min_confidence: float = 0.3
    confidence_ramp: float = 0.1
    max_pan_w_s: float = 3.0  # clamps for a wild fit, in the MotionState units
    max_zoom: float = 2.0
    max_roll: float = 3.0
    tv: TvFrame | None = None
    # Eased state, MotionState units: pan_w_s, tilt_w_s, zoom_rate, roll_rad_s.
    state: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def target(self, motion: Any) -> np.ndarray:
        """The motion to ease toward: the measured motion, gated by confidence and clamped."""
        if motion is None:
            return np.zeros(4)
        try:
            raw = np.array(
                [motion.pan_w_s, motion.tilt_w_s, motion.zoom_rate, motion.roll_rad_s], dtype=np.float64
            )
            gate = confidence_gate(float(motion.confidence), self.min_confidence, self.confidence_ramp)
        except (AttributeError, TypeError, ValueError):
            return np.zeros(4)
        if not np.all(np.isfinite(raw)):
            return np.zeros(4)
        lim = np.array([self.max_pan_w_s, self.max_pan_w_s, self.max_zoom, self.max_roll])
        return np.clip(raw, -lim, lim) * gate

    def update(self, motion: Any, dt: float, tv: TvFrame | None = None) -> None:
        if tv is not None:
            self.tv = tv
        dt = max(float(dt), 0.0)
        k = 1.0 if self.response_s <= 0 else 1.0 - math.exp(-dt / self.response_s)
        self.state = self.state + (self.target(motion) - self.state) * k

    def reset(self) -> None:
        self.state = np.zeros(4)

    def _tv(self) -> TvFrame:
        if self.tv is None:
            raise RuntimeError("CameraFlow has no TV frame yet: pass tv= to update()")
        return self.tv

    @property
    def pan(self) -> float:
        return float(self.state[0])

    @property
    def tilt(self) -> float:
        return float(self.state[1])

    @property
    def zoom(self) -> float:
        return float(self.state[2])

    @property
    def roll(self) -> float:
        return float(self.state[3])

    @property
    def angular_velocity(self) -> float:
        """Content rotation rate in render-target space, rad/s, in the y-down matrix sense.

        Positive turns +x toward +y, which looks clockwise on screen. Camera roll clockwise
        (roll > 0) turns the content counter-clockwise, so this is -roll (times the TV handedness).
        """
        return -self.roll * self._tv().handedness

    @property
    def translation_velocity(self) -> np.ndarray:
        """Content translation in render-target px/s (the world slides opposite the camera)."""
        tv = self._tv()
        return tv.width * (-self.pan * tv.ex + self.tilt * tv.ey)

    def velocity(self, pts: np.ndarray) -> np.ndarray:
        """Flow at render-target points (N, 2), in px/s: translation, zoom and roll about the TV centre."""
        tv = self._tv()
        rel = np.asarray(pts, dtype=np.float64) - tv.centre
        w = self.angular_velocity
        perp = np.stack([-rel[..., 1], rel[..., 0]], axis=-1)
        return self.translation_velocity + self.zoom * rel + w * perp

    def increment(self, dt: float) -> tuple[float, float, np.ndarray]:
        """The content motion over `dt` as a similarity about the TV centre.

        Returns (scale, angle, translation): p' - c = scale * R(angle) (p - c) + translation, with
        R in the y-down matrix sense used by `angular_velocity`.
        """
        return math.exp(self.zoom * dt), self.angular_velocity * dt, self.translation_velocity * dt
