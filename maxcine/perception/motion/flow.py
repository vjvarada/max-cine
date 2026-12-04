"""Optical-flow backends. The analyzer only sees the `FlowBackend` protocol."""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np


class FlowBackend(Protocol):
    """Dense flow between two frames. Hardware (NVIDIA OFA) or NeuFlow v2 backends drop in here."""

    name: str

    def compute(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        """Return float32 (H, W, 2) displacement in pixels of prev_gray content into gray."""
        ...


class DISFlowBackend:
    """OpenCV DIS optical flow on the CPU. The default backend (FAST preset: ~3 ms at small)."""

    name = "opencv-dis"

    def __init__(self, preset: int = cv2.DISOPTICAL_FLOW_PRESET_FAST) -> None:
        self._dis = cv2.DISOpticalFlow_create(preset)

    def compute(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        return self._dis.calc(prev_gray, gray, None)
