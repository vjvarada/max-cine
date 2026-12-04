"""Synthetic clip generators for motion tests: textured canvas, known camera motion, distractor."""

from __future__ import annotations

import cv2
import numpy as np

W, H = 256, 144


def canvas(seed: int = 0, size: tuple[int, int] = (1600, 1000)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.normalize(img, None, 20, 235, cv2.NORM_MINMAX)


def clip(kind: str, vx: float = 0.0, vy: float = 0.0, rate: float = 0.0, n: int = 12, seed: int = 0,
         noise: float = 3.0, distractor: bool = True, size: tuple[int, int] = (W, H)):
    """Yield n RGB frames of a camera moving over a fixed textured canvas.

    pan: window moves by (vx, vy) px/frame; vx > 0 = camera pans right, vy > 0 = camera tilts down.
    zoom: scale per frame is (1 + rate); rate > 0 = zoom in.
    roll: camera rolls by `rate` rad/frame; rate > 0 = clockwise on screen.
    """
    rng = np.random.default_rng(seed + 1)
    big = canvas(seed)
    cw, ch = size
    cx0, cy0 = big.shape[1] / 2, big.shape[0] / 2
    patch = rng.integers(40, 220, (28, 36, 3), dtype=np.uint8)
    for i in range(n):
        cx, cy, s, a = cx0, cy0, 1.0, 0.0
        if kind == "pan":
            cx, cy = cx0 + vx * i, cy0 + vy * i
        elif kind == "zoom":
            s = (1 + rate) ** i
        else:
            a = rate * i
        # cv2 positive angle = counterclockwise content = camera clockwise
        m = cv2.getRotationMatrix2D((cx, cy), float(np.degrees(a)), s)
        m[0, 2] += cw / 2 - cx
        m[1, 2] += ch / 2 - cy
        frame = cv2.warpAffine(big, m, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if distractor:  # an independently moving textured block
            bx, by = int(30 + 4 * (i % 40)) % (cw - 40), int(40 + 2 * (i % 40)) % (ch - 32)
            frame[by : by + 28, bx : bx + 36] = patch
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        yield frame
