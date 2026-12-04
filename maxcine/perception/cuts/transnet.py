"""TransNetV2 backend for Prepared mode (look-ahead allowed). Deferred stub.

TransNetV2 (MIT) needs PyTorch or ONNX at runtime plus its weights. Neither is a dependency yet,
so adding them is a separate decision. This class keeps the interface so the swap is local.
"""

from __future__ import annotations

import numpy as np

from .detector import CutState


class TransNetV2Detector:
    """Same `update()` interface as `CutDetector`. Not implemented yet."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "TransNetV2 backend is deferred: it needs torch or onnxruntime and the MIT weights. "
            "Use CutDetector (streaming, no look-ahead)."
        )

    def update(self, frame_rgb: np.ndarray, timestamp_ns: int) -> CutState:  # pragma: no cover
        raise NotImplementedError
