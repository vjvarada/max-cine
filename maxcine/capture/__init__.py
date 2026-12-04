r"""maxcine.capture: frames from the TV output, downscaled on the GPU. See AGENTS.md in this folder.

    from maxcine.capture import CaptureConfig, open_capture

    src = open_capture(CaptureConfig(device=r"\\.\DISPLAY1"))
    frame = src.latest()          # CaptureFrame | None; never blocks
    ...
    src.stop()

The pure names (`CaptureFrame`, `CaptureConfig`, `CaptureSource`, the reference downscale and the clock
helpers) import on any platform. The backends load Windows DLLs and are imported only when used.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .downscale import pack_rgba_rows, reference_downscale
from .frame import MEDIUM_SIZE, SMALL_SIZE, CaptureConfig, CaptureFrame, CaptureSource, CaptureUnavailable
from .timebase import LatencyHistogram, QpcClock, hns_to_ns, qpc_ticks_to_ns

if TYPE_CHECKING:
    from ._win import OutputInfo

log = logging.getLogger("maxcine.capture")

__all__ = [
    "MEDIUM_SIZE",
    "SMALL_SIZE",
    "CaptureConfig",
    "CaptureFrame",
    "CaptureSource",
    "CaptureUnavailable",
    "LatencyHistogram",
    "QpcClock",
    "hns_to_ns",
    "list_outputs",
    "open_capture",
    "pack_rgba_rows",
    "qpc_ticks_to_ns",
    "reference_downscale",
]


def list_outputs() -> list[OutputInfo]:
    """Every DXGI output (display) with its adapter, in enumeration order."""
    from ._win import list_outputs as _list

    return _list()


def open_capture(config: CaptureConfig | None = None) -> CaptureSource:
    """Start capturing and return the running source.

    Desktop Duplication first; Windows.Graphics.Capture if duplication fails and `allow_fallback`,
    or straight away with `force_fallback`. `stats()["backend"]` says which one runs, and
    `stats()["fallback_reason"]` why the fallback was used.
    """
    config = config or CaptureConfig()
    reason = "forced by CaptureConfig(force_fallback=True)"
    if not config.force_fallback:
        from .duplication import DuplicationSource

        primary = DuplicationSource(config)
        try:
            primary.start()
            return primary
        except CaptureUnavailable as e:
            if not config.allow_fallback:
                raise
            reason = f"Desktop Duplication failed: {e}"
            log.warning("%s; falling back to Windows.Graphics.Capture", reason)
    from .wgc import WgcSource

    fallback = WgcSource(config, fallback_reason=reason)
    fallback.start()
    return fallback
