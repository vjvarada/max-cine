"""maxcine.render.core: the projector window and the fixed frame pipeline.

Pipeline order (structural, see `pipeline.STAGE_ORDER`):
layers -> intensity -> warp -> mask -> overlay -> final-stage slot -> present.
"""

from maxcine.render.core.geometry import (
    apply_h,
    dilate_quad,
    edge_planes,
    homography,
    invert_h,
    mask_alpha,
    rect_quad,
)
from maxcine.render.core.layer import Layer, LayerStack
from maxcine.render.core.overlay import FrameTimeOverlay
from maxcine.render.core.pattern import TestPatternLayer
from maxcine.render.core.pipeline import FINAL_SLOT, STAGE_ORDER, GLPipeline, Pipeline
from maxcine.render.core.renderer import (
    MonitorError,
    MonitorInfo,
    Presenter,
    Renderer,
    default_room_profile,
    select_monitor,
    set_dpi_awareness,
)
from maxcine.render.core.stages import PassThroughStage, Stage
from maxcine.render.core.stats import FrameStats
from maxcine.render.core.textures import upload_rgb

__all__ = [
    "FINAL_SLOT",
    "STAGE_ORDER",
    "FrameStats",
    "FrameTimeOverlay",
    "GLPipeline",
    "Layer",
    "LayerStack",
    "MonitorError",
    "MonitorInfo",
    "PassThroughStage",
    "Pipeline",
    "Presenter",
    "Renderer",
    "Stage",
    "TestPatternLayer",
    "apply_h",
    "default_room_profile",
    "dilate_quad",
    "edge_planes",
    "homography",
    "invert_h",
    "mask_alpha",
    "rect_quad",
    "select_monitor",
    "set_dpi_awareness",
    "upload_rgb",
]
