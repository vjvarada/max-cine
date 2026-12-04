"""The fixed frame pipeline.

The order is structural: `Pipeline.render` walks `STAGE_ORDER`, not a list a caller can edit. A
caller can only replace what sits in a slot, never move a slot. Present is not a stage: it only
resamples the final slot's texture to the window (see `renderer.Presenter`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import moderngl
import numpy as np

from maxcine.profile import tv_rect_to_quad
from maxcine.render.core import geometry
from maxcine.render.core.layer import Layer, LayerStack
from maxcine.render.core.stages import (
    IntensityStage,
    MaskStage,
    OverlayStage,
    PassThroughStage,
    Stage,
    WarpStage,
)

STAGE_ORDER: tuple[str, ...] = ("layers", "intensity", "warp", "mask", "overlay", "final")
FINAL_SLOT = STAGE_ORDER[-1]


class Pipeline:
    """Runs one stage per slot, in `STAGE_ORDER`. Each slot reads the previous slot's output."""

    def __init__(self, stages: Mapping[str, Stage]):
        missing = [name for name in STAGE_ORDER if name not in stages]
        extra = [name for name in stages if name not in STAGE_ORDER]
        if missing or extra:
            raise ValueError(
                f"pipeline slots must be exactly {STAGE_ORDER}; missing {missing}, unknown {extra}"
            )
        self._slots: dict[str, Stage] = {name: stages[name] for name in STAGE_ORDER}
        self.last_trace: list[str] = []

    def stage(self, slot: str) -> Stage:
        return self._slots[slot]

    def set_stage(self, slot: str, stage: Stage) -> Stage:
        """Put a stage in an existing slot and return the one it replaces. Slots never move."""
        if slot not in self._slots:
            raise KeyError(f"no slot {slot!r}; slots are {STAGE_ORDER}")
        old, self._slots[slot] = self._slots[slot], stage
        return old

    def set_final_stage(self, stage: Stage) -> Stage:
        """Fill the final-stage slot, which always runs last (the limiter goes here)."""
        return self.set_stage(FINAL_SLOT, stage)

    def render(self, inputs: dict[str, Any], t: float, dt: float) -> Any:
        """Run every slot in order and return the final slot's output, the frame to present."""
        trace: list[str] = []
        out = None
        for name in STAGE_ORDER:
            out = self._slots[name].run(out, inputs, t, dt)
            trace.append(name)
        self.last_trace = trace
        return out

    def release(self) -> None:
        for stage in self._slots.values():
            release = getattr(stage, "release", None)
            if release is not None:
                release()


class GLPipeline(Pipeline):
    """The pipeline with its GL stages, sized and configured from a room profile."""

    def __init__(self, ctx: moderngl.Context, room_profile: dict[str, Any], intensity: float = 1.0):
        res = room_profile["projector_resolution"]
        self.ctx = ctx
        self.render_size: tuple[int, int] = (int(res["width"]), int(res["height"]))
        self.output_size: tuple[int, int] = self.render_size
        self.layer_stack = LayerStack(ctx, self.render_size)
        self.intensity_stage = IntensityStage(ctx, self.render_size, intensity)
        self.warp_stage = WarpStage(ctx, self.render_size, self.output_size)
        self.mask_stage = MaskStage(ctx, self.output_size)
        self.overlay_stage = OverlayStage(ctx, self.output_size)
        super().__init__(
            {
                "layers": self.layer_stack,
                "intensity": self.intensity_stage,
                "warp": self.warp_stage,
                "mask": self.mask_stage,
                "overlay": self.overlay_stage,
                "final": PassThroughStage(),
            }
        )
        self.tv_quad_out: list[list[float]] = []
        self.tv_quad_wall: list[list[float]] = []
        self.set_room_profile(room_profile)

    @property
    def intensity(self) -> float:
        return self.intensity_stage.intensity

    @intensity.setter
    def intensity(self, value: float) -> None:
        self.intensity_stage.intensity = value

    def add_layer(self, layer: Layer) -> None:
        self.layer_stack.add_layer(layer)

    def set_overlay(self, layer: Layer | None) -> None:
        old = self.overlay_stage.overlay
        if layer is not None:
            layer.setup(self.ctx, self.output_size)
        self.overlay_stage.overlay = layer
        if old is not None and old is not layer:
            old.release()

    def set_stats_overlay(self, layer: Layer | None) -> None:
        old = self.overlay_stage.stats_overlay
        if layer is not None:
            layer.setup(self.ctx, self.output_size)
        self.overlay_stage.stats_overlay = layer
        if old is not None and old is not layer:
            old.release()

    def set_room_profile(self, profile: dict[str, Any]) -> None:
        """Apply the warp and the mask. The projector resolution cannot change while running."""
        res = profile["projector_resolution"]
        if (int(res["width"]), int(res["height"])) != self.render_size:
            raise ValueError(
                f"projector_resolution changed from {self.render_size} to {res}; restart the renderer"
            )
        tv_quad = profile_tv_quad(profile)
        mask = profile["mask"]
        self.warp_stage.set_quad(profile["wall_warp_quad"])
        self.mask_stage.set_mask(tv_quad, float(mask["dilation_px"]), float(mask["feather_px"]))
        self.tv_quad_out = tv_quad.tolist()
        self.tv_quad_wall = geometry.apply_h(geometry.invert_h(self.warp_stage.wall_to_out), tv_quad).tolist()


def profile_tv_quad(profile: dict[str, Any]) -> np.ndarray:
    """The TV quad of a profile in output pixels, from `tv_quad`, or derived from `tv_rect`."""
    if "tv_quad" in profile:
        return np.asarray(profile["tv_quad"], dtype=np.float64)
    return np.asarray(tv_rect_to_quad(profile["tv_rect"]), dtype=np.float64)
