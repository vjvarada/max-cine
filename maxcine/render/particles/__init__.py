"""Shared particle engine for wall layers (dust, rain, snow, embers). See AGENTS.md in this folder."""

from .camera_flow import CameraFlow, confidence_gate
from .curves import Curve, Palette
from .emitters import BoxEmitter, Emitter, LineEmitter, PointEmitter
from .forces import CameraWind, Drag, Force, Gravity, Turbulence, Wind
from .state import FIELDS, Particles
from .system import ParticleSystem
from .wall import TvFrame, border_fade, smoothstep

__all__ = [
    "FIELDS",
    "BoxEmitter",
    "CameraFlow",
    "CameraWind",
    "Curve",
    "Drag",
    "Emitter",
    "Force",
    "Gravity",
    "LineEmitter",
    "Palette",
    "ParticleSystem",
    "Particles",
    "PointEmitter",
    "Turbulence",
    "TvFrame",
    "Wind",
    "border_fade",
    "confidence_gate",
    "smoothstep",
]
