"""maxcine.audio: loopback capture and beat, onset and loudness features. See AGENTS.md.

LoopbackCapture lives in maxcine.audio.capture (needs Windows and PyAudioWPatch)."""

from .analyzer import AudioAnalyzer, audio_delay_ms, audio_endpoint_match, hop_for
from .beat import BeatTracker
from .delay import DelayLine
from .features import FEATURE_RATE_HZ, AudioFeatures, FeatureCallback, NullTagger, Tag, Tagger
from .layout import Layout, resolve_layout
from .loudness import LoudnessMeter

__all__ = [
    "FEATURE_RATE_HZ",
    "AudioAnalyzer",
    "AudioFeatures",
    "BeatTracker",
    "DelayLine",
    "FeatureCallback",
    "Layout",
    "LoudnessMeter",
    "NullTagger",
    "Tag",
    "Tagger",
    "audio_delay_ms",
    "audio_endpoint_match",
    "hop_for",
    "resolve_layout",
]
