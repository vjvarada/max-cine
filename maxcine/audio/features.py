"""Plain data the audio analysis publishes, and the pluggable tagger seam."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

FEATURE_RATE_HZ = 100
"""Features are published once per 10 ms hop (the contract asks for 50 to 100 Hz)."""

SILENCE_LUFS = -70.0
"""Floor used for loudness when the signal is below the BS.1770 absolute gate."""


@dataclass(frozen=True)
class Tag:
    """One audio event class and its score (0 to 1)."""

    label: str
    score: float


@dataclass(frozen=True)
class AudioFeatures:
    """One frame of audio features. `t` is stream time in seconds of the audio they describe."""

    t: float
    bpm: float
    beat_phase: float
    beat_confidence: float
    onset_strength: float
    momentary_lufs: float
    short_term_lufs: float
    tags: tuple[Tag, ...] = ()
    bass_onset: float = 0.0
    """0 to 1 onset of the LFE channel (0 when the stream has none)."""


class Tagger(Protocol):
    """Audio event classifier run at 1 Hz on the last second of mono audio.

    The EfficientAT implementation needs PyTorch and arrives with the GPU runtime (MC-3.2).
    """

    def tag(self, samples: np.ndarray, sample_rate: int) -> tuple[Tag, ...]: ...


class NullTagger:
    """Default tagger: reports no tags."""

    def tag(self, samples: np.ndarray, sample_rate: int) -> tuple[Tag, ...]:
        return ()


FeatureCallback = Callable[[AudioFeatures], None]
