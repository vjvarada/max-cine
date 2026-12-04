"""Turns a stream of audio chunks into delayed `AudioFeatures` and publishes them to callbacks."""

from __future__ import annotations

import numpy as np

from .beat import BeatTracker
from .delay import DelayLine
from .features import FEATURE_RATE_HZ, AudioFeatures, FeatureCallback, NullTagger, Tag, Tagger
from .loudness import LoudnessMeter

_TAG_PERIOD_S = 1.0


def audio_delay_ms(config: dict) -> float:
    """`audio.delay_ms` from a validated config dict (default 0: TV lag is not measured yet)."""
    return float(config.get("audio", {}).get("delay_ms", 0.0))


class AudioAnalyzer:
    """Beat, onset and loudness at 100 Hz, delayed by `delay_ms`, with optional 1 Hz tags.

    `feed` takes float audio of shape (n, channels) or (n,). Published frames go to every callback
    in `on_update`, from the thread that called `feed`. Nothing is played.
    """

    def __init__(
        self,
        sample_rate: int,
        channels: int = 2,
        delay_ms: float = 0.0,
        tagger: Tagger | None = None,
    ) -> None:
        if sample_rate % FEATURE_RATE_HZ:
            raise ValueError(f"sample rate {sample_rate} is not a multiple of {FEATURE_RATE_HZ}")
        self.sample_rate = sample_rate
        self.channels = channels
        self.hop = sample_rate // FEATURE_RATE_HZ
        self.on_update: list[FeatureCallback] = []
        self.tagger: Tagger = tagger or NullTagger()
        self._beat = BeatTracker(sample_rate, self.hop)
        self._loud = LoudnessMeter(sample_rate, self.hop, channels)
        self.delay = DelayLine(delay_ms)
        self._rest = np.zeros((0, channels))
        self._hops_done = 0
        self._tag_buf = np.zeros(sample_rate)
        self._tags: tuple[Tag, ...] = ()
        self._next_tag = int(_TAG_PERIOD_S * FEATURE_RATE_HZ)

    def feed(self, audio: np.ndarray) -> list[AudioFeatures]:
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        x = np.concatenate([self._rest, x])
        n = x.shape[0] // self.hop
        if n == 0:
            self._rest = x
            return []
        whole, self._rest = x[: n * self.hop], x[n * self.hop :]
        mono = whole.mean(axis=1)
        beat = self._beat.process(mono)
        mom, short = self._loud.process(whole)
        self._tag_buf = np.concatenate([self._tag_buf, mono])[-self.sample_rate :]
        published = []
        for i in range(n):
            self._hops_done += 1
            if self._hops_done >= self._next_tag:
                self._next_tag += int(_TAG_PERIOD_S * FEATURE_RATE_HZ)
                self._tags = tuple(self.tagger.tag(self._tag_buf, self.sample_rate))
            frame = AudioFeatures(
                t=self._hops_done / FEATURE_RATE_HZ,
                bpm=float(beat[i, 0]),
                beat_phase=float(beat[i, 1]),
                beat_confidence=float(beat[i, 2]),
                onset_strength=float(beat[i, 3]),
                momentary_lufs=float(mom[i]),
                short_term_lufs=float(short[i]),
                tags=self._tags,
            )
            out = self.delay.push(frame)
            if out is not None:
                published.append(out)
                for cb in self.on_update:
                    cb(out)
        return published
