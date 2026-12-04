"""Turns a stream of audio chunks into delayed `AudioFeatures` and publishes them to callbacks."""

from __future__ import annotations

import logging

import numpy as np

from .beat import BeatTracker, EnergyOnset
from .delay import DelayLine
from .features import FEATURE_RATE_HZ, AudioFeatures, FeatureCallback, NullTagger, Tag, Tagger
from .layout import Layout, resolve_layout
from .loudness import LoudnessMeter

_TAG_PERIOD_S = 1.0
log = logging.getLogger("maxcine.audio")


def audio_delay_ms(config: dict) -> float:
    """`audio.delay_ms` from a validated config dict (default 0: TV lag is not measured yet)."""
    return float(config.get("audio", {}).get("delay_ms", 0.0))


def audio_endpoint_match(config: dict) -> str | None:
    """`audio.output.endpoint_name_contains` from a validated config dict (None: the default device)."""
    return config.get("audio", {}).get("output", {}).get("endpoint_name_contains") or None


def hop_for(sample_rate: int) -> int:
    """Samples per 10 ms hop. Rates that are not a multiple of 100 Hz (22.05 kHz, 11.025 kHz) are refused."""
    if sample_rate <= 0 or sample_rate % FEATURE_RATE_HZ:
        raise ValueError(
            f"unsupported sample rate {sample_rate} Hz: it must be a multiple of {FEATURE_RATE_HZ} Hz "
            "(for example 32000, 44100, 48000, 96000)"
        )
    return sample_rate // FEATURE_RATE_HZ


class AudioAnalyzer:
    """Beat, onset and loudness at 100 Hz, delayed by `delay_ms`, with optional 1 Hz tags.

    `feed` takes float audio of shape (n, channels) or (n,). Layouts of 1, 2, 6 (5.1) and 8 (7.1)
    channels are supported; `channel_mask` (WAVEFORMATEXTENSIBLE) overrides the count-based guess.
    `set_format` rebuilds the analysis state when the stream's rate or channels change; `feed` does
    that by itself when the channel count changes. Published frames go to every callback in
    `on_update`, from the thread that called `feed`. Nothing is played.
    """

    def __init__(
        self,
        sample_rate: int,
        channels: int = 2,
        delay_ms: float = 0.0,
        tagger: Tagger | None = None,
        channel_mask: int | None = None,
    ) -> None:
        self.on_update: list[FeatureCallback] = []
        self.tagger: Tagger = tagger or NullTagger()
        self.delay = DelayLine(delay_ms)
        self._hops_done = 0
        self._next_tag = int(_TAG_PERIOD_S * FEATURE_RATE_HZ)
        self.set_format(sample_rate, channels, channel_mask)

    def set_format(self, sample_rate: int, channels: int, channel_mask: int | None = None) -> None:
        """Adopt a new stream format. Drops the partial hop and the tracker state; stream time goes on."""
        hop = hop_for(sample_rate)
        layout: Layout = resolve_layout(channels, channel_mask)
        self.sample_rate, self.channels, self.hop, self.layout = sample_rate, channels, hop, layout
        self._onset_w = layout.onset_weights
        self._beat = BeatTracker(sample_rate, hop)
        self._loud = LoudnessMeter(sample_rate, hop, channels, layout)
        self._bass = EnergyOnset() if layout.lfe_index is not None else None
        self._rest = np.zeros((0, channels))
        self._tag_buf = np.zeros(sample_rate)
        self._tags: tuple[Tag, ...] = ()

    def feed(self, audio: np.ndarray) -> list[AudioFeatures]:
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] != self.channels:
            log.warning(
                "channel count changed from %d to %d; rebuilding the analyzer", self.channels, x.shape[1]
            )
            self.set_format(self.sample_rate, x.shape[1])
        x = np.concatenate([self._rest, x])
        n = x.shape[0] // self.hop
        if n == 0:
            self._rest = x
            return []
        whole, self._rest = x[: n * self.hop], x[n * self.hop :]
        mono = whole @ self._onset_w  # onset downmix: surrounds at 0.7, LFE left out
        beat = self._beat.process(mono)
        bass = self._bass.process(whole[:, self.layout.lfe_index], self.hop) if self._bass else np.zeros(n)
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
                bass_onset=float(bass[i]),
            )
            out = self.delay.push(frame)
            if out is not None:
                published.append(out)
                for cb in self.on_update:
                    cb(out)
        return published
