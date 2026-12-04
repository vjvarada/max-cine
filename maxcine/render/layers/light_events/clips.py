"""Synthetic test clips for the light events: the TV picture, the audio features and the cuts.

`iter_clip(name, ...)` yields `(t, dt, inputs)` per render frame, with the inputs the layer reads:
`capture_frame`, `audio_features`, `cut_state` and `tv_quad_wall`. Used by the tests and by
`tools/light_events_preview.py`. Scenarios: strobe (10 Hz black/white), strobe_cool, explosion,
lightning, fire, cuts and click (a 120-180 BPM kick with bouncing loudness over a bright TV).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from maxcine.audio import AudioFeatures
from maxcine.capture import CaptureFrame
from maxcine.perception.cuts import CutState

SCENARIOS = ("strobe", "strobe_cool", "explosion", "lightning", "fire", "cuts", "click")
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
COOL_WHITE = (190, 215, 255)
HOT = (255, 190, 90)
EMBER = (255, 120, 40)
_NO_AUDIO_LUFS = -45.0


def solid(rgb: tuple[int, int, int], scale: float = 1.0) -> np.ndarray:
    px = np.clip(np.array(rgb, np.float64) * scale, 0, 255).astype(np.uint8)
    return np.broadcast_to(px, (144, 256, 3)).copy()


def _frame(rgb: np.ndarray, i: int, t: float) -> CaptureFrame:
    return CaptureFrame(
        small=rgb,
        medium=rgb,
        timestamp_ns=int(round(t * 1e9)),
        present_ns=None,
        source_size=(1920, 1080),
        frame_index=i,
        hdr=False,
    )


def _audio(
    t: float,
    lufs: float = _NO_AUDIO_LUFS,
    bass: float = 0.0,
    onset: float = 0.0,
    bpm: float = 0.0,
    phase: float = 0.0,
) -> AudioFeatures:
    return AudioFeatures(
        t=t,
        bpm=bpm,
        beat_phase=phase,
        beat_confidence=1.0 if bpm else 0.0,
        onset_strength=onset,
        momentary_lufs=lufs,
        short_term_lufs=lufs,
        bass_onset=bass,
    )


def default_quad(size: tuple[int, int]) -> list[list[float]]:
    w, h = size
    cx, cy, tw = w / 2, h * 0.4, w * 0.3
    th = tw * 9 / 16
    return [
        [cx - tw / 2, cy - th / 2],
        [cx + tw / 2, cy - th / 2],
        [cx + tw / 2, cy + th / 2],
        [cx - tw / 2, cy + th / 2],
    ]


def iter_clip(
    name: str,
    seconds: float = 10.0,
    fps: int = 60,
    size: tuple[int, int] = (256, 128),
    bpm: float = 150.0,
    shift: float = 0.0,
) -> Iterator[tuple[float, float, dict[str, Any]]]:
    """`shift` offsets the event times (explosion, lightning) so tests can vary them."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; one of {SCENARIOS}")
    quad = default_quad(size)
    dt = 1.0 / fps
    cuts_colours = [(40, 60, 140), (200, 120, 60), (60, 160, 90), (150, 150, 170), (230, 90, 90)]
    for i in range(int(round(seconds * fps))):
        t = i * dt
        audio = None
        cut = None
        if name in ("strobe", "strobe_cool"):
            # 10 Hz: 50 ms on, 50 ms off. The cool one starts dark (first bright frame = lightning).
            on = int(t * 20) % 2 == (1 if name == "strobe_cool" else 0)
            rgb = solid(COOL_WHITE if name == "strobe_cool" and on else WHITE if on else BLACK)
            audio = _audio(t, -30.0)
        elif name == "explosion":
            te = 2.0 + shift
            k = t - te
            lum = 0.0 if k < 0 else (1.0 if k < 0.25 else max(0.0, 1.0 - (k - 0.25) / 0.6))
            rgb = solid(HOT, lum)
            bass = 1.0 if 0 <= k < 0.06 else 0.0
            lufs = -32.0 if k < 0 else -14.0 - 12.0 * min(1.0, max(0.0, (k - 0.3) / 1.5))
            audio = _audio(t, lufs, bass, 1.0 if bass else 0.0)
        elif name == "lightning":
            tl = 2.0 + shift
            k = t - tl
            bright = (0 <= k < 0.07) or (0.25 <= k < 0.32)
            rgb = solid(COOL_WHITE if bright else (10, 12, 20))
            audio = _audio(t, -38.0)
        elif name == "fire":
            rgb = solid(EMBER, 0.9 + 0.1 * np.sin(2 * np.pi * 0.7 * t))
            audio = _audio(t, -28.0)
        elif name == "cuts":
            shot = int(t / 1.2)
            rgb = solid(cuts_colours[shot % len(cuts_colours)])
            first = i > 0 and int(((i - 1) * dt) / 1.2) != shot
            cut = CutState(
                is_cut=first, shot_id=shot, score=1.0 if first else 0.0, shot_start_ns=int(shot * 1.2e9)
            )
            audio = _audio(t, -28.0)
        else:  # click
            period = 60.0 / bpm
            ph = (t / period) % 1.0
            kick = (ph * period) < 0.08
            bounce = 6.0 * (1.0 - ph)
            audio = _audio(t, -22.0 + bounce - 3.0, 1.0 if kick else 0.0, 1.0 if kick else 0.0, bpm, ph)
            rgb = solid(HOT, 0.9)
        yield (
            t,
            dt,
            {
                "capture_frame": _frame(rgb, i, t),
                "audio_features": audio,
                "cut_state": cut,
                "tv_quad_wall": quad,
                "render_size": size,
            },
        )
