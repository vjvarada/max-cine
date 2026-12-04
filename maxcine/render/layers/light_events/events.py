"""Light events from sound and picture: explosion, lightning and fire flicker.

Pure state machines, no GL. `LightEvents.update()` returns the three event levels (0..1, times
their peaks) for one frame. Rules that keep them safe:

- Every event rises over `attack_s` and falls over `decay_s` along a smoothstep, so the 10-90% rise
  is at least 0.6 * attack_s (>= 100 ms here) and the fall at least 0.6 * decay_s (>= 330 ms).
- At most one start per `MIN_GAP_S` (1.5 s) per type.
- Nothing is keyed to the beat. `bpm` and `beat_phase` are not read at all. A regular kick
  inhibits explosions (kick density gate), because 1.5 s is a whole number of beats at common
  tempos and a kick-triggered start would pulse in time with the music.
- New starts are blocked while the TV flashes (`blocked=True`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

MIN_GAP_S = 1.5
EXPLOSION, LIGHTNING, FIRE = 0, 1, 2
NAMES = ("explosion", "lightning", "fire")
COLOURS = np.array([[1.0, 0.50, 0.15], [0.72, 0.84, 1.0], [1.0, 0.40, 0.08]], np.float32)
PEAKS = (0.60, 0.45, 0.35)  # display-encoded level at intensity 1, next to the TV edge
ATTACK_S = (0.20, 0.18, 0.60)
DECAY_S = (1.40, 0.55, 0.80)

BASS_HIT = 0.7  # bass_onset needed for an explosion
KICK_DENSITY_MAX = 1  # bass hits in the last 2 s (before this one) that still allow an explosion
LOUDNESS_JUMP_LU = 4.0
BRIGHT_EXPLOSION = 0.5  # display-encoded mean luma of the TV frame
BRIGHT_LIGHTNING = 0.6
LIGHTNING_JUMP = 0.3
LIGHTNING_MAX_BASS = 0.3
FIRE_LUFS = (-42.0, -16.0)
SILENCE_LUFS = -70.0
PENDING_S = 0.5


def _lufs(v: float) -> float:
    return SILENCE_LUFS if not np.isfinite(v) else float(max(v, SILENCE_LUFS))


@dataclass(frozen=True)
class TvLook:
    """What the events need from a TV frame: display-encoded 0..1 values."""

    luma: float
    rgb: np.ndarray  # mean colour of the whole frame
    edge_rgb: np.ndarray  # mean colour of the outer 10% ring


def tv_look(small: np.ndarray) -> TvLook:
    px = np.asarray(small)[::4, ::4].astype(np.float32) / 255.0
    h, w = px.shape[:2]
    m = max(1, int(round(min(h, w) * 0.1)))
    ring = np.ones((h, w), bool)
    ring[m:-m, m:-m] = False
    rgb = px.reshape(-1, 3).mean(axis=0)
    edge = px[ring].mean(axis=0)
    luma = float(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    return TvLook(luma, rgb, edge)


class Envelope:
    """Smoothstep attack then decay. `x` is the progress 0..1, level = peak * smoothstep(x)."""

    def __init__(self, attack_s: float, decay_s: float) -> None:
        self.attack_s, self.decay_s = attack_s, decay_s
        self.x = 0.0
        self.attacking = False
        self.peak = 0.0

    def trigger(self, strength: float = 1.0) -> None:
        self.attacking = True
        self.peak = float(np.clip(strength, 0.0, 1.0))

    def step(self, dt: float) -> float:
        if self.attacking:
            self.x = min(1.0, self.x + dt / self.attack_s)
            if self.x >= 1.0:
                self.attacking = False
        elif self.x > 0.0:
            self.x = max(0.0, self.x - dt / self.decay_s)
        return self.level

    @property
    def level(self) -> float:
        x = self.x
        return self.peak * x * x * (3.0 - 2.0 * x)

    @property
    def active(self) -> bool:
        return self.attacking or self.x > 0.0


class LightEvents:
    def __init__(self) -> None:
        self.env = [Envelope(ATTACK_S[i], DECAY_S[i]) for i in range(3)]
        self.fire_level = 0.0
        self.fire_on = False
        self._last_start = [-1e9] * 3
        self.starts: list[tuple[str, float]] = []  # (type, time) of every start, for tests and tools
        self._bass_prev = 0.0
        self._bass_hits: deque[float] = deque()
        self._lufs_base: float | None = None
        self._luma_base: float | None = None
        self._pending = (-1e9, 0.0)
        self._warm = 0.0
        self._mid = 0.0
        self._phase = np.zeros(2)
        self._t = 0.0

    def _start(self, kind: int, t: float, strength: float) -> bool:
        if t - self._last_start[kind] < MIN_GAP_S:
            return False
        self._last_start[kind] = t
        self.env[kind].trigger(strength)
        self.starts.append((NAMES[kind], t))
        return True

    def update(
        self, audio: Any, look: TvLook | None, t: float, dt: float, blocked: bool = False, scale: float = 1.0
    ) -> np.ndarray:
        """Advance one frame. `audio` and `look` may be None (that input is then neutral).

        `blocked` stops new starts (flashing TV); `scale` (0..1) weights the strength of a start.
        Returns the levels (explosion, lightning, fire), each already times its peak.
        """
        dt = float(np.clip(np.nan_to_num(dt, nan=0.0), 0.0, 0.25))
        self._t = t
        bass = float(np.clip(np.nan_to_num(getattr(audio, "bass_onset", 0.0)), 0.0, 1.0))
        lufs = (
            _lufs(float(getattr(audio, "momentary_lufs", SILENCE_LUFS)))
            if audio is not None
            else SILENCE_LUFS
        )
        hit = bass >= 0.5 > self._bass_prev
        self._bass_prev = bass
        prior_hits = sum(1 for h in self._bass_hits if t - h <= 2.0)
        if hit:
            self._bass_hits.append(t)
        while self._bass_hits and t - self._bass_hits[0] > 4.0:
            self._bass_hits.popleft()
        if self._lufs_base is None:
            self._lufs_base = lufs
        jump = lufs - self._lufs_base
        self._lufs_base += (lufs - self._lufs_base) * (1.0 - np.exp(-dt / 3.0))
        luma_jump = 0.0
        if look is not None:
            if self._luma_base is None:
                self._luma_base = look.luma
            luma_jump = look.luma - self._luma_base
            self._luma_base += (look.luma - self._luma_base) * (1.0 - np.exp(-dt / 0.8))

        if look is not None and not blocked:
            r, g, b = (float(v) for v in look.rgb)
            if hit and bass >= BASS_HIT and prior_hits <= KICK_DENSITY_MAX:
                self._pending = (t + PENDING_S, bass)  # momentary LUFS lags the hit by a few frames
            if self._pending[0] >= t and jump >= LOUDNESS_JUMP_LU and look.luma >= BRIGHT_EXPLOSION:
                if self._start(EXPLOSION, t, scale * self._pending[1]):
                    self._pending = (-1e9, 0.0)
            elif (
                look.luma >= BRIGHT_LIGHTNING
                and luma_jump >= LIGHTNING_JUMP
                and bass < LIGHTNING_MAX_BASS
                and b > r * 1.05
                and b >= g * 0.95
                and not self.env[LIGHTNING].active
            ):
                self._start(LIGHTNING, t, scale)

        # fire: sustained warm edge colours and mid loudness
        warm_now = 0.0
        if look is not None:
            er, eg, eb = (float(v) for v in look.edge_rgb)
            warm_now = float(er >= 0.35 and er > 1.4 * eb and er >= eg)
        mid_now = float(FIRE_LUFS[0] <= lufs <= FIRE_LUFS[1])
        self._warm += (warm_now - self._warm) * (1.0 - np.exp(-dt / 1.5))
        self._mid += (mid_now - self._mid) * (1.0 - np.exp(-dt / 1.0))
        if not self.fire_on and not blocked and self._warm > 0.7 and self._mid > 0.5:
            if t - self._last_start[FIRE] >= MIN_GAP_S:
                self.fire_on = True
                self._last_start[FIRE] = t
                self.starts.append(("fire", t))
        elif self.fire_on and (self._warm < 0.4 or self._mid < 0.3 or blocked):
            self.fire_on = False
        target = scale if self.fire_on else 0.0
        tau = ATTACK_S[FIRE] if target > self.fire_level else DECAY_S[FIRE]
        self.fire_level += (target - self.fire_level) * (1.0 - np.exp(-dt / tau))
        self._phase += 2.0 * np.pi * np.array([0.7, 1.3]) * dt  # slow noise: <= 1.3 Hz
        flick = 0.85 + 0.15 * np.sin(2.0 * np.pi * 1.7 * t)  # <= 2 Hz

        out = np.zeros(3, np.float32)
        out[EXPLOSION] = self.env[EXPLOSION].step(dt) * PEAKS[EXPLOSION]
        out[LIGHTNING] = self.env[LIGHTNING].step(dt) * PEAKS[LIGHTNING]
        out[FIRE] = self.fire_level * flick * PEAKS[FIRE]
        return out

    @property
    def fire_phase(self) -> tuple[float, float]:
        return float(self._phase[0]), float(self._phase[1])
