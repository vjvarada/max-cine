"""Speaker layouts: channel counts and WAVEFORMATEXTENSIBLE masks to BS.1770 roles and weights."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("maxcine.audio")

# WAVEFORMATEXTENSIBLE speaker bits, in channel order (the lowest set bit is channel 0).
_FRONT, _LFE, _SURROUND = "front", "lfe", "surround"
_BIT_ROLE = {
    0x1: _FRONT,  # FL
    0x2: _FRONT,  # FR
    0x4: _FRONT,  # FC
    0x8: _LFE,
    0x10: _SURROUND,  # BL
    0x20: _SURROUND,  # BR
    0x40: _FRONT,  # FLC
    0x80: _FRONT,  # FRC
    0x100: _SURROUND,  # BC
    0x200: _SURROUND,  # SL
    0x400: _SURROUND,  # SR
}
_DEFAULT_ROLES = {
    1: [_FRONT],
    2: [_FRONT, _FRONT],
    6: [_FRONT, _FRONT, _FRONT, _LFE, _SURROUND, _SURROUND],  # FL FR FC LFE BL BR
    8: [_FRONT, _FRONT, _FRONT, _LFE, _SURROUND, _SURROUND, _SURROUND, _SURROUND],  # ... SL SR
}
SUPPORTED_CHANNELS = tuple(_DEFAULT_ROLES)
LOUDNESS_SURROUND_WEIGHT = 1.41  # BS.1770 power weight of Ls, Rs and the back surrounds
ONSET_SURROUND_WEIGHT = 0.7  # amplitude weight of the surrounds in the onset downmix


@dataclass(frozen=True)
class Layout:
    channels: int
    roles: tuple[str, ...]

    @property
    def loudness_weights(self) -> np.ndarray:
        """Power weights per channel (BS.1770). LFE is 0: excluded."""
        w = {_FRONT: 1.0, _LFE: 0.0, _SURROUND: LOUDNESS_SURROUND_WEIGHT}
        return np.array([w[r] for r in self.roles])

    @property
    def onset_weights(self) -> np.ndarray:
        """Amplitude weights of the beat downmix, normalised to sum 1. Stereo is the plain mean."""
        w = np.array([{_FRONT: 1.0, _LFE: 0.0, _SURROUND: ONSET_SURROUND_WEIGHT}[r] for r in self.roles])
        return w / w.sum()

    @property
    def lfe_index(self) -> int | None:
        return self.roles.index(_LFE) if _LFE in self.roles else None


def resolve_layout(channels: int, channel_mask: int | None = None) -> Layout:
    """Layout from the device channel mask when it is given and consistent, else from the count."""
    if channels not in SUPPORTED_CHANNELS and not channel_mask:
        raise ValueError(f"unsupported channel count {channels}; supported: {SUPPORTED_CHANNELS}")
    if channel_mask:
        bits = [b for b in sorted(_BIT_ROLE) if channel_mask & b]
        if len(bits) == channels and not channel_mask & ~sum(_BIT_ROLE):
            return Layout(channels, tuple(_BIT_ROLE[b] for b in bits))
        log.warning(
            "channel mask 0x%x does not match %d channels; assuming the default layout",
            channel_mask,
            channels,
        )
    if channels not in SUPPORTED_CHANNELS:
        raise ValueError(f"unsupported channel count {channels}; supported: {SUPPORTED_CHANNELS}")
    if channels > 2:
        log.info(
            "no channel mask: assuming the standard %d-channel layout (FL FR FC LFE BL BR [SL SR])", channels
        )
    return Layout(channels, tuple(_DEFAULT_ROLES[channels]))
