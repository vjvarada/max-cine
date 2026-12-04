"""Audio analysis: beat phase, loudness, delay line, config."""

import numpy as np
import pyloudnorm
import pytest

from maxcine.audio import AudioAnalyzer, AudioFeatures, DelayLine, NullTagger, audio_delay_ms

SR = 48000


def click_track(bpm: float, seconds: float, offset: float = 0.13, sr: int = SR, noise: float = 0.0):
    n = int(seconds * sr)
    x = np.zeros(n)
    rng = np.random.default_rng(1)
    period = 60.0 / bpm
    t = offset
    burst = int(0.01 * sr)
    env = np.exp(-np.arange(burst) / (0.002 * sr))
    tone = np.sin(2 * np.pi * 1000 * np.arange(burst) / sr)
    while t < seconds - 0.02:
        i = int(round(t * sr))
        x[i : i + burst] += 0.8 * env * tone
        t += period
    if noise:
        x += noise * rng.standard_normal(n)
    return x, offset, period


def run(analyzer, x, chunk=1024):
    out = []
    for i in range(0, len(x), chunk):
        out.extend(analyzer.feed(x[i : i + chunk]))
    return out


def phase_error_ms(frames, offset, period, after_s):
    errs = []
    for f in frames:
        if f.t < after_s:
            continue
        true = ((f.t - offset) / period) % 1.0
        d = (f.beat_phase - true + 0.5) % 1.0 - 0.5
        errs.append(d * period * 1000)
    return np.array(errs)


@pytest.mark.parametrize("bpm,offset", [(120, 0.13), (120, 0.37), (100, 0.2), (140, 0.05)])
def test_beat_phase_within_20ms_on_click_track(bpm, offset):
    x, off, period = click_track(bpm, 30, offset, noise=0.01)
    frames = run(AudioAnalyzer(SR, channels=1), x)
    last = frames[-1]
    assert last.bpm == pytest.approx(bpm, rel=0.01)
    err = phase_error_ms(frames, off, period, after_s=12)
    assert np.abs(err).max() <= 20.0, f"max {np.abs(err).max():.1f} ms, mean {err.mean():.1f}"
    assert last.beat_confidence > 0.3


def test_features_in_range_and_rate():
    x, *_ = click_track(120, 5)
    frames = run(AudioAnalyzer(SR, channels=1), x)
    assert len(frames) == 500  # 100 Hz
    assert all(0.0 <= f.beat_phase < 1.0 and 0.0 <= f.onset_strength <= 1.0 for f in frames)
    assert frames[0].tags == ()


def test_loudness_1khz_sine_matches_ebu_reference():
    # EBU R128 / BS.1770: 997 Hz stereo sine at -23 dBFS reads -23.0 LUFS.
    t = np.arange(SR * 6) / SR
    s = 10 ** (-23 / 20) * np.sin(2 * np.pi * 1000 * t)
    frames = run(AudioAnalyzer(SR, channels=2), np.stack([s, s], axis=1))
    assert frames[-1].momentary_lufs == pytest.approx(-23.0, abs=1.0)
    assert frames[-1].short_term_lufs == pytest.approx(-23.0, abs=1.0)


def test_loudness_matches_pyloudnorm_on_synthetic_signal():
    rng = np.random.default_rng(3)
    t = np.arange(SR * 8) / SR
    x = 0.1 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(len(t))
    x = np.stack([x, 0.7 * x], axis=1)
    frames = run(AudioAnalyzer(SR, channels=2), x)
    meter = pyloudnorm.Meter(SR)
    ref_short = meter.integrated_loudness(x[-3 * SR :])
    ref_mom = meter.integrated_loudness(x[-int(0.4 * SR) :])
    assert frames[-1].short_term_lufs == pytest.approx(ref_short, abs=1.0)
    assert frames[-1].momentary_lufs == pytest.approx(ref_mom, abs=1.0)


def test_silence_reports_floor():
    frames = run(AudioAnalyzer(SR, channels=2), np.zeros((SR, 2)))
    assert frames[-1].momentary_lufs == -70.0 and frames[-1].bpm == 0.0


def _f(t: float) -> AudioFeatures:
    return AudioFeatures(t, 0, 0, 0, 0, 0, 0)


def test_delay_line_delays_by_whole_hops():
    d = DelayLine(50)  # 5 hops at 100 Hz
    assert d.delay_frames == 5
    outs = [d.push(_f(i)) for i in range(10)]
    assert outs[:5] == [None] * 5
    assert [o.t for o in outs[5:]] == [0, 1, 2, 3, 4]


def test_delay_zero_passes_through():
    d = DelayLine(0)
    assert d.push(_f(1)).t == 1


def test_delay_rejects_negative():
    with pytest.raises(ValueError):
        DelayLine(-1)


def test_analyzer_applies_delay_and_calls_back():
    got = []
    a = AudioAnalyzer(SR, channels=1, delay_ms=200)
    a.on_update.append(got.append)
    frames = a.feed(np.zeros(SR))
    assert len(frames) == 100 - 20 and len(got) == len(frames)
    assert frames[0].t == pytest.approx(0.01)  # first published frame is the oldest, 200 ms behind


def test_tagger_is_pluggable_at_1hz():
    from maxcine.audio import Tag

    calls = []

    class T:
        def tag(self, samples, sample_rate):
            calls.append(len(samples))
            return (Tag("speech", 0.9),)

    frames = run(AudioAnalyzer(SR, channels=1, tagger=T()), np.zeros(SR * 3))
    assert len(calls) == 3 and calls[0] == SR
    assert frames[-1].tags == (Tag("speech", 0.9),)
    assert NullTagger().tag(np.zeros(10), SR) == ()


def test_audio_delay_ms_from_config():
    assert audio_delay_ms({}) == 0.0
    assert audio_delay_ms({"audio": {"delay_ms": 120}}) == 120.0


def test_config_schema_accepts_audio_delay():
    import json
    from pathlib import Path

    import jsonschema

    root = Path(__file__).resolve().parent.parent
    schema = json.loads((root / "schemas" / "config.schema.json").read_text(encoding="utf-8"))
    cfg = json.loads((root / "schemas" / "examples" / "config.example.json").read_text(encoding="utf-8"))
    jsonschema.validate(cfg, schema)  # audio stays optional
    cfg["audio"] = {"delay_ms": 120}
    jsonschema.validate(cfg, schema)
    cfg["audio"] = {"delay_ms": -1}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)
