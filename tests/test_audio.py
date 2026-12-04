"""Audio analysis: beat phase, loudness, delay line, config."""

import numpy as np
import pytest

from maxcine.audio import (
    AudioAnalyzer,
    AudioFeatures,
    DelayLine,
    NullTagger,
    audio_delay_ms,
    audio_endpoint_match,
    resolve_layout,
)
from maxcine.audio.loudness import k_weight_biquads, k_weight_fir, k_weight_response

SR = 48000


def click_track(
    bpm: float,
    seconds: float,
    offset: float = 0.13,
    sr: int = SR,
    noise: float = 0.0,
    jitter_ms: float = 0.0,
    seed: int = 1,
):
    n = int(seconds * sr)
    x = np.zeros(n)
    rng = np.random.default_rng(seed)
    period = 60.0 / bpm
    t = offset
    burst = int(0.01 * sr)
    env = np.exp(-np.arange(burst) / (0.002 * sr))
    tone = np.sin(2 * np.pi * 1000 * np.arange(burst) / sr)
    while t < seconds - 0.02:
        i = int(round((t + rng.normal(0.0, jitter_ms / 1000.0)) * sr))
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


def to_channels(x, channels):
    """Click on every channel but the LFE (index 3 of 5.1 and 7.1)."""
    out = np.stack([x] * channels, axis=1)
    if channels >= 6:
        out[:, 3] = 0.0
    return out


@pytest.mark.parametrize("bpm,offset", [(120, 0.13), (120, 0.37), (100, 0.2), (140, 0.05)])
def test_beat_phase_within_20ms_on_click_track(bpm, offset):
    x, off, period = click_track(bpm, 30, offset, noise=0.01)
    frames = run(AudioAnalyzer(SR, channels=1), x)
    last = frames[-1]
    assert last.bpm == pytest.approx(bpm, rel=0.01)
    err = phase_error_ms(frames, off, period, after_s=12)
    assert np.abs(err).max() <= 20.0, f"max {np.abs(err).max():.1f} ms, mean {err.mean():.1f}"
    assert last.beat_confidence > 0.3


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("channels", [2, 6])
@pytest.mark.parametrize("jitter_ms,seed", [(0.0, 1), (5.0, 1), (5.0, 2), (5.0, 3)])
def test_beat_phase_within_20ms_both_rates_layouts_and_jitter(sr, channels, jitter_ms, seed):
    x, off, period = click_track(120, 30, 0.13, sr=sr, noise=0.01, jitter_ms=jitter_ms, seed=seed)
    frames = run(AudioAnalyzer(sr, channels=channels), to_channels(x, channels))
    err = phase_error_ms(frames, off, period, after_s=12)
    assert frames[-1].bpm == pytest.approx(120, rel=0.01)
    assert np.abs(err).max() <= 20.0, f"max {np.abs(err).max():.1f} ms"


def test_features_in_range_and_rate():
    x, *_ = click_track(120, 5)
    frames = run(AudioAnalyzer(SR, channels=1), x)
    assert len(frames) == 500  # 100 Hz
    assert all(0.0 <= f.beat_phase < 1.0 and 0.0 <= f.onset_strength <= 1.0 for f in frames)
    assert frames[0].tags == ()


def sine(db, seconds=8.0, sr=SR, freq=1000.0):
    return 10 ** (db / 20) * np.sin(2 * np.pi * freq * np.arange(int(sr * seconds)) / sr)


def multi(sig, channels, on):
    out = np.zeros((len(sig), channels))
    out[:, list(on)] = sig[:, None]
    return out


def final(x, channels, sr=SR):
    f = run(AudioAnalyzer(sr, channels=channels), x)[-1]
    return f.momentary_lufs, f.short_term_lufs


@pytest.mark.parametrize("sr", [44100, 48000])
def test_loudness_stereo_1khz_sine_minus23(sr):
    # BS.1770 / EBU R128: a stereo sine at -23 dBFS (both channels) reads -23.0 LUFS.
    s = sine(-23, sr=sr)
    m, st = final(np.stack([s, s], axis=1), 2, sr)
    assert m == pytest.approx(-23.0, abs=0.1) and st == pytest.approx(-23.0, abs=0.1)


@pytest.mark.parametrize("level", [-23.0, -33.0])
def test_loudness_ebu_tech3341_cases_1_and_2(level):
    # Tech 3341 cases 1 and 2: 1 kHz stereo sine at -23 and -33 LUFS; momentary and short-term +-0.1.
    s = sine(level, seconds=20)
    m, st = final(np.stack([s, s], axis=1), 2)
    assert m == pytest.approx(level, abs=0.1) and st == pytest.approx(level, abs=0.1)


@pytest.mark.parametrize("channels", [6, 8])
def test_loudness_front_channels_only_follow_bs1770(channels):
    # L, R, C each at -23 dBFS: power sums to 3/2 of the stereo case, +1.76 dB.
    m, st = final(multi(sine(-23), channels, (0, 1, 2)), channels)
    expected = -23.0 + 10 * np.log10(3 / 2)
    assert m == pytest.approx(expected, abs=0.2) and st == pytest.approx(expected, abs=0.2)


@pytest.mark.parametrize("channels,surround", [(6, 4), (6, 5), (8, 4), (8, 6), (8, 7)])
def test_loudness_surround_is_1_41_weighted(channels, surround):
    left, _ = final(multi(sine(-23), channels, (0,)), channels)
    sur, _ = final(multi(sine(-23), channels, (surround,)), channels)
    assert sur - left == pytest.approx(10 * np.log10(1.41), abs=0.05)  # +1.5 dB


@pytest.mark.parametrize("channels", [6, 8])
def test_loudness_lfe_only_is_excluded(channels):
    assert final(multi(sine(-10, freq=60), channels, (3,)), channels) == (-70.0, -70.0)


def test_loudness_window_lengths():
    # A 0.2 s burst after silence: momentary (400 ms) holds it, short-term (3 s) dilutes it by 15x.
    x = np.zeros((SR * 4, 2))
    s = sine(-23, seconds=0.4)
    x[SR * 2 : SR * 2 + len(s)] = s[:, None]
    frames = run(AudioAnalyzer(SR, channels=2), x)
    peak_m = max(f.momentary_lufs for f in frames)
    peak_s = max(f.short_term_lufs for f in frames)
    assert peak_m == pytest.approx(-23.0, abs=0.1)
    assert peak_s == pytest.approx(-23.0 + 10 * np.log10(0.4 / 3.0), abs=0.1)


def test_k_weighting_biquads_match_published_48k_coefficients():
    shelf, hp = k_weight_biquads(48000)
    assert shelf[0] == pytest.approx([1.53512485958697, -2.69169618940638, 1.19839281085285], abs=1e-9)
    assert shelf[1] == pytest.approx([1.0, -1.69065929318241, 0.73248077421585], abs=1e-9)
    assert hp[1] == pytest.approx([1.0, -1.99004745483398, 0.99007225036621], abs=1e-6)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_k_weighting_fir_within_0_1_db_of_the_iir(sr):
    f = np.geomspace(20, 20000, 500)
    h = k_weight_fir(sr)
    assert len(h) >= 2048
    fir = np.polyval(h[::-1], np.exp(-1j * 2 * np.pi * f / sr))
    err = 20 * np.log10(np.abs(fir) / np.abs(k_weight_response(sr, f)))
    assert np.abs(err).max() <= 0.1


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


def test_layouts_from_count_and_mask():
    assert resolve_layout(6).roles == ("front", "front", "front", "lfe", "surround", "surround")
    assert resolve_layout(8).loudness_weights.tolist() == [1, 1, 1, 0, 1.41, 1.41, 1.41, 1.41]
    side = resolve_layout(6, 0x60F)  # FL FR FC LFE SL SR
    assert side.roles == resolve_layout(6).roles and resolve_layout(8, 0x63F).lfe_index == 3
    # a mask that disagrees with the count falls back to the count
    assert resolve_layout(6, 0x3).roles == resolve_layout(6).roles
    with pytest.raises(ValueError, match="unsupported channel count 4"):
        resolve_layout(4)


def test_onset_downmix_excludes_lfe_and_weights_surrounds():
    w = resolve_layout(6).onset_weights
    assert w[3] == 0 and w[4] / w[0] == pytest.approx(0.7) and w.sum() == pytest.approx(1.0)
    assert resolve_layout(2).onset_weights.tolist() == [0.5, 0.5]


def test_bass_onset_follows_lfe_only():
    n = SR * 3
    lfe = np.zeros(n)
    lfe[SR : SR + 4800] = 0.5 * np.sin(2 * np.pi * 50 * np.arange(4800) / SR)
    frames = run(AudioAnalyzer(SR, channels=6), multi(lfe, 6, (3,)))
    assert max(f.bass_onset for f in frames if 0.95 < f.t < 1.15) > 0.9
    assert max(f.bass_onset for f in frames if f.t < 0.9) == 0.0
    assert all(f.bass_onset == 0.0 for f in run(AudioAnalyzer(SR, channels=2), np.zeros((SR, 2))))


def test_channel_count_change_rebuilds_instead_of_raising():
    a = AudioAnalyzer(SR, channels=2)
    a.feed(np.zeros((SR // 2 + 17, 2)))
    frames = a.feed(np.zeros((SR // 2, 6)))  # device switched to a 5.1 endpoint
    assert a.channels == 6 and len(frames) == 50
    assert a.feed(np.zeros((SR // 2, 8)))[-1].t == pytest.approx(1.5, abs=0.02)


def test_set_format_adopts_new_sample_rate_and_keeps_stream_time():
    a = AudioAnalyzer(48000, channels=2)
    t0 = a.feed(np.zeros((48000, 2)))[-1].t
    a.set_format(44100, 6)
    frames = a.feed(np.zeros((44100, 6)))
    assert a.hop == 441 and len(frames) == 100 and frames[-1].t == pytest.approx(t0 + 1.0)


@pytest.mark.parametrize("sr", [22050, 11025, 0])
def test_unsupported_sample_rate_fails_clearly(sr):
    with pytest.raises(ValueError, match="unsupported sample rate"):
        AudioAnalyzer(sr, channels=2)


def test_endpoint_match_from_config():
    assert audio_endpoint_match({}) is None
    assert audio_endpoint_match({"audio": {"output": {"endpoint_name_contains": "LG TV"}}}) == "LG TV"
    assert audio_endpoint_match({"audio": {"output": {"endpoint_name_contains": None}}}) is None


def test_loopback_endpoint_selection_by_name_with_default_fallback():
    pytest.importorskip("pyaudiowpatch")
    from maxcine.audio.capture import _pick

    devs = [
        {"index": 1, "name": "Speakers (Realtek) [Loopback]", "is_default": True},
        {"index": 2, "name": "LG TV (NVIDIA High Definition Audio) [Loopback]", "is_default": False},
    ]
    assert _pick(devs, "lg tv")["index"] == 2
    assert _pick(devs, "nonexistent")["index"] == 1
    assert _pick(devs, None)["index"] == 1


def test_config_schema_accepts_audio_output_endpoint():
    import json
    from pathlib import Path

    import jsonschema

    root = Path(__file__).resolve().parent.parent
    schema = json.loads((root / "schemas" / "config.schema.json").read_text(encoding="utf-8"))
    cfg = json.loads((root / "schemas" / "examples" / "config.example.json").read_text(encoding="utf-8"))
    for v in ("LG TV", None):
        cfg["audio"] = {"output": {"endpoint_name_contains": v}}
        jsonschema.validate(cfg, schema)
    cfg["audio"] = {"output": {"endpoint_name_contains": 5}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(cfg, schema)


class _FakeStream:
    def stop_stream(self):
        pass

    def close(self):
        pass


class _FakePyAudio:
    """Stands in for pyaudiowpatch.PyAudio: one stereo loopback endpoint, opens fail on demand."""

    fail_open = False
    opens = 0

    def get_default_wasapi_loopback(self):
        return {"index": 7}

    def get_loopback_device_info_generator(self):
        yield {"index": 7, "name": "LG TV [Loopback]", "maxInputChannels": 2, "defaultSampleRate": 48000}

    def open(self, **kw):
        if _FakePyAudio.fail_open:
            raise OSError("endpoint busy")
        _FakePyAudio.opens += 1
        return _FakeStream()

    def terminate(self):
        pass


def test_recheck_retries_after_a_failed_reopen(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("pyaudiowpatch")
    fake.PyAudio = _FakePyAudio
    fake.paFloat32 = 1
    fake.paContinue = 0
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake)
    from maxcine.audio.capture import LoopbackCapture

    _FakePyAudio.fail_open, _FakePyAudio.opens = False, 0
    cap = LoopbackCapture()
    cap._open()
    assert cap._stream is not None
    # The device's format changes and the reopen fails (e.g. the TV was switched off mid-swap).
    cap._dev = dict(cap._dev, channels=6)
    _FakePyAudio.fail_open = True
    with pytest.raises(OSError):
        cap._recheck()
    assert cap._stream is None
    # The endpoint is back with the same facts: the next recheck must reopen, not give up.
    _FakePyAudio.fail_open = False
    cap._recheck()
    assert cap._stream is not None
    assert cap.reopens == 1
