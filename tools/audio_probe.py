"""Print audio features live from WASAPI loopback of the default output, or from a synthetic click track.

    uv run python tools/audio_probe.py --seconds 10
    uv run python tools/audio_probe.py --synthetic 120 --seconds 20
    uv run python tools/audio_probe.py --list         # loopback endpoints: channels, rate, default
    uv run python tools/audio_probe.py --endpoint "LG TV" --seconds 10   # loop back that endpoint
    uv run python tools/audio_probe.py --cpu          # CPU of one core on 60 s of 7.1 synthetic audio

Captures only. It never plays audio.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from maxcine.audio import AudioAnalyzer, AudioFeatures


def _print(f: AudioFeatures) -> None:
    if round(f.t * 100) % 10 == 0:  # 10 lines per second
        print(
            f"t={f.t:7.2f}s bpm={f.bpm:6.1f} phase={f.beat_phase:4.2f} conf={f.beat_confidence:4.2f} "
            f"onset={f.onset_strength:4.2f} M={f.momentary_lufs:6.1f} S={f.short_term_lufs:6.1f} LUFS"
        )


def _click_track(bpm: float, seconds: float, sr: int) -> np.ndarray:
    x = np.zeros(int(seconds * sr))
    burst = int(0.01 * sr)
    tone = np.exp(-np.arange(burst) / (0.002 * sr)) * np.sin(2 * np.pi * 1000 * np.arange(burst) / sr)
    t = 0.13
    while t < seconds - 0.02:
        i = int(t * sr)
        x[i : i + burst] += 0.8 * tone
        t += 60.0 / bpm
    return x + 0.01 * np.random.default_rng(0).standard_normal(len(x))


def measure_cpu(seconds: float = 60.0, sr: int = 48000, bpm: float = 120.0, channels: int = 8) -> float:
    """Percent of one core used to analyse `seconds` of `channels`-channel audio, fed in 1024-frame chunks."""
    x = _click_track(bpm, seconds, sr)
    x = np.stack([x] * channels, axis=1)
    a = AudioAnalyzer(sr, channels=channels)
    t0, c0 = time.perf_counter(), time.process_time()
    for i in range(0, len(x), 1024):
        a.feed(x[i : i + 1024])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    print(f"{channels} ch, {sr} Hz: {seconds:.0f} s of audio analysed in {wall:.2f} s wall, {cpu:.2f} s CPU")
    pct = 100.0 * cpu / seconds
    print(f"CPU: {pct:.1f}% of one core when real-time ({pct / 100:.3f} cores)")
    return pct


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--delay-ms", type=float, default=0.0)
    p.add_argument("--synthetic", type=float, metavar="BPM", help="use a click track instead of loopback")
    p.add_argument("--list", action="store_true", help="list loopback devices with channels and format")
    p.add_argument("--endpoint", metavar="NAME", help="loop back the endpoint whose name contains NAME")
    p.add_argument("--cpu", action="store_true", help="measure CPU on 60 s of synthetic audio")
    args = p.parse_args(argv)

    if args.list:
        from maxcine.audio.capture import list_loopback_devices

        for d in list_loopback_devices():
            mask = f" mask=0x{d['channel_mask']:x}" if d["channel_mask"] else ""
            star = " (default)" if d["is_default"] else ""
            print(f"[{d['index']}] {d['name']}: {d['channels']} ch, {d['sample_rate']} Hz{mask}{star}")
        return 0
    if args.cpu:
        return 0 if measure_cpu() < 100.0 else 1
    if args.synthetic:
        sr = 48000
        a = AudioAnalyzer(sr, channels=1, delay_ms=args.delay_ms)
        a.on_update.append(_print)
        x = _click_track(args.synthetic, args.seconds, sr)
        for i in range(0, len(x), 1024):
            a.feed(x[i : i + 1024])
        return 0

    from maxcine.audio.capture import LoopbackCapture

    cap = LoopbackCapture(delay_ms=args.delay_ms, endpoint_match=args.endpoint)
    print(f"loopback of: {cap.device_name} ({cap.sample_rate} Hz, {cap.channels} ch)", file=sys.stderr)
    cap.analyzer.on_update.append(_print)
    cap.start()
    try:
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        cap.stop()
    print(f"dropped buffers: {cap.dropped}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
