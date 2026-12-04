r"""Run the TV capture for a while and print fps, delay percentiles and memory.

    uv run python tools/capture_probe.py --device "\\.\DISPLAY1" --seconds 600 --animate
    uv run python tools/capture_probe.py --device DISPLAY1 --seconds 60 --fallback
    uv run python tools/capture_probe.py --list

Desktop capture delivers a frame only when the screen changes. `--animate` opens a small window on the
captured display that changes colour every 10 ms, so the compositor presents at the refresh rate
(done-when 1). Without it, a static screen shows as timeouts and repeated frames, which is expected.

Nothing is written to disk. Frames stay in memory; the probe prints only their mean and spread
(a black or frozen capture shows up there).
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import sys
import time
from ctypes import wintypes

from maxcine.capture import CaptureConfig, CaptureSource, list_outputs, open_capture

MB = 1024 * 1024


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, int]:
    """Working set (RSS) and private commit of this process, in bytes."""
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    pmc = _ProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(pmc)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return {"rss": pmc.WorkingSetSize, "private": pmc.PagefileUsage}


def memory_line(src: CaptureSource) -> dict[str, float]:
    m = process_memory()
    s = src.stats()
    out = {"rss_mb": m["rss"] / MB, "private_mb": m["private"] / MB}
    if "gpu_local_bytes" in s:
        out["gpu_local_mb"] = s["gpu_local_bytes"] / MB
        out["gpu_nonlocal_mb"] = s["gpu_nonlocal_bytes"] / MB
    return out


def fmt_mem(m: dict[str, float]) -> str:
    return " ".join(f"{k}={v:.1f}" for k, v in m.items())


def keep_display_on(on: bool) -> None:
    """Ask Windows not to blank the display while the probe runs (released at the end)."""
    es_continuous, es_system, es_display = 0x80000000, 0x1, 0x2
    flags = es_continuous | (es_system | es_display if on else 0)
    ctypes.WinDLL("kernel32").SetThreadExecutionState(flags)


class Poller:
    """A stand-in consumer: polls `latest()` and checks the repeat-on-static invariant."""

    def __init__(self, src: CaptureSource):
        self.src = src
        self.polls = 0
        self.repeats = 0
        self.unique = 0
        self.violations = 0
        self._last = None
        self.report_state: dict = {}

    def poll(self) -> None:
        f = self.src.latest()
        self.polls += 1
        if f is None:
            return
        if self._last is not None and f.frame_index == self._last.frame_index:
            self.repeats += 1
            if f.timestamp_ns != self._last.timestamp_ns or f is not self._last:
                self.violations += 1
        else:
            self.unique += 1
        self._last = f


def report_line(t: float, src: CaptureSource, poller: Poller, prev: dict) -> str:
    mem = memory_line(src)
    prev.setdefault("warm_mem", mem)  # memory at the first progress line, after warm-up
    s = src.stats()
    lat = s["latency"]
    frames = s["frames"]
    window_fps = (frames - prev.get("frames", 0)) / max(1e-9, t - prev.get("t", 0.0))
    prev.update(frames=frames, t=t)
    f = src.latest()
    content = "no frame"
    if f is not None:
        content = f"small_mean={f.small.mean():.1f} small_std={f.small.std():.1f}"
    return (
        f"t={t:6.1f}s frames={frames} fps={window_fps:5.1f} {s['latency_kind']} p50={lat['p50_ms']}ms "
        f"p99={lat['p99_ms']}ms timeouts={s['timeouts']} pointer_only={s['pointer_only']} "
        f"missed={s['missed']} errors={s['errors']} "
        f"{fmt_mem(mem)} {content}"
    )


def run(src: CaptureSource, seconds: float, interval: float, animate_rect=None) -> Poller:
    poller = Poller(src)
    prev = poller.report_state
    t0 = time.perf_counter()
    next_report = interval

    def due() -> float:
        return time.perf_counter() - t0

    if animate_rect is None:
        while due() < seconds:
            poller.poll()
            if due() >= next_report:
                print(report_line(due(), src, poller, prev), flush=True)
                next_report += interval
            time.sleep(1 / 120)
        return poller

    import tkinter as tk

    ctypes.WinDLL("winmm").timeBeginPeriod(1)
    root = tk.Tk()
    root.title("maxcine capture probe")
    left, top = animate_rect[0] + 40, animate_rect[1] + 40
    root.geometry(f"240x135+{left}+{top}")
    root.attributes("-topmost", True)
    canvas = tk.Canvas(root, width=240, height=135, highlightthickness=0)
    canvas.pack()
    step = [0]

    def tick() -> None:
        nonlocal next_report
        step[0] += 1
        hue = step[0] % 256
        canvas.configure(bg=f"#{hue:02x}{(hue * 3) % 256:02x}{255 - hue:02x}")
        poller.poll()
        if due() >= next_report:
            print(report_line(due(), src, poller, prev), flush=True)
            next_report += interval
        if due() >= seconds:
            root.destroy()
            return
        root.after(10, tick)

    root.after(10, tick)
    root.mainloop()
    ctypes.WinDLL("winmm").timeEndPeriod(1)
    return poller


def main() -> int:
    faulthandler.enable()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None, help=r'output name, e.g. "\\.\DISPLAY1" (default: primary)')
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--fallback", action="store_true", help="force Windows.Graphics.Capture")
    ap.add_argument("--no-auto-fallback", action="store_true", help="fail instead of falling back")
    ap.add_argument("--animate", action="store_true", help="animate a small window on the captured display")
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between progress lines")
    ap.add_argument("--list", action="store_true", help="list the outputs and exit")
    args = ap.parse_args()

    ctypes.WinDLL("user32").SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # physical pixels
    outputs = list_outputs()
    if args.list:
        for o in outputs:
            print(f"adapter {o.adapter_index} output {o.output_index}: {o.device_name} on {o.adapter_name} "
                  f"rect={o.desktop_rect} attached={o.attached} hdr={o.hdr} bpc={o.bits_per_color}")
        return 0

    config = CaptureConfig(device=args.device, force_fallback=args.fallback,
                           allow_fallback=not args.no_auto_fallback, log_interval_s=0)
    keep_display_on(True)
    try:
        src = open_capture(config)
        try:
            s = src.stats()
            print(f"probe: backend={s['backend']} api={s.get('api')} device={s.get('device')} "
                  f"adapter={s.get('adapter')} mode={s.get('mode_size')} refresh_hz={s.get('refresh_hz')} "
                  f"display_hdr={s.get('display_hdr')} cursor_off={s.get('cursor_off', 'n/a (not drawn)')} "
                  f"border_off={s.get('border_off', 'n/a (no border)')}", flush=True)
            if s.get("fallback_reason"):
                print(f"fallback_reason: {s['fallback_reason']}", flush=True)
            print(f"present_time: {s.get('present_time')}", flush=True)
            start_mem = memory_line(src)
            print(f"start: {fmt_mem(start_mem)}", flush=True)
            rect = None
            if args.animate:
                rects = [o.desktop_rect for o in outputs if o.device_name == s.get("device")]
                rect = rects[0] if rects else (0, 0, 0, 0)
            poller = run(src, args.seconds, args.interval, rect)
            end_mem = memory_line(src)
            s = src.stats()
        finally:
            src.stop()
    finally:
        keep_display_on(False)

    f_lat, f_proc = s["latency"], s["process"]
    print(f"end: {fmt_mem(end_mem)}")
    delta = {k: round(end_mem[k] - start_mem[k], 1) for k in end_mem if k in start_mem}
    warm_mem = poller.report_state.get("warm_mem", start_mem)
    warm_delta = {k: round(end_mem[k] - warm_mem[k], 1) for k in end_mem if k in warm_mem}
    summary = {
        "backend": s["backend"],
        "device": s.get("device"),
        "seconds": args.seconds,
        "frames": s["frames"],
        "fps_avg": s["fps_avg"],
        "refresh_hz": s.get("refresh_hz"),
        "latency_kind": s["latency_kind"],
        "latency_p50_ms": f_lat["p50_ms"],
        "latency_p99_ms": f_lat["p99_ms"],
        "latency_max_ms": f_lat["max_ms"],
        "process_p50_ms": f_proc["p50_ms"],
        "process_p99_ms": f_proc["p99_ms"],
        "no_new_image": s["no_new_image"],
        "timeouts_static": s["timeouts"],
        "pointer_only": s["pointer_only"],
        "missed": s["missed"],
        "errors": s["errors"],
        "reopens": s["reopens"],
        "protected_frames": s["protected"],
        "poller_unique_frames": poller.unique,
        "poller_repeat_polls": poller.repeats,
        "repeat_invariant_violations": poller.violations,
        "memory_start": {k: round(v, 1) for k, v in start_mem.items()},
        "memory_end": {k: round(v, 1) for k, v in end_mem.items()},
        "memory_delta": delta,
        "memory_warm": {k: round(v, 1) for k, v in warm_mem.items()},
        "memory_delta_from_warm": warm_delta,
        "access_lost": s.get("access_lost", 0),
        "latency_negative": f_lat["negative"],
    }
    print("summary: " + json.dumps(summary))
    return 0 if s["frames"] > 0 and poller.violations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
