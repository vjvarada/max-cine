"""The capture thread shared by both backends: publish the newest frame, recover from errors, keep stats.

A backend subclasses `ThreadedSource` and implements, all on the capture thread:

- `_open()`: create the device and start capturing; raise `CaptureUnavailable` if it cannot.
- `_grab(timeout_ms) -> Grab | None`: wait for the next desktop image and downscale it on the GPU.
  None means no new image arrived in time (a static screen).
- `_close()`: release everything `_open` made. Must be safe after a partial `_open`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .frame import CaptureConfig, CaptureFrame, CaptureUnavailable
from .timebase import LatencyHistogram

log = logging.getLogger("maxcine.capture")

_START_TIMEOUT_S = 15.0
_REOPEN_DELAY_S = 0.5


@dataclass
class Grab:
    """One new desktop image, downscaled. Produced by a backend's `_grab`."""

    medium: np.ndarray
    small: np.ndarray
    present_ns: int | None
    source_size: tuple[int, int]
    hdr: bool
    acquired_ns: int  # perf_counter_ns when the backend got the image, before the GPU work
    missed: int = 0  # images the compositor produced that this grab skipped over
    protected: bool = False  # DRM content was masked out (reported only; no workaround)
    initial: bool = False  # first image after (re)starting: presented before we were listening


class ThreadedSource:
    backend = "base"

    def __init__(self, config: CaptureConfig | None = None):
        self.config = config or CaptureConfig()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: CaptureFrame | None = None
        self._index = 0
        self._latency = LatencyHistogram()
        self._interval = LatencyHistogram()
        self._process = LatencyHistogram()
        self._recent_ts: deque[int] = deque(maxlen=121)
        self._counters = {
            # no_new_image: every wait that published nothing. Of those, the backends count
            # timeouts (nothing changed within timeout_ms) and pointer_only (only the cursor moved).
            "no_new_image": 0, "timeouts": 0, "pointer_only": 0,
            "missed": 0, "errors": 0, "reopens": 0, "access_lost": 0, "protected": 0,
        }
        self._last_error: str | None = None
        self._started_ns: int | None = None
        self._info: dict[str, Any] = {}

    # ---- public API -----------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        ready = threading.Event()
        failure: list[BaseException] = []
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(ready, failure), name=f"maxcine-capture-{self.backend}", daemon=True
        )
        self._thread.start()
        if not ready.wait(_START_TIMEOUT_S):
            self.stop()
            raise CaptureUnavailable(f"{self.backend}: capture did not start within {_START_TIMEOUT_S:.0f} s")
        if failure:
            self._thread.join()
            self._thread = None
            err = failure[0]
            if isinstance(err, CaptureUnavailable):
                raise err
            raise CaptureUnavailable(f"{self.backend}: {err}") from err

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def latest(self) -> CaptureFrame | None:
        with self._lock:
            return self._latest

    def stats(self) -> dict[str, Any]:
        with self._lock:
            frames = self._index
            recent = list(self._recent_ts)
            out: dict[str, Any] = {
                "backend": self.backend,
                "running": self._thread is not None and self._thread.is_alive(),
                "frames": frames,
                **self._counters,
                "last_error": self._last_error,
                **self._info,
            }
            latency = self._latency.summary_ms()
            interval = self._interval.summary_ms()
            process = self._process.summary_ms()
            started = self._started_ns
        now = time.perf_counter_ns()
        out["uptime_s"] = round((now - started) / 1e9, 3) if started else 0.0
        out["fps_avg"] = round(frames / ((now - started) / 1e9), 2) if started and frames else 0.0
        if len(recent) >= 2 and recent[-1] > recent[0]:
            out["fps_recent"] = round((len(recent) - 1) / ((recent[-1] - recent[0]) / 1e9), 2)
        else:
            out["fps_recent"] = 0.0
        if latency["count"]:
            out["latency_kind"] = "present_to_available"
            out["latency"] = latency
        else:
            out["latency_kind"] = "capture_interval"
            out["latency"] = interval
        out["interval"] = interval
        out["process"] = process  # acquire -> available: the GPU downscale and readback
        out.update(self._memory())
        return out

    # ---- backend hooks ----------------------------------------------------------------------------------
    def _open(self) -> None:
        raise NotImplementedError

    def _grab(self, timeout_ms: int) -> Grab | None:
        raise NotImplementedError

    def _close(self) -> None:
        raise NotImplementedError

    def _memory(self) -> dict[str, Any]:
        return {}

    def _count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + n

    # ---- the thread -------------------------------------------------------------------------------------
    def _run(self, ready: threading.Event, failure: list[BaseException]) -> None:
        try:
            self._open()
        except BaseException as e:  # noqa: BLE001 - handed to start()
            failure.append(e)
            try:
                self._close()
            except Exception:  # noqa: BLE001
                log.exception("capture cleanup after a failed open")
            ready.set()
            return
        self._started_ns = time.perf_counter_ns()
        ready.set()
        last_log = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    grab = self._grab(self.config.timeout_ms)
                except Exception as e:  # noqa: BLE001 - every error is recoverable by reopening
                    self._recover(e)
                    continue
                if grab is None:
                    with self._lock:
                        self._counters["no_new_image"] += 1
                else:
                    self._publish(grab)
                if self.config.log_interval_s and time.monotonic() - last_log >= self.config.log_interval_s:
                    last_log = time.monotonic()
                    self._log_stats()
        finally:
            try:
                self._close()
            except Exception:  # noqa: BLE001
                log.exception("capture cleanup")

    def _publish(self, g: Grab) -> None:
        now = time.perf_counter_ns()
        with self._lock:
            prev = self._latest
            self._index += 1
            frame = CaptureFrame(
                small=g.small,
                medium=g.medium,
                timestamp_ns=now,
                present_ns=g.present_ns,
                source_size=g.source_size,
                frame_index=self._index,
                hdr=g.hdr,
            )
            self._latest = frame
            self._recent_ts.append(now)
            self._counters["missed"] += g.missed
            self._counters["protected"] += int(g.protected)
            if g.present_ns is not None and not g.initial:
                self._latency.add(now - g.present_ns)
            if prev is not None and not g.initial:
                self._interval.add(now - prev.timestamp_ns)
            self._process.add(now - g.acquired_ns)

    def _recover(self, err: Exception) -> None:
        with self._lock:
            self._counters["errors"] += 1
            self._last_error = str(err)
        log.warning("%s capture error, reopening: %s", self.backend, err)
        try:
            self._close()
        except Exception:  # noqa: BLE001
            log.exception("capture cleanup during recovery")
        delay = 0.0  # first retry at once, then back off
        while not self._stop.wait(delay):
            delay = _REOPEN_DELAY_S
            try:
                self._open()
            except Exception as e:  # noqa: BLE001
                with self._lock:
                    self._last_error = f"reopen: {e}"
                try:
                    self._close()
                except Exception:  # noqa: BLE001
                    log.exception("capture cleanup after a failed reopen")
                continue
            with self._lock:
                self._counters["reopens"] += 1
            log.info("%s capture reopened", self.backend)
            return

    def _log_stats(self) -> None:
        s = self.stats()
        lat = s["latency"]
        log.info(
            "%s %s fps=%.1f %s p50=%sms p99=%sms frames=%d timeouts=%d missed=%d errors=%d",
            self.backend, s.get("device", "?"), s["fps_recent"], s["latency_kind"],
            lat["p50_ms"], lat["p99_ms"], s["frames"], s["timeouts"], s["missed"], s["errors"],
        )
