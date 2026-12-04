"""WASAPI loopback capture through PyAudioWPatch (Apache-2.0), multichannel, of a chosen endpoint.

This records what Windows is already playing to an output endpoint. It never plays audio and never
changes the Windows default device. `endpoint_match` picks the endpoint by a name substring (for
example the TV name in "LG TV (NVIDIA High Definition Audio)"); with no match it uses the default
render device. The loopback carries the endpoint's mix format, so a 5.1 or 7.1 HDMI endpoint gives
6 or 8 channels. Dolby Atmos through Windows Spatial Sound reaches the loopback as the endpoint's
mixed channels, not as objects.

If the endpoint's format changes, or the default device changes while following the default, the
stream is reopened and the analyzer is rebuilt for the new format.

Per-process loopback (AUDIOCLIENT_PROCESS_LOOPBACK, Windows 10 build 20348+) is a documented
follow-up: PyAudioWPatch does not expose `ActivateAudioInterfaceAsync`, so it needs a small COM
binding of its own. The playing app id comes from `maxcine.context.now_playing`.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from .analyzer import AudioAnalyzer

log = logging.getLogger("maxcine.audio")
_RECHECK_S = 3.0


def _info(dev: dict, default_index: int | None) -> dict:
    return {
        "index": int(dev["index"]),
        "name": dev["name"],
        "channels": int(dev["maxInputChannels"]),
        "sample_rate": int(dev["defaultSampleRate"]),
        "channel_mask": dev.get("channelMask"),
        "is_default": default_index is not None and int(dev["index"]) == default_index,
    }


def list_loopback_devices() -> list[dict]:
    """WASAPI loopback devices (one per output endpoint): index, name, channels, sample_rate, is_default."""
    import pyaudiowpatch as pa

    p = pa.PyAudio()
    try:
        try:
            default = int(p.get_default_wasapi_loopback()["index"])
        except Exception:  # no output device
            default = None
        return [_info(d, default) for d in p.get_loopback_device_info_generator()]
    finally:
        p.terminate()


def _pick(devices: list[dict], endpoint_match: str | None) -> dict:
    if endpoint_match:
        needle = endpoint_match.casefold()
        hits = [d for d in devices if needle in d["name"].casefold()]
        if hits:
            return hits[0]
        log.warning("no loopback endpoint matches %r; using the default render device", endpoint_match)
    for d in devices:
        if d["is_default"]:
            return d
    raise RuntimeError("no default render device to loop back")


class LoopbackCapture:
    """Captures one render endpoint and feeds an `AudioAnalyzer` on a worker thread."""

    def __init__(
        self,
        delay_ms: float = 0.0,
        tagger=None,
        frames_per_buffer: int = 1024,
        endpoint_match: str | None = None,
    ) -> None:
        import pyaudiowpatch as pa  # lazy: Windows only

        self._pa_mod = pa
        self.endpoint_match = endpoint_match
        self._pa = pa.PyAudio()
        try:
            self._dev = _pick(self._devices(), endpoint_match)
            self.analyzer = AudioAnalyzer(
                self._dev["sample_rate"], self._dev["channels"], delay_ms, tagger, self._dev["channel_mask"]
            )
        except Exception:
            self._pa.terminate()
            raise
        self._frames = frames_per_buffer
        self._q: queue.Queue[bytes] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._stream = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.dropped = 0
        self.reopens = 0

    # -- device facts ----------------------------------------------------------------------------

    @property
    def sample_rate(self) -> int:
        return self._dev["sample_rate"]

    @property
    def channels(self) -> int:
        return self._dev["channels"]

    @property
    def device_name(self) -> str:
        return self._dev["name"]

    def _devices(self) -> list[dict]:
        try:
            default = int(self._pa.get_default_wasapi_loopback()["index"])
        except Exception:
            default = None
        return [_info(d, default) for d in self._pa.get_loopback_device_info_generator()]

    # -- stream ----------------------------------------------------------------------------------

    def _callback(self, data, frame_count, time_info, status):  # runs on the PortAudio thread
        try:
            self._q.put_nowait(bytes(data))
        except queue.Full:
            self.dropped += 1
        return (None, self._pa_mod.paContinue)

    def _open(self) -> None:
        self._stream = self._pa.open(
            format=self._pa_mod.paFloat32,
            channels=self._dev["channels"],
            rate=self._dev["sample_rate"],
            input=True,
            input_device_index=self._dev["index"],
            frames_per_buffer=self._frames,
            stream_callback=self._callback,
        )

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            finally:
                self._stream = None

    def _recheck(self) -> None:
        """Reopen when the endpoint's format or, if following the default, the default device changed."""
        import pyaudiowpatch as pa

        fresh = pa.PyAudio()  # PortAudio caches the device list, so look with a new instance
        try:
            default = int(fresh.get_default_wasapi_loopback()["index"])
            devs = [_info(d, default) for d in fresh.get_loopback_device_info_generator()]
            new = _pick(devs, self.endpoint_match)
        except Exception as e:
            log.debug("endpoint recheck failed: %s", e)
            return
        finally:
            fresh.terminate()
        keys = ("index", "name", "channels", "sample_rate", "channel_mask")
        # A dead stream (a failed reopen, e.g. the TV was switched off mid-swap) retries every recheck.
        if self._stream is not None and all(new[k] == self._dev[k] for k in keys):
            return
        log.info(
            "audio endpoint changed to %s (%d Hz, %d ch); reopening",
            new["name"],
            new["sample_rate"],
            new["channels"],
        )
        with self._lock:
            self._close_stream()
            self._pa.terminate()
            self._pa = pa.PyAudio()
            self._dev = new
            self.analyzer.set_format(new["sample_rate"], new["channels"], new["channel_mask"])
            while not self._q.empty():
                self._q.get_nowait()
            self._open()
            self.reopens += 1

    def _work(self) -> None:
        last_check = time.monotonic()
        while not self._stop.is_set():
            try:
                raw = self._q.get(timeout=0.2)
            except queue.Empty:
                raw = None
            if raw is not None:
                ch = self._dev["channels"]
                pcm = np.frombuffer(raw, dtype=np.float32)
                pcm = pcm[: len(pcm) // ch * ch].reshape(-1, ch)
                try:
                    self.analyzer.feed(pcm)
                except Exception:  # one bad buffer must not end the worker thread
                    log.exception("audio analysis failed on a buffer; skipping it")
            if time.monotonic() - last_check >= _RECHECK_S:
                last_check = time.monotonic()
                try:
                    self._recheck()
                except Exception:
                    log.exception("could not reopen the audio endpoint")

    def start(self) -> None:
        self._open()
        self._thread = threading.Thread(target=self._work, name="maxcine-audio", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        with self._lock:
            self._close_stream()
        self._pa.terminate()
