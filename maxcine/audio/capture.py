"""WASAPI loopback capture of the default render device through PyAudioWPatch (Apache-2.0).

This records what Windows is already playing. It never plays audio.

Per-process loopback (AUDIOCLIENT_PROCESS_LOOPBACK, Windows 10 build 20348+) is a documented
follow-up: PyAudioWPatch does not expose `ActivateAudioInterfaceAsync`, so it needs a small COM
binding of its own. The playing app id comes from `maxcine.context.now_playing`.
"""

from __future__ import annotations

import queue
import threading

import numpy as np

from .analyzer import AudioAnalyzer


class LoopbackCapture:
    """Captures the default render device and feeds an `AudioAnalyzer` on a worker thread."""

    def __init__(self, delay_ms: float = 0.0, tagger=None, frames_per_buffer: int = 1024) -> None:
        import pyaudiowpatch as pa  # lazy: Windows only

        self._pa_continue = pa.paContinue

        self._pa = pa.PyAudio()
        self._dev = self._pa.get_default_wasapi_loopback()
        self.sample_rate = int(self._dev["defaultSampleRate"])
        self.channels = int(self._dev["maxInputChannels"])
        self.device_name: str = self._dev["name"]
        if self.sample_rate % 100:
            self._pa.terminate()
            raise RuntimeError(f"loopback sample rate {self.sample_rate} Hz is not a multiple of 100")
        self.analyzer = AudioAnalyzer(self.sample_rate, self.channels, delay_ms, tagger)
        self._frames = frames_per_buffer
        self._q: queue.Queue[bytes] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._stream = None
        self._thread: threading.Thread | None = None
        self.dropped = 0

    def _callback(self, data, frame_count, time_info, status):  # runs on the PortAudio thread
        try:
            self._q.put_nowait(bytes(data))
        except queue.Full:
            self.dropped += 1
        return (None, self._pa_continue)

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            pcm = np.frombuffer(raw, dtype=np.float32).reshape(-1, self.channels)
            self.analyzer.feed(pcm)

    def start(self) -> None:
        import pyaudiowpatch as pa

        self._stream = self._pa.open(
            format=pa.paFloat32,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=self._dev["index"],
            frames_per_buffer=self._frames,
            stream_callback=self._callback,
        )
        self._thread = threading.Thread(target=self._work, name="maxcine-audio", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop_stream()
            self._stream.close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._pa.terminate()
