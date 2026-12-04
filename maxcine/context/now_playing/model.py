"""The NowPlaying record and the Publisher protocol (MC-3.2 adapts this to the scene-state bus)."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class NowPlaying:
    app_id: str
    title: str
    artist: str = ""
    position_s: float = 0.0  # extrapolated to `updated_at`
    duration_s: float | None = None
    playback_rate: float = 1.0
    status: str = "unknown"  # closed|opened|changing|stopped|playing|paused|unknown
    updated_at: float = 0.0  # time.time() when position_s was computed
    youtube_id: str | None = None
    metadata: dict[str, Any] | None = None


class Publisher(Protocol):
    def publish(self, item: NowPlaying) -> None: ...


class CallbackPublisher:
    """Fan out to subscribed callbacks."""

    def __init__(self) -> None:
        self._subs: list[Callable[[NowPlaying], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, fn: Callable[[NowPlaying], None]) -> None:
        with self._lock:
            self._subs.append(fn)

    def publish(self, item: NowPlaying) -> None:
        with self._lock:
            subs = list(self._subs)
        for fn in subs:
            fn(item)


@dataclass
class QueuePublisher:
    """Put every item on a queue.Queue."""

    queue: queue.Queue[NowPlaying] = field(default_factory=queue.Queue)

    def publish(self, item: NowPlaying) -> None:
        self.queue.put(item)
