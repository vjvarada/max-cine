"""Windows media session (SMTC) reader and the tracker that publishes NowPlaying."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .extrapolate import extrapolate_position
from .model import NowPlaying, Publisher

# GlobalSystemMediaTransportControlsSessionPlaybackStatus values.
_STATUS = {0: "closed", 1: "opened", 2: "changing", 3: "stopped", 4: "playing", 5: "paused"}


@dataclass(frozen=True)
class SessionSnapshot:
    """One raw read of the current session. Times are epoch seconds."""

    app_id: str
    title: str
    artist: str
    timeline_pos_s: float
    last_updated_s: float
    duration_s: float | None
    rate: float
    status: str


SnapshotSource = Callable[[], SessionSnapshot | None]


class SmtcSource:
    """Reads the current SMTC session. Needs Windows and the pywinrt packages."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._manager = None

    def __call__(self) -> SessionSnapshot | None:
        return self._loop.run_until_complete(self._read())

    async def _read(self) -> SessionSnapshot | None:
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager as Manager,
        )

        if self._manager is None:
            self._manager = await Manager.request_async()
        session = self._manager.get_current_session()
        if session is None:
            return None
        props = await session.try_get_media_properties_async()
        tl = session.get_timeline_properties()
        info = session.get_playback_info()
        rate = info.playback_rate
        duration = (tl.end_time - tl.start_time).total_seconds()
        return SessionSnapshot(
            app_id=session.source_app_user_model_id,
            title=props.title or "",
            artist=props.artist or "",
            timeline_pos_s=tl.position.total_seconds(),
            last_updated_s=tl.last_updated_time.timestamp(),
            duration_s=duration if duration > 0 else None,
            rate=float(rate) if rate else 1.0,
            status=_STATUS.get(int(info.playback_status), "unknown"),
        )

    def close(self) -> None:
        self._loop.close()


def to_now_playing(
    snap: SessionSnapshot, now_s: float, youtube_id: str | None = None, metadata: dict | None = None
) -> NowPlaying:
    pos = extrapolate_position(
        snap.timeline_pos_s, snap.last_updated_s, now_s, snap.rate, snap.status == "playing", snap.duration_s
    )
    return NowPlaying(
        app_id=snap.app_id,
        title=snap.title,
        artist=snap.artist,
        position_s=pos,
        duration_s=snap.duration_s,
        playback_rate=snap.rate,
        status=snap.status,
        updated_at=now_s,
        youtube_id=youtube_id,
        metadata=metadata,
    )


class NowPlayingTracker:
    """Polls a snapshot source every `poll_s` (<= 0.25 s) and publishes NowPlaying.

    `youtube_id` / `metadata` are optional providers (see youtube.py); they are only
    consulted while the session looks like a browser.
    """

    def __init__(
        self,
        publisher: Publisher,
        source: SnapshotSource,
        poll_s: float = 0.25,
        clock: Callable[[], float] = time.time,
        youtube_id: Callable[[], str | None] | None = None,
        metadata: Callable[[str], dict | None] | None = None,
    ) -> None:
        self._pub = publisher
        self._source = source
        self.poll_s = min(poll_s, 0.25)
        self._clock = clock
        self._yt_id = youtube_id
        self._meta = metadata
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self) -> NowPlaying | None:
        snap = self._source()
        if snap is None:
            return None
        yt = self._yt_id() if self._yt_id else None
        meta = self._meta(yt) if (yt and self._meta) else None
        item = to_now_playing(snap, self._clock(), yt, meta)
        self._pub.publish(item)
        return item

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="now-playing", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        # Build the (loop-bound) source on this thread's behalf: SmtcSource owns its event loop.
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.poll_once()
            except Exception:  # noqa: BLE001  keep polling through transient WinRT errors
                pass
            self._stop.wait(max(0.0, self.poll_s - (time.monotonic() - t0)))
