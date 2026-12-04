"""Print live NowPlaying updates with a timestamp.

    uv run python tools/now_playing_probe.py [--seconds 20] [--with-extension]

Done-when 1: start a video in Edge or Chrome and note when the title line first appears.
Done-when 2: watch `pos` against the player's own clock; `--seconds 300` for the 5-minute run.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

from maxcine.context.now_playing import (
    CachedMetadata,
    CallbackPublisher,
    NowPlaying,
    NowPlayingTracker,
    SmtcSource,
    YouTubeIdReceiver,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--with-extension", action="store_true", help="listen on 127.0.0.1 for the extension")
    ap.add_argument("--metadata", action="store_true", help="look up metadata for the YouTube id")
    args = ap.parse_args()

    pub = CallbackPublisher()
    last: list[tuple | None] = [None]

    def show(n: NowPlaying) -> None:
        key = (n.app_id, n.title, n.status, n.youtube_id)
        marker = "CHANGE" if key != last[0] else "tick  "
        last[0] = key
        stamp = datetime.fromtimestamp(n.updated_at).strftime("%H:%M:%S.%f")[:-3]
        meta = (n.metadata or {}).get("title")
        pos = f"{n.position_s:8.2f}"
        dur = f"{n.duration_s:.1f}" if n.duration_s else "-"
        print(
            f"{stamp} {marker} {n.status:8} rate={n.playback_rate:g} pos={pos}/{dur} "
            f"{n.app_id} | {n.artist} - {n.title} yt={n.youtube_id} meta={meta}",
            flush=True,
        )

    pub.subscribe(show)
    recv = YouTubeIdReceiver() if args.with_extension else None
    if recv:
        recv.start()
    tracker = NowPlayingTracker(
        pub,
        SmtcSource(),
        youtube_id=recv.get_id if recv else None,
        metadata=CachedMetadata() if args.metadata else None,
    )
    tracker.start()
    try:
        time.sleep(args.seconds)
    finally:
        tracker.stop()
        if recv:
            recv.stop()


if __name__ == "__main__":
    main()
