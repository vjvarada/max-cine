"""Video metadata: yt-dlp JSON (no download) or the YouTube Data API (key from the environment)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from typing import Any

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def watch_url(video_id: str) -> str:
    if not _ID_RE.match(video_id):
        raise ValueError(f"not a YouTube video id: {video_id!r}")
    return f"https://www.youtube.com/watch?v={video_id}"


def ytdlp_metadata(video_id: str, runner=subprocess.run, timeout: float = 20.0) -> dict[str, Any] | None:
    """Metadata only: --dump-json with --skip-download, always. Nothing is fetched but JSON."""
    cmd = ["yt-dlp", "--dump-json", "--skip-download", "--no-playlist", watch_url(video_id)]
    try:
        r = runner(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        raw = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None
    keys = ("id", "title", "channel", "uploader", "duration", "categories", "tags", "description")
    return {k: raw.get(k) for k in keys if k in raw}


def data_api_metadata(
    video_id: str, opener=urllib.request.urlopen, timeout: float = 10.0
) -> dict[str, Any] | None:
    """YouTube Data API v3. Reads YOUTUBE_API_KEY from the environment; returns None if unset."""
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        return None
    qs = urllib.parse.urlencode({"part": "snippet,contentDetails", "id": video_id, "key": key})
    try:
        with opener(f"https://www.googleapis.com/youtube/v3/videos?{qs}", timeout=timeout) as resp:
            items = json.load(resp).get("items", [])
    except (OSError, ValueError):
        return None
    if not items:
        return None
    sn = items[0].get("snippet", {})
    return {
        "id": video_id,
        "title": sn.get("title"),
        "channel": sn.get("channelTitle"),
        "duration_iso8601": items[0].get("contentDetails", {}).get("duration"),
        "tags": sn.get("tags"),
        "description": sn.get("description"),
    }


def fetch_metadata(video_id: str) -> dict[str, Any] | None:
    return ytdlp_metadata(video_id) or data_api_metadata(video_id)
