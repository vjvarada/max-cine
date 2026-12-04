"""Now-playing context: app, title, position, rate (SMTC) and optional YouTube id and metadata."""

from .extrapolate import extrapolate_position
from .metadata import data_api_metadata, fetch_metadata, ytdlp_metadata
from .model import CallbackPublisher, NowPlaying, Publisher, QueuePublisher
from .smtc import NowPlayingTracker, SessionSnapshot, SmtcSource, to_now_playing
from .youtube import CachedMetadata, YouTubeIdReceiver

__all__ = [
    "CachedMetadata",
    "CallbackPublisher",
    "NowPlaying",
    "NowPlayingTracker",
    "Publisher",
    "QueuePublisher",
    "SessionSnapshot",
    "SmtcSource",
    "YouTubeIdReceiver",
    "data_api_metadata",
    "extrapolate_position",
    "fetch_metadata",
    "to_now_playing",
    "ytdlp_metadata",
]
