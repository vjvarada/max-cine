"""YouTube id from the optional browser extension, plus cached metadata lookups.

The extension (tools/browser-extension/) POSTs {"id": "<video id>"|null} to
http://127.0.0.1:<port>/youtube. The server binds to loopback only.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .metadata import fetch_metadata

DEFAULT_PORT = 8765
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


class YouTubeIdReceiver:
    def __init__(self, port: int = DEFAULT_PORT) -> None:
        self._id: str | None = None
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_OPTIONS(self):  # CORS preflight from the extension
                self._reply(204)

            def do_POST(self):
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    outer.set_id(body.get("id"))
                except (ValueError, AttributeError):
                    return self._reply(400)
                self._reply(204)

            def _reply(self, code: int) -> None:
                self.send_response(code)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "content-type")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def set_id(self, video_id: str | None) -> None:
        if video_id is not None and not _ID_RE.match(str(video_id)):
            raise ValueError("bad video id")
        with self._lock:
            self._id = video_id

    def get_id(self) -> str | None:
        with self._lock:
            return self._id

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class CachedMetadata:
    """Looks metadata up once per video id on a background thread; never blocks the poll loop."""

    def __init__(self, fetch: Callable[[str], dict | None] = fetch_metadata) -> None:
        self._fetch = fetch
        self._cache: dict[str, dict | None] = {}
        self._pending: set[str] = set()
        self._lock = threading.Lock()

    def __call__(self, video_id: str) -> dict | None:
        with self._lock:
            if video_id in self._cache:
                return self._cache[video_id]
            if video_id not in self._pending:
                self._pending.add(video_id)
                threading.Thread(target=self._work, args=(video_id,), daemon=True).start()
        return None

    def _work(self, video_id: str) -> None:
        result = self._fetch(video_id)
        with self._lock:
            self._cache[video_id] = result
            self._pending.discard(video_id)
