# Max Cine video id reporter (optional stub)

Chromium MV3 extension. Reports the current youtube.com video id to `http://127.0.0.1:8765/youtube`
and talks to nothing else.

Load it: `edge://extensions` or `chrome://extensions`, Developer mode, Load unpacked, pick this folder.
The app side is `YouTubeIdReceiver` in `maxcine/context/now_playing/youtube.py`
(`uv run python tools/now_playing_probe.py --with-extension`).
