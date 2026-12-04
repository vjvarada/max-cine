import json
import queue
import subprocess
import urllib.request

import pytest

from maxcine.context.now_playing import (
    CallbackPublisher,
    NowPlayingTracker,
    QueuePublisher,
    SessionSnapshot,
    YouTubeIdReceiver,
    data_api_metadata,
    extrapolate_position,
    ytdlp_metadata,
)


def test_rate_one():
    assert extrapolate_position(10.0, 100.0, 103.0, 1.0) == pytest.approx(13.0)


def test_rate_two():
    assert extrapolate_position(10.0, 100.0, 103.0, 2.0) == pytest.approx(16.0)


def test_paused_does_not_advance():
    assert extrapolate_position(10.0, 100.0, 160.0, 1.0, playing=False) == 10.0


def test_timeline_update_resets_anchor():
    before = extrapolate_position(10.0, 100.0, 105.0)
    after = extrapolate_position(4.0, 105.0, 105.0)  # player reports 4.0 at t=105
    assert before == pytest.approx(15.0)
    assert after == pytest.approx(4.0)


def test_seek_then_continue():
    assert extrapolate_position(300.0, 200.0, 202.5) == pytest.approx(302.5)


def test_clamped_to_duration_and_zero():
    assert extrapolate_position(58.0, 0.0, 10.0, duration_s=60.0) == 60.0
    assert extrapolate_position(1.0, 10.0, 5.0) == 1.0  # clock skew never goes backwards


def test_five_minute_drift_under_half_second():
    # Truth: media position = 12 + 1.25*(t-1000). The anchor is the last timeline update.
    truth = lambda t: 12.0 + 1.25 * (t - 1000.0)  # noqa: E731
    anchor_t = 1000.0
    worst = 0.0
    for i in range(0, 300 * 4):
        t = 1000.0 + i * 0.25
        worst = max(worst, abs(extrapolate_position(12.0, anchor_t, t, 1.25) - truth(t)))
    assert worst < 0.5


def snap(**kw):
    base = dict(
        app_id="msedge.exe", title="A Video", artist="Chan", timeline_pos_s=10.0,
        last_updated_s=100.0, duration_s=200.0, rate=1.0, status="playing",
    )  # fmt: skip
    base.update(kw)
    return SessionSnapshot(**base)


def test_tracker_publishes_extrapolated_item():
    pub = QueuePublisher()
    tr = NowPlayingTracker(pub, lambda: snap(), clock=lambda: 102.0)
    tr.poll_once()
    item = pub.queue.get_nowait()
    assert (item.title, item.app_id, item.status) == ("A Video", "msedge.exe", "playing")
    assert item.position_s == pytest.approx(12.0)
    assert item.updated_at == 102.0


def test_tracker_no_session_publishes_nothing():
    pub = QueuePublisher()
    assert NowPlayingTracker(pub, lambda: None).poll_once() is None
    assert pub.queue.empty()


def test_tracker_poll_capped_and_youtube_fields():
    got = []
    pub = CallbackPublisher()
    pub.subscribe(got.append)
    tr = NowPlayingTracker(
        pub, lambda: snap(), poll_s=5, clock=lambda: 100.0,
        youtube_id=lambda: "dQw4w9WgXcQ", metadata=lambda i: {"id": i},
    )  # fmt: skip
    assert tr.poll_s <= 0.25
    tr.poll_once()
    assert got[0].youtube_id == "dQw4w9WgXcQ" and got[0].metadata == {"id": "dQw4w9WgXcQ"}


def test_tracker_thread_runs_and_stops():
    pub = QueuePublisher()
    tr = NowPlayingTracker(pub, lambda: snap(), poll_s=0.01)
    tr.start()
    pub.queue.get(timeout=2)
    tr.stop()


class _Proc:
    def __init__(self, out, code=0):
        self.stdout, self.returncode = out, code


def test_ytdlp_metadata_mocked_and_never_downloads():
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return _Proc(json.dumps({"id": "dQw4w9WgXcQ", "title": "T", "duration": 212, "formats": [1]}))

    meta = ytdlp_metadata("dQw4w9WgXcQ", runner=runner)
    assert meta == {"id": "dQw4w9WgXcQ", "title": "T", "duration": 212}
    assert "--dump-json" in calls[0] and "--skip-download" in calls[0]


def test_ytdlp_metadata_failures_return_none():
    assert ytdlp_metadata("dQw4w9WgXcQ", runner=lambda c, **k: _Proc("", 1)) is None

    def boom(c, **k):
        raise subprocess.TimeoutExpired(c, 1)

    assert ytdlp_metadata("dQw4w9WgXcQ", runner=boom) is None
    with pytest.raises(ValueError):
        ytdlp_metadata("bad id; rm", runner=boom)


def test_data_api_needs_env_key(monkeypatch):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    assert data_api_metadata("dQw4w9WgXcQ", opener=lambda *a, **k: 1 / 0) is None
    monkeypatch.setenv("YOUTUBE_API_KEY", "k")
    seen = []

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return json.dumps({"items": [{"snippet": {"title": "T", "channelTitle": "C"}}]}).encode()

    def opener(url, timeout):
        seen.append(url)
        return R()

    meta = data_api_metadata("dQw4w9WgXcQ", opener=opener)
    assert meta["title"] == "T" and "key=k" in seen[0]


def test_receiver_accepts_post_on_loopback():
    r = YouTubeIdReceiver(port=0)
    r.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{r.port}/youtube",
            data=json.dumps({"id": "dQw4w9WgXcQ"}).encode(),
            headers={"content-type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=2).close()
        assert r.get_id() == "dQw4w9WgXcQ"
        with pytest.raises(ValueError):
            r.set_id("nope")
    finally:
        r.stop()


def test_queue_publisher_is_a_queue():
    assert isinstance(QueuePublisher().queue, queue.Queue)
