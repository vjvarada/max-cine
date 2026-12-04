import numpy as np
import pytest

from maxcine.render.layers.shared.letterbox import NO_BARS, Bars, LetterboxTracker, measure_bars

H, W = 144, 256


def picture(seed=0, lo=60, hi=230):
    """A busy, clearly-lit 144 x 256 frame."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([xx / W * 200 + 40, yy / H * 200 + 40, (xx + yy) % 97 + 100], axis=-1)
    noise = rng.integers(-20, 20, (H, W, 3))
    return np.clip(base + noise, lo, hi).astype(np.uint8)


def with_bars(frame, top=0, bottom=0, left=0, right=0, level=6):
    f = frame.copy()
    rng = np.random.default_rng(1)
    dark = rng.integers(0, level + 1, f.shape).astype(np.uint8)  # black with codec noise
    if top:
        f[:top] = dark[:top]
    if bottom:
        f[H - bottom :] = dark[H - bottom :]
    if left:
        f[:, :left] = dark[:, :left]
    if right:
        f[:, W - right :] = dark[:, W - right :]
    return f


def test_full_frame_has_no_bars():
    assert measure_bars(picture()) == NO_BARS


def test_scope_letterbox_239():
    # 2.39:1 inside 16:9: the picture is 107 rows of 144, so about 18 rows top and bottom.
    assert measure_bars(with_bars(picture(), top=18, bottom=18)) == Bars(18, 18, 0, 0)


def test_pillarbox_4_3():
    assert measure_bars(with_bars(picture(), left=32, right=32)) == Bars(0, 0, 32, 32)


def test_windowbox_both_ways():
    assert measure_bars(with_bars(picture(), top=10, bottom=10, left=20, right=20)) == Bars(10, 10, 20, 20)


def test_asymmetric_top_only_bar():
    assert measure_bars(with_bars(picture(), top=24)) == Bars(24, 0, 0, 0)


def test_subtitle_inside_the_bottom_bar_does_not_end_it():
    f = with_bars(picture(), top=18, bottom=18)
    # White subtitle strokes: every 4th pixel lit across the middle 60% of 6 rows (15% of the row).
    f[H - 12 : H - 6, int(W * 0.2) : int(W * 0.8) : 4] = 235
    assert measure_bars(f) == Bars(18, 18, 0, 0)


def test_all_black_frame_is_no_information():
    assert measure_bars(np.zeros((H, W, 3), np.uint8)) is None


def test_dark_scene_with_small_bright_object_is_no_information():
    f = np.full((H, W, 3), 3, np.uint8)
    f[60:84, 110:146] = 200  # a lamp in a dark room: "bars" of 60+ rows would be > 30%
    assert measure_bars(f) is None


def test_value_hysteresis_keeps_a_grey_row_inside_the_current_bar():
    f = with_bars(picture(), top=18, bottom=18)
    f[18:22] = int(0.095 * 255)  # luma 0.094: between threshold 0.08 and threshold + hysteresis 0.11
    # Seen fresh, grey above 0.08 is picture, so the bar ends at row 18.
    assert measure_bars(f).top == 18
    # Inside the current bar (22 rows), a row stays dark up to 0.11.
    assert measure_bars(f, current=Bars(22, 18, 0, 0)).top == 22
    # Brighter than 0.11, it leaves the bar.
    f[18:22] = int(0.12 * 255)
    assert measure_bars(f, current=Bars(22, 18, 0, 0)).top == 18


def test_active_area_is_normalised_and_y_down():
    x0, y0, x1, y1 = Bars(top=18, bottom=36, left=0, right=64).active_area(W, H)
    assert (x0, y0) == (0.0, 18 / 144)
    assert x1 == pytest.approx(0.75)
    assert y1 == pytest.approx(1 - 36 / 144)


def test_tracker_adopts_the_first_measurement_at_once():
    tracker = LetterboxTracker(hold_frames=10)
    assert tracker.update(with_bars(picture(), top=18, bottom=18)) == Bars(18, 18, 0, 0)


def test_tracker_needs_hold_frames_to_change():
    tracker = LetterboxTracker(hold_frames=5)
    tracker.update(picture())
    boxed = with_bars(picture(), top=18, bottom=18)
    results = [tracker.update(boxed) for _ in range(5)]
    assert all(r == NO_BARS for r in results[:4])
    assert results[4] == Bars(18, 18, 0, 0)


def test_tracker_ignores_flicker_and_black_frames():
    tracker = LetterboxTracker(hold_frames=4)
    tracker.update(picture())
    boxed = with_bars(picture(), top=18, bottom=18)
    black = np.zeros((H, W, 3), np.uint8)
    for _ in range(20):  # alternating content never repeats 4 times in a row
        tracker.update(boxed)
        tracker.update(picture())
        tracker.update(black)
    assert tracker.bars == NO_BARS


def test_tracker_tolerates_one_pixel_jitter():
    tracker = LetterboxTracker(hold_frames=3, tolerance_px=2)
    tracker.update(with_bars(picture(), top=18, bottom=18))
    for top in (17, 19, 18, 19, 17):
        assert tracker.update(with_bars(picture(), top=top, bottom=18)) == Bars(18, 18, 0, 0)


def test_measure_rejects_a_wrong_shape():
    with pytest.raises(ValueError):
        measure_bars(np.zeros((H, W), np.uint8))
