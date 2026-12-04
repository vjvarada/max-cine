"""MC-1.5: warp and mask math (pure numpy, no GL)."""

import numpy as np
import pytest

from maxcine.render.core import geometry as g

SQUARE = [[10, 10], [110, 10], [110, 60], [10, 60]]
SKEWED = [[40, 25], [1250, 5], [1180, 700], [90, 650]]


def test_homography_maps_the_four_corners():
    src = g.rect_quad(1280, 720)
    h = g.homography(src, SKEWED)
    assert np.allclose(g.apply_h(h, src), SKEWED, atol=1e-9)
    assert h[2, 2] == pytest.approx(1.0)


def test_homography_of_equal_quads_is_identity():
    assert np.allclose(g.homography(SQUARE, SQUARE), np.eye(3), atol=1e-12)


def test_homography_of_a_scale_and_shift():
    h = g.homography(g.rect_quad(2, 1), [[5, 7], [9, 7], [9, 9], [5, 9]])
    assert np.allclose(h, [[2, 0, 5], [0, 2, 7], [0, 0, 1]])
    assert np.allclose(g.apply_h(h, [1, 0.5]), [7, 8])


def test_invert_h_round_trips_points():
    h = g.homography(g.rect_quad(1280, 720), SKEWED)
    pts = np.array([[0, 0], [640, 360], [1279.5, 719.5], [3.25, 500]])
    assert np.allclose(g.apply_h(g.invert_h(h), g.apply_h(h, pts)), pts, atol=1e-7)
    assert np.allclose(g.invert_h(h) @ h / (g.invert_h(h) @ h)[2, 2], np.eye(3), atol=1e-9)


def test_apply_h_keeps_the_shape_of_one_point():
    assert g.apply_h(np.eye(3), [3, 4]).shape == (2,)
    assert g.apply_h(np.eye(3), [[3, 4]]).shape == (1, 2)


def test_homography_rejects_a_degenerate_quad():
    with pytest.raises(ValueError):
        g.homography(g.rect_quad(10, 10), [[0, 0], [5, 0], [10, 0], [0, 10]])


def test_dilate_square_grows_each_side():
    assert np.allclose(g.dilate_quad(SQUARE, 6), [[4, 4], [116, 4], [116, 66], [4, 66]])
    assert np.allclose(g.dilate_quad(SQUARE, 0), SQUARE)


def test_dilate_works_for_either_winding():
    ccw = SQUARE[::-1]
    assert np.allclose(g.dilate_quad(ccw, 6), np.array([[4, 4], [116, 4], [116, 66], [4, 66]])[::-1])


def test_dilated_rotated_quad_is_offset_by_px():
    from maxcine.profile import tv_rect_to_quad

    quad = tv_rect_to_quad({"cx": 300, "cy": 200, "width": 160, "height": 90, "rotation_deg": 17})
    grown = g.dilate_quad(quad, 5)
    # every grown corner is 5 px outside both edges that meet there
    d = g.quad_distance(grown, quad)
    assert np.allclose(d, 5.0)


def test_edge_planes_are_positive_outside():
    planes = g.edge_planes(SQUARE)
    assert np.allclose(np.linalg.norm(planes[:, :2], axis=1), 1)
    assert g.quad_distance([[60, 35]], SQUARE)[0] == pytest.approx(-25)
    assert g.quad_distance([[60, 0]], SQUARE)[0] == pytest.approx(10)


def test_edge_planes_reject_a_concave_quad():
    with pytest.raises(ValueError):
        g.edge_planes([[0, 0], [100, 0], [20, 20], [0, 100]])


def test_mask_alpha_black_inside_dilated_quad_and_feathers_outward():
    pts = np.array(
        [
            [60, 35],  # centre of the TV
            [10, 10],  # TV corner
            [60, 5],  # inside the 6 px dilation
            [60, 4],  # on the dilated edge
            [60, 0],  # 4 px into the 24 px feather
            [60, -8],  # 12 px into the feather
            [60, -20],  # past the feather
        ]
    )
    a = g.mask_alpha(pts, SQUARE, dilation_px=6, feather_px=24)
    assert np.allclose(a, [0, 0, 0, 0, 4 / 24, 12 / 24, 1])


def test_mask_alpha_without_feather_is_a_hard_edge():
    a = g.mask_alpha([[60, 4.5], [60, 3.5]], SQUARE, dilation_px=6, feather_px=0)
    assert a.tolist() == [0.0, 1.0]
