import numpy as np
import pytest

from fishmeasure.calibration import (
    Calibration,
    MarkerBoard,
    calibrate_from_board,
    calibrate_single_marker,
    fit_scale,
    scale_from_marker,
)
from fishmeasure.instances import InstanceMask
from fishmeasure.measure import measure_mask, measure_plane_polygons, measure_polygons
from fishmeasure.synthetic import FishShape, fish_outline, generate_scene, place


@pytest.fixture(scope="module")
def board():
    return MarkerBoard.preset("large")


def test_board_presets_and_roundtrip(tmp_path):
    for key in ("a4", "a3", "large", "xl"):
        b = MarkerBoard.preset(key)
        assert len(b.markers) >= 4
        for mid in b.markers:
            c = b.marker_object_corners(mid)
            assert (c[:, 0] <= b.width_cm + 1e-9).all() and (c[:, 1] <= b.height_cm + 1e-9).all()
    p = tmp_path / "b.yaml"
    MarkerBoard.preset("a3").save_yaml(p)
    b2 = MarkerBoard.load(p)
    assert b2.markers == MarkerBoard.preset("a3").markers


def test_scale_calibration_roundtrip():
    c = Calibration.from_scale(25.0)
    pts = np.array([[0, 0], [250, 0], [0, 500]])
    cm = c.to_plane(pts)
    assert np.allclose(cm, [[0, 0], [10, 0], [0, 20]])
    assert np.allclose(c.to_image(cm), pts)
    assert c.local_px_per_cm((100, 100)) == pytest.approx(25.0)
    c2 = Calibration.from_dict(c.to_dict())
    assert np.allclose(c2.H, c.H)


@pytest.mark.parametrize("tilt", [0, 25, 40])
def test_board_homography_recovers_true_plane(board, tilt):
    rng = np.random.default_rng(tilt)
    sc = generate_scene(rng, board, n_fish=2, tilt_deg=tilt)
    cal = calibrate_from_board(sc.image, board)
    assert cal is not None and cal.n_points >= 16
    assert cal.rms_cm < 0.05
    true = Calibration(sc.H_img_to_plane)
    probe = np.array([[400, 300], [800, 600], [1200, 900]], float)
    a, b = cal.to_plane(probe), true.to_plane(probe)
    # positions may differ by a rigid offset only if the board frame differs; distances must agree
    da = np.linalg.norm(a[1:] - a[:-1], axis=1)
    db = np.linalg.norm(b[1:] - b[:-1], axis=1)
    assert np.allclose(da, db, rtol=5e-3)


def test_straight_fish_length_is_accurate_after_tilt(board):
    rng = np.random.default_rng(3)
    errs = []
    for tilt in (0, 20, 35):
        sc = generate_scene(rng, board, n_fish=3, tilt_deg=tilt)
        cal = calibrate_from_board(sc.image, board)
        for poly, L in zip(sc.polygons_px, sc.lengths_cm):
            errs.append(abs(measure_polygons([poly], cal).length_cm - L) / L)
    assert np.mean(errs) < 0.01
    assert np.max(errs) < 0.02


def test_scale_only_calibration_fails_under_tilt(board):
    """Sanity check of the experiment's premise: ignoring perspective breaks at 40 degrees."""
    rng = np.random.default_rng(11)
    sc = generate_scene(rng, board, n_fish=3, tilt_deg=40)
    naive = scale_from_marker(sc.image, board.marker_size_cm, board.dictionary)
    good = calibrate_from_board(sc.image, board)
    e_naive = np.mean([abs(measure_polygons([p], naive).length_cm - L) / L for p, L in zip(sc.polygons_px, sc.lengths_cm)])
    e_good = np.mean([abs(measure_polygons([p], good).length_cm - L) / L for p, L in zip(sc.polygons_px, sc.lengths_cm)])
    assert e_good < e_naive


def test_single_marker_calibration_runs(board):
    sc = generate_scene(np.random.default_rng(5), board, n_fish=1, tilt_deg=10)
    cal = calibrate_single_marker(sc.image, board.marker_size_cm, board.dictionary)
    assert cal is not None
    L = sc.lengths_cm[0]
    assert abs(measure_polygons(sc.polygons_px, cal).length_cm - L) / L < 0.05


@pytest.mark.parametrize("bend", [0, 60, 110])
@pytest.mark.parametrize("angle", [0, 33, 90, 147])
def test_midline_is_rotation_invariant_and_follows_bends(bend, angle):
    L = 30.0
    p = place(fish_outline(FishShape(L, curvature=np.deg2rad(bend) / L)), 40, 40, angle)
    r = measure_plane_polygons([(p, [])], method="midline")
    assert abs(r.length_cm - L) / L < 0.02
    if bend >= 110:
        assert r.feret_cm < r.length_cm  # a straight calliper under-reads a bent fish
        assert r.straightness < 0.97


def test_measure_mask_from_pixels_matches_polygon():
    L = 25.0
    poly_cm = place(fish_outline(FishShape(L)), 20, 15, 20)
    cal = Calibration.from_scale(20.0)
    poly_px = poly_cm * 20.0
    m = InstanceMask.from_polygons([poly_px], (700, 900))
    r = measure_mask(m.crop, cal, offset=(m.x0, m.y0))
    assert abs(r.length_cm - L) / L < 0.015
    assert r.n_components == 1 and not r.fragmented


def test_fragmented_mask_falls_back_to_span():
    L = 30.0
    poly = place(fish_outline(FishShape(L)), 25, 15, 0) * 10.0
    m = InstanceMask.from_polygons([poly], (400, 600))
    x0, y0, x1, y1 = m.bbox
    mid = (x0 + x1) / 2
    cut = m.subtract_boxes([(mid - 15, 0, mid + 15, 400)])  # occluder across the middle
    r = measure_mask(cut.crop, Calibration.from_scale(10.0), offset=(cut.x0, cut.y0))
    assert r.fragmented and r.method == "feret_fallback"
    assert abs(r.length_cm - L) / L < 0.03


def test_fit_scale():
    true = np.array([10.0, 20.0, 30.0, 40.0])
    px = true * 17.3 + np.array([0.5, -0.4, 0.2, -0.1])
    s, info = fit_scale(px, true)
    assert s == pytest.approx(17.3, rel=1e-3)
    assert info["n"] == 4
