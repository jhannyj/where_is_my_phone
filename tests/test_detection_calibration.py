"""D-024: the planner's detection-range model is calibrated per blur
condition against the rendered red-pixel detector.

Data: data/calibration/ (detection_counts.csv = raw red-pixel counts,
detection_range.json = fitted parameters loaded by the planner), written by
``python -m wimp.calibrate_detection``. These tests check that the saved
calibration covers every run_trials condition, that the planner loads the
right entry, that the fit matches the saved measurements, and the helper
geometry of the calibration script (no rendering here).
"""

import json
import os

import numpy as np
import pytest
from pydrake.all import CameraInfo, RigidTransform, RotationMatrix

from wimp import NBV_Selection as nbv
from wimp import calibrate_detection as cal
from wimp.adding_noise.blur import RgbdBlurConfig
from wimp.adding_noise.run_trials import (
    BLUR_MODES,
    DEFAULT_KERNEL_SIZE,
    DEFAULT_SIGMAS,
    build_conditions,
)
from wimp.perception.zed_detector import RED_PIXEL_THRESHOLD_RANGE

JSON_PATH = nbv.DETECTION_CALIBRATION
CAL_DIR = os.path.dirname(JSON_PATH)
CSV_PATH = os.path.join(CAL_DIR, cal.COUNTS_CSV)
D020 = nbv.DetectionModel(2.0, 5.0, 0.95)


def _config(mode, sigma, kernel_size):
    return RgbdBlurConfig() if mode == "none" else RgbdBlurConfig(mode, sigma, kernel_size)


@pytest.fixture(scope="module")
def calibration():
    with open(JSON_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def by_key(calibration):
    return {c["key"]: c for c in calibration["conditions"]}


@pytest.fixture(scope="module")
def counts():
    return cal.read_counts_csv(CSV_PATH)


# ------------------------------------------------------------ saved data
def test_calibration_json_has_every_run_trials_condition(calibration, by_key):
    conditions = build_conditions(list(BLUR_MODES), list(DEFAULT_SIGMAS), DEFAULT_KERNEL_SIZE)
    keys = {nbv.blur_condition_key(_config(c.mode, c.sigma, c.kernel_size)) for c in conditions}
    assert len(keys) == len(conditions) == 10
    assert keys <= set(by_key)
    for key in keys:
        c = by_key[key]
        assert 0.0 <= c["full_range"] < c["zero_range"] <= 7.0
        assert 0.0 < c["max_detect"] <= nbv.MAX_DETECT
        assert c["fit"]["rmse_bins"] >= 0
    assert os.path.exists(os.path.join(CAL_DIR, cal.PLOT_PNG))
    # Provenance and validity: same camera and detector as the code now.
    assert calibration["camera"] == nbv.camera_signature()
    assert calibration["detector"]["threshold_range"] == list(RED_PIXEL_THRESHOLD_RANGE)


def test_planner_picks_the_entry_of_its_blur_config(by_key):
    for key, c in by_key.items():
        m = nbv.detection_model(_config(c["mode"], c["sigma"], c["kernel_size"]))
        assert (m.full_range, m.zero_range, m.max_detect) == (
            c["full_range"], c["zero_range"], c["max_detect"])
    clear = nbv.detection_model(RgbdBlurConfig())
    assert nbv.detection_model(None) == clear
    assert nbv.detection_model(RgbdBlurConfig("none", 0.0, 3)) == clear   # kernel irrelevant
    assert nbv.detection_model(RgbdBlurConfig("both", 1.5, 5)) == nbv.DetectionModel(
        by_key["both_s1.5_k5"]["full_range"], by_key["both_s1.5_k5"]["zero_range"],
        by_key["both_s1.5_k5"]["max_detect"])
    # A condition that was never calibrated is refused, not guessed.
    with pytest.raises(KeyError, match="calibrate_detection"):
        nbv.detection_model(RgbdBlurConfig("color", 2.5, 5))
    with pytest.raises(KeyError):
        nbv.detection_model(RgbdBlurConfig("color", 1.0, 7))


def test_stale_calibration_is_refused(tmp_path, calibration):
    for field, change in (("camera", {"fov_y": 1.0}),
                          ("detector", {"threshold_range": [10, 50]})):
        stale = dict(calibration)
        stale[field] = {**calibration[field], **change}
        path = tmp_path / f"{field}.json"
        path.write_text(json.dumps(stale))
        with pytest.raises(ValueError, match=field):
            nbv.detection_model(None, path=str(path))


def test_depth_blur_leaves_the_detection_range_unchanged(by_key):
    """Depth blur does not touch the colour image, so the red-pixel count,
    hence the fitted range, equals clear air; 'both' equals 'color'."""
    params = ("full_range", "zero_range", "max_detect")
    for s in DEFAULT_SIGMAS:
        k = DEFAULT_KERNEL_SIZE
        depth, color, both = (by_key[f"{m}_s{s:g}_k{k}"] for m in ("depth", "color", "both"))
        assert [depth[p] for p in params] == [by_key["none"][p] for p in params]
        assert [both[p] for p in params] == [color[p] for p in params]


@pytest.mark.xfail(strict=True, reason=(
    "D-024 measurement (2026-12-04): the Gaussian colour blur of the E-9 smoke "
    "proxy spreads the saturated red phone over neighbouring pixels that still "
    "pass the red mask, so blur INCREASES red-pixel counts and extends the "
    "detection range (data/calibration/detection_range.png). The planner uses "
    "the measured values. Strict: if a future smoke model makes this pass, "
    "remove the xfail and update D-024."))
def test_more_blur_never_extends_detection_range(by_key):
    k = DEFAULT_KERNEL_SIZE
    for mode in BLUR_MODES:
        seq = [by_key["none"]] + [by_key[f"{mode}_s{s:g}_k{k}"] for s in sorted(DEFAULT_SIGMAS)]
        for less, more in zip(seq, seq[1:]):
            assert more["zero_range"] <= less["zero_range"] + 1e-9
            assert more["full_range"] <= less["full_range"] + 1e-9


def test_csv_covers_both_surfaces_distances_bearings_and_yaws(counts, calibration):
    rows, keys = counts
    assert {c["key"] for c in calibration["conditions"]} <= set(keys)
    assert len(rows) == calibration["samples"]["accepted"]
    surfaces = np.array([r["surface"] for r in rows])
    assert np.sum(surfaces == "floor") >= 100 and np.sum(surfaces == "furniture") >= 100
    d = np.array([r["distance_m"] for r in rows])
    assert d.min() <= 0.8 and d.max() >= 4.5
    assert len(np.unique(np.round(d, 2))) >= 10
    b = np.array([r["bearing_deg"] for r in rows])
    assert b.min() <= -25 and b.max() >= 25
    assert len({r["rel_yaw_deg"] for r in rows}) >= 3
    # Counts are non-negative integers for every condition.
    for k in keys:
        n = np.array([r["red_px_" + k] for r in rows])
        assert np.all(n >= 0) and np.all(n == np.round(n))


def test_fitted_clear_model_roughly_matches_measured_hit_rates(counts):
    """At zero blur the planner's model follows the detector's measured hit
    rate (marginalised over the per-run threshold) within 0.15 at every
    distance, while the old D-020 model (2 m / 5 m) over-trusted far views."""
    rows, _ = counts
    d = np.round(np.array([r["distance_m"] for r in rows]), 2)
    h = cal.marginal_hit_rate([r["red_px_none"] for r in rows], RED_PIXEL_THRESHOLD_RANGE)
    model = nbv.detection_model()
    levels = np.unique(d)
    measured = np.array([h[d == lv].mean() for lv in levels])
    err = model.p_range(levels) - measured
    assert np.max(np.abs(err)) <= 0.15, dict(zip(levels.tolist(), np.round(err, 3).tolist()))
    assert np.sqrt(np.mean(err ** 2)) <= 0.08
    old_err = D020.p_range(levels) - measured
    assert np.max(old_err) >= 0.3   # old model: far views counted as near-certain looks


def test_refitting_the_saved_counts_reproduces_the_saved_parameters(counts, calibration):
    rows, keys = counts
    refit = cal.fit_all(rows, keys, tuple(calibration["detector"]["threshold_range"]),
                        cal.calibration_conditions())
    saved = {c["key"]: c for c in calibration["conditions"]}
    for c in refit:
        for p in ("full_range", "zero_range", "max_detect"):
            assert c[p] == pytest.approx(saved[c["key"]][p], abs=1e-9), (c["key"], p)


# ------------------------------------------------------------ fitting helpers
def test_marginal_hit_rate_is_the_threshold_cdf():
    low, high = 20, 100
    for n in (0, 19, 20, 21, 59, 60, 99, 100, 101, 500):
        brute = np.mean([n >= t for t in range(low, high + 1)])
        assert cal.marginal_hit_rate([n], (low, high))[0] == pytest.approx(brute)


def test_fit_range_recovers_known_parameters():
    rng = np.random.default_rng(0)
    d = np.repeat(np.arange(0.5, 5.01, 0.25), 20)
    true = (1.3, 3.4, 0.9)
    h = cal.piecewise_linear(d, *true) + rng.normal(0, 0.02, len(d))
    free = cal.fit_range(d, h)
    assert free["full_range"] == pytest.approx(true[0], abs=0.05)
    assert free["zero_range"] == pytest.approx(true[1], abs=0.05)
    assert free["max_detect"] == pytest.approx(true[2], abs=0.02)
    fixed = cal.fit_range(d, h, max_detect=0.9)
    assert fixed["max_detect"] == 0.9
    assert fixed["zero_range"] == pytest.approx(true[1], abs=0.05)


def test_fit_condition_caps_max_detect_and_fits_thresholds():
    d = np.repeat(np.arange(0.5, 5.01, 0.25), 10)
    counts = np.round(400.0 / d ** 2)         # pixel count ~ 1 / d^2
    res = cal.fit_condition(d, counts, (20, 100))
    assert res["fitted_max_detect"] == pytest.approx(1.0, abs=1e-3)
    assert res["max_detect"] == nbv.MAX_DETECT
    assert set(res["by_threshold"]) == {"20", "40", "60", "80", "100"}
    # A higher threshold needs the phone closer.
    zs = [res["by_threshold"][t]["zero_range"] for t in ("20", "60", "100")]
    assert zs[0] > zs[1] > zs[2]


# ------------------------------------------------------------ pose helpers
def test_yaw_for_bearing_puts_the_target_at_the_requested_bearing():
    rng = np.random.default_rng(1)
    for _ in range(20):
        cam = np.array([*rng.uniform(-3, 3, 2), nbv.CAM_HEIGHT])
        azimuth, dist = rng.uniform(-np.pi, np.pi), rng.uniform(0.8, 4.0)
        target = np.array([cam[0] + dist * np.cos(azimuth), cam[1] + dist * np.sin(azimuth),
                           rng.choice([0.0085, 0.4585])])
        bearing = np.deg2rad(rng.uniform(-35, 35))
        yaw = cal.yaw_for_bearing(cam, target, bearing)
        b, _ = cal.bearing_and_elevation(target, cam, yaw)
        assert b == pytest.approx(bearing, abs=1e-6)
        # The planner's own camera model agrees (frustum test uses the same angle).
        q = cal.base_from_camera(cam, yaw)
        pos, fwd, right, _ = nbv.camera_frames(q)
        np.testing.assert_allclose(pos[0], cam, atol=1e-9)
        v = target - pos[0]
        assert np.arctan2(v @ right[0], v @ fwd[0]) == pytest.approx(bearing, abs=1e-6)


def test_interior_cells_need_all_eight_neighbours():
    xs = np.arange(0.0, 0.41, 0.1)
    cells = np.array([[x, y, 0.45] for x in xs for y in xs] + [[3.0, 3.0, 0.0]])
    inner = cal.interior_cells(cells)
    assert len(inner) == 9   # the 3 x 3 inside a 5 x 5 patch
    assert np.all((inner[:, :2] > 0.05) & (inner[:, :2] < 0.35))


def test_phone_pixels_and_line_of_sight():
    """Synthetic camera 2 m in front of a phone lying on a table: with the
    depth image of the phone alone the view is clear; an object in front of
    part of the phone blocks it."""
    info = CameraInfo(width=nbv.IMG_W, height=nbv.IMG_H, fov_y=nbv.FOV_Y)
    X_WP = cal.phone_pose([2.0, 0.0], 0.45, 0.0)
    cam = np.array([0.0, 0.0, nbv.CAM_HEIGHT])
    target = X_WP.translation()
    q = cal.base_from_camera(cam, cal.yaw_for_bearing(cam, target, 0.0))
    R_WC, p_WC = cal.camera_pose_matrix(q)
    X_WC = RigidTransform(RotationMatrix(R_WC), p_WC)
    u, v, near = cal.phone_pixels(X_WP, X_WC, info)
    assert 20 < len(u) < 200
    # The phone projects near the image centre column.
    assert abs(np.mean(u) - info.center_x()) < 3
    depth = np.full((info.height(), info.width()), 5.0)
    exact = cal._ray_box_entry(X_WP, X_WC, info, u.astype(float), v.astype(float))
    depth[v, u] = exact
    assert np.all(near <= exact + 1e-12)
    assert cal.line_of_sight_clear(depth, u, v, near)
    blocked = depth.copy()
    blocked[v[:3], u[:3]] = 1.0     # something 1 m in front of a few phone pixels
    assert not cal.line_of_sight_clear(blocked, u, v, near)
    assert not cal.line_of_sight_clear(depth, u[:0], v[:0], near[:0])   # nothing visible
