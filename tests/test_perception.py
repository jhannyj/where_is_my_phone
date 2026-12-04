"""Rendered-camera perception: search-camera detector, wrist RGB-D, and the
inspection planner that connects them (D-016, D-017, D-018).

Extends test_zed_detector.py / test_rgbd_inspection.py with negative cases,
blur behaviour, and a full search-view -> wrist-view pose estimate.
"""

import numpy as np
import pytest

from wimp import scene
from wimp.adding_noise.blur import RgbdBlurConfig
from wimp.NBV_Selection import IMG_H, IMG_W
from wimp.perception.inspection import (
    INSPECTION_HEIGHT,
    find_approach_plan,
    find_inspection_plan,
    rank_local_view_targets,
)
from wimp.perception.wrist_camera import (
    WristRgbdCamera,
    estimate_phone_pose_from_top_surface,
)
from wimp.perception.zed_detector import (
    RED_PIXEL_THRESHOLD_RANGE,
    VirtualZedRedPixelDetector,
    count_red_pixels,
    draw_red_pixel_threshold,
)

PHONE_XYYAW = (2.7, 0.2, 135.0)
PHONE_TOP_Z = 0.45 + 0.015 + 0.001
SEES_PHONE = np.array([2.8, -1.6, np.pi / 2])    # south of the table, facing it
FACING_AWAY = np.array([2.8, -1.6, -np.pi / 2])  # same spot, facing the south wall


@pytest.fixture(scope="module")
def phone_pose():
    return scene.phone_on_table(*PHONE_XYYAW)


@pytest.fixture(scope="module")
def detector(phone_pose):
    return VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=17)


@pytest.fixture(scope="module")
def phone_planning_scene(phone_pose):
    from pydrake.all import RigidTransform

    from wimp.planning.planning_scene import PlanningScene

    # As in the fetch demos: the planner does not know where the phone is.
    return PlanningScene(phone_pose=RigidTransform([0.0, 0.0, -10.0]))


@pytest.fixture(scope="module")
def car_planner(phone_planning_scene):
    # The skid-steer planner, the fetch demos' default since D-028 (the
    # fixture name predates that). From SEES_PHONE the car planner used to
    # need minutes to reach the inspection base (K-3, fixed; see
    # test_end_to_end.py::test_car_inspection_planning_returns_within_time_budget).
    from wimp.planning.base_planner import BasePlanner

    return BasePlanner(phone_planning_scene)


def _q_arm(det):
    return det.q_template[det.robot_indices.arm_q]


# ----------------------------------------------------- red pixel detector
def test_threshold_range_validation_and_default_range():
    low, high = RED_PIXEL_THRESHOLD_RANGE
    draws = {draw_red_pixel_threshold(s) for s in range(200)}
    assert min(draws) >= low and max(draws) <= high
    assert len(draws) > 20  # actually random across seeds
    with pytest.raises(ValueError):
        draw_red_pixel_threshold(0, (-1, 5))
    with pytest.raises(ValueError):
        draw_red_pixel_threshold(0, (10, 5))


def test_count_red_pixels_on_synthetic_images():
    img = np.zeros((IMG_H, IMG_W, 4), dtype=np.uint8)
    assert count_red_pixels(img) == 0
    img[10:20, 30:40, 0] = 200
    assert count_red_pixels(img) == 100


def test_detector_threshold_is_drawn_from_seed(phone_pose):
    det = VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=5)
    assert det.minimum_red_pixels == draw_red_pixel_threshold(5)


def test_detector_sees_phone_only_when_facing_it(detector):
    q_arm = _q_arm(detector)
    n_toward = detector.count_red_pixels(SEES_PHONE, q_arm)
    n_away = detector.count_red_pixels(FACING_AWAY, q_arm)
    assert n_toward >= detector.minimum_red_pixels
    assert n_away == 0
    found, n = detector.detects_phone(FACING_AWAY, q_arm)
    assert not found and n == 0
    pts, mask = detector.red_points_world(FACING_AWAY, q_arm)
    assert pts.shape == (0, 3) and mask.shape == (IMG_H, IMG_W) and not mask.any()


def test_detector_render_is_deterministic(detector):
    q_arm = _q_arm(detector)
    assert detector.count_red_pixels(SEES_PHONE, q_arm) == detector.count_red_pixels(SEES_PHONE, q_arm)


def test_search_view_depth_localizes_phone(detector):
    pts, mask = detector.red_points_world(SEES_PHONE, _q_arm(detector))
    assert len(pts) == mask.sum() >= 20
    med = np.median(pts, axis=0)
    np.testing.assert_allclose(med, [PHONE_XYYAW[0], PHONE_XYYAW[1], PHONE_TOP_Z], atol=0.06)


def test_phone_hidden_behind_couch_is_not_detected(detector):
    # Behind the couch back (x ~ 0.5), at camera height 0.9 m, the low phone
    # on the table is blocked by the couch.
    found, _ = detector.detects_phone(np.array([0.3, 0.0, 0.0]), _q_arm(detector))
    assert not found


@pytest.mark.parametrize("sigma", [0.5, 1.5])
def test_color_blur_never_creates_red_pixels_far_from_phone(phone_pose, sigma):
    blurred = VirtualZedRedPixelDetector(
        phone_pose=phone_pose, seed=17,
        blur=RgbdBlurConfig(mode="color", sigma=sigma, kernel_size=5),
    )
    assert blurred.count_red_pixels(FACING_AWAY, _q_arm(blurred)) == 0
    assert blurred.count_red_pixels(SEES_PHONE, _q_arm(blurred)) > 0


# ---------------------------------------------------------- wrist camera
def test_pose_estimate_yaw_is_defined_modulo_pi():
    yaw = np.deg2rad(-100.0)
    c = np.array([1.0, 1.0, 0.4585])
    x, y = np.meshgrid(np.linspace(-0.0375, 0.0375, 8), np.linspace(-0.075, 0.075, 15))
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = np.column_stack([x.ravel(), y.ravel()]) @ R.T + c[:2]
    pts = np.column_stack([xy, np.full(len(xy), 0.466)])
    est = estimate_phone_pose_from_top_surface(pts, 0.015)
    est_yaw = est.rotation().ToRollPitchYaw().yaw_angle()
    d = (est_yaw - yaw + np.pi / 2) % np.pi - np.pi / 2
    assert abs(d) < 1e-6
    # Robust to a few NaNs and outlier rows.
    noisy = np.vstack([pts, np.full((3, 3), np.nan)])
    np.testing.assert_allclose(
        estimate_phone_pose_from_top_surface(noisy, 0.015).translation(), c, atol=1e-6
    )


def test_pose_estimate_rejects_bad_shapes():
    with pytest.raises(ValueError):
        estimate_phone_pose_from_top_surface(np.zeros((30, 2)), 0.015)


@pytest.fixture(scope="module")
def inspection(phone_planning_scene, car_planner, detector):
    pts, _ = detector.red_points_world(SEES_PHONE, _q_arm(detector))
    target = np.median(pts, axis=0)
    plan = find_inspection_plan(phone_planning_scene, car_planner, SEES_PHONE, target, seed=0)
    return target, plan


def test_find_inspection_plan_puts_camera_above_target(phone_planning_scene, inspection):
    from wimp.perception.zed_detector import X_OPTICAL_FROM_CAMERA

    ps = phone_planning_scene
    target, plan = inspection
    assert plan is not None
    np.testing.assert_allclose(plan.target, target)
    q_full = ps.full_q(plan.q_base, plan.q_arm)
    assert ps.is_free(q_full)
    ps.plant.SetPositions(ps.plant_context, q_full)
    body = ps.plant.GetBodyByName("camera_body", ps.plant.GetModelInstanceByName("zed_camera"))
    X_WC = ps.plant.CalcRelativeTransform(ps.plant_context, ps.plant.world_frame(),
                                          body.body_frame()) @ X_OPTICAL_FROM_CAMERA
    # Optical axis (+z) points down at the target from INSPECTION_HEIGHT.
    np.testing.assert_allclose(X_WC.rotation().matrix()[:, 2], [0, 0, -1], atol=0.05)
    np.testing.assert_allclose(X_WC.translation(), target + [0, 0, INSPECTION_HEIGHT], atol=0.01)
    # The arm path starts stowed and ends at the scan posture, collision-free.
    np.testing.assert_allclose(plan.arm_path[0], ps.arm_stow())
    np.testing.assert_allclose(plan.arm_path[-1], plan.q_arm)
    assert ps.all_free(ps.full_q(plan.q_base, q) for q in plan.arm_path)
    # The base plan drives from the search pose to the inspection base.
    np.testing.assert_allclose(plan.base_plan.path[0], SEES_PHONE, atol=1e-9)
    np.testing.assert_allclose(plan.base_plan.path[-1][:2], plan.q_base[:2], atol=1e-6)


def test_wrist_rgbd_estimates_phone_pose(phone_pose, inspection):
    _, plan = inspection
    cam = WristRgbdCamera(phone_pose=phone_pose)
    color, depth, X_WC = cam.capture(plan.q_base, plan.q_arm)
    assert color.shape[:2] == (IMG_H, IMG_W)
    assert depth.shape[:2] == (IMG_H, IMG_W)
    pts, mask = cam.red_points_world(plan.q_base, plan.q_arm)
    assert len(pts) >= 200 and mask.sum() == len(pts)
    est = estimate_phone_pose_from_top_surface(pts, 0.015)
    true = phone_pose.translation()
    np.testing.assert_allclose(est.translation()[:2], true[:2], atol=0.01)
    assert est.translation()[2] == pytest.approx(true[2], abs=0.01)
    yaw_err = (est.rotation().ToRollPitchYaw().yaw_angle() - np.deg2rad(PHONE_XYYAW[2])
               + np.pi / 2) % np.pi - np.pi / 2
    assert abs(yaw_err) < np.deg2rad(8)


def test_wrist_blur_keeps_pose_estimate_close(phone_pose, inspection):
    _, plan = inspection
    cam = WristRgbdCamera(phone_pose=phone_pose,
                          blur=RgbdBlurConfig(mode="both", sigma=1.0, kernel_size=5))
    pts, _ = cam.red_points_world(plan.q_base, plan.q_arm)
    est = estimate_phone_pose_from_top_surface(pts, 0.015)
    np.testing.assert_allclose(est.translation()[:2], phone_pose.translation()[:2], atol=0.02)


def test_wrist_smoke_keeps_pose_estimate_close(phone_pose, inspection):
    """D-029: at the 0.5 m inspection height even smoke 0.9 (t = 0.64)
    leaves the phone red; about a third of its depth returns drop out, and
    the kept ones are exact, so the pose estimate stays close."""
    _, plan = inspection
    p0, _ = WristRgbdCamera(phone_pose=phone_pose).red_points_world(plan.q_base, plan.q_arm)
    for level in (0.3, 0.6, 0.9):
        cam = WristRgbdCamera(phone_pose=phone_pose, smoke=level, seed=3)
        pts, _ = cam.red_points_world(plan.q_base, plan.q_arm)
        assert 0.3 * len(p0) < len(pts) < len(p0)
        est = estimate_phone_pose_from_top_surface(pts, 0.015)
        np.testing.assert_allclose(est.translation()[:2], phone_pose.translation()[:2],
                                   atol=0.02)


def test_search_camera_smoke_hazes_colour_and_drops_depth(phone_pose):
    """D-029 on the search camera: colour is exactly the haze of the clear
    frame, depth returns drop out at rate 1 - t (kept ones exact), the red
    count never grows with the smoke level, and dropouts are seeded per run
    but fresh in every frame."""
    from wimp.adding_noise.smoke import SmokeConfig, haze_color

    clear = VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=0)
    q_arm = _q_arm(clear)
    c0, d0, _ = clear.render(SEES_PHONE, q_arm)
    v0 = clear.look(SEES_PHONE, q_arm)
    assert v0.red_pixels > 50 and not np.isnan(d0).any()
    counts = [v0.red_pixels]
    finite = np.isfinite(d0) & (d0 > 0)
    for level in (0.3, 0.6, 0.9):
        det = VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=0, smoke=level)
        c, d, _ = det.render(SEES_PHONE, q_arm)
        dropped = np.isnan(d) & finite
        t = np.exp(-level * d0[finite] * det.ray_factor[finite])
        assert dropped.sum() / finite.sum() == pytest.approx(1 - t.mean(), abs=0.01)
        kept = finite & ~np.isnan(d)
        np.testing.assert_array_equal(d[kept], d0[kept])
        np.testing.assert_array_equal(
            c, haze_color(c0, d0, SmokeConfig(level), det.ray_factor))
        counts.append(det.look(SEES_PHONE, q_arm).red_pixels)
    assert counts == sorted(counts, reverse=True) and counts[-1] < counts[0]
    a = VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=5, smoke=0.6)
    b = VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=5, smoke=0.6)
    da1, da2 = a.render(SEES_PHONE, q_arm)[1], a.render(SEES_PHONE, q_arm)[1]
    db1 = b.render(SEES_PHONE, q_arm)[1]
    np.testing.assert_array_equal(np.isnan(da1), np.isnan(db1))
    assert not np.array_equal(np.isnan(da1), np.isnan(da2))


def test_find_approach_plan_reaches_free_base_near_target(phone_planning_scene, car_planner):
    target = np.array([PHONE_XYYAW[0], PHONE_XYYAW[1], PHONE_TOP_Z])
    plan = find_approach_plan(phone_planning_scene, car_planner, SEES_PHONE, target, seed=0)
    assert plan is not None
    assert car_planner.is_free(plan.q_base)
    assert np.linalg.norm(plan.q_base[:2] - target[:2]) == pytest.approx(0.65, abs=0.16)
    np.testing.assert_allclose(plan.base_plan.path[-1][:2], plan.q_base[:2], atol=1e-6)
    with pytest.raises(ValueError):
        find_approach_plan(phone_planning_scene, car_planner, SEES_PHONE, np.array([1.0, 2.0]))


def test_rank_local_view_targets_scores_are_posterior_fractions():
    rng = np.random.default_rng(0)
    cells = np.column_stack([rng.uniform(2.5, 3.1, 80), rng.uniform(-0.6, 0.6, 80),
                             np.full(80, 0.45)])
    belief = rng.random(80)
    depth = np.array([2.8, 0.0, 0.466])
    ranked = rank_local_view_targets(cells, belief, depth)
    assert ranked
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 1.0 + 1e-12 for s in scores)
    for target, _ in ranked:
        assert np.linalg.norm(target[:2] - depth[:2]) <= 0.15 + 1e-12
    # Scaling the belief does not change the ranking.
    ranked2 = rank_local_view_targets(cells, 7.0 * belief, depth)
    assert [tuple(t) for t, _ in ranked] == [tuple(t) for t, _ in ranked2]
    with pytest.raises(ValueError):
        rank_local_view_targets(cells, -belief, depth)
