import numpy as np
import pytest

from wimp.perception.inspection import rank_local_view_targets
from wimp.perception.wrist_camera import estimate_phone_pose_from_top_surface


def test_top_surface_pose_estimates_phone_center_and_short_axis_yaw():
    yaw = np.deg2rad(37.0)
    phone_center = np.array([2.7, 0.2, 0.4585])
    x = np.linspace(-0.0375, 0.0375, 9)
    y = np.linspace(-0.075, 0.075, 17)
    local_xy = np.array([(x_i, y_i) for x_i in x for y_i in y])
    rotation = np.array(
        [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    )
    world_xy = local_xy @ rotation.T + phone_center[:2]
    points = np.column_stack((world_xy, np.full(len(world_xy), 0.466)))

    estimate = estimate_phone_pose_from_top_surface(points, phone_thickness=0.015)

    np.testing.assert_allclose(estimate.translation(), phone_center, atol=1e-9)
    assert estimate.rotation().ToRollPitchYaw().yaw_angle() == pytest.approx(
        yaw, abs=1e-9
    )


def test_top_surface_pose_rejects_too_few_valid_points():
    with pytest.raises(ValueError, match="At least 20"):
        estimate_phone_pose_from_top_surface(np.zeros((19, 3)), 0.015)

    points = np.full((25, 3), np.nan)
    with pytest.raises(ValueError, match="Too few finite"):
        estimate_phone_pose_from_top_surface(points, 0.015)


def test_rank_local_views_prefers_nearby_posterior_mass_over_distant_map():
    cells = np.array(
        [
            [0.0, 0.0, 0.45],
            [0.1, 0.0, 0.45],
            [1.0, 0.0, 0.45],
            [0.0, 0.0, 0.0],
        ]
    )
    belief = np.array([0.2, 0.3, 0.49, 0.01])

    ranked = rank_local_view_targets(cells, belief, np.array([0.0, 0.0, 0.466]))

    assert ranked
    np.testing.assert_array_equal(ranked[0][0], cells[0])
    assert ranked[0][1] == pytest.approx(1.0)
    assert all(np.linalg.norm(target[:2]) <= 0.15 for target, _ in ranked)


def test_rank_local_view_targets_rejects_mismatched_belief():
    with pytest.raises(ValueError, match="matching the belief"):
        rank_local_view_targets(
            np.zeros((2, 3)), np.ones(1), np.zeros(3)
        )


def test_rank_local_view_targets_returns_empty_if_no_cells_near_depth():
    ranked = rank_local_view_targets(
        np.array([[2.0, 2.0, 0.45]]), np.ones(1), np.zeros(3)
    )
    assert ranked == []
