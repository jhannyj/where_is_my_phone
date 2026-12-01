import numpy as np
import pytest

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

