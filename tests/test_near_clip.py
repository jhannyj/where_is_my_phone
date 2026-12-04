"""D-031 near-clip regression: the camera stand-ins sit inside the WSG
gripper; with the gripper rendered, the 0.1 m near clip cut its fingers open
and the depth and label passes (which do not cull back faces, unlike colour)
reported 0.10-0.14 m in the bottom rows of every search image, so red phone
pixels there got a depth of about 0.1 m and the D-017 handoff target landed
next to the camera. The cameras no longer render the gripper and wrist-camera
geometry (``hide_gripper_from_renderers``).

Problem case: phone at (2.85, -0.3), yaw 20 deg on the table; search camera
at base pose (3.5, 0, pi) (agent 4b's failing look).
"""

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from wimp import scene
from wimp.perception.zed_detector import (
    MIN_RED_DEPTH,
    VirtualZedRedPixelDetector,
    red_mask,
    RED_DOMINANCE_RATIO,
    RED_MIN_INTENSITY,
)

PHONE_XY_YAW = (2.85, -0.3, 20.0)
PROBLEM_POSE = np.array([3.5, 0.0, np.pi])


@pytest.fixture(scope="module")
def phone():
    return scene.phone_on_table(*PHONE_XY_YAW)


@pytest.fixture(scope="module")
def detectors(phone):
    fixed = VirtualZedRedPixelDetector(phone_pose=phone, seed=0)
    old = VirtualZedRedPixelDetector(phone_pose=phone, seed=0, render_gripper=True)
    q_arm = fixed.q_template[fixed.robot_indices.arm_q]
    return fixed, old, q_arm


def _labels(det):
    return np.asarray(det.camera.label_image_output_port().Eval(det.camera_context).data)[:, :, 0]


def _gripper_labels(det):
    plant = det.plant
    return {int(b) for name in (scene.GRIPPER_INSTANCE, scene.CAMERA_INSTANCE)
            for b in plant.GetBodyIndices(plant.GetModelInstanceByName(name))}


def test_red_pixels_have_plausible_depths_and_the_handoff_target_is_the_phone(
        detectors, phone):
    fixed, _, q_arm = detectors
    color, depth, _ = fixed.render(PROBLEM_POSE, q_arm)
    red = red_mask(color, RED_MIN_INTENSITY, RED_DOMINANCE_RATIO)
    assert red.sum() >= 300
    assert np.all(np.isfinite(depth[red]))
    assert np.all(depth[red] >= 0.4) and np.all(depth[red] <= 0.7)
    points, _ = fixed.red_points_world(PROBLEM_POSE, q_arm)
    assert fixed.last_red_too_close == 0          # the safety net never fires
    assert len(points) == red.sum()
    target = np.median(points, axis=0)
    assert np.linalg.norm(target[:2] - phone.translation()[:2]) <= 0.1
    assert abs(target[2] - phone.translation()[2]) <= 0.05


def test_no_depth_return_from_the_gripper(detectors):
    fixed, _, q_arm = detectors
    _, depth, _ = fixed.render(PROBLEM_POSE, q_arm)
    with np.errstate(invalid="ignore"):
        assert not np.any((depth > 0) & (depth < MIN_RED_DEPTH))
    assert not set(np.unique(_labels(fixed))) & _gripper_labels(fixed)


def test_colour_changes_only_where_the_gripper_was(detectors):
    """Hiding the gripper must not change the rest of the colour image (the
    renderer stays in PBR mode, RENDER_PARAMS): only the finger tips that
    the colour pass drew differ, plus a thin rim (measured: 2,090 px, all in
    the bottom 48 rows; 6 px just outside a 3 px rim, by at most 7 of 255)."""
    fixed, old, q_arm = detectors
    c_new, _, _ = fixed.render(PROBLEM_POSE, q_arm)
    c_old, _, _ = old.render(PROBLEM_POSE, q_arm)
    gripper = np.isin(_labels(old), list(_gripper_labels(old)))
    assert gripper.sum() > 1000                   # the artefact region exists
    diff = np.abs(c_new.astype(int) - c_old.astype(int)).max(axis=2)
    assert np.count_nonzero(diff) > 0
    outside = ~binary_dilation(gripper, iterations=3)
    assert np.count_nonzero(diff[outside]) <= 20
    assert diff[outside].max() <= 10


def test_rendering_the_gripper_reproduces_the_artefact_and_the_safety_net_drops_it(
        detectors, phone):
    fixed, old, q_arm = detectors
    color, depth, _ = old.render(PROBLEM_POSE, q_arm)
    red = red_mask(color, RED_MIN_INTENSITY, RED_DOMINANCE_RATIO)
    with np.errstate(invalid="ignore"):
        near_red = red & (depth > 0) & (depth < MIN_RED_DEPTH)
        near = (depth > 0) & (depth < MIN_RED_DEPTH)
    assert near_red.sum() >= 100
    assert near.sum() >= 4000
    points, _ = old.red_points_world(PROBLEM_POSE, q_arm)
    assert old.last_red_too_close == near_red.sum()
    # What is left after the safety net is the phone itself.
    target = np.median(points, axis=0)
    assert np.linalg.norm(target[:2] - phone.translation()[:2]) <= 0.1
