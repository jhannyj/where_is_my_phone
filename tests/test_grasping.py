"""Grasp generation, gripper check, IK, and base placement (D-012..D-014)."""

import numpy as np
import pytest
from pydrake.all import RigidTransform, RotationMatrix

from wimp import scene
from wimp.grasping import antipodal as ap
from wimp.grasping.base_placement import (
    PREGRASP_STANDOFF,
    REACH_MAX,
    candidate_bases,
    choose_base,
    plan_grasp_from_base,
    shoulder_position,
)
from wimp.grasping.gripper_checker import GripperChecker
from wimp.grasping.kinematics import diff_ik_line, pose_error, solve_arm_ik

PHONE_SIZE = np.array([0.075, 0.15, 0.015])
START = np.array([-3.5, 0.0, 0.0])


@pytest.fixture(scope="module")
def phone_pose():
    return scene.phone_on_table(2.7, 0.2, 135)


@pytest.fixture(scope="module")
def phone_scene(phone_pose):
    from wimp.planning.planning_scene import PlanningScene

    return PlanningScene(phone_pose=phone_pose)


@pytest.fixture(scope="module")
def phone_grasps(phone_pose):
    rng = np.random.default_rng(0)
    P, N = ap.sample_box_surface(phone_pose, PHONE_SIZE, 3000, rng)
    return ap.antipodal_grasps(P, N, rng)


@pytest.fixture(scope="module")
def checker(phone_pose):
    return GripperChecker(phone_pose)


# ----------------------------------------------------- surface sampling
def test_sample_box_surface_points_on_faces_with_outward_normals():
    X = RigidTransform(RotationMatrix.MakeZRotation(0.7), [1.0, -2.0, 0.5])
    P, N = ap.sample_box_surface(X, PHONE_SIZE, 2000, np.random.default_rng(1))
    assert P.shape == N.shape == (2000, 3)
    np.testing.assert_allclose(np.linalg.norm(N, axis=1), 1.0)
    R = X.rotation().matrix()
    P_O = (P - X.translation()) @ R
    N_O = N @ R
    half = PHONE_SIZE / 2
    assert np.all(np.abs(P_O) <= half + 1e-9)
    # Each point lies on the face its normal points out of.
    ax = np.argmax(np.abs(N_O), axis=1)
    on_face = np.abs(P_O[np.arange(2000), ax]) == pytest.approx(half[ax])
    assert on_face
    np.testing.assert_allclose(np.sign(P_O[np.arange(2000), ax]), np.sign(N_O[np.arange(2000), ax]))
    # Area weighting: the big top/bottom faces get most samples.
    frac_z = np.mean(ax == 2)
    areas = np.array([PHONE_SIZE[1] * PHONE_SIZE[2], PHONE_SIZE[0] * PHONE_SIZE[2],
                      PHONE_SIZE[0] * PHONE_SIZE[1]])
    assert frac_z == pytest.approx(areas[2] / areas.sum(), abs=0.05)


# ----------------------------------------------------- antipodal grasps
def test_antipodal_grasps_are_antipodal_on_the_box(phone_pose, phone_grasps):
    assert len(phone_grasps) > 20
    scores = [g.score for g in phone_grasps]
    assert scores == sorted(scores, reverse=True)
    R_WO = phone_pose.rotation().matrix()
    cos_cone = np.cos(np.deg2rad(15.0))
    for g in phone_grasps[:200]:
        R = g.X_WG.rotation().matrix()
        assert np.linalg.det(R) == pytest.approx(1.0)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
        a = R[:, 0]  # closing axis
        a_O = R_WO.T @ a
        # Closing axis within the friction cone of a box face normal.
        assert np.max(np.abs(a_O)) >= cos_cone - 1e-9
        k = int(np.argmax(np.abs(a_O)))
        # Width = box extent along that axis (sampled contacts on opposite faces).
        assert g.width == pytest.approx(PHONE_SIZE[k], abs=0.01)
        assert 0 < g.width <= ap.MAX_GRASP_WIDTH
        # The point between the pads lies inside the box.
        y = R[:, 1]
        for e in (0.003, 0.006, 0.009):
            mid = g.X_WG.translation() + (ap.PAD_CENTER_Y + e) * y
            mid_O = R_WO.T @ (mid - phone_pose.translation())
            if np.all(np.abs(mid_O) <= PHONE_SIZE / 2 + 0.006):
                break
        else:
            pytest.fail("grasp centre is not inside the phone")


def test_antipodal_rejects_objects_wider_than_gripper():
    X = RigidTransform([0.0, 0.0, 0.5])
    P, N = ap.sample_box_surface(X, [0.2, 0.2, 0.2], 2000, np.random.default_rng(2))
    assert ap.antipodal_grasps(P, N, np.random.default_rng(2)) == []


def test_top_down_grasps_score_higher(phone_grasps):
    best = phone_grasps[0]
    approach = best.X_WG.rotation().matrix()[:, 1]
    assert approach[2] < -0.9  # approaching from above
    # Pregrasp backs off along -approach (i.e. upward for a top-down grasp).
    pre = best.pregrasp(0.1)
    np.testing.assert_allclose(pre.translation(), best.X_WG.translation() - 0.1 * approach, atol=1e-12)
    np.testing.assert_allclose(pre.rotation().matrix(), best.X_WG.rotation().matrix())


def _top_surface_points(center, yaw, size=PHONE_SIZE, n=400, seed=3):
    rng = np.random.default_rng(seed)
    local = np.column_stack([rng.uniform(-size[0] / 2, size[0] / 2, n),
                             rng.uniform(-size[1] / 2, size[1] / 2, n),
                             np.full(n, size[2] / 2)])
    R = RotationMatrix.MakeZRotation(yaw).matrix()
    return local @ R.T + center


@pytest.mark.parametrize("yaw", [0.0, 0.6, -1.2, np.pi / 2])
def test_pca_top_down_grasps_close_across_short_axis(yaw):
    center = np.array([2.7, 0.2, 0.4585])
    pts = _top_surface_points(center, yaw)
    grasps = ap.pca_top_down_grasps(pts)
    assert len(grasps) == 6
    short = RotationMatrix.MakeZRotation(yaw).matrix()[:, 0]
    for g in grasps:
        R = g.X_WG.rotation().matrix()
        assert np.linalg.det(R) == pytest.approx(1.0)
        np.testing.assert_allclose(R[:, 1], [0, 0, -1], atol=1e-9)  # straight down
        assert abs(R[:, 0] @ short) == pytest.approx(1.0, abs=0.02)
        assert g.width == pytest.approx(PHONE_SIZE[0], abs=0.01)
        # Pads centred over the cloud centre, a pad-length above it.
        mid = g.X_WG.translation() + ap.PAD_CENTER_Y * R[:, 1]
        np.testing.assert_allclose(mid[:2], pts.mean(axis=0)[:2], atol=1e-9)
    assert {round(float(np.sign(g.X_WG.rotation().matrix()[:, 0] @ short))) for g in grasps} == {-1, 1}


def test_pca_top_down_rejects_too_wide_objects():
    pts = _top_surface_points(np.zeros(3), 0.0, size=np.array([0.2, 0.3, 0.02]))
    assert ap.pca_top_down_grasps(pts) == []


# ---------------------------------------------------------- gripper check
def test_gripper_checker_free_above_and_blocked_inside_table(checker, phone_pose):
    p = phone_pose.translation()
    R_down = RotationMatrix(np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))
    above = RigidTransform(R_down, p + [0, 0, 0.4])
    inside_table = RigidTransform(R_down, [2.8, -0.4, 0.40])
    assert checker.is_free(above)
    assert not checker.is_free(inside_table)


def test_gripper_filter_keeps_only_free_grasps(checker, phone_grasps):
    kept = checker.filter(phone_grasps, max_keep=10)
    assert 0 < len(kept) <= 10
    for g in kept:
        assert checker.is_free(g.X_WG) and checker.is_free(g.pregrasp(0.10))
    # Grasps approaching from below the table top are rejected.
    from_below = [g for g in phone_grasps if g.X_WG.rotation().matrix()[2, 1] > 0.5][:30]
    assert from_below
    assert not any(checker.is_free(g.X_WG) for g in from_below)


# --------------------------------------------------------------- IK
def test_solve_arm_ik_reaches_a_reachable_target(planning_scene):
    ps = planning_scene
    q_stow = ps.arm_stow()
    q_goal = q_stow + np.array([0.4, 0.5, -0.2, 0.6, 0.1, -0.4, 0.3])
    X_target = ps.gripper_pose(ps.full_q(START, q_goal))
    q = solve_arm_ik(ps, START, X_target, q_stow, restarts=3)
    assert q is not None and q.shape == (7,)
    lo, hi = ps.arm_limits()
    assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9)
    dp, dR = pose_error(ps.gripper_pose(ps.full_q(START, q)), X_target)
    assert dp <= 0.003 * np.sqrt(3) + 1e-6
    assert dR <= 0.03 + 1e-6


def test_solve_arm_ik_fails_for_unreachable_target(planning_scene):
    ps = planning_scene
    X_far = RigidTransform([0.0, 0.0, 0.5])  # 3.5 m from the base
    assert solve_arm_ik(ps, START, X_far, ps.arm_stow(), restarts=1) is None


def test_pose_error():
    X = RigidTransform(RotationMatrix.MakeZRotation(0.3), [1, 2, 3])
    Y = RigidTransform(RotationMatrix.MakeZRotation(0.5), [1, 2, 3.4])
    dp, dR = pose_error(X, Y)
    assert dp == pytest.approx(0.4) and dR == pytest.approx(0.2)


def test_diff_ik_line_follows_straight_line(planning_scene):
    ps = planning_scene
    q0 = ps.arm_stow() + np.array([0.4, 0.5, -0.2, 0.6, 0.1, -0.4, 0.3])
    X0 = ps.gripper_pose(ps.full_q(START, q0))
    X1 = RigidTransform(X0.rotation(), X0.translation() + [0.0, 0.0, -0.10])
    qs = diff_ik_line(ps, START, q0, X1, duration=1.0, dt=0.01)
    assert len(qs) == 101
    np.testing.assert_allclose(qs[0], q0)
    dp, dR = pose_error(ps.gripper_pose(ps.full_q(START, qs[-1])), X1)
    assert dp < 0.005 and dR < 0.02
    # Every intermediate gripper position stays near the straight segment.
    p0, p1 = X0.translation(), X1.translation()
    for q in qs[::10]:
        p = ps.gripper_pose(ps.full_q(START, q)).translation()
        t = np.clip((p - p0) @ (p1 - p0) / np.sum((p1 - p0) ** 2), 0, 1)
        assert np.linalg.norm(p - (p0 + t * (p1 - p0))) < 0.01
    lo, hi = ps.arm_limits()
    assert all(np.all(q >= lo) and np.all(q <= hi) for q in qs)


# ------------------------------------------------------- base placement
def test_candidate_bases_ring_and_facing():
    target = np.array([2.7, 0.2])
    cands = candidate_bases(target)
    assert len(cands) == 2 * 16 * 3
    d = np.array([np.linalg.norm(c[:2] - target) for c in cands])
    assert set(np.round(d, 6)) == {0.65, 0.8}
    facing = [c for c in cands[::3]]  # yaw offset 0 comes first per angle
    for c in facing:
        to_target = np.arctan2(target[1] - c[1], target[0] - c[0])
        assert abs((c[2] - to_target + np.pi) % (2 * np.pi) - np.pi) < 1e-9


def test_choose_base_returns_reachable_collision_free_grasp(phone_scene, phone_pose, phone_grasps, checker):
    ps = phone_scene
    grasps = checker.filter(phone_grasps)
    assert grasps
    plan, reach, stats = choose_base(ps, [phone_pose], [grasps], START,
                                     lambda b: ps.is_free(ps.full_q(q_base=b)))
    assert plan is not None
    assert reach == pytest.approx(1.0)
    assert stats["evaluated"] >= 1 and stats["free_candidates"] >= stats["evaluated"]
    q_base = plan.q_base
    # Base is one of the ring candidates and collision-free.
    assert np.linalg.norm(q_base[:2] - phone_pose.translation()[:2]) == pytest.approx(0.65, abs=0.16)
    assert ps.is_free(ps.full_q(q_base=q_base))
    # Grasp is within the arm's reach band from that base.
    assert np.linalg.norm(plan.grasp.X_WG.translation() - shoulder_position(ps, q_base)) <= REACH_MAX
    # IK solutions reach the pregrasp / grasp poses and are collision-free.
    for q_arm, X in ((plan.q_pregrasp, plan.grasp.pregrasp(PREGRASP_STANDOFF)),
                     (plan.q_grasp, plan.grasp.X_WG)):
        assert ps.is_free(ps.full_q(q_base, q_arm))
        dp, dR = pose_error(ps.gripper_pose(ps.full_q(q_base, q_arm)), X)
        assert dp < 0.006 and dR < 0.035
    # The straight-line approach ends at the grasp and never collides.
    assert ps.all_free(ps.full_q(q_base, q) for q in plan.approach)
    dp, _ = pose_error(ps.gripper_pose(ps.full_q(q_base, plan.approach[-1])), plan.grasp.X_WG)
    assert dp < 0.005


def test_plan_grasp_from_far_base_returns_none(phone_scene, phone_grasps, checker):
    grasps = checker.filter(phone_grasps)
    assert plan_grasp_from_base(phone_scene, START, grasps) is None  # 6 m away


# ------------------------------------- checker construction (D-031 batch bug)
def _room_plant_with_phone(X_WP):
    import os

    from pydrake.all import LoadModelDirectives, ProcessModelDirectives, RobotDiagramBuilder

    builder = RobotDiagramBuilder(time_step=0.0)
    parser, plant = builder.parser(), builder.plant()
    scene.add_packages(parser)
    room = os.path.join(scene.REPO_ROOT, "living_room_scene", "living_room_scene.dmd.yaml")
    ProcessModelDirectives(LoadModelDirectives(room), plant, parser)
    plant.SetDefaultFloatingBaseBodyPose(plant.GetBodyByName("phone_link"), X_WP)
    diagram = builder.Build()
    return diagram.plant()


def _interpolation_reproduces_default(plant):
    from pydrake.planning import LinearDistanceAndInterpolationProvider

    q = plant.GetPositions(plant.CreateDefaultContext())
    q_i = LinearDistanceAndInterpolationProvider(plant).InterpolateBetweenConfigurations(q, q, 0.0)
    return np.array_equal(q, q_i)


@pytest.fixture(scope="module")
def unstable_phone_pose():
    """A phone pose on the table whose default quaternion the collision
    checker's interpolation does not reproduce bit for bit (about 1 % of
    yaws). Before the fix, building a checker with it aborted the process."""
    for yaw in np.arange(0.0, 360.0, 0.37):
        yaw = float(yaw)
        if not _interpolation_reproduces_default(
                _room_plant_with_phone(scene.phone_on_table(2.85, -0.3, yaw))):
            return yaw
    pytest.fail("no interpolation-unstable phone yaw found")


def test_stabilized_default_quaternions_survive_the_checkers_interpolation(
        unstable_phone_pose):
    from wimp.planning.planning_scene import stabilize_default_quaternions

    X_WP = scene.phone_on_table(2.85, -0.3, unstable_phone_pose)
    plant = _room_plant_with_phone(X_WP)
    assert stabilize_default_quaternions(plant) == 1
    assert _interpolation_reproduces_default(plant)
    assert stabilize_default_quaternions(plant) == 0
    phone = plant.GetBodyByName("phone_link")
    X = plant.EvalBodyPoseInWorld(plant.CreateDefaultContext(), phone)
    assert X.IsNearlyEqualTo(X_WP, 1e-12)


def test_checkers_build_for_an_interpolation_unstable_phone_pose(unstable_phone_pose):
    """The D-031 batch crash (visual_fetch, smoke 0, seed 1): GripperChecker
    with the estimated phone pose aborted in SceneGraphCollisionChecker
    ('test_interpolated_q(index) == default_q(index)'). Run in a subprocess,
    since a regression aborts the interpreter instead of raising."""
    import subprocess
    import sys

    code = (
        "from wimp import scene\n"
        "from wimp.grasping.gripper_checker import GripperChecker\n"
        "from wimp.planning.planning_scene import PlanningScene\n"
        f"X = scene.phone_on_table(2.85, -0.3, {unstable_phone_pose!r})\n"
        "GripperChecker(X)\nPlanningScene(phone_pose=X)\nprint('built')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=scene.REPO_ROOT, timeout=300)
    assert out.returncode == 0 and "built" in out.stdout, out.stderr[-2000:]
