"""Base planners against the full Drake scene (D-002..D-006, D-015, D-022).

Plans between known free poses must be collision-free along the densely
sampled executed trajectory, start and end at the requested poses, and obey
the base's motion model (car: bounded curvature; skid-steer: turn-drive-turn).
"""

import numpy as np
import pytest

from wimp.planning import reeds_shepp
from wimp.planning.base_planner import V_MAX, W_MAX, BasePlanner, time_parameterize
from wimp.planning.car_base_planner import CarBasePlanner

START = np.array([-3.5, 0.0, 0.0])
# Goals around the couch/coffee table, so the planner must go around.
GOALS = [
    np.array([3.6, 1.6, -np.pi / 2]),   # TV side of the coffee table
    np.array([2.8, -1.4, np.pi / 2]),   # south of the coffee table
]


@pytest.fixture(scope="module")
def car_planner(planning_scene):
    return CarBasePlanner(planning_scene)


@pytest.fixture(scope="module")
def skid_planner(planning_scene):
    return BasePlanner(planning_scene)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _sample_traj(traj, dt=0.02):
    ts = np.append(np.arange(traj.start_time(), traj.end_time(), dt), traj.end_time())
    return ts, np.array([traj.value(t).ravel() for t in ts])


def _assert_all_free(ps, qs):
    flags = ps.checker.CheckConfigsCollisionFree(
        [ps.full_q(q_base=q, q_arm=ps.arm_stow()) for q in qs]
    )
    bad = [q for q, ok in zip(qs, flags) if not ok]
    assert not bad, f"{len(bad)} colliding samples, first {np.round(bad[0], 3)}"


def test_start_and_goals_are_free(planning_scene, car_planner):
    assert car_planner.is_free(START)
    for g in GOALS:
        assert car_planner.is_free(g)
    assert not car_planner.is_free(np.array([1.5, 0.0, 0.0]))  # inside couch
    assert not car_planner.is_free(np.array([4.95, 0.0, 0.0]))  # in the wall


@pytest.mark.parametrize("goal_idx", range(len(GOALS)))
def test_car_plan_is_collision_free_and_reaches_goal(planning_scene, car_planner, goal_idx):
    goal = GOALS[goal_idx]
    plan = car_planner.plan(START, goal, seed=0)
    assert plan is not None
    np.testing.assert_allclose(plan.path[0], START, atol=1e-9)
    np.testing.assert_allclose(plan.path[-1][:2], goal[:2], atol=1e-6)
    assert abs(_wrap(plan.path[-1][2] - goal[2])) < 1e-6
    # The densified Reeds-Shepp path is collision-free ...
    _assert_all_free(planning_scene, plan.path)
    # ... and so is the executed (time-parameterized) trajectory.
    ts, qs = _sample_traj(plan.trajectory)
    _assert_all_free(planning_scene, qs)
    np.testing.assert_allclose(qs[0], START, atol=1e-9)
    np.testing.assert_allclose(qs[-1][:2], goal[:2], atol=1e-6)
    # Bounded curvature: no turning in place.
    pts = np.array(plan.path)
    chord = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    dyaw = np.abs(np.diff(pts[:, 2]))
    assert np.all(dyaw <= chord / car_planner.turning_radius * 1.002 + 1e-9)
    # Speed limits (small tolerance for spline interpolation).
    vel = np.array([plan.trajectory.EvalDerivative(t, 1).ravel() for t in ts])
    assert np.max(np.hypot(vel[:, 0], vel[:, 1])) <= 1.15 * V_MAX
    assert np.max(np.abs(vel[:, 2])) <= 1.15 * W_MAX


def test_car_plan_direct_shortcut_when_line_of_sight(car_planner):
    goal = np.array([-2.0, 0.0, 0.0])
    plan = car_planner.plan(START, goal, seed=0)
    assert plan is not None and plan.rrt is None  # direct Reeds-Shepp curve
    assert "Direct" in CarBasePlanner.describe(plan)
    np.testing.assert_allclose(plan.path[-1], goal, atol=1e-6)


def test_car_edge_check_rejects_edge_through_couch(car_planner):
    a = np.array([0.4, 0.0, 0.0])
    b = np.array([2.2, 0.0, 0.0])
    assert car_planner.is_free(a)
    assert not car_planner.edge_is_free(a, b)


def test_car_planner_distance_is_reeds_shepp(car_planner):
    a, b = START, GOALS[0]
    assert car_planner.distance(a, b) == pytest.approx(reeds_shepp.distance(a, b, r=car_planner.turning_radius))
    np.testing.assert_allclose(car_planner.interpolate(a, b, 0.0), a)


@pytest.mark.parametrize("goal_idx", range(len(GOALS)))
def test_skid_steer_plan_is_collision_free_turn_drive_turn(planning_scene, skid_planner, goal_idx):
    goal = GOALS[goal_idx]
    plan = skid_planner.plan(START, goal, seed=0)
    assert plan is not None
    pts = np.array(plan.path)
    np.testing.assert_allclose(pts[0], START, atol=1e-9)
    np.testing.assert_allclose(pts[-1][:2], goal[:2], atol=1e-6)
    assert abs(_wrap(pts[-1][2] - goal[2])) < 1e-6
    # Between primitive waypoints only yaw or only (x, y) changes, and
    # driving is along the heading (no sideways motion).
    for p, q in zip(pts[:-1], pts[1:]):
        moved = np.hypot(*(q[:2] - p[:2]))
        turned = abs(q[2] - p[2])
        assert moved < 1e-9 or turned < 1e-9
        if moved > 1e-9:
            heading = np.arctan2(q[1] - p[1], q[0] - p[0])
            err = _wrap(heading - p[2])
            assert min(abs(err), abs(abs(err) - np.pi)) < 1e-6
    ts, qs = _sample_traj(plan.trajectory, dt=0.02)
    _assert_all_free(planning_scene, qs)
    vel = np.array([plan.trajectory.EvalDerivative(t, 1).ravel() for t in ts])
    lateral = -np.sin(qs[:, 2]) * vel[:, 0] + np.cos(qs[:, 2]) * vel[:, 1]
    assert np.max(np.abs(lateral)) < 1e-6
    assert np.max(np.hypot(vel[:, 0], vel[:, 1])) <= V_MAX * (1 + 1e-6)
    assert np.max(np.abs(vel[:, 2])) <= W_MAX * (1 + 1e-6)
    assert "RRT-Connect" in BasePlanner.describe(plan)


def test_skid_steer_rejects_colliding_start(skid_planner):
    with pytest.raises(ValueError):
        skid_planner.plan(np.array([1.5, 0.0, 0.0]), START, seed=0)


def test_stop_and_go_timing_stops_at_waypoints():
    path = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0])]
    traj = time_parameterize(path)
    for t in traj.get_segment_times():
        np.testing.assert_allclose(traj.EvalDerivative(t, 1).ravel(), 0.0, atol=1e-12)
    np.testing.assert_allclose(traj.value(traj.end_time()).ravel(), path[-1])


def test_skid_steer_plan_to_current_pose_is_a_short_hold(skid_planner):
    """The search may pick the view the robot is already at (audio-visual
    seed 3, first step). Timing a one-waypoint path used to raise; it is a
    0.1 s hold now, as with the car planner."""
    for goal in (START, START + np.array([0.0, 0.0, 2 * np.pi])):
        plan = skid_planner.plan(START, goal, seed=0)
        assert plan is not None and plan.rrt is None
        traj = plan.trajectory
        assert traj.end_time() == pytest.approx(0.1)
        np.testing.assert_allclose(traj.value(traj.end_time()).ravel(), START, atol=1e-12)
        assert "Direct" in BasePlanner.describe(plan)


def test_skid_steer_uses_direct_motion_when_edge_is_free(skid_planner):
    """K-1: a turn in place (and any move with a free straight edge) is
    executed exactly, not via a random RRT detour."""
    turn = START + np.array([0.0, 0.0, -np.pi / 4])
    for shortcut_iterations in (10, 200):
        plan = skid_planner.plan(START, turn, seed=3, max_iterations=80,
                                 shortcut_iterations=shortcut_iterations)
        assert plan.rrt is None and len(plan.path) == 2
        qs = np.array([plan.trajectory.value(t).ravel()
                       for t in np.linspace(0, plan.trajectory.end_time(), 50)])
        np.testing.assert_allclose(qs[:, :2], np.tile(START[:2], (50, 1)), atol=1e-12)
        assert np.ptp(qs[:, 2]) == pytest.approx(np.pi / 4)
    goal = np.array([-2.0, 0.0, 0.0])
    plan = skid_planner.plan(START, goal, seed=0)
    assert plan.rrt is None and "Direct" in BasePlanner.describe(plan)
    np.testing.assert_allclose(plan.path[-1], goal, atol=1e-12)
