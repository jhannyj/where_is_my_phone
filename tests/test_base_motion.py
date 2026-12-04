"""The base motion the simulator tracks is continuous and within the D-006
limits (K-2), and the fetch timeline puts the phases in the right order.

K-2 (fixed 2026-12-03): after the search had unwound the base yaw (e.g. to
-14.9 rad), the parking drive was planned from the inspection pose written
with yaw in [-pi, pi]. Joining the trajectories made the yaw reference jump
by 4 pi; the yaw PD then spun the base at up to ~50 rad/s, which in one run
pushed the base 0.75 m off its parking pose and the grasp missed by 1 m.
"""

import time

import numpy as np
import pytest
from pydrake.all import PiecewisePolynomial

from wimp import sim
from wimp.fetch_timeline import build_fetch_timeline, end_pose
from wimp.grasping.base_placement import candidate_bases
from wimp.planning import diff_drive
from wimp.planning.base_planner import (
    V_MAX,
    W_MAX,
    BasePlanner,
    base_motion_report,
    time_parameterize,
)
from wimp.planning.car_base_planner import CarBasePlanner

PHONE_XY = np.array([2.85, -0.3])
# Search viewpoints from the D-023 batch logs (collision-free at their yaw).
SEARCH_GOALS = [
    np.array([1.0, 2.0, 0.0]),
    np.array([2.5, 1.5, -np.pi / 2]),
    np.array([3.79, 1.01, -1.80]),
]
STRICT = 1 + 1e-6


def _line(a, b, duration=2.0):
    Q = np.column_stack([a, b]).astype(float)
    return PiecewisePolynomial.CubicHermite([0.0, duration], Q, np.zeros_like(Q))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------ concat_base
def test_concat_base_removes_2pi_jumps_and_rejects_real_gaps():
    wound = -4 * np.pi - 2.356
    search = _line([0, 0, 0.0], [1, 0, wound], duration=40.0)
    park = _line([1, 0, -2.356], [1.2, 0, -2.0])  # planned from the wrapped yaw

    old = sim.concat([search, park])  # what the pipelines used before
    report = base_motion_report(old)
    assert not report["ok"]
    assert report["max_jump_yaw"] == pytest.approx(4 * np.pi, abs=0.01)

    joined = sim.concat_base([search, park])
    report = base_motion_report(joined)
    assert report["ok"], report
    assert report["max_jump_yaw"] < W_MAX * 0.01 * STRICT
    np.testing.assert_allclose(end_pose(joined), [1.2, 0, -2.0 - 4 * np.pi], atol=1e-9)
    # Derivatives are unchanged by the 2 pi shift.
    np.testing.assert_allclose(joined.EvalDerivative(41.0, 1).ravel(),
                               park.EvalDerivative(1.0, 1).ravel(), atol=1e-9)

    with pytest.raises(ValueError):  # a real position gap
        sim.concat_base([search, _line([1.1, 0, wound], [1.2, 0, wound])])
    with pytest.raises(ValueError):  # a yaw gap that is not a multiple of 2 pi
        sim.concat_base([search, _line([1, 0, wound + 0.5], [1.2, 0, wound])])


def test_base_motion_report_measures_turning_and_driving():
    path = diff_drive.expand_to_primitives(
        [np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, np.pi / 2])])
    report = base_motion_report(time_parameterize(path))
    assert report["ok"]
    assert report["distance"] == pytest.approx(np.sqrt(2), rel=1e-3)
    # turn pi/4 toward the goal, drive, turn the remaining pi/4
    assert report["yaw_turned"] == pytest.approx(np.pi / 2, rel=1e-3)
    assert report["max_v"] <= V_MAX * STRICT and report["max_w"] <= W_MAX * STRICT
    assert report["max_w"] > 0.95 * W_MAX  # the cubic profile peaks at the limit


# ------------------------------------------ whole fetch base reference
def _plan_phases(ps, planner, rng, start_yaw_offset):
    """Plan the base motions of a fetch run like the pipelines do: search
    moves with step_toward, then the drive to an inspection pose and on to a
    parking pose, both written with wrapped yaw (candidate_bases)."""
    from wimp.search_loop import step_toward

    q = ps.default_base_q()
    q[2] += start_yaw_offset  # as if the search had already wound up the yaw
    trajs = []
    for goal in SEARCH_GOALS:
        assert planner.is_free(goal)
        for _ in range(6):
            if np.linalg.norm(goal[:2] - q[:2]) < 1e-6:
                break
            plan = step_toward(ps, planner, q, goal, rng, step_dist=1.8)
            assert plan is not None
            trajs.append(plan.trajectory)
            q = end_pose(plan.trajectory)

    goals = []
    for cand in candidate_bases(PHONE_XY):
        if not planner.is_free(cand):
            continue
        plan = planner.plan(q, cand, rng=rng)
        if plan is None:
            continue
        # The drive ends at the candidate pose, yaw equal modulo 2 pi only.
        end = end_pose(plan.trajectory)
        np.testing.assert_allclose(end[:2], cand[:2], atol=1e-6)
        assert abs(_wrap(end[2] - cand[2])) < 1e-6
        goals.append((cand, plan))
        q = end  # the pipelines continue from the executed end pose
        if len(goals) == 2:
            break
    assert len(goals) == 2
    (q_insp, to_insp), (q_park, park) = goals
    return trajs + [to_insp.trajectory], park, q_insp, q_park


def _timeline(drive_to_inspection, park_traj):
    q_stow, q_insp, q_pre = np.zeros(7), np.full(7, 0.3), np.full(7, -0.2)
    approach = [q_pre + 0.1 * s for s in np.linspace(0, 1, 201)]
    lift = [approach[-1] + 0.1 * s for s in np.linspace(0, 1, 251)]
    return build_fetch_timeline(
        drive_to_inspection=drive_to_inspection,
        park_drive=park_traj,
        q_arm_stow=q_stow,
        q_arm_inspection=q_insp,
        arm_to_inspection=sim.ramp(q_stow, q_insp, 2.0),
        arm_to_stow=sim.ramp(q_insp, q_stow, 2.0),
        arm_to_pregrasp=sim.ramp(q_stow, q_pre, 1.5),
        approach=approach,
        lift=lift,
        dt=0.01,
    ), q_stow


@pytest.mark.parametrize("planner_kind", ["skid_steer", "car"])
def test_whole_fetch_base_reference_is_continuous_and_within_limits(
        planning_scene, planner_kind):
    ps = planning_scene
    planner = BasePlanner(ps) if planner_kind == "skid_steer" else CarBasePlanner(ps)
    rng = np.random.default_rng(0)
    drive, park, q_insp, q_park = _plan_phases(ps, planner, rng, -4 * np.pi)
    timeline, q_stow = _timeline(drive, park.trajectory)

    report = base_motion_report(timeline.base, dt=0.01)
    assert report["ok"], report
    # Continuous, and never faster than the limits anywhere (finite
    # differences between 10 ms samples catch jumps; derivatives catch peaks).
    assert report["max_w"] <= W_MAX * STRICT, report
    assert report["max_v"] <= V_MAX * STRICT, report
    assert report["max_jump_xy"] <= V_MAX * 0.01 * STRICT
    assert report["max_jump_yaw"] <= W_MAX * 0.01 * STRICT

    # The base reaches the inspection and parking poses (modulo 2 pi in yaw).
    for t, q in ((timeline.t_inspection, q_insp), (timeline.t_parked, q_park)):
        at = timeline.base.value(t).ravel()
        np.testing.assert_allclose(at[:2], q[:2], atol=1e-6)
        assert abs(_wrap(at[2] - q[2])) < 1e-6

    # The old way of joining (next plan from the wrapped candidate pose)
    # jumps by 2 pi k here; the regression the fix removes.
    k = np.round((end_pose(drive[-1])[2] - q_insp[2]) / (2 * np.pi))
    assert k != 0  # the search left the yaw wound up, as in the K-2 runs
    old_park = planner.plan(q_insp, q_park, rng=np.random.default_rng(1))
    assert not base_motion_report(sim.concat(drive + [old_park.trajectory]))["ok"]


def test_fetch_timeline_orders_inspection_parking_and_grasp(planning_scene):
    ps = planning_scene
    planner = BasePlanner(ps)
    drive, park, q_insp, q_park = _plan_phases(ps, planner, np.random.default_rng(0), 0.0)
    tl, q_stow = _timeline(drive, park.trajectory)

    ts = np.arange(0.0, tl.t_end, 0.02)
    base_v = tl.base.MakeDerivative(1).vector_values(ts)
    base_moving = np.linalg.norm(base_v, axis=0) > 1e-9
    arm_q = tl.arm.vector_values(ts)
    arm_out = np.max(np.abs(arm_q - q_stow[:, None]), axis=0) > 1e-9

    # The arm is stowed whenever the base moves; the base is still whenever
    # the arm is out (inspection, grasp, lift).
    assert not np.any(base_moving & arm_out)
    # The inspection happens at the inspection pose, after the drive there
    # (before the fix the arm unfolded during the search drive).
    first_out = ts[np.argmax(arm_out)]
    assert first_out >= tl.t_inspection - 1e-9
    assert tl.t_inspection < tl.t_parked < tl.t_close < tl.t_end
    # The base does not move after parking, and drives during the search.
    assert not np.any(base_moving[ts > tl.t_parked + 1e-6])
    assert np.any(base_moving[ts < tl.t_inspection])
    # The gripper is open until t_close, then closes.
    np.testing.assert_allclose(tl.gripper.value(tl.t_close - 0.01).ravel(), sim.GRIPPER_OPEN)
    np.testing.assert_allclose(tl.gripper.value(tl.t_end).ravel(), sim.GRIPPER_CLOSED)
    # Time to grasp = all driving + inspection + stow -> pregrasp + approach
    # (unchanged from the old timeline).
    drive_total = sum(t.end_time() - t.start_time() for t in drive) + park.trajectory.end_time()
    expected = drive_total + (2.0 + 0.5 + 2.0) + 1.5 + 2.0
    assert tl.t_close == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------- K-3 budgets
def test_car_planner_fails_cleanly_when_time_budget_runs_out(planning_scene):
    start = np.array([0.4, 0.0, 0.0])  # in front of the couch
    goal = np.array([3.6, 1.6, -np.pi / 2])  # behind it: needs the RRT
    planner = CarBasePlanner(planning_scene, time_budget_s=1e-6)
    assert planner.is_free(start) and planner.is_free(goal)
    assert not planner.edge_is_free(start, goal)
    t0 = time.monotonic()
    assert planner.plan(start, goal, seed=0) is None
    assert time.monotonic() - t0 < 10.0
    assert "time budget" in planner.last_failure

    planner = CarBasePlanner(planning_scene, total_time_budget_s=1e-6)
    assert planner.plan(start, goal, seed=0) is None
    assert planner.planning_time_s > 1e-6
    t0 = time.monotonic()
    assert planner.plan(start, goal, seed=0) is None
    assert time.monotonic() - t0 < 1.0
    assert "budget" in planner.last_failure and "used up" in planner.last_failure


def test_step_toward_escapes_a_pose_where_the_base_cannot_turn(planning_scene):
    """D-031 batch bug: next to the north wall at (-0.77, 4.64, 0.06) the
    base cannot turn in place, so every direct candidate move fails; the
    80-iteration RRT fallback then found nothing, reachable views were
    banned as unreachable, and vision-only smoke 0.6 seeds 0/3/4 never moved
    again. The fallback must find the drive-out-then-turn motion."""
    from wimp.search_loop import step_toward

    ps = planning_scene
    planner = BasePlanner(ps)
    q = np.array([-0.770741, 4.641504, 0.063147])
    stow = ps.arm_stow()
    assert ps.is_free(ps.full_q(q_base=q, q_arm=stow))
    assert not ps.is_free(ps.full_q(q_base=np.array([q[0], q[1], -np.pi / 2]), q_arm=stow))
    reached = 0
    for goal in ([1.5, 2.0, -np.pi / 2], [1.0, 2.0, -np.pi / 4], [0.0, 4.0, -np.pi / 4]):
        plan = step_toward(ps, planner, q, np.array(goal), np.random.default_rng(0))
        if plan is not None:
            reached += 1
            assert np.allclose(plan.path[0], q)
            assert ps.all_free([ps.full_q(q_base=p, q_arm=stow) for p in plan.path])
    assert reached == 3
