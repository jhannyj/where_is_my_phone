"""Car-like base navigation planner: RRT-Connect in (x, y, yaw) with the arm
stowed, using Reeds-Shepp edges (forward/reverse arcs + straight lines, no
spinning in place).

Drop-in alternative to wimp/planning/base_planner.py. Not the default since
D-028 (select it with --car in the demos).

K-3: every plan() call has a wall-clock budget, and so does the planner as a
whole (one planner per trial), so a hard query fails cleanly (plan() returns
None and last_failure says why) instead of hanging the trial.
"""

import copy
import time
from typing import Optional

import numpy as np

from wimp import scene
from wimp.planning import reeds_shepp
from wimp.planning.base_planner import V_MAX, W_MAX, BasePlan, base_motion_report
from wimp.planning.planning_scene import PlanningScene
from wimp.planning.rrt_connect import ConfigSpace, rrt_connect, shortcut

# Tuned for Reeds-Shepp arcs: faster planning & half the collision checks
# while remaining safe with ENV_PADDING = 0.03 m.
CAR_RRT_STEP = 0.6
CAR_EDGE_RESOLUTION = 0.06
# K-3: wall-clock limits. One inspection query ran 8+ minutes: RRT-Connect's
# CONNECT step never ended because, with the incomplete Reeds-Shepp
# families, a step toward the target can end farther from it (now stopped
# in rrt_connect._connect). The budgets make sure no other slowdown (the
# brute-force nearest neighbour grows with the trees) can hang a trial.
# Every successful car query in the D-023 batch took under 1.3 s, so 10 s
# per query leaves a wide margin. The total caps a caller that tries many
# goals in a row (find_inspection_plan tries up to 96 base candidates).
CAR_PLAN_TIME_BUDGET_S = 10.0
CAR_TOTAL_TIME_BUDGET_S = 120.0

wrap_angle = reeds_shepp.wrap_angle
base_distance = reeds_shepp.distance
base_interpolate = reeds_shepp.interpolate


def _within_limits(traj):
    """K-2: reeds_shepp.time_parameterize interpolates its samples with
    cubic Hermite segments, which overshoot the speed limits by a few percent
    where an arc meets a straight (|yaw rate| up to 0.855 rad/s measured
    against W_MAX = 0.8). Slow the whole trajectory down uniformly just
    enough that it stays within V_MAX and W_MAX, like the skid-steer base."""
    report = base_motion_report(traj, dt=0.005)
    scale = max(report["max_v"] / V_MAX, report["max_w"] / W_MAX)
    if scale > 1.0:
        traj = copy.copy(traj)
        traj.ScaleTime(scale * 1.001)
    return traj


def _polyline_length(path) -> float:
    return float(
        sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:]))
    )


class CarBasePlanner:
    # A car-like base cannot turn in place (D-022): the search's turn to the
    # view's heading before a look (D-032.2) is skipped for it.
    can_turn_in_place = False

    def __init__(
        self,
        ps: Optional[PlanningScene] = None,
        turning_radius: float = reeds_shepp.TURNING_RADIUS,
        time_budget_s: Optional[float] = CAR_PLAN_TIME_BUDGET_S,
        total_time_budget_s: Optional[float] = CAR_TOTAL_TIME_BUDGET_S,
    ):
        self.ps = ps if ps is not None else PlanningScene()
        self.turning_radius = turning_radius
        self.time_budget_s = time_budget_s
        self.total_time_budget_s = total_time_budget_s
        self.planning_time_s = 0.0  # wall time spent in plan() so far
        self.last_failure: Optional[str] = None  # why the last plan() gave None
        lo, hi = -scene.ROOM_HALF_EXTENT, scene.ROOM_HALF_EXTENT
        self.cspace = ConfigSpace(
            sample=lambda rng: np.array(
                [rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(-np.pi, np.pi)]
            ),
            distance=self.distance,
            interpolate=self.interpolate,
            is_free=self.is_free,
            edge_is_free=self.edge_is_free,
            edge_resolution=CAR_EDGE_RESOLUTION,
        )

    def distance(self, a, b) -> float:
        return reeds_shepp.distance(a, b, r=self.turning_radius)

    def interpolate(self, a, b, t: float) -> np.ndarray:
        return reeds_shepp.interpolate(a, b, t, r=self.turning_radius)

    def default_base_q(self) -> np.ndarray:
        return self.ps.default_base_q()

    def is_free(self, q_base) -> bool:
        return self.ps.is_free(self.ps.full_q(q_base=q_base))

    def edge_is_free(self, a, b) -> bool:
        """Compute the Reeds-Shepp path once and batch-check all samples."""
        segs = reeds_shepp.shortest_path(a, b, r=self.turning_radius)
        cur = np.asarray(a, float)
        qs = []
        for kind, length in segs:
            n = max(1, int(np.ceil(abs(length) / CAR_EDGE_RESOLUTION)))
            for i in range(1, n + 1):
                q_base = reeds_shepp._advance(
                    cur, kind, length * (i / n), self.turning_radius
                )
                qs.append(self.ps.full_q(q_base=q_base))
            cur = reeds_shepp._advance(cur, kind, length, self.turning_radius)
        return self.ps.all_free(qs)

    def plan(
        self,
        q_start,
        q_goal,
        seed=None,
        max_iterations=5000,
        shortcut_iterations=200,
        rng=None,
        time_budget_s: Optional[float] = None,
    ) -> Optional[BasePlan]:
        """Plan q_start -> q_goal. Returns None if no path is found within
        max_iterations or the time budget (time_budget_s if given, else the
        planner's per-call budget, capped by what is left of its total
        budget); last_failure then says which."""
        t0 = time.monotonic()
        self.last_failure = None
        try:
            return self._plan(q_start, q_goal, seed, max_iterations,
                              shortcut_iterations, rng, time_budget_s)
        finally:
            self.planning_time_s += time.monotonic() - t0

    def _fail(self, reason: str, loud: bool = True) -> None:
        self.last_failure = reason
        if loud:
            print(f"[car planner] {reason}", flush=True)

    def _plan(self, q_start, q_goal, seed, max_iterations, shortcut_iterations,
              rng, time_budget_s) -> Optional[BasePlan]:
        q_start = np.asarray(q_start, float)
        q_goal = np.asarray(q_goal, float)
        budget = time_budget_s if time_budget_s is not None else self.time_budget_s
        if self.total_time_budget_s is not None:
            left = self.total_time_budget_s - self.planning_time_s
            if left <= 0:
                self._fail(
                    f"total planning time budget of {self.total_time_budget_s:g} s "
                    "used up; not planning (K-3)")
                return None
            budget = left if budget is None else min(budget, left)

        # Fast path: if the direct Reeds-Shepp curve is collision-free, skip RRT.
        if self.edge_is_free(q_start, q_goal):
            direct = [q_start, q_goal]
            curve = reeds_shepp.sample_path(direct, r=self.turning_radius)
            traj = _within_limits(reeds_shepp.time_parameterize(
                direct, v_max=V_MAX, w_max=W_MAX, r=self.turning_radius
            ))
            return BasePlan(raw_path=curve, path=curve, rrt=None, trajectory=traj)

        rng = rng if rng is not None else np.random.default_rng(seed)
        step = max(CAR_RRT_STEP, 0.5 * self.turning_radius)
        res = rrt_connect(
            q_start,
            q_goal,
            self.cspace,
            step=step,
            max_iterations=max_iterations,
            rng=rng,
            time_budget_s=budget,
        )
        if res.path is None:
            if res.timed_out:
                self._fail(
                    f"no path from {np.round(q_start, 2)} to {np.round(q_goal, 2)} "
                    f"within the {budget:.1f} s time budget "
                    f"({res.iterations} RRT iterations) (K-3)")
            else:
                # Quiet: short searches (step_toward's 80-iteration fallback)
                # are expected to fail often.
                self._fail(
                    f"no path from {np.round(q_start, 2)} to {np.round(q_goal, 2)} "
                    f"in {res.iterations} RRT iterations", loud=False)
            return None

        short_waypoints = shortcut(res.path, self.cspace, shortcut_iterations, rng)
        raw_curve = reeds_shepp.sample_path(res.path, r=self.turning_radius)
        short_curve = reeds_shepp.sample_path(short_waypoints, r=self.turning_radius)
        traj = _within_limits(reeds_shepp.time_parameterize(
            short_waypoints, v_max=V_MAX, w_max=W_MAX, r=self.turning_radius
        ))
        return BasePlan(raw_path=raw_curve, path=short_curve, rrt=res, trajectory=traj)

    @staticmethod
    def describe(plan: BasePlan) -> str:
        if plan.rrt is None:
            return (
                f"Direct Reeds-Shepp: {len(plan.path)} pts, "
                f"length {_polyline_length(plan.path):.2f} m | "
                f"duration {plan.trajectory.end_time():.1f} s"
            )
        return (
            f"RRT-Connect (Reeds-Shepp): {plan.rrt.iterations} iterations, "
            f"{len(plan.rrt.start_tree.nodes) + len(plan.rrt.goal_tree.nodes)} nodes | "
            f"raw path {len(plan.raw_path)} pts, length {_polyline_length(plan.raw_path):.2f} m | "
            f"shortcut path {len(plan.path)} pts, length {_polyline_length(plan.path):.2f} m | "
            f"duration {plan.trajectory.end_time():.1f} s"
        )
