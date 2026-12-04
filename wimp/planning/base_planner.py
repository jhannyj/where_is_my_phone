"""Base navigation planner: RRT-Connect in (x, y, yaw) with the arm stowed,
using turn-drive-turn edges for the skid-steer base (D-015).

Collision checking uses the robot's full 3D collision geometry (chassis box,
iiwa primitives, gripper, camera) against the scene via the shared
PlanningScene. See docs/DECISIONS.md D-002..D-006.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from pydrake.all import PiecewisePolynomial

from wimp import scene
from wimp.planning import diff_drive
from wimp.planning.planning_scene import PlanningScene
from wimp.planning.rrt_connect import (
    ConfigSpace,
    RRTConnectResult,
    path_length,
    rrt_connect,
    shortcut,
)

# D-002: RRT-Connect extension step in the cost metric (m).
RRT_STEP = 0.3
# Collision-check spacing along an edge, in the cost metric (0.03 m of
# driving, or 0.06 rad of turning).
BASE_EDGE_RESOLUTION = 0.03
# D-006: velocity limits used to time the path.
V_MAX = 0.5  # m/s
W_MAX = 0.8  # rad/s

# D-015: the base is a skid-steer / differential drive. Edges are
# turn-drive-turn motions; see wimp/planning/diff_drive.py.
wrap_angle = diff_drive.wrap_angle
base_distance = diff_drive.distance
base_interpolate = diff_drive.interpolate


@dataclass
class BasePlan:
    raw_path: List[np.ndarray]
    path: List[np.ndarray]  # shortcut, expanded into turn/drive primitives
    rrt: Optional[RRTConnectResult]  # None if no search was needed
    trajectory: PiecewisePolynomial  # (x, y, yaw) over time


class BasePlanner:
    # A skid-steer base can turn in place (D-015); the search uses this to
    # turn to a view's heading before looking (D-032.2).
    can_turn_in_place = True

    def __init__(self, ps: Optional[PlanningScene] = None):
        self.ps = ps if ps is not None else PlanningScene()
        lo, hi = -scene.ROOM_HALF_EXTENT, scene.ROOM_HALF_EXTENT
        self.cspace = ConfigSpace(
            sample=lambda rng: np.array(
                [rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(-np.pi, np.pi)]
            ),
            distance=base_distance,
            interpolate=base_interpolate,
            is_free=self.is_free,
            edge_is_free=self.edge_is_free,
            edge_resolution=BASE_EDGE_RESOLUTION,
        )

    def default_base_q(self) -> np.ndarray:
        return self.ps.default_base_q()

    def is_free(self, q_base) -> bool:
        return self.ps.is_free(self.ps.full_q(q_base=q_base))

    def edge_is_free(self, a, b) -> bool:
        n = max(1, int(np.ceil(base_distance(a, b) / BASE_EDGE_RESOLUTION)))
        return self.ps.all_free(
            self.ps.full_q(q_base=base_interpolate(a, b, i / n)) for i in range(1, n + 1)
        )

    def plan(self, q_start, q_goal, seed=None, max_iterations=5000,
             shortcut_iterations=200, rng=None,
             time_budget_s: Optional[float] = None) -> Optional[BasePlan]:
        """Plan q_start -> q_goal; None if RRT-Connect finds no path within
        max_iterations (or time_budget_s seconds, if given). The trajectory
        starts exactly at q_start; its final yaw equals q_goal's yaw modulo
        2 pi (yaw stays continuous, so it may differ by a multiple of 2 pi)."""
        rng = rng if rng is not None else np.random.default_rng(seed)
        q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
        if not self.is_free(q_start):
            raise ValueError("start configuration is in collision")
        if not self.is_free(q_goal):
            raise ValueError("goal configuration is in collision")
        if base_distance(q_start, q_goal) < 1e-9:
            # Already there (e.g. the search picks the view the robot is at):
            # a 0.1 s hold, as the car planner does. Before D-028 made this
            # planner the default, the expanded path had one waypoint here
            # and timing it raised.
            path = [q_start.copy(), q_start.copy()]
            return BasePlan(raw_path=path, path=path, rrt=None,
                            trajectory=time_parameterize(path))
        if self.edge_is_free(q_start, q_goal):
            # Direct turn-drive-turn motion when it is collision-free, as the
            # car planner does (K-1, 2026-12-03). Shortcutting would reduce
            # the RRT path to this anyway, but with few shortcut tries
            # (step_toward's fallback uses 10) random detours survived: a 45
            # deg turn in place was executed as 5.5 rad of turning plus
            # 0.75 m of driving.
            path = diff_drive.expand_to_primitives([q_start, q_goal])
            if len(path) < 2:  # equal up to rounding
                path = [q_start.copy(), q_start.copy()]
            return BasePlan(raw_path=[q_start, q_goal], path=path, rrt=None,
                            trajectory=time_parameterize(path))
        res = rrt_connect(np.asarray(q_start, float), np.asarray(q_goal, float),
                          self.cspace, step=RRT_STEP, max_iterations=max_iterations,
                          rng=rng, time_budget_s=time_budget_s)
        if res.path is None:
            return None
        # Expand each edge into its turn / drive / turn primitives, so the
        # trajectory below executes exactly the collision-checked motion.
        short = diff_drive.expand_to_primitives(
            shortcut(res.path, self.cspace, shortcut_iterations, rng))
        return BasePlan(raw_path=res.path, path=short, rrt=res,
                        trajectory=time_parameterize(short))

    @staticmethod
    def describe(plan: BasePlan) -> str:
        if plan.rrt is None:
            return (f"Direct turn-drive-turn: length "
                    f"{path_length(plan.path, base_distance):.2f} | "
                    f"duration {plan.trajectory.end_time():.1f} s")
        return (
            f"RRT-Connect: {plan.rrt.iterations} iterations, "
            f"{len(plan.rrt.start_tree.nodes) + len(plan.rrt.goal_tree.nodes)} nodes | "
            f"raw path {len(plan.raw_path)} pts, length {path_length(plan.raw_path, base_distance):.2f} | "
            f"shortcut path {len(plan.path)} pts, length {path_length(plan.path, base_distance):.2f} | "
            f"duration {plan.trajectory.end_time():.1f} s"
        )


def base_motion_report(traj, v_max=V_MAX, w_max=W_MAX, dt=0.01, rel_tol=0.01) -> dict:
    """Check a base (x, y, yaw) reference trajectory as the simulator will
    track it (K-2). Samples every dt and measures, from both the analytic
    derivative and finite differences between samples (the latter catches
    jumps, which have zero derivative on both sides):

      max_w, max_v   peak |yaw rate| (rad/s) and |planar speed| (m/s)
      max_jump_yaw, max_jump_xy   largest change between two samples
      yaw_turned, distance        total |yaw| turned (rad), distance driven (m)
      ok   True iff max_w <= w_max and max_v <= v_max (within rel_tol), so
           the trajectory is continuous and within the D-006 limits.
    """
    t0, t1 = traj.start_time(), traj.end_time()
    ts = np.append(np.arange(t0, t1, dt), t1)
    qs = traj.vector_values(ts).T
    vel = traj.MakeDerivative(1).vector_values(ts).T
    dq = np.diff(qs, axis=0)
    step = np.maximum(np.diff(ts), 1e-12)
    dyaw = np.abs(dq[:, 2])
    dxy = np.hypot(dq[:, 0], dq[:, 1])
    w_fd = dyaw / step if len(step) else np.zeros(1)
    v_fd = dxy / step if len(step) else np.zeros(1)
    max_w = float(max(np.max(np.abs(vel[:, 2])), np.max(w_fd, initial=0.0)))
    max_v = float(max(np.max(np.hypot(vel[:, 0], vel[:, 1])), np.max(v_fd, initial=0.0)))
    return dict(
        duration=float(t1 - t0),
        max_w=max_w,
        max_v=max_v,
        t_max_w=float(ts[int(np.argmax(w_fd))]) if len(w_fd) else float(t0),
        max_jump_yaw=float(np.max(dyaw, initial=0.0)),
        max_jump_xy=float(np.max(dxy, initial=0.0)),
        yaw_turned=float(np.sum(dyaw)),
        distance=float(np.sum(dxy)),
        ok=bool(max_w <= w_max * (1 + rel_tol) and max_v <= v_max * (1 + rel_tol)),
    )


def stop_and_go_times(path, segment_time) -> np.ndarray:
    times = [0.0]
    for a, b in zip(path[:-1], path[1:]):
        times.append(times[-1] + max(segment_time(a, b), 0.1))
    return np.array(times)


def time_parameterize(path, v_max=V_MAX, w_max=W_MAX) -> PiecewisePolynomial:
    """D-006: stop-at-each-waypoint cubic timing.

    Each primitive (a pure turn or a pure straight drive) uses
    s(tau) = 3 tau^2 - 2 tau^3 (zero velocity at both ends), so the robot
    stops between turning and driving and stays exactly on the
    collision-checked motion. Peak speed is 1.5 L / T, so T = 1.5 * max(L_xy / v_max,
    |dyaw| / w_max) respects the limits.
    """
    times = stop_and_go_times(
        path,
        lambda a, b: 1.5 * max(np.hypot(b[0] - a[0], b[1] - a[1]) / v_max,
                               abs(b[2] - a[2]) / w_max),
    )
    Q = np.array(path).T
    return PiecewisePolynomial.CubicHermite(times, Q, np.zeros_like(Q))
