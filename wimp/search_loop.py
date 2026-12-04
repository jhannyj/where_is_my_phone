"""Phase 1 of both fetch pipelines: the next-best-view search loop (D-020,
D-023, D-030, D-031).

One loop for both methods (D-031): every step picks the viewpoint with the
highest ``P(detect) / (travel + look time)`` over **all** non-banned views of
the room (plain greedy D-020; no room quarters), drives toward it, takes one
search-camera look, integrates its depth into the search voxel map, and either
stops (red-pixel threshold reached, D-017 handoff) or updates the belief with
the count-aware likelihood of the look (D-030). The only difference between
the methods is ``before_step``: audio-visual search (method B) passes a
function that multiplies one fresh audio likelihood into the belief at the
start of every step; vision-only search (method A) passes nothing. This module
imports no audio code.

A step is one look. If the base cannot plan a move toward the chosen view,
the view is banned (D-020: "step_toward found no motion toward it") and the
next-best view is chosen within the same step; failed plans do not use search
steps (D-031). At most ``max_plan_retries`` failed plans are allowed per step
(provisional); a step that reaches the cap ends without a look ("capped
step"), so a run of unreachable views cannot stall the search. Every failed
plan and capped step is counted and printed (``SEARCH_STATS`` line).

Turn before looking (D-032.2): when a move stops short of its chosen view
(the view is more than one move away, or step_toward had to side-step), the
robot ends facing its driving direction. Before the look it now turns in
place to the chosen view's heading (shortest way, yaw kept continuous, at
most W_MAX, the whole sweep collision-checked with the arm stowed). If that
turn is in collision both ways, or the planner cannot turn in place (the car
planner, --car), it looks from where it stopped, as before; both cases are
counted (``turns_blocked``) and logged. Looking from where it stopped is
provisional, needs team confirmation (D-032.2; alternatives: ban the view,
or move to a nearby free pose first).

Search budget (D-032.1): the step limit defaults to 60 looks for both
methods, and the look number and simulated time of the detection are logged
(``detection_look``, ``detection_time_s`` in SEARCH_STATS), so success can be
cut at any smaller budget afterwards without re-running. Looks take no
simulated time: the executed timeline only contains the base motions
(``LOOK_TIME`` is a scoring constant of D-020).

``observer`` (evaluation only, e.g. wimp.trial_log.TrialRecorder) gets every
look with the belief before and after it; it never changes the search.
"""

from dataclasses import dataclass, field
import json
import os
import time
from typing import Callable, Optional

import numpy as np

from wimp.fetch_timeline import end_pose
from wimp.NBV_Selection import (
    observed_cells,
    select_next_viewpoint,
    update_after_look,
    wrap,
)
from wimp.perception.zed_detector import save_search_view_png
from wimp.planning.base_planner import BASE_EDGE_RESOLUTION, time_parameterize
from wimp.planning.diff_drive import YAW_WEIGHT

# Default search-step limit (looks) of both fetch scripts and run_trials.
# D-032.1 (Jhanny, 2026-12-04): a generous cap of 60 looks; the detection's
# look number and time are logged so the budget can be cut later (30, 45, 60)
# without re-running. Before: 30 for both methods (D-031); before that,
# vision-only 30, audio-visual 15.
DEFAULT_SEARCH_STEPS = 60
STEP_DIST = 1.8            # m, longest search move toward the chosen view
MIN_VIEW_CHANCE = 1e-4     # below this no view covers any belief: stop
# RRT-Connect iterations of step_toward's fallback when no direct move works.
# Was 80 (D-031 batch bug): next to a wall, where the base cannot turn in
# place, every direct candidate move fails and 80 iterations never found the
# drive-out-then-turn manoeuvre, so reachable views were banned as
# unreachable and the robot never moved again (vision-only smoke 0.6, seeds
# 0/3/4, stuck at (-0.77, 4.64)). 500 iterations found a motion toward 6 of
# the 10 views it had failed on, in <= 0.7 s each; a failing fallback now
# costs about 0.9 s instead of 0.1 s. An implementation budget, like the
# planner budgets of K-3.
FALLBACK_RRT_ITERATIONS = 500
# Provisional (D-031): failed base plans allowed per search step before the
# step ends without a look. Failed plans do not use steps; the cap only bounds
# planner time when many views in a row are unreachable (each failed
# step_toward costs up to a few seconds of planning). Alternatives: 5 (less
# planning time per step), no cap (pure D-020: try views until one is
# reachable or none is left).
MAX_PLAN_RETRIES_PER_STEP = 10
# D-032.2: turn to the chosen view's heading before looking when the robot
# does not already face it (more than TURN_TOL off). The sweep is checked
# every TURN_CHECK_STEP rad, the skid-steer planner's own edge resolution
# (BASE_EDGE_RESOLUTION of cost = 0.06 rad of turning).
TURN_TOL = 1e-3
TURN_CHECK_STEP = BASE_EDGE_RESOLUTION / YAW_WEIGHT


@dataclass
class TurnPlan:
    """A turn in place (same fields the search uses from a base plan)."""

    path: list
    trajectory: object


def turn_in_place(ps, planner, q_base, yaw_goal):
    """D-032.2: turn in place from q_base to heading yaw_goal before a look.

    Returns (TurnPlan or None, status, turned yaw in rad). The shorter
    direction is tried first, then the other one; each sweep is checked for
    collisions with the arm stowed (the planning scene's padding, as every
    base motion). The yaw stays continuous (q_base's yaw plus the turn), and
    the motion is timed like every skid-steer primitive (D-006: peak yaw rate
    W_MAX). status: "facing" (no turn needed), "turned", "blocked" (both
    directions in collision), "no turn in place" (car planner)."""
    q_base = np.asarray(q_base, dtype=float)
    dyaw = float(wrap(yaw_goal - q_base[2]))
    if abs(dyaw) <= TURN_TOL:
        return None, "facing", 0.0
    if not getattr(planner, "can_turn_in_place", True):
        return None, "no turn in place", 0.0
    q_arm = ps.arm_stow()
    other = dyaw - np.sign(dyaw) * 2 * np.pi
    for d in (dyaw, other):
        n = max(1, int(np.ceil(abs(d) / TURN_CHECK_STEP)))
        qs = []
        for i in range(1, n + 1):
            q = q_base.copy()
            q[2] += d * i / n
            qs.append(ps.full_q(q_base=q, q_arm=q_arm))
        free = (ps.all_free(qs) if hasattr(ps, "all_free")
                else all(ps.is_free(q) for q in qs))
        if free:
            q_goal = q_base.copy()
            q_goal[2] += d
            path = [q_base.copy(), q_goal]
            return TurnPlan(path=path, trajectory=time_parameterize(path)), "turned", d
    return None, "blocked", 0.0


def step_toward(
    ps,
    planner,
    q_base: np.ndarray,
    goal_pose: np.ndarray,
    rng: np.random.Generator,
    step_dist: float = STEP_DIST,
):
    """Move the base continuously toward goal_pose, trying shorter strides and
    lateral steering angles if an obstacle is directly ahead. Returns the
    planner's plan, or None if no motion toward the goal was found."""
    dxy = goal_pose[:2] - q_base[:2]
    dist = float(np.linalg.norm(dxy))
    base_yaw = float(np.arctan2(dxy[1], dxy[0])) if dist > 1e-6 else float(q_base[2])

    if dist <= step_dist:
        target = goal_pose.copy()
    else:
        direction = dxy / dist
        xy = q_base[:2] + step_dist * direction
        target = np.array([xy[0], xy[1], base_yaw])

    # Deduplicated strides, longest first.
    strides = []
    for s in (min(dist, step_dist), min(dist, 1.0), min(dist, 0.6)):
        if s > 1e-3 and all(abs(s - prev) > 0.05 for prev in strides):
            strides.append(s)

    for stride in strides:
        for ang_off in (0.0, 0.4, -0.4, 0.8, -0.8, 1.3, -1.3):
            if ang_off == 0.0 and abs(stride - dist) < 1e-3:
                cand = goal_pose.copy()
            else:
                th = base_yaw + ang_off
                xy = q_base[:2] + stride * np.array([np.cos(th), np.sin(th)])
                cand = np.array([xy[0], xy[1], th])

            if not ps.is_free(ps.full_q(q_base=cand, q_arm=ps.arm_stow())):
                continue
            if planner.edge_is_free(q_base, cand):
                plan = planner.plan(q_base, cand, rng=rng)
                if plan is not None:
                    return plan

    # Short-range RRT fallback if furniture is directly in the way (or the
    # base cannot turn where it stands).
    if ps.is_free(ps.full_q(q_base=target, q_arm=ps.arm_stow())):
        return planner.plan(
            q_base, target, rng=rng, max_iterations=FALLBACK_RRT_ITERATIONS,
            shortcut_iterations=10,
        )
    return None


@dataclass
class SearchResult:
    """What the search hands to Phase 2 and to the run's logs."""

    found: bool
    q_base: np.ndarray                 # pose actually reached (yaw unwrapped)
    belief: np.ndarray
    base_trajs: list
    full_path: list
    belief_history: list               # (step, belief) at the start of each step
    looks: int = 0                     # = viewpoints visited (actual looks)
    failed_plans: int = 0              # base plans that failed (no step used)
    capped_steps: int = 0              # steps that hit MAX_PLAN_RETRIES_PER_STEP
    partial_sightings: int = 0         # looks with 0 < red pixels < threshold
    steps_limit: int = 0
    stop_reason: str = ""              # "detected" / "step limit" / "no view left"
    views: list = field(default_factory=list)   # SearchView per look
    time_map_s: float = 0.0
    time_select_s: float = 0.0
    turns_before_look: int = 0         # D-032.2 turns in place before a look
    turns_blocked: int = 0             # needed a turn but could not turn
    turn_yaw_rad: float = 0.0          # total |yaw| of those turns
    look_times: list = field(default_factory=list)   # simulated time of each look (s)
    detection_look: Optional[int] = None             # 1-based look that detected
    detection_time_s: Optional[float] = None         # simulated time of that look
    search_time_s: float = 0.0         # simulated duration of all search motion

    def stats(self) -> dict:
        """Search counters for the run's logs (SEARCH_STATS line)."""
        return {
            "looks": self.looks,
            "failed_plans": self.failed_plans,
            "capped_steps": self.capped_steps,
            "partial_sightings": self.partial_sightings,
            "steps_limit": self.steps_limit,
            "detected": bool(self.found),
            "stop_reason": self.stop_reason,
            "turns_before_look": self.turns_before_look,
            "turns_blocked": self.turns_blocked,
            "turn_yaw_rad": round(float(self.turn_yaw_rad), 4),
            "detection_look": self.detection_look,
            "detection_time_s": (None if self.detection_time_s is None
                                 else round(float(self.detection_time_s), 3)),
            "search_time_s": round(float(self.search_time_s), 3),
        }


def run_search(
    *,
    ps,
    planner,
    cells: np.ndarray,
    viewpoints: np.ndarray,
    P: np.ndarray,
    detector,
    counts,
    bans,
    search_map,
    q_base: np.ndarray,
    belief: np.ndarray,
    steps: int,
    rng: np.random.Generator,
    before_step: Optional[Callable] = None,
    max_plan_retries: int = MAX_PLAN_RETRIES_PER_STEP,
    camera_dir: Optional[str] = None,
    turn_before_look: bool = True,
    observer=None,
) -> SearchResult:
    """Greedy D-020 search over the whole room (D-031); see the module doc.

    ``before_step(step, q_base, belief) -> belief`` runs once at the start of
    every step (audio-visual: one fresh audio measurement at the current
    pose); None for vision-only search. ``camera_dir``, if given, gets every
    look's colour image as look_NN.png (--show-camera). ``turn_before_look``
    (D-032.2) turns to the chosen view's heading when a move stops short.
    ``observer.on_look(...)`` / ``observer.on_capped_step(...)``, if given,
    receive every look / capped step for evaluation (wimp/trial_log.py).
    """
    q_arm_stow = ps.arm_stow()
    b = np.asarray(belief, dtype=float)
    q_base = np.asarray(q_base, dtype=float)
    res = SearchResult(found=False, q_base=q_base, belief=b, base_trajs=[],
                       full_path=[q_base.copy()], belief_history=[], steps_limit=steps)
    t_sim = 0.0      # simulated time on the executed timeline (base motions only)
    for step in range(steps):
        if before_step is not None:
            b = before_step(step, q_base, b)
        res.belief_history.append((step, b.copy()))

        # Choose a view and a motion toward it. A view the base cannot plan
        # to is banned and the next-best one is tried in the same step.
        plan = None
        retries = 0
        failed_views = []
        while plan is None:
            t0 = time.time()
            v, chance = select_next_viewpoint(
                b, P, q_base, viewpoints, banned=bans.banned,
                voxel_map=search_map, cells=cells,
            )
            res.time_select_s += time.time() - t0
            if chance < MIN_VIEW_CHANCE:
                break
            goal_pose = viewpoints[v]
            plan = step_toward(ps, planner, q_base, goal_pose, rng, step_dist=STEP_DIST)
            if plan is None:
                bans.unreachable(v)
                res.failed_plans += 1
                retries += 1
                failed_views.append(int(v))
                print(
                    f"Step {step:2d} (plan) : no base motion toward view {v} "
                    f"{np.round(goal_pose, 2)}; banned, picking the next view "
                    f"(failed plan {retries}/{max_plan_retries} this step, "
                    f"{res.failed_plans} in total)",
                    flush=True,
                )
                if retries >= max_plan_retries:
                    break
        if plan is None:
            if retries >= max_plan_retries:
                res.capped_steps += 1
                print(f"Step {step:2d} (plan) : {retries} failed plans in a row; "
                      "this step ends without a look.", flush=True)
                if observer is not None and hasattr(observer, "on_capped_step"):
                    observer.on_capped_step(step, failed_views)
                continue
            print("No reachable NBV viewpoint left.", flush=True)
            res.stop_reason = "no view left"
            break

        # Within one move of the view: this move tried to reach it (D-020).
        tried_to_reach = np.linalg.norm(goal_pose[:2] - q_base[:2]) <= STEP_DIST
        res.base_trajs.append(plan.trajectory)
        res.full_path.extend(plan.path[1:])
        t_sim += plan.trajectory.end_time() - plan.trajectory.start_time()
        q_base = end_pose(plan.trajectory)

        # D-032.2: a move that stopped short of the view ends facing its
        # driving direction; turn in place to the view's heading first.
        turn_status, turn_rad = "off", 0.0
        if turn_before_look:
            turn, turn_status, turn_rad = turn_in_place(ps, planner, q_base, goal_pose[2])
            if turn is not None:
                res.base_trajs.append(turn.trajectory)
                res.full_path.extend(turn.path[1:])
                t_sim += turn.trajectory.end_time() - turn.trajectory.start_time()
                q_base = end_pose(turn.trajectory)
                res.turns_before_look += 1
                res.turn_yaw_rad += abs(turn_rad)
                print(f"Step {step:2d} (turn) : stopped short of view {v}; turned "
                      f"{np.rad2deg(turn_rad):+.0f} deg in place to its heading "
                      f"(D-032.2)", flush=True)
            elif turn_status in ("blocked", "no turn in place"):
                res.turns_blocked += 1
                print(f"Step {step:2d} (turn) : stopped short of view {v}; cannot turn "
                      f"to its heading ({turn_status}); looking from here", flush=True)

        # Render the search camera at the pose actually reached: red-pixel
        # detection, and its depth updates the voxel map (D-023).
        view = detector.look(q_base, q_arm_stow)
        res.views.append(view)
        res.look_times.append(t_sim)
        if camera_dir is not None:
            save_search_view_png(view, os.path.join(camera_dir, f"look_{len(res.views):02d}.png"))
        t0 = time.time()
        search_map.integrate_view(view)
        res.time_map_s += time.time() - t0
        res.looks += 1
        counts_now = search_map.counts()
        print(
            f"Step {step:2d} (look) : pose={np.round(q_base, 2)} | "
            f"red_pixels={view.red_pixels} / {detector.minimum_red_pixels} | "
            f"found={view.found} | chance={chance:.3f} | "
            f"map occ/free={counts_now['occupied']}/{counts_now['free']}",
            flush=True,
        )
        if view.found:
            print("Red-pixel threshold reached; stopping NBV and using detection-view depth.",
                  flush=True)
            res.found = True
            res.stop_reason = "detected"
            res.detection_look = res.looks
            res.detection_time_s = t_sim
            _observe(observer, res, step, t_sim, q_base, v, goal_pose, chance,
                     failed_views, turn_rad, turn_status, view, detector, cells,
                     b, b, None, search_map)
            break

        # Count-aware Bayes update (D-030) at the pose actually reached: the
        # likelihood of this red-pixel count if the phone were at each cell.
        # Only cells the depth image reached count as looked at (D-023, with
        # the D-031 pixel window); a partial sighting (0 < n < threshold)
        # raises the cells that explain it.
        b_before = b
        b, info = update_after_look(b, view.red_pixels, q_base, cells, view, counts)
        res.partial_sightings += view.red_pixels > 0
        _observe(observer, res, step, t_sim, q_base, v, goal_pose, chance,
                 failed_views, turn_rad, turn_status, view, detector, cells,
                 b_before, b, info, search_map)
        print(
            f"Step {step:2d} (update): count-aware (D-030), n={view.red_pixels}"
            f"{' PARTIAL SIGHTING' if view.red_pixels > 0 else ''} | belief on observed "
            f"cells {info['mass_observed_before']:.3f} -> {info['mass_observed_after']:.3f}",
            flush=True,
        )
        # D-020: ban the views actually looked from (position and heading),
        # and the target after repeated failed tries to reach it.
        bans.looked(q_base, target=v, tried_to_reach=tried_to_reach)
    else:
        res.stop_reason = res.stop_reason or "step limit"

    res.search_time_s = t_sim
    res.q_base, res.belief = q_base, b
    print(
        f"Search map: {search_map.n_views} views integrated in {res.time_map_s:.1f} s; "
        f"viewpoint selection {res.time_select_s:.1f} s; {res.partial_sightings} partial "
        f"sightings; {res.failed_plans} failed plans ({res.capped_steps} capped steps)",
        flush=True,
    )
    print("SEARCH_STATS " + json.dumps(res.stats()), flush=True)
    return res


def _observe(observer, res, step, t_sim, q_base, v, goal_pose, chance, failed_views,
             turn_rad, turn_status, view, detector, cells, b_before, b_after, info,
             search_map):
    """Hand one look to the evaluation observer (no effect on the search)."""
    if observer is None:
        return
    rng_m, observed = observed_cells(q_base, cells, view)
    observer.on_look(
        look=res.looks, step=step, t_sim=t_sim, pose=np.asarray(q_base, float),
        view_index=int(v), view_pose=np.asarray(goal_pose, float), chance=chance,
        failed_views=list(failed_views), turn_rad=turn_rad, turn_status=turn_status,
        view=view, threshold=detector.minimum_red_pixels, rng_m=rng_m,
        observed=observed, belief_before=b_before, belief_after=b_after,
        update_info=info, search_map=search_map)
