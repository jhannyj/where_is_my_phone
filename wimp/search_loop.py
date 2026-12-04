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

Approach on partial sighting (D-033, both methods): with ``approach`` (a
wimp.search_approach.SearchApproach), after every look that does not detect
the phone the D-033 trigger checks whether the belief is confident about one
spot (at least P_APPROACH within R_APPROACH). If so, the next step is a
wrist-camera close-up of that spot instead of a search-camera look (one
look of the budget): found -> the search ends (``detected_via`` "approach")
and Phase 2 continues from the close-up's wrist cloud; not found -> strong
miss update of the cells the wrist image reached, the arm returns to stow
and the search resumes; red pixels touching the wrist image border ->
"recenter": the arm returns to stow and the next step is one more close-up
centred on the red cloud. The close-up's arm motion is returned in
``arm_events`` so the executed timeline holds the base while the arm moves.
``approach=None`` is the search before D-033 (also ``--no-approach``).

``observer`` (evaluation only, e.g. wimp.trial_log.TrialRecorder) gets every
look with the belief before and after it; it never changes the search.
"""

from dataclasses import dataclass, field
import json
import os
import time
from typing import Callable, Optional

import numpy as np

from wimp import sim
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
from wimp.search_approach import (
    TriggerCheck,
    closeup_observed_cells,
    red_depth_target,
    update_after_closeup_miss,
)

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
    # D-033 approach on partial sighting
    detected_via: str = ""             # "search_threshold" / "approach" ("" = not detected)
    triggers: int = 0                  # trigger fired (incl. close-ups not executed)
    approaches: int = 0                # close-ups taken (each is one look)
    approach_successes: int = 0        # close-ups that found the phone (0 or 1)
    approach_plan_failures: int = 0    # trigger fired, but no reachable close-up
    approach_time_s: float = 0.0       # simulated time in close-ups (drive + arm)
    failed_approach_time_s: float = 0.0    # ... of close-ups that did not end the search
    approach_wall_s: float = 0.0       # wall time planning / rendering close-ups
    closeup: object = None             # the CloseUpResult that found the phone
    arm_events: list = field(default_factory=list)       # (t_start, arm traj) during search
    approach_events: list = field(default_factory=list)  # one dict per trigger (raw log)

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
            "detected_via": self.detected_via,
            "triggers": self.triggers,
            "approaches": self.approaches,
            "approach_successes": self.approach_successes,
            "approach_plan_failures": self.approach_plan_failures,
            "approach_time_s": round(float(self.approach_time_s), 3),
            "failed_approach_time_s": round(float(self.failed_approach_time_s), 3),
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
    approach=None,
) -> SearchResult:
    """Greedy D-020 search over the whole room (D-031); see the module doc.

    ``before_step(step, q_base, belief) -> belief`` runs once at the start of
    every step (audio-visual: one fresh audio measurement at the current
    pose); None for vision-only search. ``camera_dir``, if given, gets every
    look's colour image as look_NN.png (--show-camera; a close-up saves its
    wrist image). ``turn_before_look`` (D-032.2) turns to the chosen view's
    heading when a move stops short. ``approach``
    (wimp.search_approach.SearchApproach) enables the D-033 close-ups; None
    is the search before D-033. ``observer.on_look(...)`` /
    ``observer.on_capped_step(...)``, if given, receive every look (search
    looks and close-ups, ``kind``) / capped step for evaluation
    (wimp/trial_log.py).
    """
    q_arm_stow = ps.arm_stow()
    b = np.asarray(belief, dtype=float)
    q_base = np.asarray(q_base, dtype=float)
    res = SearchResult(found=False, q_base=q_base, belief=b, base_trajs=[],
                       full_path=[q_base.copy()], belief_history=[], steps_limit=steps)
    t_sim = 0.0      # simulated time on the executed timeline (base motions only)
    pending = None   # D-033: trigger that fired; its close-up is the next step
    t_search_end = None   # search phase ends where a successful close-up starts
    for step in range(steps):
        if before_step is not None:
            b = before_step(step, q_base, b)
        res.belief_history.append((step, b.copy()))

        # D-033: the trigger fired after the last look; this step is the
        # wrist-camera close-up of its spot instead of a search look.
        if pending is not None:
            check, pending = pending, None
            event = {"step": step, "look": None, "target": _r(check.target),
                     "target_source": check.target_source, "mass": round(check.mass, 6),
                     "t_start_s": round(t_sim, 4)}
            res.approach_events.append(event)
            # At most one re-centring per trigger (search_approach, point 3).
            cu = approach.closeup(q_base, check.target,
                                  recenter=check.target_source != "closeup_red")
            res.approach_wall_s += cu.wall_s
            event["wall_s"] = round(cu.wall_s, 3)
            # Whatever happens, this spot needs new evidence to trigger again.
            approach.trigger.suppress(check.target, res.partial_sightings)
            if cu.status == "no_plan":
                # Like a failed base plan (D-031): no look, no step used; the
                # step continues with a normal search look.
                res.approach_plan_failures += 1
                event["outcome"] = "no_plan"
                print(f"Step {step:2d} (approach): no reachable close-up of "
                      f"{np.round(check.target, 2)} (D-033); searching on", flush=True)
            else:
                t_start = t_sim
                res.approaches += 1
                res.looks += 1
                res.base_trajs.append(cu.drive)
                res.full_path.extend(cu.inspection.base_plan.path[1:])
                t_sim += _duration(cu.drive)
                q_base = end_pose(cu.drive)
                t_look = t_sim + _duration(cu.arm_to_inspection)
                res.look_times.append(t_look)
                if camera_dir is not None:
                    save_search_view_png(cu.view, os.path.join(camera_dir,
                                                               f"look_{res.looks:02d}.png"))
                event.update(look=res.looks, outcome=cu.status, red_pixels=cu.red_pixels,
                             red_points=int(len(cu.red_points)),
                             inspection_base=_r(cu.inspection.q_base))
                print(f"Step {step:2d} (approach): close-up of {np.round(check.target, 2)} "
                      f"from base {np.round(q_base, 2)} | wrist red_pixels={cu.red_pixels}, "
                      f"red depth points={len(cu.red_points)} / {approach.closeup.min_red_points}"
                      f" | {cu.status.upper() if cu.found else cu.status.replace('_', ' ')} (D-033)",
                      flush=True)
                if cu.found:
                    res.found = True
                    res.stop_reason = "detected"
                    res.detected_via = "approach"
                    res.approach_successes += 1
                    res.closeup = cu
                    res.detection_look = res.looks
                    res.detection_time_s = t_look
                    res.approach_time_s += t_look - t_start
                    event["t_end_s"] = round(t_look, 4)
                    t_search_end = t_start
                    _observe(observer, res, step, t_look, q_base, -1, cu.inspection.q_base,
                             check.mass, [], 0.0, "closeup", cu.view, detector, cells,
                             b, b, None, search_map, kind="closeup", closeup=cu)
                    break
                # Not found: hold the base while the arm goes up, looks and
                # comes back; strong miss on the cells the wrist image reached.
                arm = sim.concat([cu.arm_to_inspection,
                                  sim.hold(cu.inspection.q_arm, approach.closeup.hold),
                                  cu.arm_return])
                res.arm_events.append((t_sim, arm))
                res.base_trajs.append(sim.hold(q_base, _duration(arm)))
                t_sim += _duration(arm)
                res.approach_time_s += t_sim - t_start
                res.failed_approach_time_s += t_sim - t_start
                event["t_end_s"] = round(t_sim, 4)
                b_before = b
                if cu.status == "recenter":
                    # The phone is in the image but touches its border: no
                    # belief update (it was seen); the next step is a
                    # close-up centred on its red cloud.
                    nxt = TriggerCheck(fired=True, mass=check.mass, peak_xyz=check.peak_xyz,
                                       peak_mass_all=check.peak_mass_all, suppressed=False,
                                       target=cu.recenter_target, target_source="closeup_red",
                                       red_points=int(len(cu.red_points)))
                    if step + 1 < steps:
                        pending = nxt
                    else:
                        res.approach_events.append(
                            {"step": step, "look": None, "target": _r(nxt.target),
                             "target_source": nxt.target_source, "mass": round(nxt.mass, 6),
                             "outcome": "no_budget"})
                    _observe(observer, res, step, t_look, q_base, -1, cu.inspection.q_base,
                             check.mass, [], 0.0, "closeup", cu.view, detector, cells,
                             b_before, b, None, search_map, kind="closeup", closeup=cu)
                    print(f"Step {step:2d} (approach): red pixels touch the wrist image border;"
                          f" re-centring on {np.round(cu.recenter_target, 2)} next (D-033)",
                          flush=True)
                    continue
                b, info = update_after_closeup_miss(b, cells, cu.view)
                _observe(observer, res, step, t_look, q_base, -1, cu.inspection.q_base,
                         check.mass, [], 0.0, "closeup", cu.view, detector, cells,
                         b_before, b, info, search_map, kind="closeup", closeup=cu)
                print(f"Step {step:2d} (update): close-up strong miss (D-033) | belief on "
                      f"observed cells {info['mass_observed_before']:.3f} -> "
                      f"{info['mass_observed_after']:.3f}", flush=True)
                continue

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
            save_search_view_png(view, os.path.join(camera_dir, f"look_{res.looks + 1:02d}.png"))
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
            res.detected_via = "search_threshold"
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
        # D-033 trigger: is the belief now confident about one spot?
        check = None
        if approach is not None:
            check = approach.trigger.check(b, res.partial_sightings)
            if check.fired:
                res.triggers += 1
                target, n_red = red_depth_target(view)
                check.red_points = n_red
                if target is not None:
                    check.target, check.target_source = target, "red_depth"
                print(f"Step {step:2d} (trigger): belief mass {check.mass:.3f} within "
                      f"{approach.trigger.radius:g} m of {np.round(check.peak_xyz, 2)} "
                      f">= {approach.trigger.p_approach:g}; close-up of "
                      f"{np.round(check.target, 2)} ({check.target_source}) next (D-033)",
                      flush=True)
                if step + 1 < steps:
                    pending = check
                else:
                    res.approach_events.append(
                        {"step": step, "look": None, "target": _r(check.target),
                         "target_source": check.target_source, "mass": round(check.mass, 6),
                         "outcome": "no_budget"})
        _observe(observer, res, step, t_sim, q_base, v, goal_pose, chance,
                 failed_views, turn_rad, turn_status, view, detector, cells,
                 b_before, b, info, search_map, trigger=check)
        print(
            f"Step {step:2d} (update): count-aware (D-030), n={view.red_pixels}"
            f"{' PARTIAL SIGHTING' if view.red_pixels > 0 else ''} | belief on observed "
            f"cells {info['mass_observed_before']:.3f} -> {info['mass_observed_after']:.3f}"
            + ("" if check is None else f" | peak mass within {approach.trigger.radius:g} m "
               f"{check.peak_mass_all:.3f}"),
            flush=True,
        )
        # D-020: ban the views actually looked from (position and heading),
        # and the target after repeated failed tries to reach it.
        bans.looked(q_base, target=v, tried_to_reach=tried_to_reach)
    else:
        res.stop_reason = res.stop_reason or "step limit"

    res.search_time_s = t_sim if t_search_end is None else t_search_end
    res.q_base, res.belief = q_base, b
    print(
        f"Search map: {search_map.n_views} views integrated in {res.time_map_s:.1f} s; "
        f"viewpoint selection {res.time_select_s:.1f} s; {res.partial_sightings} partial "
        f"sightings; {res.failed_plans} failed plans ({res.capped_steps} capped steps)"
        + ("" if approach is None else
           f"; {res.approaches} close-ups ({res.approach_successes} found, "
           f"{res.approach_plan_failures} not plannable, {res.approach_wall_s:.1f} s)"),
        flush=True,
    )
    print("SEARCH_STATS " + json.dumps(res.stats()), flush=True)
    return res


def _duration(traj) -> float:
    return float(traj.end_time() - traj.start_time())


def _r(x, nd=4):
    return None if x is None else [round(float(v), nd) for v in np.asarray(x).ravel()]


def _observe(observer, res, step, t_sim, q_base, v, goal_pose, chance, failed_views,
             turn_rad, turn_status, view, detector, cells, b_before, b_after, info,
             search_map, kind="search", trigger=None, closeup=None):
    """Hand one look to the evaluation observer (no effect on the search).
    ``kind`` "closeup" (D-033): ``view`` is the wrist frame and the observed
    cells are those the wrist depth image reached."""
    if observer is None:
        return
    if kind == "closeup":
        rng_m, observed = closeup_observed_cells(cells, view)
    else:
        rng_m, observed = observed_cells(q_base, cells, view)
    extra = {}
    if kind != "search" or trigger is not None or closeup is not None:
        extra = dict(kind=kind, trigger=trigger, closeup=closeup)
    observer.on_look(
        look=res.looks, step=step, t_sim=t_sim, pose=np.asarray(q_base, float),
        view_index=int(v), view_pose=np.asarray(goal_pose, float), chance=chance,
        failed_views=list(failed_views), turn_rad=turn_rad, turn_status=turn_status,
        view=view, threshold=detector.minimum_red_pixels, rng_m=rng_m,
        observed=observed, belief_before=b_before, belief_after=b_after,
        update_info=info, search_map=search_map, **extra)
