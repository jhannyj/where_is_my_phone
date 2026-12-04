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
"""

from dataclasses import dataclass, field
import json
import os
import time
from typing import Callable, Optional

import numpy as np

from wimp.fetch_timeline import end_pose
from wimp.NBV_Selection import select_next_viewpoint, update_after_look
from wimp.perception.zed_detector import save_search_view_png

# Default search-step limit (looks) of both fetch scripts and run_trials
# (D-031: the same for both methods; before, vision-only 30, audio-visual 15).
DEFAULT_SEARCH_STEPS = 30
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
) -> SearchResult:
    """Greedy D-020 search over the whole room (D-031); see the module doc.

    ``before_step(step, q_base, belief) -> belief`` runs once at the start of
    every step (audio-visual: one fresh audio measurement at the current
    pose); None for vision-only search. ``camera_dir``, if given, gets every
    look's colour image as look_NN.png (--show-camera).
    """
    q_arm_stow = ps.arm_stow()
    b = np.asarray(belief, dtype=float)
    q_base = np.asarray(q_base, dtype=float)
    res = SearchResult(found=False, q_base=q_base, belief=b, base_trajs=[],
                       full_path=[q_base.copy()], belief_history=[], steps_limit=steps)
    for step in range(steps):
        if before_step is not None:
            b = before_step(step, q_base, b)
        res.belief_history.append((step, b.copy()))

        # Choose a view and a motion toward it. A view the base cannot plan
        # to is banned and the next-best one is tried in the same step.
        plan = None
        retries = 0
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
                continue
            print("No reachable NBV viewpoint left.", flush=True)
            res.stop_reason = "no view left"
            break

        # Within one move of the view: this move tried to reach it (D-020).
        tried_to_reach = np.linalg.norm(goal_pose[:2] - q_base[:2]) <= STEP_DIST
        res.base_trajs.append(plan.trajectory)
        res.full_path.extend(plan.path[1:])
        q_base = end_pose(plan.trajectory)

        # Render the search camera at the pose actually reached: red-pixel
        # detection, and its depth updates the voxel map (D-023).
        view = detector.look(q_base, q_arm_stow)
        res.views.append(view)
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
            break

        # Count-aware Bayes update (D-030) at the pose actually reached: the
        # likelihood of this red-pixel count if the phone were at each cell.
        # Only cells the depth image reached count as looked at (D-023, with
        # the D-031 pixel window); a partial sighting (0 < n < threshold)
        # raises the cells that explain it.
        b, info = update_after_look(b, view.red_pixels, q_base, cells, view, counts)
        res.partial_sightings += view.red_pixels > 0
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

    res.q_base, res.belief = q_base, b
    print(
        f"Search map: {search_map.n_views} views integrated in {res.time_map_s:.1f} s; "
        f"viewpoint selection {res.time_select_s:.1f} s; {res.partial_sightings} partial "
        f"sightings; {res.failed_plans} failed plans ({res.capped_steps} capped steps)",
        flush=True,
    )
    print("SEARCH_STATS " + json.dumps(res.stats()), flush=True)
    return res
