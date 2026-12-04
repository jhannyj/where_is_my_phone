"""Per-trial evaluation and logging for the fetch scripts and run_trials
(D-025 explored metrics, D-026 collision fields, D-032 search budget).

Everything here is **evaluation only**: it reads what the robot did (looks,
beliefs, the true phone pose, simulated contacts) and never feeds anything
back into the search or the grasp. It imports no Drake code, so the trial
runner (``wimp/adding_noise/run_trials.py``) can use the key lists below.

What one trial produces:

* one ``TRIAL_METRICS {json}`` line on stdout, **always** (also when the
  search fails, a plan fails or the script raises; then ``failure_stage`` and
  ``failure_reason`` say why). Keys: ``METRIC_KEYS``.
* with ``--trial-log PATH.json``: a raw per-trial log (schema
  ``RAW_LOG_SCHEMA``) with one record per look (``LOOK_KEYS``), the search
  stats, base-motion reports, the executed timeline, every simulated contact
  pair, and the Phase-2 estimates; plus ``PATH.npz`` (unless ``--no-arrays``)
  with the belief before every look and the cells each look observed, so any
  coverage definition can be recomputed without re-running.

Explored metrics (D-025; "provisional, needs team confirmation" where marked).
Notation: N belief cells (the D-019 surface grid kept in the NBV cache, i.e.
cells inside some candidate view's frustum), looks j = 1..L, k = the
detecting look (k = L + 1 if the phone was never detected).

* A look j **observes** cell c if c is inside the planning frustum at the pose
  actually reached (90 x 60 deg, 0.3-5 m; ``frustum_range_matrix``) and the
  rendered depth image reached it (D-023 test with the D-031 3 x 3 pixel
  window, ``cells_reached_by_depth``; smoke dropouts never count).
* A look j **covers** cell c if it observes c and the trial's calibrated
  detection probability at that camera-to-cell distance is at least
  ``COVERAGE_MIN_P`` = 0.5 (D-024 model of the trial's smoke level; i.e. the
  distance is at most the model's 50 % distance: 2.27 / 1.88 / 1.36 / 1.23 m
  at smoke 0 / 0.3 / 0.6 / 0.9). Provisional.
* ``coverage_before_detection`` (headline) = |union of cells covered by looks
  1..k-1| / N. ``coverage_at_detection`` includes look k.
* ``coverage_belief_weighted`` = sum over the same covered cells of b0(c),
  where b0 is the belief the method used to choose its first view (uniform
  for vision-only, after the first audio update for audio-visual).
  Provisional.
* ``coverage_soft`` = (1/N) sum_c [1 - prod_{j<k} (1 - p_j(c) o_j(c))], with
  p_j the calibrated detection probability and o_j the observed flag: the
  expected share of cells where a phone would have been detected by the
  looks so far (no threshold).
* ``voxel_known_fraction`` = share of the room's voxels (x, y in [-5, 5],
  z in [0, 2.5] m, 0.1 m voxels) that are no longer unknown in the search
  voxel map after looks 1..k-1 (``SearchVoxelMap.room_counts``). Voxels inside
  furniture or above the camera's view can never become known, so 1.0 is not
  reachable.
* D-033 close-ups (approach on partial sighting) count as looks (they use
  the look budget): a close-up record has ``kind`` "closeup", its wrist
  image's red-pixel count, and as observed cells the cells the wrist depth
  image reached (all within ~0.6 m, so they count as covered). Every search
  look also logs the D-033 trigger check (``trigger_fired``,
  ``trigger_mass`` = belief mass within R_APPROACH of the best allowed spot
  after the look's update, ``trigger_peak_mass`` with suppressed spots).
* Per look (raw log): the same quantities after that look, as a curve. The
  ``.npz`` stores each look's observed cells with their float32 distances, so
  the curve (and any other threshold) can be recomputed exactly from it.

Exit paths: ``TrialRecorder.guard`` prints the line on success, on every
``fail(stage, ...)``, on any exception, and when the run's wall-clock limit
(``--time-limit-s``, set by run_trials just below its hard timeout) expires
(``failure_stage`` "timeout"). Only a hard kill (SIGKILL) or a crash of the
interpreter itself can end a run without the line; run_trials then records
the run with its own stage (``timeout`` / ``crash`` / ``no_metrics``).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import threading
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

RAW_LOG_SCHEMA = "wimp-trial-log/1"

# D-025 (provisional, needs team confirmation): a look covers a cell it
# observed if the trial's calibrated detection probability (D-024) at that
# distance is at least this. 0.5 = "the detector would more likely than not
# have seen a phone there"; the model's 50 % distances match the measured
# ones within 0.01 m (D-029 table). Alternatives: > 0 (the model's zero
# range: anything the detector could see at all), the full range (P = 0.95),
# or no threshold (coverage_soft, logged too).
COVERAGE_MIN_P = 0.5
# Belief mass "near" the true phone (raw log only): cells within this
# horizontal distance of the phone centre on its own surface (+-0.15 m).
NEAR_PHONE_RADIUS = 0.25
NEAR_PHONE_DZ = 0.15

# Keys of the TRIAL_METRICS line, in CSV order. The first four are the
# original contract (tests/test_trial_metrics_contract.py).
REQUIRED_METRIC_KEYS = ("success", "time_to_grasp_s", "viewpoints_visited", "phone_detected")
METRIC_KEYS = REQUIRED_METRIC_KEYS + (
    # trial identity
    "method", "smoke", "blur_mode", "blur_sigma", "blur_kernel_size", "seed",
    "steps_limit", "planner",
    "layout", "layout_id", "layout_seed",
    # outcome (D-026)
    "success_lift_only", "collision_free", "lifted", "in_hand", "lift_cm",
    "phone_to_pads_cm", "failure_stage", "failure_reason",
    # collisions (D-026)
    "first_collision_pair", "first_collision_phase", "first_collision_time_s",
    "collision_pairs", "collision_steps", "self_contact_steps",
    "gripper_phone_contact", "phone_moved_before_grasp_cm", "contact_samples",
    # start pose (D-032.4)
    "start_x", "start_y", "start_yaw_deg", "start_source", "start_phone_distance_m",
    # phone: true and estimated (evaluation only)
    "phone_x", "phone_y", "phone_z", "phone_yaw_deg", "phone_surface", "phone_support",
    "phone_est_x", "phone_est_y", "phone_est_z", "phone_est_yaw_deg",
    "phone_est_error_m", "phone_est_error_xy_m", "phone_est_yaw_error_deg",
    "approach_target_error_m",
    # detection (D-032.1: look and time of detection, so the budget can be cut later)
    "threshold_px", "detection_look", "detection_time_s", "detection_red_pixels",
    "detection_distance_m",
    # search (SEARCH_STATS summary)
    "looks", "failed_plans", "capped_steps", "partial_sightings",
    "turns_before_look", "turns_blocked", "stop_reason",
    # D-033 approach on partial sighting (close-ups count as looks)
    "detected_via", "n_triggers", "n_approaches", "approach_successes",
    "approach_plan_failures", "t_approaches_s", "t_failed_approaches_s",
    "wall_approaches_s", "approach_enabled",
    # explored (D-025)
    "coverage_before_detection", "coverage_at_detection", "coverage_belief_weighted",
    "coverage_soft", "voxel_known_fraction", "n_cells",
    # belief at the end of the search (evaluation only)
    "belief_entropy_final", "belief_max_final", "belief_at_phone_final",
    "belief_map_error_final_m",
    # simulated time per phase (s), executed timeline
    "t_search_s", "t_approach_s", "t_inspect_s", "t_park_s", "t_grasp_s",
    "t_lift_s", "t_total_s",
    # base motion (BASE_MOTION summary)
    "search_yaw_turned_rad", "search_distance_m", "all_yaw_turned_rad",
    "all_distance_m", "base_motion_ok",
    # wall time (s)
    "wall_time_s", "wall_search_s", "wall_phase2_s", "wall_sim_s",
    # logs
    "trial_log",
)
SEARCH_STATS_KEYS = (
    "looks", "failed_plans", "capped_steps", "partial_sightings", "steps_limit",
    "detected", "stop_reason", "turns_before_look", "turns_blocked",
    "turn_yaw_rad", "detection_look", "detection_time_s", "search_time_s",
    "detected_via", "triggers", "approaches", "approach_successes",
    "approach_plan_failures", "approach_time_s", "failed_approach_time_s",
)
BASE_MOTION_PHASES = ("search", "all")
BASE_MOTION_KEYS = (
    "duration", "max_w", "max_v", "t_max_w", "max_jump_yaw", "max_jump_xy",
    "yaw_turned", "distance", "ok",
)
# One record per look in the raw log.
LOOK_KEYS = (
    "look", "step", "t_sim_s", "wall_s", "pose", "view_index", "view_pose",
    "chance", "failed_plans_step", "failed_views", "turn_rad", "turn_status",
    "red_pixels", "threshold_px", "detected", "partial",
    "n_observed", "n_covered_new", "coverage", "coverage_belief_weighted",
    "coverage_soft", "voxel_known_fraction", "voxel_occupied", "voxel_free",
    "phone_distance_m", "phone_cell_observed", "phone_cell_covered",
    "belief_before", "belief_after", "mass_observed_before", "mass_observed_after",
    "audio",
    # D-033 (search looks: the trigger check after the update; close-ups: outcome)
    "kind", "trigger_fired", "trigger_mass", "trigger_peak_mass", "trigger_peak_xyz",
    "trigger_suppressed", "approach_target", "approach_target_source",
    "closeup_outcome", "closeup_red_pixels", "closeup_red_points",
)
BELIEF_STAT_KEYS = ("entropy", "max", "at_phone", "near_phone", "map_error_m")
# Phases of the executed timeline (D-026 collision phase, time breakdown).
PHASES = ("search", "approach", "inspect", "park", "grasp", "lift")
# Short failure codes (failure_stage); free text is in failure_reason.
FAILURE_STAGES = (
    "layout_generation",    # requested furniture and clearance did not fit
    "not_detected",          # search ended without reaching the threshold
    "handoff",               # too few red depth points to locate the phone (D-017)
    "approach",              # audio-visual: no base pose near the depth estimate
    "inspection",            # no reachable wrist-camera view
    "wrist_camera",          # too few red points in the wrist image
    "grasp_candidates",      # no collision-free grasp
    "arm_plan",              # arm path planning failed
    "parking",               # no reachable parking pose (choose_base)
    "phone_placement",       # no reachable phone pose for the seed (D-027, D-034)
    "not_lifted",            # simulated, phone not lifted 10 cm or not in hand
    "collision",             # lifted and in hand, but the robot touched the environment
    "timeout",               # the run's wall-clock limit (--time-limit-s) expired
    "exception",             # the script raised (traceback in the log)
)


class TrialFailure(SystemExit):
    """A fetch run that stops early: a SystemExit (so the process exits with
    status 1 and the message, as before) that also carries a short
    ``stage`` code from FAILURE_STAGES for the trial metrics."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.message = message


def fail(stage: str, message: str):
    raise TrialFailure(stage, message)


def _f(x, nd=6):
    """JSON-friendly float (None for None / non-finite)."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd)


def wrap_deg(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def belief_stats(b, cells, phone_xyz) -> dict:
    """Entropy (nats), max, mass at the cell nearest the true phone, mass
    within NEAR_PHONE_RADIUS of it on its surface, and the distance (m) from
    the most likely cell to the phone. Evaluation only."""
    b = np.asarray(b, dtype=float)
    cells = np.asarray(cells, dtype=float)
    nz = b[b > 0]
    out = {"entropy": _f(-np.sum(nz * np.log(nz))), "max": _f(np.max(b), 8)}
    if phone_xyz is None:
        out.update(at_phone=None, near_phone=None, map_error_m=None)
        return out
    p = np.asarray(phone_xyz, dtype=float)
    d = np.linalg.norm(cells - p, axis=1)
    dxy = np.linalg.norm(cells[:, :2] - p[:2], axis=1)
    near = (dxy <= NEAR_PHONE_RADIUS) & (np.abs(cells[:, 2] - p[2]) <= NEAR_PHONE_DZ)
    out["at_phone"] = _f(b[int(np.argmin(d))], 8)
    out["near_phone"] = _f(np.sum(b[near]), 8)
    out["map_error_m"] = _f(d[int(np.argmax(b))], 4)
    return out


def nearest_cell(cells, phone_xyz) -> int | None:
    if phone_xyz is None:
        return None
    return int(np.argmin(np.linalg.norm(np.asarray(cells, float) - np.asarray(phone_xyz, float),
                                        axis=1)))


class CoverageTracker:
    """Cumulative D-025 coverage over the looks of one search (see the module
    doc for the definitions). ``p_range`` is the trial's calibrated detection
    probability as a function of distance (``DetectionModel.p_range``)."""

    def __init__(self, n_cells: int, p_range, min_p: float = COVERAGE_MIN_P):
        self.n = int(n_cells)
        self.p_range = p_range
        self.min_p = float(min_p)
        self.covered = np.zeros(self.n, dtype=bool)
        self.miss_prob = np.ones(self.n)      # prod_j (1 - p_j o_j)
        self.prior = None                     # b0
        self.looks = 0

    def set_prior(self, b0):
        if self.prior is None:
            b0 = np.asarray(b0, dtype=float)
            self.prior = b0 / b0.sum()

    def add(self, rng_m, observed) -> dict:
        """Add one look: ``rng_m`` (N,) camera-to-cell distance in the
        planning frustum (inf elsewhere), ``observed`` (N,) bool."""
        rng_m = np.asarray(rng_m, dtype=float)
        observed = np.asarray(observed, dtype=bool) & np.isfinite(rng_m)
        p = np.zeros(self.n)
        if np.any(observed):
            p[observed] = self.p_range(rng_m[observed])
        covered_now = observed & (p >= self.min_p)
        new = covered_now & ~self.covered
        self.covered |= covered_now
        self.miss_prob *= 1.0 - p
        self.looks += 1
        return {"n_observed": int(observed.sum()), "n_covered_new": int(new.sum()),
                "covered_now": covered_now, **self.summary()}

    def summary(self) -> dict:
        prior = self.prior if self.prior is not None else np.full(self.n, 1.0 / max(self.n, 1))
        return {
            "coverage": _f(self.covered.mean() if self.n else 0.0),
            "coverage_belief_weighted": _f(prior[self.covered].sum()),
            "coverage_soft": _f(np.mean(1.0 - self.miss_prob) if self.n else 0.0),
        }


@dataclass
class TrialRecorder:
    """Collects one fetch run's metrics and raw records; prints
    TRIAL_METRICS once (``finish``), also on every failure path (``guard``),
    and writes the raw log if ``trial_log`` is set."""

    method: str
    trial_log: str | None = None
    save_arrays: bool = True
    metrics: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    looks: list = field(default_factory=list)
    capped: list = field(default_factory=list)
    audio: dict = field(default_factory=dict)       # step -> audio record (method B)
    printed: bool = False
    _finishing: bool = False

    def __post_init__(self):
        self.t0 = time.time()
        self.metrics = {k: None for k in METRIC_KEYS}
        self.metrics.update(method=self.method, success=False, phone_detected=False,
                            viewpoints_visited=0, failure_stage="", failure_reason="",
                            trial_log=self.trial_log)
        self.raw = {"schema": RAW_LOG_SCHEMA, "method": self.method, "config": {},
                    "search_stats": None, "base_motion": {}, "timeline": None,
                    "contacts": None, "phase2": {}, "approach_events": []}
        self.cells = None
        self.phone_xyz = None
        self.phone_cell = None
        self.coverage = None
        self.voxel_known = None
        self.t_search_start = None
        self._arrays = {"belief_before": [], "obs_cells": [], "obs_dist": [], "poses": []}
        self._final_belief = None

    # ------------------------------------------------------------ setters
    def set(self, **kw):
        for k, v in kw.items():
            if k not in self.metrics:
                raise KeyError(f"unknown trial metric {k!r}")
            if isinstance(v, (np.floating, np.integer, np.bool_)):
                v = v.item()
            if isinstance(v, float):
                v = _f(v)
            self.metrics[k] = v

    def config(self, **kw):
        self.raw["config"].update(kw)

    def phase2(self, **kw):
        self.raw["phase2"].update(kw)

    def set_base_motion(self, phase: str, report: dict):
        if not report:
            return
        self.raw["base_motion"][phase] = report
        if phase in ("search", "all"):
            self.set(**{f"{phase}_yaw_turned_rad": report["yaw_turned"],
                        f"{phase}_distance_m": report["distance"]})
        oks = [r["ok"] for r in self.raw["base_motion"].values()]
        self.set(base_motion_ok=bool(all(oks)))

    # ------------------------------------------------------------ search
    def begin_search(self, cells, phone_xyz, p_range, voxel_known=None):
        """Call once before run_search. ``voxel_known(map) -> dict`` gives
        the map's room counts (SearchVoxelMap.room_counts)."""
        self.cells = np.asarray(cells, dtype=float)
        self.phone_xyz = None if phone_xyz is None else np.asarray(phone_xyz, dtype=float)
        self.phone_cell = nearest_cell(self.cells, self.phone_xyz)
        self.coverage = CoverageTracker(len(self.cells), p_range)
        self.voxel_known = voxel_known
        self.t_search_start = time.time()
        self.set(n_cells=len(self.cells))

    def record_audio(self, step: int, **kw):
        self.audio[int(step)] = {k: (np.round(np.asarray(v, float), 9).tolist()
                                     if isinstance(v, (np.ndarray, list, tuple)) else _f(v))
                                 for k, v in kw.items()}

    def on_capped_step(self, step: int, failed_views):
        self.capped.append({"step": int(step), "failed_views": [int(v) for v in failed_views]})

    def on_look(self, *, look, step, t_sim, pose, view_index, view_pose, chance,
                failed_views, turn_rad, turn_status, view, threshold, rng_m, observed,
                belief_before, belief_after, update_info, search_map, kind="search",
                trigger=None, closeup=None):
        """One look of the search (wimp/search_loop.run_search): a search
        look, or a D-033 close-up (``kind`` "closeup", ``closeup`` its
        CloseUpResult). Evaluation only."""
        self.coverage.set_prior(belief_before)
        cov = self.coverage.add(rng_m, observed)
        counts = self.voxel_known(search_map) if self.voxel_known else {}
        phone_dist = None
        if self.phone_xyz is not None:
            phone_dist = float(np.linalg.norm(view.X_WC.translation() - self.phone_xyz))
        pc = self.phone_cell
        rec = {
            "look": int(look), "step": int(step), "t_sim_s": _f(t_sim, 4),
            "wall_s": _f(time.time() - (self.t_search_start or self.t0), 3),
            "pose": [_f(x, 5) for x in pose],
            "view_index": int(view_index), "view_pose": [_f(x, 5) for x in view_pose],
            "chance": _f(chance), "failed_plans_step": len(failed_views),
            "failed_views": [int(v) for v in failed_views],
            "turn_rad": _f(turn_rad, 5), "turn_status": turn_status,
            "red_pixels": int(view.red_pixels), "threshold_px": int(threshold),
            "detected": bool(view.found), "partial": bool(0 < view.red_pixels and not view.found),
            "n_observed": cov["n_observed"], "n_covered_new": cov["n_covered_new"],
            "coverage": cov["coverage"],
            "coverage_belief_weighted": cov["coverage_belief_weighted"],
            "coverage_soft": cov["coverage_soft"],
            "voxel_known_fraction": counts.get("known_fraction"),
            "voxel_occupied": counts.get("occupied"), "voxel_free": counts.get("free"),
            "phone_distance_m": _f(phone_dist, 4),
            "phone_cell_observed": None if pc is None else bool(observed[pc]),
            "phone_cell_covered": None if pc is None else bool(cov["covered_now"][pc]),
            "belief_before": belief_stats(belief_before, self.cells, self.phone_xyz),
            "belief_after": belief_stats(belief_after, self.cells, self.phone_xyz),
            "mass_observed_before": _f((update_info or {}).get("mass_observed_before")),
            "mass_observed_after": _f((update_info or {}).get("mass_observed_after")),
            "audio": self.audio.get(int(step)),
            "kind": kind,
        }
        rec.update(_approach_fields(kind, trigger, closeup))
        self.looks.append(rec)
        self._final_belief = np.asarray(belief_after, dtype=float)
        if self.save_arrays:
            idx = np.flatnonzero(np.asarray(observed, bool) & np.isfinite(rng_m))
            self._arrays["belief_before"].append(np.asarray(belief_before, np.float32))
            self._arrays["obs_cells"].append(idx.astype(np.int32))
            # float32, not float16: float16 rounds ~2 m to 2 mm steps, enough to
            # flip cells at the coverage threshold when recomputed from the file.
            self._arrays["obs_dist"].append(np.asarray(rng_m, float)[idx].astype(np.float32))
            self._arrays["poses"].append(np.asarray(pose, float))

    def end_search(self, search, belief):
        """After run_search: SEARCH_STATS, detection look/time and the
        explored metrics before / at detection."""
        stats = search.stats()
        self.raw["search_stats"] = stats
        self.set(looks=stats["looks"], viewpoints_visited=stats["looks"],
                 failed_plans=stats["failed_plans"], capped_steps=stats["capped_steps"],
                 partial_sightings=stats["partial_sightings"],
                 turns_before_look=stats["turns_before_look"],
                 turns_blocked=stats["turns_blocked"], stop_reason=stats["stop_reason"],
                 steps_limit=stats["steps_limit"], phone_detected=bool(stats["detected"]),
                 detection_look=stats["detection_look"],
                 detection_time_s=stats["detection_time_s"],
                 t_search_s=stats["search_time_s"],
                 wall_search_s=time.time() - (self.t_search_start or self.t0),
                 detected_via=stats.get("detected_via") or None,
                 n_triggers=stats.get("triggers", 0),
                 n_approaches=stats.get("approaches", 0),
                 approach_successes=stats.get("approach_successes", 0),
                 approach_plan_failures=stats.get("approach_plan_failures", 0),
                 t_approaches_s=stats.get("approach_time_s", 0.0),
                 t_failed_approaches_s=stats.get("failed_approach_time_s", 0.0),
                 wall_approaches_s=getattr(search, "approach_wall_s", 0.0))
        self.raw["approach_events"] = list(getattr(search, "approach_events", []))
        k = stats["detection_look"]
        before = [r for r in self.looks if k is None or r["look"] < k]
        last_before = before[-1] if before else None
        self.set(
            coverage_before_detection=last_before["coverage"] if last_before else 0.0,
            coverage_belief_weighted=(last_before["coverage_belief_weighted"]
                                      if last_before else 0.0),
            coverage_soft=last_before["coverage_soft"] if last_before else 0.0,
            voxel_known_fraction=(last_before["voxel_known_fraction"]
                                  if last_before else 0.0),
            coverage_at_detection=self.looks[-1]["coverage"] if self.looks else 0.0,
        )
        if k is not None and self.looks:
            det = self.looks[-1]
            self.set(detection_red_pixels=det["red_pixels"],
                     detection_distance_m=det["phone_distance_m"])
        b = np.asarray(belief, dtype=float)
        self._final_belief = b
        st = belief_stats(b, self.cells, self.phone_xyz)
        self.set(belief_entropy_final=st["entropy"], belief_max_final=st["max"],
                 belief_at_phone_final=st["at_phone"],
                 belief_map_error_final_m=st["map_error_m"])

    # ------------------------------------------------------------ output
    def _fail_from(self, exc) -> None:
        if isinstance(exc, TrialFailure):
            self.set(failure_stage=exc.stage, failure_reason=exc.message)
        elif isinstance(exc, SystemExit):
            msg = str(exc.code) if exc.code is not None else ""
            self.set(failure_stage="exception", failure_reason=f"SystemExit: {msg}")
        elif isinstance(exc, KeyboardInterrupt):
            self.set(failure_stage="exception", failure_reason="KeyboardInterrupt")
        else:
            self.set(failure_stage="exception",
                     failure_reason=f"{type(exc).__name__}: {exc}")
            self.raw["traceback"] = traceback.format_exc()
        self.set(success=False)

    @contextlib.contextmanager
    def guard(self, time_limit_s: float | None = None):
        """Print TRIAL_METRICS (and write the raw log) however the run ends;
        exceptions are re-raised unchanged.

        ``time_limit_s``: wall-clock limit of the run. When it expires (and
        the metrics are not printed yet) the run stops with
        ``TrialFailure("timeout", ...)`` at the next Python bytecode, so the
        line and the raw log are still written (a long call inside Drake
        finishes first). Uses SIGALRM, so only in the main thread on POSIX;
        elsewhere the limit is ignored and the caller's hard timeout applies."""
        restore = self._arm_time_limit(time_limit_s)
        try:
            yield self
        except BaseException as exc:            # noqa: BLE001 - re-raised below
            restore()                           # no alarm while the line is written
            if not self.printed:
                self._fail_from(exc)
                self.finish()
            raise
        else:
            restore()
            if not self.printed:
                self.finish()
        finally:
            restore()

    def _arm_time_limit(self, time_limit_s):
        if (time_limit_s is None or not hasattr(signal, "SIGALRM")
                or threading.current_thread() is not threading.main_thread()):
            return lambda: None
        limit = float(time_limit_s)

        def on_alarm(signum, frame):
            if not (self.printed or self._finishing):
                raise TrialFailure("timeout", f"wall-clock limit of {limit:g} s reached "
                                              "(--time-limit-s)")

        previous = signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(limit, 1e-3))

        def restore():
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        return restore

    def finish(self):
        """Print the TRIAL_METRICS line once and write the raw log."""
        if self.printed:
            return
        self._finishing = True
        self.set(wall_time_s=time.time() - self.t0)
        if not self.metrics.get("failure_stage") and not self.metrics.get("success"):
            if self.metrics.get("success_lift_only") and self.metrics.get("collision_free") is False:
                self.set(failure_stage="collision",
                         failure_reason="lifted and in hand, but the robot touched the "
                                        "environment (D-026): "
                                        f"{self.metrics.get('first_collision_pair')}")
            elif self.metrics.get("success_lift_only") is False:
                self.set(failure_stage="not_lifted",
                         failure_reason="phone did not meet lift-and-in-hand success criteria")
        print("TRIAL_METRICS " + json.dumps(self.metrics), flush=True)
        self.printed = True
        if self.trial_log:
            try:
                self.write_raw()
            except Exception as exc:            # never lose the metrics line over the log
                print(f"WARNING: could not write trial log {self.trial_log}: {exc}", flush=True)

    def write_raw(self):
        path = self.trial_log
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        raw = dict(self.raw)
        raw["metrics"] = self.metrics
        raw["looks"] = self.looks
        raw["capped_steps"] = self.capped
        raw["audio_steps"] = [dict(step=s, **a) for s, a in sorted(self.audio.items())]
        raw["coverage_min_p"] = COVERAGE_MIN_P
        arrays_path = None
        if self.save_arrays and self.cells is not None:
            arrays_path = os.path.splitext(path)[0] + ".npz"
            a = self._arrays
            n = len(a["obs_cells"])
            offsets = np.zeros(n + 1, dtype=np.int64)
            if n:
                offsets[1:] = np.cumsum([len(x) for x in a["obs_cells"]])
            np.savez_compressed(
                arrays_path,
                cells=self.cells.astype(np.float32),
                belief_before=(np.stack(a["belief_before"]) if n
                               else np.zeros((0, len(self.cells)), np.float32)),
                belief_final=(self._final_belief.astype(np.float32)
                              if self._final_belief is not None
                              else np.zeros(0, np.float32)),
                obs_offsets=offsets,
                obs_cells=(np.concatenate(a["obs_cells"]) if n else np.zeros(0, np.int32)),
                obs_dist=(np.concatenate(a["obs_dist"]) if n else np.zeros(0, np.float32)),
                look_poses=(np.stack(a["poses"]) if n else np.zeros((0, 3))),
                phone_xyz=(self.phone_xyz if self.phone_xyz is not None
                           else np.full(3, np.nan)),
            )
        raw["arrays"] = None if arrays_path is None else os.path.basename(arrays_path)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(raw, f, indent=1, default=_json_default)
        os.replace(tmp, path)


def _approach_fields(kind, trigger, closeup) -> dict:
    """D-033 fields of one look record (None where not applicable)."""
    out = {k: None for k in ("trigger_fired", "trigger_mass", "trigger_peak_mass",
                             "trigger_peak_xyz", "trigger_suppressed", "approach_target",
                             "approach_target_source", "closeup_outcome",
                             "closeup_red_pixels", "closeup_red_points")}
    if trigger is not None:
        r = trigger.record()
        out.update(trigger_fired=r["fired"], trigger_mass=r["mass"],
                   trigger_peak_mass=r["peak_mass_all"], trigger_peak_xyz=r["peak_xyz"],
                   trigger_suppressed=r["suppressed"])
        if r["fired"]:
            out.update(approach_target=r["target"], approach_target_source=r["target_source"])
    if closeup is not None:
        out.update(closeup_outcome=closeup.status,
                   closeup_red_pixels=int(closeup.red_pixels),
                   closeup_red_points=int(len(closeup.red_points)),
                   approach_target=[round(float(v), 4) for v in closeup.target])
    return out


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)
