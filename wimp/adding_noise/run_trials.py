"""Run paired visual and audio-visual trials per smoke level and log everything.

Default: the proposal's smoke levels 0 / 0.3 / 0.6 / 0.9 (D-029 haze) x both
methods x 50 seeds, 60-look search budget (D-032.1), paired random start
poses (D-032.4), the single reference room (D-034) with the phone on any
reachable surface of it (floor or furniture top, sampled per seed by
wimp/phone_placement.py), and the D-033 approach on partial sighting in
both methods. The E-9 blur proxies are a side experiment (--experiment
blur); randomized rooms (D-027) stay selectable with --layout random.
Run inside the Drake environment:
    python -m wimp.adding_noise.run_trials
    python -m wimp.adding_noise.run_trials --smoke-levels 0 0.9 --trials 10
    python -m wimp.adding_noise.run_trials --trials 5 --workers 4 --output-dir outputs/trials/pilot
    python -m wimp.adding_noise.run_trials --surface floor          # floor phones only
    python -m wimp.adding_noise.run_trials --no-approach            # ablation: no D-033
    python -m wimp.adding_noise.run_trials --experiment blur --modes color --sigmas 1.0

Pairing: trial i uses seed = --seed + i - 1 for every method and condition.
The seed fixes the phone pose on a reachable surface (and the room, with
--layout random), the robot's start pose (drawn by the fetch script from the
seed, --random-start) and the detector's red-pixel threshold (drawn from the
seed), so the two methods and all smoke levels see the same room, start,
phone and threshold for a seed. The runner checks this afterwards from the
logged values (manifest "pairing_ok").

Output folder (one per batch; default outputs/trials/<date-time>/):
    manifest.json   git commit and dirty files, arguments, calibration hash,
                    dates, conditions, seeds, pairing check
    trials.csv      one row per run: runner fields, every TRIAL_METRICS key,
                    SEARCH_STATS as search_*, BASE_MOTION as motion_<phase>_*
    summary.csv     per method and condition: rates and means
    summary_by_surface.csv   the same per phone surface (floor / furniture)
    failures.csv    per method and condition: count of each failure_stage
    logs/<run>.log  the run's full stdout / stderr
    raw/<run>.json  the run's raw trial log (per-look records, contacts,
                    timeline; schema in wimp/trial_log.py) and raw/<run>.npz
                    (beliefs and observed cells per look)
    camera/<run>/look_NN.png + filmstrips/<run>.png   only with --filmstrips

Meshcat (K-4): trial runs never open Meshcat (--no-meshcat), and the runner
removes MESHCAT_PORT from every run's environment, so parallel workers can
never bind the same fixed port.

Timeouts: every run gets --time-limit-s a little below --timeout-s, so a run
that is too slow stops itself and still prints TRIAL_METRICS (failure_stage
"timeout") and writes its raw log; the hard --timeout-s kill is only the
backstop (then the row's failure_stage is "timeout" without metrics).
trial_metrics_lines in trials.csv counts the run's TRIAL_METRICS lines (1 for
every run that got that far; the manifest counts the runs with exactly one).
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import numpy as np

from concurrent.futures import ProcessPoolExecutor, as_completed

from wimp.adding_noise.smoke import SMOKE_LEVELS
from wimp.layout import LayoutConfig, add_layout_args, parse_layout_config, random_layout, reference_record
from wimp.trial_log import (
    BASE_MOTION_KEYS,
    BASE_MOTION_PHASES,
    METRIC_KEYS,
    REQUIRED_METRIC_KEYS,
    SEARCH_STATS_KEYS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_FILE = REPO_ROOT / "data" / "calibration" / "detection_range.json"
BLUR_MODES = ("color", "depth", "both")
# Default smoke levels (D-029; the proposal's 0 / 0.3 / 0.6 / 0.9).
DEFAULT_SMOKE_LEVELS = SMOKE_LEVELS
# Default blur levels (E-9, side experiment). The planner's detection range
# is calibrated for exactly these conditions and the smoke levels above
# (D-024, D-029, wimp/calibrate_detection.py).
DEFAULT_SIGMAS = (0.5, 1.0, 1.5)
DEFAULT_KERNEL_SIZE = 5
# Search budget of every trial (D-032.1): 60 looks, cut later at any limit.
# Same as wimp.search_loop.DEFAULT_SEARCH_STEPS (not imported here to keep
# the runner free of Drake imports; tested).
DEFAULT_STEPS = 60
EXPERIMENTS = ("smoke", "blur")
# Phone placement (D-034): sampled over the reachable surfaces (any / floor /
# furniture, wimp/phone_placement.py), or the old paired coffee-table poses
# (_phone_pose_for_seed; reference room only).
SURFACES = ("any", "floor", "furniture", "coffee_table")
# Each run stops itself (--time-limit-s) this long before the runner's hard
# timeout, so it can still print TRIAL_METRICS and write its raw log.
SOFT_TIMEOUT_MARGIN_S = 60.0
METHOD_MODULES = {
    "visual": "wimp.visual_fetch",
    "audio_visual": "wimp.audio_visual_fetch",
}
METRICS_PATTERN = re.compile(r"^TRIAL_METRICS (.+)$", re.MULTILINE)
SEARCH_STATS_PATTERN = re.compile(r"^SEARCH_STATS (.+)$", re.MULTILINE)
BASE_MOTION_PATTERN = re.compile(r"^BASE_MOTION (.+)$", re.MULTILINE)

# Columns of trials.csv: what the runner knows, then every TRIAL_METRICS key
# (wimp/trial_log.METRIC_KEYS), then SEARCH_STATS and BASE_MOTION.
RUNNER_COLUMNS = (
    "run_id", "method", "smoke", "blur_mode", "sigma", "kernel_size", "trial", "seed",
    "phone_x", "phone_y", "phone_yaw_deg", "random_start", "steps",
    "detected", "success", "time_to_grasp_s", "viewpoints_visited",
    "wall_time_s", "return_code", "timed_out", "failure_reason", "log_file",
    "raw_log", "raw_log_ok", "trial_metrics_lines",
)
METRIC_COLUMNS = tuple(k for k in METRIC_KEYS if k not in RUNNER_COLUMNS)
SEARCH_COLUMNS = tuple(f"search_{k}" for k in SEARCH_STATS_KEYS)
MOTION_COLUMNS = tuple(f"motion_{p}_{k}" for p in BASE_MOTION_PHASES for k in BASE_MOTION_KEYS)
TRIAL_COLUMNS = RUNNER_COLUMNS + METRIC_COLUMNS + SEARCH_COLUMNS + MOTION_COLUMNS
PAIRING_NUMERIC_FIELDS = ("start_x", "start_y", "start_yaw_deg", "phone_x", "phone_y",
                          "phone_z", "phone_yaw_deg", "threshold_px")
PAIRING_TEXT_FIELDS = ("layout_id", "phone_surface", "phone_support")
PAIRING_FIELDS = PAIRING_NUMERIC_FIELDS + PAIRING_TEXT_FIELDS


@dataclass(frozen=True)
class BlurCondition:
    """One sensor condition of a trial: blur (E-9) and smoke level (D-029)."""

    mode: str
    sigma: float
    kernel_size: int
    smoke: float = 0.0


@dataclass(frozen=True)
class RunOptions:
    """Per-run flags the runner passes to every fetch script."""

    random_start: bool = True      # D-032.4 paired random start (else the fixed start)
    raw_log: Path | None = None    # --trial-log path (None: next to the log file)
    arrays: bool = True            # write the .npz next to the raw log
    camera_dir: Path | None = None  # --camera-dir (filmstrips)
    run_id: str = ""
    layout: str = "reference"
    surface: str | None = None
    layout_config: LayoutConfig | None = None
    approach: bool = True          # D-033 close-ups (False: --no-approach)


def build_smoke_conditions(
    levels, kernel_size: int = DEFAULT_KERNEL_SIZE
) -> list[BlurCondition]:
    """One condition per smoke level, no blur (D-029). Level 0 = clear air."""
    levels = [float(level) for level in levels]
    if not levels or any(not np.isfinite(l) or not 0.0 <= l <= 1.0 for l in levels):
        raise ValueError("smoke levels must be a non-empty list of values in [0, 1]")
    if len(set(levels)) != len(levels):
        raise ValueError("smoke levels must be distinct")
    return [BlurCondition("none", 0.0, kernel_size, smoke=level) for level in levels]


def build_conditions(
    modes: list[str], sigmas: list[float], kernel_size: int, include_clear: bool = True
) -> list[BlurCondition]:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if not sigmas or any(not np.isfinite(sigma) or sigma <= 0 for sigma in sigmas):
        raise ValueError("sigmas must be a non-empty list of positive finite values")
    if not modes or any(mode not in BLUR_MODES for mode in modes):
        raise ValueError(f"modes must be selected from {BLUR_MODES}")

    conditions = (
        [BlurCondition("none", 0.0, kernel_size)] if include_clear else []
    )
    conditions.extend(
        BlurCondition(mode, float(sigma), kernel_size)
        for mode in modes
        for sigma in sigmas
    )
    return conditions


def parse_trial_metrics(log_text: str) -> dict | None:
    """Return the last structured result line from a fetch-demo log."""
    matches = METRICS_PATTERN.findall(log_text)
    if not matches:
        return None
    metrics = json.loads(matches[-1])
    required = set(REQUIRED_METRIC_KEYS)
    if not required.issubset(metrics):
        raise ValueError(f"trial metrics are missing keys: {required - metrics.keys()}")
    return metrics


def parse_search_stats(log_text: str) -> dict | None:
    """The run's SEARCH_STATS line (last one), or None."""
    matches = SEARCH_STATS_PATTERN.findall(log_text)
    return json.loads(matches[-1]) if matches else None


def parse_base_motion(log_text: str) -> dict:
    """{phase: report} of the run's BASE_MOTION lines (last one per phase)."""
    out = {}
    for line in BASE_MOTION_PATTERN.findall(log_text):
        report = json.loads(line)
        out[report.get("phase", "?")] = report
    return out


def _phone_pose_for_seed(seed: int) -> tuple[float, float, float]:
    """Sample paired phone poses within the coffee-table grasp test area."""
    rng = np.random.default_rng(seed)
    return (
        float(rng.uniform(2.55, 3.05)),
        float(rng.uniform(-0.5, 0.5)),
        float(rng.uniform(-180.0, 180.0)),
    )


def soft_time_limit(timeout_s: float) -> float:
    """The --time-limit-s a run gets: SOFT_TIMEOUT_MARGIN_S before the hard
    timeout, but at least 80 % of it."""
    return max(float(timeout_s) - SOFT_TIMEOUT_MARGIN_S, 0.8 * float(timeout_s))


def run_environment(base_env=None) -> dict:
    """Environment of one trial subprocess (K-4): the parent's, without
    MESHCAT_PORT, so no run binds a fixed Meshcat port (trial runs do not
    open Meshcat at all; if one ever does, Drake picks a free port)."""
    env = dict(os.environ if base_env is None else base_env)
    env.pop("MESHCAT_PORT", None)
    return env


def build_command(method, condition, seed, phone, steps, options: RunOptions,
                  raw_log: Path, time_limit_s: float | None = None) -> list[str]:
    command = [
        sys.executable, "-m", METHOD_MODULES[method],
        "--steps", str(steps),
        "--seed", str(seed),
        "--blur-mode", condition.mode,
        "--blur-sigma", str(condition.sigma),
        "--blur-kernel-size", str(condition.kernel_size),
        "--smoke", f"{condition.smoke:g}",
        "--html", "",
        "--no-meshcat",
        "--trial-log", str(raw_log),
    ]
    if phone is not None:
        command += ["--phone", *(f"{value:.8f}" for value in phone)]
    if options.layout != "reference":
        command += ["--layout", options.layout]
    if options.layout_config is not None:
        command += ["--furniture-count", str(options.layout_config.furniture_count),
                    "--aisle-width", str(options.layout_config.aisle_width)]
    if options.surface is not None:
        command += ["--surface", options.surface]
        if options.layout == "reference":
            command.append("--random-phone")
    if not options.approach:
        command.append("--no-approach")
    if options.random_start:
        command.append("--random-start")
    if not options.arrays:
        command.append("--no-arrays")
    if options.camera_dir is not None:
        command += ["--camera-dir", str(options.camera_dir)]
    if time_limit_s is not None:
        command += ["--time-limit-s", f"{time_limit_s:g}"]
    return command


def _run_one(
    method: str,
    condition: BlurCondition,
    trial: int,
    seed: int,
    phone: tuple[float, float, float] | None,
    steps: int,
    timeout_s: float,
    log_path: Path,
    options: RunOptions = RunOptions(),
) -> dict:
    log_path = Path(log_path)
    raw_log = Path(options.raw_log) if options.raw_log is not None else log_path.with_suffix(".json")
    command = build_command(method, condition, seed, phone, steps, options, raw_log,
                            time_limit_s=soft_time_limit(timeout_s))

    started = time.monotonic()
    timed_out = False
    return_code = -1
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=timeout_s,
                env=run_environment(),
                cwd=str(REPO_ROOT),
            )
            return_code = result.returncode
        except subprocess.TimeoutExpired:
            timed_out = True

    wall_time_s = time.monotonic() - started
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    metrics_lines = len(METRICS_PATTERN.findall(log_text))
    metrics = parse_trial_metrics(log_text)
    # The run stopped itself at --time-limit-s (metrics still printed).
    soft_timeout = metrics is not None and metrics.get("failure_stage") == "timeout"
    search = parse_search_stats(log_text) or {}
    motion = parse_base_motion(log_text)
    detected = (
        metrics["phone_detected"]
        if metrics is not None
        else "Red-pixel threshold reached" in log_text
    )
    success = bool(metrics["success"]) if metrics is not None else False
    failure_reason = ""
    if timed_out:
        failure_reason = f"timeout after {timeout_s:g} seconds"
    elif metrics is not None and metrics.get("failure_reason"):
        failure_reason = str(metrics["failure_reason"])
    elif return_code != 0:
        failure_reason = f"fetch process exited with status {return_code}"
    elif metrics is None:
        failure_reason = "fetch process exited without trial metrics"
    elif not success:
        failure_reason = "phone did not meet lift-and-in-hand success criteria"

    row = {k: (metrics or {}).get(k) for k in METRIC_COLUMNS}
    if metrics is not None:
        # failure_stage: the script's code; the runner adds its own cases.
        row["failure_stage"] = metrics.get("failure_stage") or ""
    if timed_out:
        row["failure_stage"] = "timeout"
    elif metrics is None:
        row["failure_stage"] = "crash" if return_code != 0 else "no_metrics"
    row.update({f"search_{k}": search.get(k) for k in SEARCH_STATS_KEYS})
    for phase in BASE_MOTION_PHASES:
        report = motion.get(phase, {})
        row.update({f"motion_{phase}_{k}": report.get(k) for k in BASE_MOTION_KEYS})
    row.update({
        "run_id": options.run_id or log_path.stem,
        "method": method,
        "smoke": condition.smoke,
        "blur_mode": condition.mode,
        "sigma": condition.sigma,
        "kernel_size": condition.kernel_size,
        "trial": trial,
        "seed": seed,
        "random_start": options.random_start,
        "steps": steps,
        "detected": bool(detected),
        "success": success and return_code == 0 and not timed_out,
        "time_to_grasp_s": metrics["time_to_grasp_s"] if metrics is not None else None,
        "viewpoints_visited": metrics["viewpoints_visited"] if metrics is not None else None,
        "wall_time_s": wall_time_s,
        "return_code": return_code,
        "timed_out": timed_out or soft_timeout,
        "failure_reason": failure_reason,
        "log_file": str(log_path),
        "raw_log": str(raw_log),
        "raw_log_ok": raw_log.exists(),
        "trial_metrics_lines": metrics_lines,
    })
    fallback_phone = phone if phone is not None else (None, None, None)
    for key, fallback in zip(("phone_x", "phone_y", "phone_yaw_deg"), fallback_phone):
        value = (metrics or {}).get(key)
        row[key] = fallback if value is None else value
    if not row["success"] and metrics is not None and metrics.get("success"):
        row["failure_stage"] = row.get("failure_stage") or "exit_status"
    return row


# ------------------------------------------------------------------ summary
def _num(rows, key):
    out = []
    for row in rows:
        v = row.get(key)
        if v is None or v == "":
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def _truthy(v) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() == "true") or v == 1


def _mean(values):
    return float(np.mean(values)) if values else ""


def _median(values):
    return float(np.median(values)) if values else ""


SUMMARY_COLUMNS = (
    "method", "smoke", "blur_mode", "sigma", "kernel_size", "trials",
    "detections", "detection_rate", "successes", "success_rate",
    "successes_lift_only", "success_lift_only_rate", "collision_free",
    "collision_free_rate", "mean_time_to_grasp_s_successes",
    "median_time_to_grasp_s_successes", "mean_looks", "mean_detection_look",
    "mean_detection_time_s", "mean_coverage_before_detection",
    "mean_coverage_belief_weighted", "mean_coverage_soft",
    "mean_voxel_known_fraction", "mean_failed_plans", "mean_partial_sightings",
    "mean_turns_before_look", "timeouts", "crashes", "mean_wall_time_s",
    # D-033 approach on partial sighting
    "detections_via_approach", "approaches", "approach_successes",
    "approach_plan_failures", "mean_approaches", "mean_t_approaches_s",
)


def _write_summary(rows: list[dict], path: Path, by_surface: bool = False) -> None:
    """summary.csv (per method and condition), or with ``by_surface`` the same
    per phone surface (first column ``phone_surface``)."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["method"], float(row.get("smoke", 0.0) or 0.0), row["blur_mode"],
               row["sigma"], row["kernel_size"])
        if by_surface:
            key = (str(row.get("phone_surface") or "unknown"),) + key
        groups.setdefault(key, []).append(row)

    columns = (("phone_surface",) if by_surface else ()) + SUMMARY_COLUMNS
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for key, group in sorted(groups.items()):
            surface_col = {"phone_surface": key[0]} if by_surface else {}
            method, smoke, mode, sigma, kernel_size = key[1:] if by_surface else key
            n = len(group)
            successes = [r for r in group if _truthy(r.get("success"))]
            successful_times = [
                float(r["time_to_grasp_s"]) for r in successes
                if r.get("time_to_grasp_s") not in (None, "")
            ]
            detected = [r for r in group if _truthy(r.get("detected"))]
            lift_only = sum(_truthy(r.get("success_lift_only")) for r in group)
            coll_known = [r for r in group if r.get("collision_free") not in (None, "")]
            coll_free = sum(_truthy(r.get("collision_free")) for r in coll_known)
            writer.writerow({
                **surface_col,
                "method": method, "smoke": smoke, "blur_mode": mode, "sigma": sigma,
                "kernel_size": kernel_size, "trials": n,
                "detections": len(detected), "detection_rate": len(detected) / n,
                "successes": len(successes), "success_rate": len(successes) / n,
                "successes_lift_only": lift_only, "success_lift_only_rate": lift_only / n,
                "collision_free": coll_free,
                "collision_free_rate": coll_free / len(coll_known) if coll_known else "",
                "mean_time_to_grasp_s_successes": _mean(successful_times),
                "median_time_to_grasp_s_successes": _median(successful_times),
                "mean_looks": _mean(_num(group, "looks")),
                "mean_detection_look": _mean(_num(detected, "detection_look")),
                "mean_detection_time_s": _mean(_num(detected, "detection_time_s")),
                "mean_coverage_before_detection": _mean(_num(group, "coverage_before_detection")),
                "mean_coverage_belief_weighted": _mean(_num(group, "coverage_belief_weighted")),
                "mean_coverage_soft": _mean(_num(group, "coverage_soft")),
                "mean_voxel_known_fraction": _mean(_num(group, "voxel_known_fraction")),
                "mean_failed_plans": _mean(_num(group, "failed_plans")),
                "mean_partial_sightings": _mean(_num(group, "partial_sightings")),
                "mean_turns_before_look": _mean(_num(group, "turns_before_look")),
                "timeouts": sum(_truthy(r.get("timed_out")) for r in group),
                "crashes": sum(r.get("failure_stage") == "crash" for r in group),
                "mean_wall_time_s": _mean(_num(group, "wall_time_s")),
                "detections_via_approach": sum(r.get("detected_via") == "approach"
                                               for r in group),
                "approaches": int(sum(_num(group, "n_approaches"))),
                "approach_successes": int(sum(_num(group, "approach_successes"))),
                "approach_plan_failures": int(sum(_num(group, "approach_plan_failures"))),
                "mean_approaches": _mean(_num(group, "n_approaches")),
                "mean_t_approaches_s": _mean(_num(group, "t_approaches_s")),
            })


def _write_failures(rows: list[dict], path: Path) -> None:
    """Count of each failure_stage per method and condition (success rows
    count as "success")."""
    counts: dict[tuple, int] = {}
    for row in rows:
        stage = "success" if _truthy(row.get("success")) else (row.get("failure_stage") or "unknown")
        key = (row["method"], float(row.get("smoke", 0.0) or 0.0), row["blur_mode"],
               row["sigma"], stage)
        counts[key] = counts.get(key, 0) + 1
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "smoke", "blur_mode", "sigma", "outcome", "count"])
        for key in sorted(counts):
            writer.writerow([*key, counts[key]])


def check_pairing(rows: list[dict]) -> list[str]:
    """Problems with the paired design: for each condition and seed, every
    method must have had the same start pose, phone pose and red-pixel
    threshold (from the logged metrics; rows without them are skipped)."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (float(row.get("smoke", 0.0) or 0.0), row["blur_mode"], row["sigma"], row["seed"])
        groups.setdefault(key, []).append(row)
    problems = []
    def logged_values(group, field):
        values = {r[field] for r in group if r.get(field) not in (None, "")}
        if field in PAIRING_NUMERIC_FIELDS:
            values = {round(float(value), 6) for value in values}
        return values

    for key, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        for f in PAIRING_FIELDS:
            values = logged_values(group, f)
            if len(values) > 1:
                problems.append(f"condition {key}: {f} differs across methods: {sorted(values)}")
    # A seed's layout, start, phone and threshold match across conditions too.
    by_seed: dict = {}
    for row in rows:
        by_seed.setdefault(row["seed"], []).append(row)
    for seed, group in sorted(by_seed.items()):
        conditions = {(r.get("smoke"), r["blur_mode"], r["sigma"]) for r in group}
        if len(conditions) < 2:
            continue
        start_fields = ("start_x", "start_y", "start_yaw_deg")
        starts = {tuple(round(float(r[f]), 6) for f in start_fields) for r in group
                  if all(r.get(f) not in (None, "") for f in start_fields)}
        if len(starts) > 1:
            problems.append(f"seed {seed}: start pose differs across conditions: {sorted(starts)}")
        for f in PAIRING_FIELDS[3:]:
            values = logged_values(group, f)
            if len(values) > 1:
                problems.append(f"seed {seed}: {f} differs across conditions: {sorted(values)}")
    return problems


# ---------------------------------------------------------------- manifest
def _git(*args) -> str | None:
    try:
        out = subprocess.run(["git", "-c", "safe.directory=*", *args], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=20, check=True)
        return out.stdout.rstrip("\n")
    except Exception:  # noqa: BLE001 - no git: record None
        return None


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def build_manifest(args, conditions, seeds, total_runs, layout_config) -> dict:
    status = _git("status", "--porcelain")
    return {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_files": None if status is None else [l[3:] for l in status.splitlines()],
        "argv": sys.argv[1:],
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "calibration_file": str(CALIBRATION_FILE.relative_to(REPO_ROOT)),
        "calibration_sha256": _sha256(CALIBRATION_FILE),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "conditions": [vars(c) for c in conditions],
        "seeds": list(seeds),
        "layouts": {str(seed): random_layout(seed, layout_config).record() if layout_config is not None
                    else reference_record() for seed in seeds},
        "methods": list(args.methods),
        "total_runs": total_runs,
        "csv_columns": list(TRIAL_COLUMNS),
    }


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _make_filmstrip(camera_dir: Path, raw_log: Path, out: Path) -> None:
    try:
        from wimp.filmstrip import make_filmstrip

        looks = None
        if raw_log.exists():
            looks = json.loads(raw_log.read_text()).get("looks")
        make_filmstrip(str(camera_dir), looks=looks, out=str(out))
    except Exception as exc:  # noqa: BLE001 - a filmstrip is never worth a failed batch
        print(f"WARNING: filmstrip for {camera_dir} failed: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=50, help="seeds per condition")
    parser.add_argument("--seed", type=int, default=0, help="first paired trial seed")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="search-step (look) limit per run (default 60, D-032.1)")
    parser.add_argument("--timeout-s", type=float, default=1200.0)
    parser.add_argument(
        "--experiment", choices=EXPERIMENTS, default="smoke",
        help="smoke: the D-029 smoke levels (default); blur: the E-9 blur proxies",
    )
    parser.add_argument(
        "--smoke-levels", type=float, nargs="+", default=None,
        help=f"smoke levels (default {' '.join(f'{l:g}' for l in DEFAULT_SMOKE_LEVELS)})",
    )
    # Blur options (only with --experiment blur).
    parser.add_argument("--kernel-size", type=int, default=None,
                        help=f"blur kernel (default {DEFAULT_KERNEL_SIZE})")
    parser.add_argument("--sigmas", type=float, nargs="+", default=None,
                        help=f"blur sigmas (default {' '.join(map(str, DEFAULT_SIGMAS))})")
    parser.add_argument("--modes", nargs="+", choices=BLUR_MODES, default=None,
                        help="blur modes (default: all)")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(METHOD_MODULES),
        default=list(METHOD_MODULES),
    )
    parser.add_argument("--no-clear-baseline", action="store_true")
    parser.add_argument("--fixed-start", action="store_true",
                        help="start every run at the fixed default pose (-3.5, 0, 0) "
                             "instead of the paired random start (D-032.4)")
    add_layout_args(parser, default="reference")
    parser.add_argument("--surface", choices=SURFACES, default="any",
                        help="phone support, sampled per seed over the reachable surfaces "
                             "(D-034; default any = floor or furniture top); coffee_table = "
                             "the old paired coffee-table poses (reference room only)")
    parser.add_argument("--no-approach", action="store_true",
                        help="turn off the D-033 approach on partial sighting (ablation)")
    parser.add_argument("--no-arrays", action="store_true",
                        help="skip the per-run .npz (beliefs and observed cells per look)")
    parser.add_argument("--filmstrips", action="store_true",
                        help="save every run's search-camera images and a filmstrip "
                             "(about 0.1 MB per look)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="number of parallel trial subprocesses",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(
            "outputs", "trials", datetime.now().strftime("%Y%m%d-%H%M%S")
        ),
    )
    args = parser.parse_args()
    layout_config = parse_layout_config(parser, args)
    if args.trials <= 0:
        parser.error("--trials must be positive")
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.surface == "coffee_table" and args.layout != "reference":
        parser.error("--surface coffee_table needs --layout reference")
    blur_flags = [flag for flag, value in (
        ("--modes", args.modes), ("--sigmas", args.sigmas),
        ("--kernel-size", args.kernel_size),
        ("--no-clear-baseline", args.no_clear_baseline or None)) if value is not None]
    try:
        if args.experiment == "smoke":
            if blur_flags:
                parser.error(f"{', '.join(blur_flags)} need --experiment blur")
            conditions = build_smoke_conditions(
                DEFAULT_SMOKE_LEVELS if args.smoke_levels is None else args.smoke_levels
            )
        else:
            if args.smoke_levels is not None:
                parser.error("--smoke-levels needs --experiment smoke")
            conditions = build_conditions(
                list(BLUR_MODES) if args.modes is None else args.modes,
                list(DEFAULT_SIGMAS) if args.sigmas is None else args.sigmas,
                DEFAULT_KERNEL_SIZE if args.kernel_size is None else args.kernel_size,
                include_clear=not args.no_clear_baseline,
            )
    except ValueError as error:
        parser.error(str(error))

    total_runs = len(conditions) * args.trials * len(args.methods)
    seeds = [args.seed + t for t in range(args.trials)]
    print(
        f"Experiment: {args.trials} paired trials x {len(args.methods)} methods "
        f"x {len(conditions)} conditions = {total_runs} runs "
        f"(workers={args.workers}, steps={args.steps}, "
        f"layout={args.layout}, phone surface={args.surface}, "
        f"start={'fixed' if args.fixed_start else 'paired random'}, "
        f"approach (D-033)={'off' if args.no_approach else 'on'})",
        flush=True,
    )
    if args.dry_run:
        for condition in conditions:
            print(
                f"  smoke={condition.smoke:g} blur {condition.mode:>5} "
                f"sigma={condition.sigma:g}, k={condition.kernel_size}"
            )
        return

    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    raw_dir = output_dir / "raw"
    trials_path = output_dir / "trials.csv"
    if trials_path.exists():
        parser.error(f"trial output already exists: {trials_path}")
    try:
        manifest = build_manifest(args, conditions, seeds, total_runs, layout_config)
    except RuntimeError as error:
        parser.error(str(error))
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    _write_json(manifest_path, manifest)

    rows = []
    jobs = []
    run_number = 0
    sampled_reference = args.surface == "coffee_table"
    for condition in conditions:
        for trial in range(1, args.trials + 1):
            seed = args.seed + trial - 1
            phone = _phone_pose_for_seed(seed) if sampled_reference else None
            for method in args.methods:
                run_number += 1
                run_id = (f"{run_number:04d}_{method}_smoke{condition.smoke:g}_"
                          f"{condition.mode}_s{condition.sigma:g}_seed{seed:03d}")
                options = RunOptions(
                    random_start=not args.fixed_start,
                    raw_log=raw_dir / f"{run_id}.json",
                    arrays=not args.no_arrays,
                    camera_dir=(output_dir / "camera" / run_id) if args.filmstrips else None,
                    run_id=run_id,
                    layout=args.layout,
                    surface=None if sampled_reference else args.surface,
                    layout_config=layout_config,
                    approach=not args.no_approach,
                )
                jobs.append((method, condition, trial, seed, phone, logs_dir / f"{run_id}.log",
                             options))

    def _record_row(completed_idx: int, row: dict, writer, file) -> None:
        rows.append(row)
        writer.writerow(row)
        file.flush()
        print(
            f"[{completed_idx}/{total_runs}] {row['method']} "
            f"smoke={float(row.get('smoke', 0.0) or 0.0):g} "
            f"{row['blur_mode']} sigma={row['sigma']:g} "
            f"trial={row['trial']}/{args.trials} seed={row.get('seed')}: "
            f"{'SUCCESS' if row['success'] else 'FAILURE'} "
            f"detected={row['detected']} "
            f"look={row.get('detection_look')} "
            f"collision_free={row.get('collision_free')} "
            f"t_grasp={row.get('time_to_grasp_s')} "
            f"{row.get('failure_stage') or ''}",
            flush=True,
        )
        _write_summary(rows, output_dir / "summary.csv")
        _write_summary(rows, output_dir / "summary_by_surface.csv", by_surface=True)
        _write_failures(rows, output_dir / "failures.csv")

    def _after(row, options):
        if options.camera_dir is not None:
            _make_filmstrip(options.camera_dir, Path(row["raw_log"]),
                            output_dir / "filmstrips" / f"{options.run_id}.png")
        return row

    completed = 0
    started = time.time()
    with trials_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        file.flush()

        if args.workers == 1:
            for method, condition, trial, seed, phone, log_path, options in jobs:
                row = _run_one(method, condition, trial, seed, phone, args.steps,
                               args.timeout_s, log_path, options)
                completed += 1
                _record_row(completed, _after(row, options), writer, file)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(_run_one, method, condition, trial, seed, phone,
                                args.steps, args.timeout_s, log_path, options): options
                    for method, condition, trial, seed, phone, log_path, options in jobs
                }
                for future in as_completed(futures):
                    completed += 1
                    _record_row(completed, _after(future.result(), futures[future]),
                                writer, file)

    problems = check_pairing(rows)
    for row in rows:
        actual = row.get("layout_id")
        expected = manifest["layouts"][str(row["seed"])]["id"]
        if actual is not None and actual != expected:
            problems.append(f"{row.get('run_id')}: layout {actual} differs from expected {expected}")
    for p in problems:
        print(f"WARNING (pairing): {p}", flush=True)
    manifest.update(
        finished=datetime.now().astimezone().isoformat(timespec="seconds"),
        wall_time_s=round(time.time() - started, 1),
        runs_completed=len(rows),
        rows_with_metrics=sum(r.get("phone_detected") is not None for r in rows),
        raw_logs_ok=sum(bool(r.get("raw_log_ok")) for r in rows),
        runs_with_one_metrics_line=sum(r.get("trial_metrics_lines") == 1 for r in rows),
        pairing_ok=not problems,
        pairing_rows_with_identity=sum(all(r.get(field) not in (None, "")
                                           for field in PAIRING_FIELDS) for r in rows),
        pairing_problems=problems,
    )
    _write_json(manifest_path, manifest)
    print(f"Trial data: {trials_path}")
    print(f"Summary: {output_dir / 'summary.csv'} (failures: {output_dir / 'failures.csv'})")
    print(f"Raw logs: {raw_dir} ({manifest['raw_logs_ok']}/{len(rows)}); "
          f"manifest: {manifest_path} (pairing_ok={manifest['pairing_ok']})")


if __name__ == "__main__":
    main()
