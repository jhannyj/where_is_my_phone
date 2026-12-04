"""Run paired 50-trial visual and audio-visual comparisons per smoke level.

Default: the proposal's smoke levels 0 / 0.3 / 0.6 / 0.9 (D-029 haze) x both
methods. The E-9 blur proxies are a side experiment (--experiment blur).
Run inside the Drake environment:
    python -m wimp.adding_noise.run_trials
    python -m wimp.adding_noise.run_trials --smoke-levels 0 0.9 --trials 10
    python -m wimp.adding_noise.run_trials --experiment blur --modes color --sigmas 1.0
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from concurrent.futures import ProcessPoolExecutor, as_completed

from wimp.adding_noise.smoke import SMOKE_LEVELS

BLUR_MODES = ("color", "depth", "both")
# Default smoke levels (D-029; the proposal's 0 / 0.3 / 0.6 / 0.9).
DEFAULT_SMOKE_LEVELS = SMOKE_LEVELS
# Default blur levels (E-9, side experiment). The planner's detection range
# is calibrated for exactly these conditions and the smoke levels above
# (D-024, D-029, wimp/calibrate_detection.py).
DEFAULT_SIGMAS = (0.5, 1.0, 1.5)
DEFAULT_KERNEL_SIZE = 5
EXPERIMENTS = ("smoke", "blur")
METHOD_MODULES = {
    "visual": "wimp.visual_fetch",
    "audio_visual": "wimp.audio_visual_fetch",
}
METRICS_PATTERN = re.compile(r"^TRIAL_METRICS (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class BlurCondition:
    """One sensor condition of a trial: blur (E-9) and smoke level (D-029)."""

    mode: str
    sigma: float
    kernel_size: int
    smoke: float = 0.0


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
    required = {"success", "time_to_grasp_s", "viewpoints_visited", "phone_detected"}
    if not required.issubset(metrics):
        raise ValueError(f"trial metrics are missing keys: {required - metrics.keys()}")
    return metrics


def _phone_pose_for_seed(seed: int) -> tuple[float, float, float]:
    """Sample paired phone poses within the coffee-table grasp test area."""
    rng = np.random.default_rng(seed)
    return (
        float(rng.uniform(2.55, 3.05)),
        float(rng.uniform(-0.5, 0.5)),
        float(rng.uniform(-180.0, 180.0)),
    )


def _run_one(
    method: str,
    condition: BlurCondition,
    trial: int,
    seed: int,
    phone: tuple[float, float, float],
    steps: int,
    timeout_s: float,
    log_path: Path,
) -> dict:
    module = METHOD_MODULES[method]
    command = [
        sys.executable,
        "-m",
        module,
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        "--phone",
        *(f"{value:.8f}" for value in phone),
        "--blur-mode",
        condition.mode,
        "--blur-sigma",
        str(condition.sigma),
        "--blur-kernel-size",
        str(condition.kernel_size),
        "--smoke",
        f"{condition.smoke:g}",
        "--html",
        "",
    ]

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
            )
            return_code = result.returncode
        except subprocess.TimeoutExpired:
            timed_out = True

    wall_time_s = time.monotonic() - started
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    metrics = parse_trial_metrics(log_text)
    detected = (
        metrics["phone_detected"]
        if metrics is not None
        else "Red-pixel threshold reached" in log_text
    )
    success = bool(metrics["success"]) if metrics is not None else False
    time_to_grasp_s = (
        metrics["time_to_grasp_s"] if metrics is not None else None
    )
    viewpoints_visited = (
        metrics["viewpoints_visited"] if metrics is not None else None
    )
    failure_reason = ""
    if timed_out:
        failure_reason = f"timeout after {timeout_s:g} seconds"
    elif return_code != 0:
        failure_reason = f"fetch process exited with status {return_code}"
    elif metrics is None:
        failure_reason = "fetch process exited without trial metrics"
    elif not success:
        failure_reason = "phone did not meet lift-and-in-hand success criteria"

    return {
        "method": method,
        "smoke": condition.smoke,
        "blur_mode": condition.mode,
        "sigma": condition.sigma,
        "kernel_size": condition.kernel_size,
        "trial": trial,
        "seed": seed,
        "phone_x": phone[0],
        "phone_y": phone[1],
        "phone_yaw_deg": phone[2],
        "detected": bool(detected),
        "success": success and return_code == 0 and not timed_out,
        "time_to_grasp_s": time_to_grasp_s,
        "viewpoints_visited": viewpoints_visited,
        "wall_time_s": wall_time_s,
        "return_code": return_code,
        "timed_out": timed_out,
        "failure_reason": failure_reason,
        "log_file": str(log_path),
    }


def _write_summary(rows: list[dict], path: Path) -> None:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["method"], float(row.get("smoke", 0.0)), row["blur_mode"],
               row["sigma"], row["kernel_size"])
        groups.setdefault(key, []).append(row)

    fieldnames = [
        "method",
        "smoke",
        "blur_mode",
        "sigma",
        "kernel_size",
        "trials",
        "detections",
        "successes",
        "success_rate",
        "mean_time_to_grasp_s_successes",
        "mean_wall_time_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for (method, smoke, mode, sigma, kernel_size), group in sorted(groups.items()):
            successful_times = [
                row["time_to_grasp_s"]
                for row in group
                if row["success"] and row["time_to_grasp_s"] is not None
            ]
            writer.writerow(
                {
                    "method": method,
                    "smoke": smoke,
                    "blur_mode": mode,
                    "sigma": sigma,
                    "kernel_size": kernel_size,
                    "trials": len(group),
                    "detections": sum(row["detected"] for row in group),
                    "successes": sum(row["success"] for row in group),
                    "success_rate": sum(row["success"] for row in group) / len(group),
                    "mean_time_to_grasp_s_successes": (
                        float(np.mean(successful_times)) if successful_times else ""
                    ),
                    "mean_wall_time_s": float(
                        np.mean([row["wall_time_s"] for row in group])
                    ),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0, help="first paired trial seed")
    # Same as wimp.search_loop.DEFAULT_SEARCH_STEPS (D-031; not imported here
    # to keep the runner free of Drake imports).
    parser.add_argument("--steps", type=int, default=30, help="search-step limit per run")
    parser.add_argument("--timeout-s", type=float, default=900.0)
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
            "outputs", "adding_noise", datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        ),
    )
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be positive")
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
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
    print(
        f"Experiment: {args.trials} paired trials x {len(args.methods)} methods "
        f"x {len(conditions)} conditions = {total_runs} runs "
        f"(workers={args.workers})",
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
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "trials.csv"
    if trials_path.exists():
        parser.error(f"trial output already exists: {trials_path}")
    logs_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    fieldnames = [
        "method",
        "smoke",
        "blur_mode",
        "sigma",
        "kernel_size",
        "trial",
        "seed",
        "phone_x",
        "phone_y",
        "phone_yaw_deg",
        "detected",
        "success",
        "time_to_grasp_s",
        "viewpoints_visited",
        "wall_time_s",
        "return_code",
        "timed_out",
        "failure_reason",
        "log_file",
    ]

    jobs = []
    run_number = 0
    for condition in conditions:
        for trial in range(1, args.trials + 1):
            seed = args.seed + trial - 1
            phone = _phone_pose_for_seed(seed)
            for method in args.methods:
                run_number += 1
                log_path = logs_dir / (
                    f"{run_number:04d}_{method}_smoke{condition.smoke:g}_"
                    f"{condition.mode}_s{condition.sigma:g}_t{trial:03d}.log"
                )
                jobs.append((method, condition, trial, seed, phone, log_path))

    def _record_row(completed_idx: int, row: dict, writer, file) -> None:
        rows.append(row)
        writer.writerow(row)
        file.flush()
        print(
            f"[{completed_idx}/{total_runs}] {row['method']} "
            f"smoke={row.get('smoke', 0.0):g} "
            f"{row['blur_mode']} sigma={row['sigma']:g} "
            f"trial={row['trial']}/{args.trials}: "
            f"{'SUCCESS' if row['success'] else 'FAILURE'} "
            f"detected={row['detected']} "
            f"t_grasp={row['time_to_grasp_s']}",
            flush=True,
        )
        _write_summary(rows, output_dir / "summary.csv")

    completed = 0
    with trials_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        file.flush()

        if args.workers == 1:
            for method, condition, trial, seed, phone, log_path in jobs:
                row = _run_one(
                    method,
                    condition,
                    trial,
                    seed,
                    phone,
                    args.steps,
                    args.timeout_s,
                    log_path,
                )
                completed += 1
                _record_row(completed, row, writer, file)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [
                    pool.submit(
                        _run_one,
                        method,
                        condition,
                        trial,
                        seed,
                        phone,
                        args.steps,
                        args.timeout_s,
                        log_path,
                    )
                    for method, condition, trial, seed, phone, log_path in jobs
                ]
                for future in as_completed(futures):
                    completed += 1
                    _record_row(completed, future.result(), writer, file)

    print(f"Trial data: {trials_path}")
    print(f"Summary: {output_dir / 'summary.csv'}")

if __name__ == "__main__":
    main()
