"""End-to-end search -> grasp -> lift runs of both methods (slow).

    python -m pytest -q tests --runslow -m slow

Each case runs a fetch demo as a subprocess with a fixed seed and phone
pose that succeeded when this suite was written (2026-12-03), and checks
its TRIAL_METRICS line. These are regression canaries, not statistics: a
single case flipping to failure after a change is worth a look at its
output (printed on failure), but the success *rate* is what run_trials
measures.

The demos read (or build) the NBV cache at outputs/nbv_cache.npz. It is
versioned (D-023): a cache written for another NBV model or scene is rebuilt
automatically; see test_nbv_selection.py::
test_stale_or_legacy_nbv_cache_is_rebuilt_not_used.
"""

import json
import os
import subprocess
import sys
import time

import pytest

from wimp.planning.base_planner import V_MAX, W_MAX

from test_trial_metrics_contract import check_trial_metrics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 1200

# (module, seed, (x, y, yaw_deg), extra args)
# Found by scanning seeds/poses on 2026-12-03, before D-023. Then most
# visual-only runs with the phone on the coffee table timed out in search
# (30 steps; the NBV model ignored occlusion by the couch), so the visual case
# uses a seed with a low red-pixel threshold (seed 27 -> 20 px).
# Since D-023 (occlusion from the search voxel map) the search paths changed:
# visual-only runs now detect this phone (10/10 seeds in the D-023 batch), but
# "visual" (seed 27) and "audio_visual_other_pose" (seed 1) fail after D-023:
# seed 27 hangs in Phase 2 car-planner inspection planning (K-3), seed 1
# sees the phone at 49-56 px against a 58 px threshold and runs out of
# search steps. Not re-picked yet; see the D-023 report.
# Since D-028 (2026-12-03) every case runs the skid-steer base planner (the
# new default); seeds unchanged. "visual_skid_steer" now passes the
# --skid-steer no-op alias, so it also checks that old commands still run.
# With D-028 and the K-2/K-3 fixes all four cases pass again (2026-12-03:
# 29-43 s wall each); seed 1 of "audio_visual_other_pose" now detects in 5
# views, as the skid-steer search reaches different poses.
CASES = {
    "visual": ("wimp.visual_fetch", 27, (2.85, -0.3, 20.0), []),
    "visual_skid_steer": ("wimp.visual_fetch", 23, (2.85, -0.3, 20.0), ["--skid-steer"]),
    "audio_visual": ("wimp.audio_visual_fetch", 2, (2.85, -0.3, 20.0), []),
    "audio_visual_other_pose": ("wimp.audio_visual_fetch", 1, (2.7, 0.2, 135.0), []),
}


def _run_fetch(module, seed, phone, extra, html, trial_log=None):
    env = dict(os.environ)
    # Let Meshcat pick a free port: a fixed MESHCAT_PORT (set in Docker)
    # would collide with any other Meshcat running in the same container.
    env.pop("MESHCAT_PORT", None)
    cmd = [sys.executable, "-m", module, "--seed", str(seed),
           "--phone", *(str(v) for v in phone), "--html", str(html), *extra]
    if trial_log is not None:
        cmd += ["--trial-log", str(trial_log)]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                          timeout=TIMEOUT_S)
    return proc, time.monotonic() - t0


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(CASES))
def test_fetch_succeeds(case, tmp_path):
    module, seed, phone, extra = CASES[case]
    html = tmp_path / f"{case}.html"
    raw_log = tmp_path / f"{case}.json"
    proc, wall = _run_fetch(module, seed, phone, extra, html, trial_log=raw_log)
    out = proc.stdout + proc.stderr
    tail = "\n".join(out.splitlines()[-40:])
    assert proc.returncode == 0, f"{case} exited {proc.returncode} after {wall:.0f} s:\n{tail}"
    metrics = check_trial_metrics(proc.stdout)
    assert metrics["phone_detected"] is True, tail
    assert metrics["success"] is True, f"{case} did not lift the phone:\n{tail}"
    assert "SUCCESS" in proc.stdout
    assert html.exists() and html.stat().st_size > 10_000
    # K-2: the whole executed base reference is continuous and within the
    # base speed limits (V_MAX, W_MAX), for the search and for the full run.
    motion = [json.loads(l[len("BASE_MOTION "):]) for l in proc.stdout.splitlines()
              if l.startswith("BASE_MOTION ")]
    assert {m["phase"] for m in motion} == {"search", "all"}, tail
    for m in motion:
        assert m["ok"] is True, f"{case} {m}"
        assert m["max_w"] <= W_MAX * 1.01 and m["max_v"] <= V_MAX * 1.01, m
    # D-026: a normal grasp-and-lift is not a collision: the fingers touch the
    # phone (allowed in the grasp / lift phases), nothing else of the robot
    # touches anything, and every plant step (1 ms) of the run was checked.
    assert metrics["collision_free"] is True and metrics["success_lift_only"] is True, tail
    assert metrics["first_collision_pair"] is None and metrics["collision_steps"] == 0
    assert metrics["gripper_phone_contact"] is True and metrics["failure_stage"] == ""
    assert abs(metrics["contact_samples"] - (round(metrics["t_total_s"] / 0.001) + 1)) <= 1
    assert "CONTACTS (D-026): collision-free True" in proc.stdout
    # The raw trial log (wimp/trial_log.py) agrees with the metrics line:
    # one record per look, the last one detecting, at the logged time (D-032.1).
    raw = json.loads(raw_log.read_text())
    assert raw["metrics"] == metrics
    assert not [p for p in raw["contacts"] if p["cls"] == "collision"]
    assert any(p["cls"] == "grasp" for p in raw["contacts"])
    looks = raw["looks"]
    assert len(looks) == metrics["viewpoints_visited"] == metrics["detection_look"]
    assert looks[-1]["detected"] and not any(r["detected"] for r in looks[:-1])
    assert metrics["detection_time_s"] == pytest.approx(looks[-1]["t_sim_s"], abs=1e-3)
    assert 0.0 <= metrics["coverage_before_detection"] <= metrics["coverage_at_detection"] <= 1.0
    print(f"{case}: {wall:.0f} s wall, metrics {metrics}")


_CAR_PROBE = """
import numpy as np, time
from pydrake.all import RigidTransform
from wimp.planning.planning_scene import PlanningScene
from wimp.planning.car_base_planner import CarBasePlanner
from wimp.perception.inspection import find_inspection_plan
ps = PlanningScene(phone_pose=RigidTransform([0, 0, -10.0]))
planner = CarBasePlanner(ps)
start = np.array([2.8, -1.6, np.pi / 2])   # search pose that sees the phone
target = np.array([2.7, 0.2, 0.466])       # phone top (depth estimate)
assert planner.is_free(start)
t = time.time()
plan = find_inspection_plan(ps, planner, start, target, seed=0)
print("INSPECTION_PLAN", plan is not None, round(time.time() - t, 1))
"""


@pytest.mark.slow
def test_car_inspection_planning_returns_within_time_budget():
    """K-3 (fixed 2026-12-03, formerly a strict xfail): find_inspection_plan
    with CarBasePlanner from (2.8, -1.6, pi/2) to a phone at (2.7, 0.2) ran
    for minutes (> 8 min observed). Cause: RRT-Connect's CONNECT loop never
    ended, because with the incomplete Reeds-Shepp steering a step toward the
    target can leave the robot *farther* from it. CONNECT now stops when a
    step makes no progress, and the car planner has per-query and per-run
    time budgets. Now ~4 s, with a plan."""
    env = dict(os.environ)
    try:
        proc = subprocess.run([sys.executable, "-c", _CAR_PROBE], cwd=REPO_ROOT, env=env,
                              capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail("find_inspection_plan (car planner) did not return within 120 s")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "INSPECTION_PLAN True" in proc.stdout
