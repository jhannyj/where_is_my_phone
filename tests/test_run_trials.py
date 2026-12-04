"""Experiment runner (wimp/adding_noise/run_trials.py): smoke levels by
default (D-029), the E-9 blur proxies with --experiment blur.

No simulations are launched: subprocess.run is replaced by a fake that
writes canned fetch-demo output to the log file.
"""

import csv
import json
import os
import socket
import subprocess
import sys

import pytest

from wimp.adding_noise import run_trials as rt

REQUIRED_KEYS = {"success", "time_to_grasp_s", "viewpoints_visited", "phone_detected"}


def _metrics_line(**overrides):
    m = {"success": True, "time_to_grasp_s": 40.0, "viewpoints_visited": 3,
         "phone_detected": True}
    m.update(overrides)
    return f"TRIAL_METRICS {json.dumps(m)}\n"


class FakeRun:
    """Stand-in for subprocess.run that writes `output` to the log."""

    def __init__(self, output="", returncode=0, timeout=False):
        self.output, self.returncode, self.timeout = output, returncode, timeout
        self.calls = []

    def __call__(self, command, stdout=None, stderr=None, check=False, timeout=None, **kw):
        self.calls.append(dict(command=command, timeout=timeout, **kw))
        stdout.write(self.output)
        stdout.flush()
        if self.timeout:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, self.returncode)


# --------------------------------------------------------- conditions
def test_build_conditions_order_and_contents():
    conds = rt.build_conditions(["depth", "both"], [1.0, 0.5], kernel_size=5)
    assert [(c.mode, c.sigma) for c in conds] == [
        ("none", 0.0), ("depth", 1.0), ("depth", 0.5), ("both", 1.0), ("both", 0.5)
    ]
    assert all(c.kernel_size == 5 for c in conds)
    no_clear = rt.build_conditions(["color"], [1.5], 3, include_clear=False)
    assert [(c.mode, c.sigma, c.kernel_size) for c in no_clear] == [("color", 1.5, 3)]


def test_default_condition_count_matches_readme():
    conds = rt.build_conditions(list(rt.BLUR_MODES), [0.5, 1.0, 1.5], 5)
    assert len(conds) == 10  # clear + 3 modes x 3 sigmas
    assert len(set(conds)) == 10
    smoke = rt.build_smoke_conditions(rt.DEFAULT_SMOKE_LEVELS)
    assert [c.smoke for c in smoke] == [0.0, 0.3, 0.6, 0.9]   # D-029 default
    assert all(c.smoke == 0.0 for c in conds)                 # blur runs are smoke-free


@pytest.mark.parametrize("modes, sigmas, k", [
    (["color"], [1.0], 4),
    (["color"], [1.0], 0),
    (["color"], [], 5),
    (["color"], [0.0], 5),
    (["color"], [float("nan")], 5),
    (["color"], [-1.0], 5),
    ([], [1.0], 5),
    (["smoke"], [1.0], 5),
    (["none"], [1.0], 5),
])
def test_build_conditions_rejects_bad_inputs(modes, sigmas, k):
    with pytest.raises(ValueError):
        rt.build_conditions(modes, sigmas, k)


def test_method_modules_are_the_two_fetch_demos():
    assert rt.METHOD_MODULES == {
        "visual": "wimp.visual_fetch",
        "audio_visual": "wimp.audio_visual_fetch",
    }


# ------------------------------------------------------ metrics parsing
def test_parse_metrics_uses_last_line_and_allows_extra_keys():
    log = (
        "noise\n" + _metrics_line(success=False)
        + "more\n" + _metrics_line(fraction_explored=0.4, collision_free=True)
    )
    m = rt.parse_trial_metrics(log)
    assert m["success"] is True
    assert m["fraction_explored"] == 0.4
    assert REQUIRED_KEYS <= m.keys()


def test_parse_metrics_missing_key_raises():
    with pytest.raises(ValueError, match="missing"):
        rt.parse_trial_metrics('TRIAL_METRICS {"success": true}\n')


def test_parse_metrics_requires_line_start():
    assert rt.parse_trial_metrics("prefix " + _metrics_line()) is None
    assert rt.parse_trial_metrics("") is None


# --------------------------------------------------------- phone poses
def test_phone_pose_for_seed_is_deterministic_and_on_coffee_table():
    poses = [rt._phone_pose_for_seed(s) for s in range(200)]
    assert rt._phone_pose_for_seed(7) == poses[7]
    assert len(set(poses)) == 200
    for x, y, yaw in poses:
        assert 2.55 <= x <= 3.05
        assert -0.55 <= y <= 0.55
        assert -180.0 <= yaw <= 180.0


# --------------------------------------------------------------- _run_one
def _run(tmp_path, monkeypatch, fake, method="visual", condition=None, trial=1):
    monkeypatch.setattr(rt.subprocess, "run", fake)
    condition = condition or rt.BlurCondition("depth", 1.0, 5)
    log = tmp_path / f"{method}_{trial}.log"
    row = rt._run_one(method, condition, trial, 11, (2.7, 0.2, 135.0), 30, 60.0, log)
    return row, log


def test_run_one_builds_command_and_records_success(tmp_path, monkeypatch):
    fake = FakeRun("planning...\nSUCCESS\n" + _metrics_line(time_to_grasp_s=42.5,
                                                             viewpoints_visited=4))
    row, log = _run(tmp_path, monkeypatch, fake, method="audio_visual")
    cmd = fake.calls[0]["command"]
    assert cmd[:3] == [sys.executable, "-m", "wimp.audio_visual_fetch"]
    joined = " ".join(cmd)
    for frag in ("--steps 30", "--seed 11", "--blur-mode depth", "--blur-sigma 1.0",
                 "--blur-kernel-size 5", "--smoke 0"):
        assert frag in joined
    i = cmd.index("--phone")
    assert [float(v) for v in cmd[i + 1:i + 4]] == [2.7, 0.2, 135.0]
    assert cmd[cmd.index("--html") + 1] == ""  # no replay files during trials
    assert fake.calls[0]["timeout"] == 60.0
    assert row["success"] is True and row["detected"] is True
    assert row["time_to_grasp_s"] == 42.5 and row["viewpoints_visited"] == 4
    assert row["failure_reason"] == "" and row["timed_out"] is False
    assert row["method"] == "audio_visual" and row["blur_mode"] == "depth"
    assert (row["phone_x"], row["phone_y"], row["phone_yaw_deg"]) == (2.7, 0.2, 135.0)
    assert row["log_file"] == str(log) and "SUCCESS" in log.read_text()
    assert row["smoke"] == 0.0


def test_run_one_passes_the_smoke_level(tmp_path, monkeypatch):
    fake = FakeRun(_metrics_line())
    row, _ = _run(tmp_path, monkeypatch, fake,
                  condition=rt.BlurCondition("none", 0.0, 5, smoke=0.6))
    cmd = fake.calls[0]["command"]
    assert cmd[cmd.index("--smoke") + 1] == "0.6"
    assert cmd[cmd.index("--blur-mode") + 1] == "none"
    assert row["smoke"] == 0.6 and row["blur_mode"] == "none"


def test_run_one_failure_reasons(tmp_path, monkeypatch):
    row, _ = _run(tmp_path, monkeypatch, FakeRun(_metrics_line(success=False)))
    assert row["success"] is False
    assert "lift" in row["failure_reason"]

    row, _ = _run(tmp_path, monkeypatch, FakeRun("Traceback\n", returncode=1), trial=2)
    assert row["success"] is False and "status 1" in row["failure_reason"]
    assert row["time_to_grasp_s"] is None and row["viewpoints_visited"] is None

    # Exit status 0 but no metrics line.
    row, _ = _run(tmp_path, monkeypatch, FakeRun("done\n"), trial=3)
    assert row["success"] is False and "without trial metrics" in row["failure_reason"]

    # A metrics line claiming success does not count if the process failed.
    row, _ = _run(tmp_path, monkeypatch, FakeRun(_metrics_line(), returncode=2), trial=4)
    assert row["success"] is False


def test_run_one_timeout_and_detection_fallback(tmp_path, monkeypatch):
    out = "Red-pixel threshold reached; stopping NBV\n"
    row, _ = _run(tmp_path, monkeypatch, FakeRun(out, timeout=True))
    assert row["timed_out"] is True and row["success"] is False
    assert "timeout" in row["failure_reason"]
    assert row["detected"] is True  # inferred from the log without metrics
    row, _ = _run(tmp_path, monkeypatch, FakeRun("searching\n", returncode=1), trial=2)
    assert row["detected"] is False


def test_concurrent_trials_do_not_share_a_fixed_meshcat_port(tmp_path, monkeypatch):
    """K-4 (fixed): inside Docker MESHCAT_PORT=7000 is set for every process.
    Parallel workers (default --workers 4) each used to start Meshcat; two
    sims on the same fixed port crashed the second ("Meshcat failed to open a
    websocket port"). Passes if run_trials gives each run its own/no fixed
    port, or if scene.start_meshcat tolerates a busy fixed port. (Was a
    strict xfail until the runner stripped MESHCAT_PORT and passed
    --no-meshcat.)"""
    pytest.importorskip("pydrake")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    monkeypatch.setenv("MESHCAT_PORT", port)
    fake = FakeRun(_metrics_line())
    _run(tmp_path, monkeypatch, fake, trial=1)
    _run(tmp_path, monkeypatch, fake, trial=2)
    ports = [(c.get("env") if c.get("env") is not None else os.environ).get("MESHCAT_PORT")
             for c in fake.calls]
    runner_ok = ports[0] is None or ports[0] != ports[1]
    if runner_ok:
        return
    from wimp import scene

    monkeypatch.setenv("MESHCAT_HOST", "localhost")
    first = scene.start_meshcat()
    try:
        second = scene.start_meshcat()
    except RuntimeError as err:
        pytest.fail(f"two runs share MESHCAT_PORT={port} and the second crashes: {err}")
    assert first.port() != second.port()


# --------------------------------------------------------------- summary
def _row(method="visual", mode="none", sigma=0.0, success=True, detected=True, t=10.0,
         wall=100.0, trial=1):
    return {"method": method, "blur_mode": mode, "sigma": sigma, "kernel_size": 5,
            "trial": trial, "success": success, "detected": detected,
            "time_to_grasp_s": t, "wall_time_s": wall}


def test_write_summary_aggregates_per_method_and_condition(tmp_path):
    rows = [
        _row(success=True, t=10.0, wall=100.0),
        _row(success=False, detected=True, t=99.0, wall=200.0, trial=2),
        _row(success=True, t=20.0, wall=300.0, trial=3),
        _row(method="audio_visual", success=False, detected=False, t=None, wall=50.0),
        _row(mode="depth", sigma=1.0, success=True, t=None, wall=10.0),
    ]
    path = tmp_path / "summary.csv"
    rt._write_summary(rows, path)
    with path.open() as f:
        out = {(r["method"], r["blur_mode"], r["sigma"]): r for r in csv.DictReader(f)}
    assert len(out) == 3
    v = out[("visual", "none", "0.0")]
    assert int(v["trials"]) == 3 and int(v["successes"]) == 2 and int(v["detections"]) == 3
    assert float(v["success_rate"]) == pytest.approx(2 / 3)
    # Mean time-to-grasp over successful trials only (failed 99 s excluded).
    assert float(v["mean_time_to_grasp_s_successes"]) == pytest.approx(15.0)
    assert float(v["mean_wall_time_s"]) == pytest.approx(200.0)
    av = out[("audio_visual", "none", "0.0")]
    assert float(av["success_rate"]) == 0.0 and av["mean_time_to_grasp_s_successes"] == ""
    d = out[("visual", "depth", "1.0")]
    assert d["mean_time_to_grasp_s_successes"] == ""  # success but no time


def test_main_dry_run_lists_conditions_without_writing(tmp_path, monkeypatch, capsys):
    out_dir = tmp_path / "exp"
    # Default (D-029): the four smoke levels.
    monkeypatch.setattr(sys, "argv", ["run_trials", "--dry-run", "--trials", "2",
                                      "--output-dir", str(out_dir)])
    rt.main()
    text = capsys.readouterr().out
    assert "2 paired trials x 2 methods x 4 conditions = 16 runs" in text
    for level in ("0", "0.3", "0.6", "0.9"):
        assert f"smoke={level} blur  none" in text
    # E-9 side experiment: clear + 3 modes x 3 sigmas, as before.
    monkeypatch.setattr(sys, "argv", ["run_trials", "--dry-run", "--trials", "2",
                                      "--experiment", "blur", "--output-dir", str(out_dir)])
    rt.main()
    text = capsys.readouterr().out
    assert "2 paired trials x 2 methods x 10 conditions = 40 runs" in text
    assert not out_dir.exists()


def test_main_runs_paired_trials_and_writes_csvs(tmp_path, monkeypatch):
    calls = []

    def fake_run_one(method, condition, trial, seed, phone, steps, timeout_s, log_path,
                     options=None):
        calls.append((method, condition, trial, seed, phone))
        ok = method == "visual"
        return {"method": method, "blur_mode": condition.mode, "sigma": condition.sigma,
                "kernel_size": condition.kernel_size, "trial": trial, "seed": seed,
                "phone_x": phone[0], "phone_y": phone[1], "phone_yaw_deg": phone[2],
                "detected": True, "success": ok, "time_to_grasp_s": 30.0 if ok else None,
                "viewpoints_visited": 2, "wall_time_s": 1.0, "return_code": 0,
                "timed_out": False, "failure_reason": "", "log_file": str(log_path)}

    monkeypatch.setattr(rt, "_run_one", fake_run_one)
    out_dir = tmp_path / "exp"
    monkeypatch.setattr(sys, "argv", [
        "run_trials", "--trials", "2", "--seed", "5", "--experiment", "blur", "--modes", "color",
        "--sigmas", "1.0", "--layout", "reference", "--surface", "coffee_table",
        "--workers", "1", "--output-dir", str(out_dir)])
    rt.main()
    # 2 conditions (clear + color) x 2 trials x 2 methods.
    assert len(calls) == 8
    # Paired design: same seed and phone pose for both methods and all
    # conditions at a given trial index.
    by_trial = {}
    for method, cond, trial, seed, phone in calls:
        by_trial.setdefault(trial, set()).add((seed, phone))
    assert all(len(v) == 1 for v in by_trial.values())
    assert {next(iter(v))[0] for v in by_trial.values()} == {5, 6}
    with (out_dir / "trials.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 8
    with (out_dir / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 4
    rates = {(r["method"], r["blur_mode"]): float(r["success_rate"]) for r in summary}
    assert rates[("visual", "none")] == 1.0 and rates[("audio_visual", "color")] == 0.0
    # Refuses to overwrite an existing experiment.
    with pytest.raises(SystemExit):
        rt.main()


@pytest.mark.parametrize("flag", [["--trials", "0"], ["--timeout-s", "0"], ["--workers", "0"],
                                  ["--experiment", "blur", "--kernel-size", "4"],
                                  ["--kernel-size", "5"],          # blur option without --experiment blur
                                  ["--smoke-levels", "1.5"],
                                  ["--smoke-levels", "0.3", "0.3"],
                                  ["--furniture-count", "2"], ["--aisle-width", "nan"],
                                  ["--layout", "reference", "--furniture-count", "9"],
                                  ["--layout", "random", "--surface", "coffee_table"],
                                  ["--experiment", "blur", "--smoke-levels", "0.3"]])
def test_main_rejects_invalid_arguments(monkeypatch, tmp_path, flag):
    monkeypatch.setattr(sys, "argv", ["run_trials", "--dry-run", "--output-dir",
                                      str(tmp_path / "x"), *flag])
    with pytest.raises(SystemExit):
        rt.main()


# ------------------------------------------- trial logging (D-025/026/032)
def _full_output(**metric_overrides):
    """Canned fetch output with SEARCH_STATS, two BASE_MOTION lines and a
    failed run's TRIAL_METRICS (search did not detect the phone)."""
    stats = {"looks": 60, "failed_plans": 3, "capped_steps": 0, "partial_sightings": 2,
             "steps_limit": 60, "detected": False, "stop_reason": "step limit",
             "turns_before_look": 4, "turns_blocked": 1, "turn_yaw_rad": 2.5,
             "detection_look": None, "detection_time_s": None, "search_time_s": 410.0}
    motion = {"duration": 410.0, "max_w": 0.8, "max_v": 0.5, "t_max_w": 3.0,
              "max_jump_yaw": 0.008, "max_jump_xy": 0.005, "yaw_turned": 30.0,
              "distance": 60.0, "ok": True}
    m = {"success": False, "time_to_grasp_s": None, "viewpoints_visited": 60,
         "phone_detected": False, "failure_stage": "not_detected",
         "failure_reason": "Visual search did not detect the phone (60 looks).",
         "coverage_before_detection": 0.42, "collision_free": None, "looks": 60,
         "start_x": 1.0, "start_y": -2.0, "start_yaw_deg": 30.0, "threshold_px": 77}
    m.update(metric_overrides)
    return ("Step  0 (look) : ...\n"
            f"SEARCH_STATS {json.dumps(stats)}\n"
            f"BASE_MOTION {json.dumps({'phase': 'search', **motion})}\n"
            f"BASE_MOTION {json.dumps({'phase': 'all', **motion, 'ok': False})}\n"
            f"TRIAL_METRICS {json.dumps(m)}\n")


def test_trial_columns_hold_every_metric_and_stat_once():
    from wimp.trial_log import BASE_MOTION_KEYS, METRIC_KEYS, SEARCH_STATS_KEYS

    cols = rt.TRIAL_COLUMNS
    assert len(cols) == len(set(cols))
    assert set(METRIC_KEYS) <= set(cols)
    assert {f"search_{k}" for k in SEARCH_STATS_KEYS} <= set(cols)
    assert {f"motion_{p}_{k}" for p in ("search", "all") for k in BASE_MOTION_KEYS} <= set(cols)


def test_run_one_records_search_stats_base_motion_and_failure_from_metrics(
        tmp_path, monkeypatch):
    row, _ = _run(tmp_path, monkeypatch, FakeRun(_full_output(), returncode=1))
    assert set(row) <= set(rt.TRIAL_COLUMNS)
    assert row["success"] is False and row["detected"] is False
    # failure_reason / failure_stage come from the script's metrics when present.
    assert row["failure_stage"] == "not_detected"
    assert "did not detect" in row["failure_reason"]
    assert row["coverage_before_detection"] == 0.42 and row["threshold_px"] == 77
    assert row["search_looks"] == 60 and row["search_stop_reason"] == "step limit"
    assert row["search_turns_before_look"] == 4
    assert row["motion_search_yaw_turned"] == 30.0 and row["motion_search_ok"] is True
    assert row["motion_all_ok"] is False
    assert row["viewpoints_visited"] == 60


def test_run_one_failure_stage_for_crash_timeout_and_no_metrics(tmp_path, monkeypatch):
    row, _ = _run(tmp_path, monkeypatch, FakeRun("Traceback\n", returncode=1))
    assert row["failure_stage"] == "crash"
    row, _ = _run(tmp_path, monkeypatch, FakeRun("done\n"), trial=2)
    assert row["failure_stage"] == "no_metrics"
    row, _ = _run(tmp_path, monkeypatch, FakeRun(_full_output(), timeout=True), trial=3)
    assert row["failure_stage"] == "timeout" and "timeout" in row["failure_reason"]


def test_run_one_passes_trial_flags_and_never_a_meshcat_port(tmp_path, monkeypatch):
    """K-4: no run gets MESHCAT_PORT, every run is told not to open Meshcat,
    and every run writes its own raw trial log."""
    monkeypatch.setenv("MESHCAT_PORT", "7000")
    fake = FakeRun(_metrics_line())
    monkeypatch.setattr(rt.subprocess, "run", fake)
    cond = rt.BlurCondition("none", 0.0, 5, smoke=0.3)
    raw = [tmp_path / "raw" / "a.json", tmp_path / "raw" / "b.json"]
    rt._run_one("visual", cond, 1, 3, (2.7, 0.2, 10.0), 60, 60.0, tmp_path / "a.log",
                rt.RunOptions(raw_log=raw[0]))
    rt._run_one("audio_visual", cond, 1, 3, (2.7, 0.2, 10.0), 60, 60.0, tmp_path / "b.log",
                rt.RunOptions(random_start=False, raw_log=raw[1], arrays=False,
                              camera_dir=tmp_path / "cam"))
    for call in fake.calls:
        assert "MESHCAT_PORT" not in call["env"]
        assert "--no-meshcat" in call["command"]
    a, b = (c["command"] for c in fake.calls)
    assert a[a.index("--trial-log") + 1] == str(raw[0])
    assert b[b.index("--trial-log") + 1] == str(raw[1])
    assert "--random-start" in a and "--random-start" not in b
    assert "--no-arrays" in b and "--no-arrays" not in a
    assert b[b.index("--camera-dir") + 1] == str(tmp_path / "cam")
    assert "--camera-dir" not in a
    assert os.environ["MESHCAT_PORT"] == "7000"  # the runner's own environment is untouched


def test_run_one_gives_every_run_a_soft_time_limit_below_the_hard_timeout(
        tmp_path, monkeypatch):
    """Each run gets --time-limit-s (60 s before --timeout-s, at least 80 %
    of it), so a slow run stops itself and still prints TRIAL_METRICS and
    writes its raw log; such a run counts as a timeout."""
    assert rt.soft_time_limit(1200) == 1140 and rt.soft_time_limit(100) == 80
    fake = FakeRun(_full_output(failure_stage="timeout", collision_free=None,
                                failure_reason="wall-clock limit of 48 s reached"))
    row, _ = _run(tmp_path, monkeypatch, fake)          # hard timeout 60 s
    cmd = fake.calls[0]["command"]
    assert cmd[cmd.index("--time-limit-s") + 1] == "48"
    assert fake.calls[0]["timeout"] == 60.0
    assert row["failure_stage"] == "timeout" and row["timed_out"] is True
    assert "wall-clock limit" in row["failure_reason"] and row["success"] is False
    assert row["coverage_before_detection"] == 0.42      # the metrics are kept
    assert row["trial_metrics_lines"] == 1


def test_run_one_counts_trial_metrics_lines(tmp_path, monkeypatch):
    """Every run must print exactly one TRIAL_METRICS line; the row records
    how many it printed (the manifest counts the runs with exactly one)."""
    row, _ = _run(tmp_path, monkeypatch, FakeRun(_metrics_line()))
    assert row["trial_metrics_lines"] == 1
    row, _ = _run(tmp_path, monkeypatch, FakeRun(_metrics_line() + _metrics_line()), trial=2)
    assert row["trial_metrics_lines"] == 2
    row, _ = _run(tmp_path, monkeypatch, FakeRun("Traceback\n", returncode=1), trial=3)
    assert row["trial_metrics_lines"] == 0


def test_run_environment_drops_only_meshcat_port():
    env = rt.run_environment({"MESHCAT_PORT": "7000", "MESHCAT_HOST": "*", "PATH": "/bin"})
    assert env == {"MESHCAT_HOST": "*", "PATH": "/bin"}


def test_check_pairing_detects_unpaired_starts_phones_and_thresholds():
    def row(method, seed=1, smoke=0.0, **kw):
        r = {"method": method, "seed": seed, "smoke": smoke, "blur_mode": "none", "sigma": 0.0,
             "start_x": 1.0, "start_y": 2.0, "start_yaw_deg": 30.0, "phone_x": 2.8,
             "phone_y": 0.1, "phone_yaw_deg": 5.0, "threshold_px": 60}
        r.update(kw)
        return r

    paired = [row("visual"), row("audio_visual"), row("visual", smoke=0.3),
              row("audio_visual", smoke=0.3), row("visual", seed=2, start_x=-1.0)]
    assert rt.check_pairing(paired) == []
    # Rows without logged values (crashed runs) are skipped.
    assert rt.check_pairing(paired + [row("audio_visual", seed=2, start_x=None)]) == []
    problems = rt.check_pairing([row("visual"), row("audio_visual", threshold_px=61)])
    assert len(problems) == 1 and "threshold_px" in problems[0]
    problems = rt.check_pairing([row("visual"), row("visual", smoke=0.6, start_y=0.0)])
    assert len(problems) == 1 and "start pose differs across conditions" in problems[0]
    problems = rt.check_pairing([row("visual", layout_id="random-1", phone_z=0.0085),
                                 row("audio_visual", smoke=0.6,
                                     layout_id="random-2", phone_z=0.4585)])
    assert any("layout_id differs across conditions" in problem for problem in problems)
    assert any("phone_z differs across conditions" in problem for problem in problems)


def test_random_layout_commands_use_seeded_phone_placement(tmp_path):
    condition = rt.build_smoke_conditions([0.3])[0]
    for method in rt.METHOD_MODULES:
        options = rt.RunOptions(layout="random", surface="floor",
                                layout_config=rt.LayoutConfig(furniture_count=9, aisle_width=1.0))
        cmd = rt.build_command(method, condition, 5, None, 60, options, tmp_path / "run.json")
        assert cmd[cmd.index("--seed") + 1] == "5"
        assert cmd[cmd.index("--layout") + 1] == "random"
        assert cmd[cmd.index("--surface") + 1] == "floor"
        assert cmd[cmd.index("--furniture-count") + 1] == "9"
        assert cmd[cmd.index("--aisle-width") + 1] == "1.0"
        assert "--phone" not in cmd and "--random-start" in cmd


def test_default_commands_sample_the_phone_in_the_reference_room(tmp_path):
    """D-034: the default batch is the reference room, with the fetch script
    sampling the phone per seed over every reachable surface; D-033 is on
    unless --no-approach."""
    condition = rt.build_smoke_conditions([0.6])[0]
    for method in rt.METHOD_MODULES:
        cmd = rt.build_command(method, condition, 7, None, 60,
                               rt.RunOptions(surface="any"), tmp_path / "run.json")
        assert "--layout" not in cmd and "--phone" not in cmd
        assert "--random-phone" in cmd and cmd[cmd.index("--surface") + 1] == "any"
        assert "--no-approach" not in cmd
        cmd = rt.build_command(method, condition, 7, None, 60,
                               rt.RunOptions(surface="floor", approach=False),
                               tmp_path / "run.json")
        assert cmd[cmd.index("--surface") + 1] == "floor" and "--no-approach" in cmd
        # --surface coffee_table: the old paired coffee-table pose, no sampling.
        cmd = rt.build_command(method, condition, 7, (0.1, 0.2, 30.0), 60,
                               rt.RunOptions(), tmp_path / "run.json")
        assert "--random-phone" not in cmd and "--surface" not in cmd and "--phone" in cmd


def test_summary_by_surface_and_approach_columns(tmp_path):
    rows = []
    for surface, via, n_app, ok in (("floor", "approach", 2, True),
                                    ("floor", "search_threshold", 0, True),
                                    ("furniture", "search_threshold", 1, False)):
        rows.append({"method": "visual", "smoke": 0.6, "blur_mode": "none", "sigma": 0.0,
                     "kernel_size": 0, "phone_surface": surface, "detected": True,
                     "success": ok, "detected_via": via, "n_approaches": n_app,
                     "approach_successes": int(via == "approach"),
                     "approach_plan_failures": 0, "t_approaches_s": 10.0 * n_app})
    rt._write_summary(rows, tmp_path / "summary.csv")
    rt._write_summary(rows, tmp_path / "by_surface.csv", by_surface=True)
    with (tmp_path / "summary.csv").open() as f:
        (overall,) = list(csv.DictReader(f))
    assert overall["detections_via_approach"] == "1" and overall["approaches"] == "3"
    assert overall["approach_successes"] == "1" and float(overall["mean_approaches"]) == 1.0
    with (tmp_path / "by_surface.csv").open() as f:
        by_surface = {r["phone_surface"]: r for r in csv.DictReader(f)}
    assert set(by_surface) == {"floor", "furniture"}
    assert float(by_surface["floor"]["success_rate"]) == 1.0
    assert float(by_surface["furniture"]["success_rate"]) == 0.0
    assert by_surface["floor"]["approaches"] == "2"


def test_random_pose_fields_survive_csv_projection(tmp_path, monkeypatch):
    condition = rt.build_smoke_conditions([0.3])[0]
    logged_pose = {"phone_x": 0.52, "phone_y": -3.13, "phone_z": 0.0085, "phone_yaw_deg": 42}

    def fake_run(cmd, stdout, **kw):
        stdout.write(_full_output(**logged_pose))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rt.subprocess, "run", fake_run)
    row = rt._run_one("visual", condition, 1, 5, None, 60, 5, tmp_path / "run.log",
                      rt.RunOptions(layout="random"))
    assert {key: row[key] for key in logged_pose} == logged_pose


def test_default_step_limit_matches_the_search_loop():
    """D-032.1: run_trials and both fetch scripts default to 60 looks."""
    pytest.importorskip("pydrake")
    from wimp import search_loop

    assert rt.DEFAULT_STEPS == search_loop.DEFAULT_SEARCH_STEPS == 60


def test_main_writes_batch_folder_with_manifest_raw_logs_and_failures(tmp_path, monkeypatch):
    seen = []

    def fake_run_one(method, condition, trial, seed, phone, steps, timeout_s, log_path,
                     options=None):
        seen.append((method, seed, steps, options, log_path))
        options.raw_log.write_text(json.dumps({"schema": "wimp-trial-log/1"}))
        ok = method == "visual"
        return {"method": method, "smoke": condition.smoke, "blur_mode": condition.mode,
                "sigma": condition.sigma, "kernel_size": condition.kernel_size,
                "trial": trial, "seed": seed, "detected": ok, "phone_detected": ok,
                "success": ok, "failure_stage": "" if ok else "exception",
                "looks": 3 if ok else None,
                "start_x": float(seed), "start_y": 0.0, "start_yaw_deg": 0.0,
                "threshold_px": 50, "raw_log": str(options.raw_log),
                "raw_log_ok": options.raw_log.exists(), "wall_time_s": 1.0}

    monkeypatch.setattr(rt, "_run_one", fake_run_one)
    out_dir = tmp_path / "batch"
    monkeypatch.setattr(sys, "argv", ["run_trials", "--trials", "2", "--smoke-levels", "0",
                                      "0.6", "--workers", "1", "--output-dir", str(out_dir)])
    rt.main()
    assert len(seen) == 8
    # Defaults: 60 looks, paired random starts, arrays on, no filmstrips, the
    # reference room with the phone sampled over all its reachable surfaces
    # (D-034), and the D-033 approach on.
    assert {s[2] for s in seen} == {60}
    assert all(s[3].random_start and s[3].arrays and s[3].camera_dir is None for s in seen)
    assert all(s[3].layout == "reference" and s[3].surface == "any"
               and s[3].layout_config is None and s[3].approach for s in seen)
    # Every run has its own log and raw log in the batch folder.
    assert len({s[3].raw_log for s in seen}) == len({s[4] for s in seen}) == 8
    assert all(s[3].raw_log.parent == out_dir / "raw" for s in seen)
    assert all(s[4].parent == out_dir / "logs" for s in seen)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    for key in ("git_commit", "git_dirty_files", "args", "calibration_sha256", "created",
                "finished", "seeds", "conditions", "csv_columns"):
        assert key in manifest
    assert manifest["seeds"] == [0, 1] and manifest["runs_completed"] == 8
    assert all(v == rt.reference_record() for v in manifest["layouts"].values())
    assert manifest["rows_with_metrics"] == manifest["raw_logs_ok"] == 8
    assert "runs_with_one_metrics_line" in manifest
    assert manifest["pairing_ok"] is True
    assert manifest["pairing_rows_with_identity"] == 0  # canned rows omit some identity fields
    with (out_dir / "trials.csv").open() as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == rt.TRIAL_COLUMNS
        assert len(list(reader)) == 8
    with (out_dir / "failures.csv").open() as f:
        failures = {(r["method"], r["smoke"], r["outcome"]): int(r["count"])
                    for r in csv.DictReader(f)}
    assert failures[("visual", "0.0", "success")] == 2
    assert failures[("audio_visual", "0.6", "exception")] == 2
    with (out_dir / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 4
    for row in summary:
        assert row["mean_looks"] == ("3.0" if row["method"] == "visual" else "")


def test_main_fixed_start_and_filmstrip_flags(tmp_path, monkeypatch):
    seen = []

    def fake_run_one(method, condition, trial, seed, phone, steps, timeout_s, log_path,
                     options=None):
        seen.append(options)
        return {"method": method, "smoke": condition.smoke, "blur_mode": condition.mode,
                "sigma": condition.sigma, "kernel_size": condition.kernel_size,
                "trial": trial, "seed": seed, "detected": False, "success": False,
                "raw_log": str(options.raw_log)}

    monkeypatch.setattr(rt, "_run_one", fake_run_one)
    out_dir = tmp_path / "batch"
    monkeypatch.setattr(sys, "argv", [
        "run_trials", "--trials", "1", "--smoke-levels", "0", "--methods", "visual",
        "--fixed-start", "--no-arrays", "--filmstrips", "--steps", "7", "--workers", "1",
        "--layout", "random", "--furniture-count", "9", "--aisle-width", "1.0",
        "--no-approach",
        "--output-dir", str(out_dir)])
    rt.main()
    (opt,) = seen
    assert not opt.random_start and not opt.arrays and not opt.approach
    assert opt.camera_dir == out_dir / "camera" / opt.run_id
    assert opt.layout_config == rt.LayoutConfig(furniture_count=9, aisle_width=1.0)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["layouts"]["0"] == rt.random_layout(0, opt.layout_config).record()
