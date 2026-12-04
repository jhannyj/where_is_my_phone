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


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: run_trials subprocesses inherit MESHCAT_PORT (7000 in Docker); with "
        "--workers > 1 two concurrent fetch sims bind the same port and the second "
        "dies with 'Meshcat failed to open a websocket port' -> recorded as a failed trial"
    ),
)
def test_concurrent_trials_do_not_share_a_fixed_meshcat_port(tmp_path, monkeypatch):
    """Inside Docker MESHCAT_PORT=7000 is set for every process. Parallel
    workers (default --workers 4) each start Meshcat; two sims on the same
    fixed port crash the second ("Meshcat failed to open a websocket port").
    Passes if run_trials gives each run its own/no fixed port, or if
    scene.start_meshcat tolerates a busy fixed port."""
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

    def fake_run_one(method, condition, trial, seed, phone, steps, timeout_s, log_path):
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
        "--sigmas", "1.0", "--workers", "1", "--output-dir", str(out_dir)])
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
                                  ["--experiment", "blur", "--smoke-levels", "0.3"]])
def test_main_rejects_invalid_arguments(monkeypatch, tmp_path, flag):
    monkeypatch.setattr(sys, "argv", ["run_trials", "--dry-run", "--output-dir",
                                      str(tmp_path / "x"), *flag])
    with pytest.raises(SystemExit):
        rt.main()
