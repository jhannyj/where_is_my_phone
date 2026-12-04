"""The TRIAL_METRICS line contract between the fetch demos and run_trials.

Both fetch scripts must print one line
    TRIAL_METRICS {"success": ..., "time_to_grasp_s": ..., "viewpoints_visited": ...,
                   "phone_detected": ...}
New keys (e.g. fraction of room explored, collision-free lift) may be added:
every check here is a subset check. The end-to-end tests
(test_end_to_end.py, --runslow) check the line in real runs.
"""

import ast
import json
import os

import pytest

from wimp.adding_noise.run_trials import METHOD_MODULES, parse_trial_metrics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED_KEYS = {"success", "time_to_grasp_s", "viewpoints_visited", "phone_detected"}


def _source(module):
    path = os.path.join(REPO_ROOT, *module.split(".")) + ".py"
    with open(path) as f:
        return f.read()


def _metrics_dict_literals(source):
    """Key sets of dict literals that look like the metrics dict."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Dict):
            keys = {k.value for k in node.keys if isinstance(k, ast.Constant)}
            if "time_to_grasp_s" in keys or "phone_detected" in keys:
                out.append(keys)
    return out


@pytest.mark.parametrize("module", sorted(METHOD_MODULES.values()))
def test_fetch_script_prints_required_metric_keys(module):
    source = _source(module)
    assert "TRIAL_METRICS" in source
    dicts = _metrics_dict_literals(source)
    if not dicts:
        pytest.skip("metrics dict not built from a literal; covered end-to-end")
    for keys in dicts:
        assert REQUIRED_KEYS <= keys, f"{module} missing {REQUIRED_KEYS - keys}"


def test_trial_recorder_line_carries_the_contract_on_success_and_failure(capsys):
    """The line both fetch scripts print comes from wimp.trial_log's
    TrialRecorder (the dict literal above only feeds it): it holds the four
    contract keys, typed as run_trials expects, plus every METRIC_KEYS key,
    on a success and on a failure."""
    from wimp import trial_log as tl

    assert tl.REQUIRED_METRIC_KEYS == ("success", "time_to_grasp_s", "viewpoints_visited",
                                       "phone_detected")
    assert set(tl.REQUIRED_METRIC_KEYS) == REQUIRED_KEYS
    assert tl.METRIC_KEYS[:4] == tl.REQUIRED_METRIC_KEYS
    assert len(set(tl.METRIC_KEYS)) == len(tl.METRIC_KEYS)
    ok = tl.TrialRecorder("visual")
    ok.set(success=True, time_to_grasp_s=40.0, viewpoints_visited=3, phone_detected=True)
    ok.finish()
    failed = tl.TrialRecorder("audio_visual")
    try:
        with failed.guard():
            tl.fail("parking", "no parking pose")
    except SystemExit:
        pass
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("TRIAL_METRICS ")]
    assert len(lines) == 2
    good, bad = (parse_trial_metrics(l) for l in lines)
    assert set(good) == set(bad) == set(tl.METRIC_KEYS)
    assert good["success"] is True and isinstance(good["viewpoints_visited"], int)
    assert bad["success"] is False and bad["phone_detected"] is False
    assert bad["failure_stage"] == "parking"


def test_parser_accepts_superset_of_required_keys():
    line = {k: 1 for k in REQUIRED_KEYS} | {"fraction_explored": 0.3, "collision_free": True}
    parsed = parse_trial_metrics("TRIAL_METRICS " + json.dumps(line))
    assert parsed == line


def check_trial_metrics(stdout: str) -> dict:
    """Shared helper for end-to-end tests: exactly one metrics line, with at
    least the required keys and sane types."""
    lines = [l for l in stdout.splitlines() if l.startswith("TRIAL_METRICS ")]
    assert len(lines) == 1, f"expected one TRIAL_METRICS line, got {len(lines)}"
    metrics = parse_trial_metrics(stdout)
    assert REQUIRED_KEYS <= metrics.keys()
    assert isinstance(metrics["success"], bool)
    assert isinstance(metrics["phone_detected"], bool)
    assert isinstance(metrics["viewpoints_visited"], int) and metrics["viewpoints_visited"] >= 1
    assert isinstance(metrics["time_to_grasp_s"], (int, float)) and metrics["time_to_grasp_s"] > 0
    return metrics
