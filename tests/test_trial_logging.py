"""Trial evaluation and logging (wimp/trial_log.py, wimp/fetch_trial.py,
wimp/sim.ContactMonitor): the D-025 explored metrics on synthetic beliefs,
the D-026 contact classification and monitor (short real simulations), the
D-032.4 random start poses, the D-032.2 turn in place, TRIAL_METRICS on
every exit path and the raw-log schema.

The fetch pipelines' use of all this is tested in test_search_pipelines.py
(fake world) and test_end_to_end.py (real runs, --runslow).
"""

import importlib.util
import json
import signal
import time
import types

import numpy as np
import pytest

from wimp import trial_log as tl


# ------------------------------------------------------------ helpers
def p_range_2m(d):
    """Synthetic detection model: 1 at 0 m, 0.5 at 2 m, 0 from 4 m."""
    return np.clip(1.0 - np.asarray(d, float) / 4.0, 0.0, 1.0)


class FakeView:
    def __init__(self, red_pixels, found, cam=(0.0, 0.0, 1.0)):
        self.red_pixels, self.found = red_pixels, found
        self.X_WC = types.SimpleNamespace(translation=lambda: np.asarray(cam, float))


def _look(rec, look, rng_m, observed, b_before, b_after, n=0, found=False, threshold=50):
    rec.on_look(look=look, step=look - 1, t_sim=2.0 * look, pose=np.array([0.0, 0.0, 0.0]),
                view_index=look, view_pose=np.array([0.0, 0.0, 0.0]), chance=0.1,
                failed_views=[], turn_rad=0.0, turn_status="facing",
                view=FakeView(n, found), threshold=threshold, rng_m=np.asarray(rng_m, float),
                observed=np.asarray(observed, bool), belief_before=b_before,
                belief_after=b_after, update_info={"mass_observed_before": 0.1,
                                                   "mass_observed_after": 0.05},
                search_map=None)


def _search_result(looks, detection_look=None, detection_time=None):
    stats = {"looks": looks, "failed_plans": 1, "capped_steps": 0, "partial_sightings": 0,
             "steps_limit": 60, "detected": detection_look is not None,
             "stop_reason": "detected" if detection_look else "step limit",
             "turns_before_look": 0, "turns_blocked": 0, "turn_yaw_rad": 0.0,
             "detection_look": detection_look, "detection_time_s": detection_time,
             "search_time_s": 2.0 * looks}
    return types.SimpleNamespace(stats=lambda: stats)


CELLS = np.array([[float(i), 0.0, 0.0] for i in range(10)])


# ------------------------------------------------- D-025 definitions
def test_coverage_counts_observed_cells_within_the_calibrated_range():
    cov = tl.CoverageTracker(10, p_range_2m)
    inf = np.inf
    # Cells 0-1 near (covered), 2 at exactly 2 m (p = 0.5: covered), 3 at 3 m
    # (observed, p = 0.25 < 0.5: not covered), 4 in range but not observed
    # (depth did not reach it), 5 observed but outside the frustum (inf).
    rng = np.array([1.0, 0.5, 2.0, 3.0, 1.0, inf, inf, inf, inf, inf])
    observed = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0], bool)
    out = cov.add(rng, observed)
    assert out["n_observed"] == 4 and out["n_covered_new"] == 3
    assert out["coverage"] == pytest.approx(0.3)
    # Soft coverage: expected share detected = mean of p over observed cells.
    assert out["coverage_soft"] == pytest.approx((0.75 + 0.875 + 0.5 + 0.25) / 10, abs=1e-6)
    # A second look over the same cells adds nothing to the hard coverage but
    # raises the soft one (1 - (1-p)^2).
    out = cov.add(rng, observed)
    assert out["n_covered_new"] == 0 and out["coverage"] == pytest.approx(0.3)
    expected = np.mean(1 - (1 - np.array([0.75, 0.875, 0.5, 0.25] + [0] * 6)) ** 2)
    assert out["coverage_soft"] == pytest.approx(expected, abs=1e-6)


def test_belief_weighted_coverage_uses_the_first_looks_prior():
    cov = tl.CoverageTracker(4, p_range_2m)
    b0 = np.array([0.7, 0.1, 0.1, 0.1])
    cov.set_prior(b0)
    cov.set_prior(np.full(4, 0.25))         # later beliefs do not replace b0
    out = cov.add(np.array([1.0, np.inf, np.inf, np.inf]), np.array([1, 0, 0, 0], bool))
    assert out["coverage"] == pytest.approx(0.25)
    assert out["coverage_belief_weighted"] == pytest.approx(0.7)


def test_belief_stats_on_a_synthetic_belief():
    b = np.full(10, 0.1)
    st = tl.belief_stats(b, CELLS, phone_xyz=[3.05, 0.0, 0.0])
    assert st["entropy"] == pytest.approx(np.log(10), abs=1e-5)
    assert st["max"] == pytest.approx(0.1) and st["at_phone"] == pytest.approx(0.1)
    b = np.zeros(10)
    b[7], b[3] = 0.6, 0.4
    st = tl.belief_stats(b, CELLS, phone_xyz=[3.05, 0.0, 0.0])
    assert st["at_phone"] == pytest.approx(0.4)          # nearest cell is 3
    assert st["near_phone"] == pytest.approx(0.4)        # within 0.25 m on its surface
    assert st["map_error_m"] == pytest.approx(3.95)      # argmax cell 7 vs phone at 3.05
    assert tl.belief_stats(b, CELLS, None)["at_phone"] is None


def _two_looks_then_detection(rec):
    u = np.full(10, 0.1)
    rec.begin_search(CELLS, [9.0, 0.0, 0.0], p_range_2m)
    inf = np.inf
    _look(rec, 1, [1, 1, inf, inf, inf, inf, inf, inf, inf, inf], [1, 1] + [0] * 8, u, u)
    _look(rec, 2, [inf, inf, 1, 1, inf, inf, inf, inf, inf, inf], [0, 0, 1, 1] + [0] * 6, u, u)
    _look(rec, 3, [inf] * 8 + [1, 1], [0] * 8 + [1, 1], u, u, n=90, found=True)


def test_coverage_before_detection_excludes_the_detecting_look(capsys):
    rec = tl.TrialRecorder("visual")
    _two_looks_then_detection(rec)
    rec.end_search(_search_result(3, detection_look=3, detection_time=6.0), np.full(10, 0.1))
    m = rec.metrics
    assert m["detection_look"] == 3 and m["detection_time_s"] == 6.0
    assert m["coverage_before_detection"] == pytest.approx(0.4)   # looks 1-2
    assert m["coverage_at_detection"] == pytest.approx(0.6)       # looks 1-3
    assert m["detection_red_pixels"] == 90
    assert m["looks"] == m["viewpoints_visited"] == 3 and m["phone_detected"] is True
    assert [r["coverage"] for r in rec.looks] == pytest.approx([0.2, 0.4, 0.6])
    assert [r["phone_cell_covered"] for r in rec.looks] == [False, False, True]


def test_coverage_without_detection_counts_every_look():
    rec = tl.TrialRecorder("visual")
    _two_looks_then_detection(rec)
    rec.end_search(_search_result(3), np.full(10, 0.1))
    assert rec.metrics["detection_look"] is None
    assert rec.metrics["coverage_before_detection"] == pytest.approx(0.6)
    assert rec.metrics["coverage_at_detection"] == pytest.approx(0.6)


def test_detection_at_the_first_look_has_zero_coverage_before():
    rec = tl.TrialRecorder("audio_visual")
    rec.begin_search(CELLS, None, p_range_2m)
    u = np.full(10, 0.1)
    _look(rec, 1, [1.0] * 10, [1] * 10, u, u, n=99, found=True)
    rec.end_search(_search_result(1, detection_look=1, detection_time=3.0), u)
    assert rec.metrics["coverage_before_detection"] == 0.0
    assert rec.metrics["coverage_at_detection"] == 1.0


# ------------------------------------------- TRIAL_METRICS on every path
def _metric_lines(out):
    return [json.loads(l[len("TRIAL_METRICS "):]) for l in out.splitlines()
            if l.startswith("TRIAL_METRICS ")]


def test_guard_prints_metrics_once_on_a_trial_failure(capsys):
    rec = tl.TrialRecorder("visual")
    with pytest.raises(SystemExit) as exc:
        with rec.guard():
            tl.fail("parking", "No reachable parking pose found")
    assert str(exc.value) == "No reachable parking pose found"   # message unchanged
    (m,) = _metric_lines(capsys.readouterr().out)
    assert m["failure_stage"] == "parking" and m["success"] is False
    assert m["failure_reason"] == "No reachable parking pose found"
    assert set(tl.REQUIRED_METRIC_KEYS) <= set(m) and m["wall_time_s"] is not None


def test_guard_prints_metrics_on_an_exception_and_logs_the_traceback(capsys, tmp_path):
    rec = tl.TrialRecorder("visual", trial_log=str(tmp_path / "t.json"))
    with pytest.raises(ZeroDivisionError):
        with rec.guard():
            1 / 0
    (m,) = _metric_lines(capsys.readouterr().out)
    assert m["failure_stage"] == "exception" and "ZeroDivisionError" in m["failure_reason"]
    raw = json.loads((tmp_path / "t.json").read_text())
    assert "ZeroDivisionError" in raw["traceback"] and raw["metrics"] == m


def test_guard_prints_once_on_success(capsys):
    rec = tl.TrialRecorder("audio_visual")
    with rec.guard():
        rec.set(success=True, time_to_grasp_s=30.0, viewpoints_visited=2, phone_detected=True)
        rec.finish()
    (m,) = _metric_lines(capsys.readouterr().out)
    assert m["success"] is True and m["failure_stage"] == "" and m["failure_reason"] == ""


def test_finish_names_collision_and_not_lifted_failures(capsys):
    rec = tl.TrialRecorder("visual")
    rec.set(success=False, success_lift_only=True, collision_free=False,
            first_collision_pair="mobile_base::base_link vs living_room::coffee_table")
    rec.finish()
    rec2 = tl.TrialRecorder("visual")
    rec2.set(success=False, success_lift_only=False, collision_free=True)
    rec2.finish()
    m1, m2 = _metric_lines(capsys.readouterr().out)
    assert m1["failure_stage"] == "collision" and "coffee_table" in m1["failure_reason"]
    assert m2["failure_stage"] == "not_lifted" and "lift" in m2["failure_reason"]


def test_guard_time_limit_stops_the_run_with_a_timeout_line_and_raw_log(capsys, tmp_path):
    """A run that exceeds --time-limit-s stops itself with failure_stage
    "timeout", still prints exactly one TRIAL_METRICS line and writes its raw
    log; the alarm is disarmed and the old SIGALRM handler restored after."""
    old = signal.getsignal(signal.SIGALRM)
    rec = tl.TrialRecorder("visual", trial_log=str(tmp_path / "t.json"))
    t0 = time.time()
    with pytest.raises(SystemExit):
        with rec.guard(time_limit_s=0.2):
            while time.time() - t0 < 10.0:     # a stuck run
                time.sleep(0.01)
    assert time.time() - t0 < 5.0
    (m,) = _metric_lines(capsys.readouterr().out)
    assert m["failure_stage"] == "timeout" and "0.2 s" in m["failure_reason"]
    assert m["success"] is False
    assert json.loads((tmp_path / "t.json").read_text())["metrics"] == m
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert signal.getsignal(signal.SIGALRM) == old


def test_guard_time_limit_never_fires_after_the_metrics_line(capsys):
    """Once TRIAL_METRICS is printed (e.g. a success, then the replay is
    saved) the time limit no longer interrupts the run."""
    rec = tl.TrialRecorder("visual")
    with rec.guard(time_limit_s=0.1):
        rec.set(success=True, time_to_grasp_s=1.0, viewpoints_visited=1, phone_detected=True)
        rec.finish()
        time.sleep(0.3)
    (m,) = _metric_lines(capsys.readouterr().out)
    assert m["success"] is True and m["failure_stage"] == ""


def test_every_failure_stage_code_is_documented():
    """Every fail(stage, ...) in the fetch pipelines uses a code listed in
    FAILURE_STAGES (the README documents the same list)."""
    import ast
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    used = set()
    for name in ("visual_fetch.py", "audio_visual_fetch.py", "fetch_trial.py"):
        tree = ast.parse(open(os.path.join(root, "wimp", name)).read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "fail"
                    and node.args and isinstance(node.args[0], ast.Constant)):
                used.add(node.args[0].value)
    assert used and used <= set(tl.FAILURE_STAGES), used - set(tl.FAILURE_STAGES)
    readme = open(os.path.join(root, "README.md")).read()
    for stage in tl.FAILURE_STAGES:
        assert f"`{stage}`" in readme, stage


def test_set_rejects_unknown_keys_and_converts_numpy():
    rec = tl.TrialRecorder("visual")
    with pytest.raises(KeyError):
        rec.set(fraction_explored=0.3)
    rec.set(lifted=np.bool_(True), looks=np.int64(3), lift_cm=np.float32(12.5))
    json.dumps(rec.metrics)   # JSON-safe
    assert rec.metrics["lifted"] is True and rec.metrics["looks"] == 3


# ------------------------------------------------------- raw-log schema
def test_raw_log_schema_and_arrays(tmp_path, capsys):
    path = tmp_path / "raw" / "run.json"
    rec = tl.TrialRecorder("audio_visual", trial_log=str(path))
    rec.record_audio(1, tdoa_s=1e-4, mic_xyz=np.array([0.0, 0.0, 1.0]), est_error_m=0.4)
    _two_looks_then_detection(rec)
    rec.end_search(_search_result(3, detection_look=3, detection_time=6.0), np.full(10, 0.1))
    rec.on_capped_step(5, [11, 12])
    rec.finish()
    raw = json.loads(path.read_text())
    assert raw["schema"] == tl.RAW_LOG_SCHEMA == "wimp-trial-log/1"
    for key in ("method", "config", "search_stats", "base_motion", "timeline", "contacts",
                "phase2", "metrics", "looks", "capped_steps", "audio_steps",
                "coverage_min_p", "arrays"):
        assert key in raw, key
    assert raw["arrays"] == "run.npz" and raw["coverage_min_p"] == tl.COVERAGE_MIN_P
    assert len(raw["looks"]) == 3
    for r in raw["looks"]:
        assert set(r) == set(tl.LOOK_KEYS)
        assert set(r["belief_before"]) == set(tl.BELIEF_STAT_KEYS)
    assert raw["looks"][1]["audio"]["tdoa_s"] == pytest.approx(1e-4)   # step 1 = look 2
    assert raw["audio_steps"][0]["step"] == 1
    assert raw["capped_steps"] == [{"step": 5, "failed_views": [11, 12]}]
    a = np.load(tmp_path / "raw" / "run.npz")
    assert a["cells"].shape == (10, 3) and a["belief_before"].shape == (3, 10)
    assert list(a["obs_offsets"]) == [0, 2, 4, 6]
    # Cells observed by look j: obs_cells[obs_offsets[j]:obs_offsets[j + 1]].
    assert list(a["obs_cells"][a["obs_offsets"][1]:a["obs_offsets"][2]]) == [2, 3]
    assert np.allclose(a["obs_dist"], 1.0) and a["look_poses"].shape == (3, 3)
    np.testing.assert_allclose(a["phone_xyz"], [9.0, 0.0, 0.0])
    # The arrays reproduce the logged coverage curve.
    covered = np.zeros(10, bool)
    for j, r in enumerate(raw["looks"]):
        idx = a["obs_cells"][a["obs_offsets"][j]:a["obs_offsets"][j + 1]]
        d = a["obs_dist"][a["obs_offsets"][j]:a["obs_offsets"][j + 1]].astype(float)
        covered[idx[p_range_2m(d) >= tl.COVERAGE_MIN_P]] = True
        assert covered.mean() == pytest.approx(r["coverage"])


def test_arrays_reproduce_coverage_at_the_threshold_exactly(tmp_path, capsys):
    """The .npz keeps each observed cell's distance exactly enough to
    recompute the logged coverage, also for cells a fraction of a millimetre
    on either side of the coverage distance (2 m here). (float16 storage
    rounded 2.0004 m to 2.0 m and flipped such cells.)"""
    path = tmp_path / "run.json"
    rec = tl.TrialRecorder("visual", trial_log=str(path))
    rec.begin_search(CELLS, [9.0, 0.0, 0.0], p_range_2m)
    u = np.full(10, 0.1)
    inf = np.inf
    _look(rec, 1, [1.9996, 2.0004, 2.0001, 1.9999, 3.1, inf, inf, inf, inf, inf],
          [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], u, u)
    _look(rec, 2, [inf, inf, inf, inf, inf, 2.0003, 1.9997, 2.00049, inf, inf],
          [0, 0, 0, 0, 0, 1, 1, 1, 0, 0], u, u)
    rec.finish()
    raw = json.loads(path.read_text())
    assert [r["coverage"] for r in raw["looks"]] == pytest.approx([0.2, 0.3])
    a = np.load(tmp_path / "run.npz")
    covered = np.zeros(10, bool)
    for j, r in enumerate(raw["looks"]):
        sl = slice(a["obs_offsets"][j], a["obs_offsets"][j + 1])
        d = a["obs_dist"][sl].astype(float)
        covered[a["obs_cells"][sl][p_range_2m(d) >= tl.COVERAGE_MIN_P]] = True
        assert covered.mean() == pytest.approx(r["coverage"])
    assert sorted(np.flatnonzero(covered)) == [0, 3, 6]


def test_no_arrays_writes_json_only(tmp_path, capsys):
    path = tmp_path / "run.json"
    rec = tl.TrialRecorder("visual", trial_log=str(path), save_arrays=False)
    _two_looks_then_detection(rec)
    rec.finish()
    assert json.loads(path.read_text())["arrays"] is None
    assert not (tmp_path / "run.npz").exists()


# ===================================================== Drake-based parts
drake = pytest.mark.skipif(importlib.util.find_spec("pydrake") is None,
                           reason="needs pydrake (run in Docker)")


@drake
def test_room_counts_only_count_the_room_interior():
    from wimp.search_voxel_map import SearchVoxelMap

    m = SearchVoxelMap()
    empty = m.room_counts()
    assert empty["occupied"] == empty["free"] == 0 and empty["known_fraction"] == 0.0
    m.integrate(np.array([0.05, 0.05, 1.05]), np.array([[2.05, 0.05, 1.05]]))
    c = m.room_counts()
    assert c["occupied"] == 1 and c["free"] >= 15
    assert c["known_fraction"] == pytest.approx((c["occupied"] + c["free"]) / c["total"])
    assert c["total"] <= 100 * 100 * 25


@drake
def test_classify_contact_d026():
    from wimp.sim import classify_contact

    for phase in ("search", "approach", "inspect", "park", "grasp", "lift"):
        assert classify_contact("robot", "env", phase) == "collision"
        assert classify_contact("env", "gripper", phase) == "collision"
        assert classify_contact("robot", "phone", phase) == "collision"
        assert classify_contact("phone", "env", phase) == "ignored"     # phone on its support
        assert classify_contact("robot", "gripper", phase) == "self"
    for phase in ("search", "approach", "inspect", "park"):
        assert classify_contact("gripper", "phone", phase) == "collision"
    for phase in ("grasp", "lift"):
        assert classify_contact("phone", "gripper", phase) == "grasp"


@drake
def test_phase_at():
    from wimp.sim import phase_at

    phases = [("search", 0.0, 5.0), ("approach", 5.0, 9.0), ("lift", 9.0, 12.0)]
    assert phase_at(phases, 0.0) == "search" and phase_at(phases, 5.0) == "approach"
    assert phase_at(phases, 11.9) == "lift" and phase_at(phases, 50.0) == "lift"
    assert phase_at([], 1.0) == "all"


def _simulate(base_points, duration, phases=None):
    """Short real simulation with the D-026 monitor: the base follows a
    straight ramp through ``base_points``, arm stowed, gripper open."""
    from pydrake.all import PiecewisePolynomial, Simulator

    from wimp import sim
    from wimp.planning.planning_scene import PlanningScene

    q_arm = PlanningScene().arm_stow()
    ts = np.linspace(0.0, duration, len(base_points))
    base = PiecewisePolynomial.FirstOrderHold(ts, np.asarray(base_points, float).T)
    diagram, plant, _, logs = sim.build_sim(
        None, base, sim.hold(q_arm, duration), sim.hold(sim.GRIPPER_OPEN, duration),
        monitor_contacts=True, phases=phases)
    simulator = Simulator(diagram)
    simulator.Initialize()
    simulator.AdvanceTo(duration)
    return logs["contacts"].summary()


@drake
def test_contact_monitor_ignores_the_phone_resting_on_the_table():
    """The robot standing still far from furniture: collision-free, even
    though the phone touches the coffee table the whole time."""
    s = _simulate([[-3.5, 0.0, 0.0], [-3.5, 0.0, 0.0]], 0.5)
    assert s["collision_free"] is True and s["collision_pairs"] == 0
    assert s["ignored_contacts"] > 0                     # phone-table contact was seen
    # Sampled at every plant step (1 ms) and at t = 0: no state is skipped.
    assert s["contact_samples"] == 501
    assert s["pairs"] == [] and s["first_collision_pair"] is None


@drake
def test_contact_monitor_flags_the_robot_driving_into_the_coffee_table():
    """Forced robot-furniture contact: the base drives from open floor
    straight into the coffee table (centre (2.8, 0)), phone on the table."""
    phases = [("search", 0.0, 2.0), ("approach", 2.0, 4.0)]
    s = _simulate([[2.8, -3.0, np.pi / 2], [2.8, -0.3, np.pi / 2]], 3.0, phases=phases)
    assert s["collision_free"] is False and s["collision_pairs"] >= 1
    # The chassis (front edge at y = -0.3 + 0.4) reaches the table (y >= -0.6
    # for x in 2.5..3.1) at about 2.2 s along the ramp, in the approach phase.
    assert s["first_collision_pair"] == "coffee_table::base_link vs mobile_base::chassis_link"
    assert s["first_collision_phase"] == "approach"
    assert 2.0 < s["first_collision_time_s"] < 3.0
    first = s["pairs"][0]
    assert first["cls"] == "collision" and first["max_force_n"] > 0
    assert s["collision_steps"] == first["steps"] > 100   # held until the end
    assert s["contact_samples"] == 3001


@drake
def test_contact_monitor_catches_a_few_millisecond_graze():
    """D-026 counts any contact, however brief: the base spins in place
    next to the west wall (inner face x = -5) so one chassis corner (radius
    0.5 m) sweeps 2 mm into it for a few milliseconds. 1 cm farther away
    there is no contact at all."""
    from pydrake.all import PiecewisePolynomial, Simulator

    from wimp import sim
    from wimp.planning.planning_scene import PlanningScene

    q_arm = PlanningScene().arm_stow()

    def spin(x_base):
        # Yaw 110 -> 176 deg in 0.4 s; the corner at atan2(0.3, 0.4) points
        # straight at -x when the yaw is 143.1 deg.
        ts = [0.0, 0.3, 0.7, 1.0]
        Q = np.array([[x_base] * 4, [0.0] * 4, np.deg2rad([110.0, 110.0, 176.0, 176.0])])
        base = PiecewisePolynomial.FirstOrderHold(ts, Q)
        diagram, _, _, logs = sim.build_sim(
            None, base, sim.hold(q_arm, 1.0), sim.hold(sim.GRIPPER_OPEN, 1.0),
            monitor_contacts=True, phases=[("search", 0.0, 1.0)])
        simulator = Simulator(diagram)
        simulator.Initialize()
        simulator.AdvanceTo(1.0)
        return logs["contacts"].summary()

    s = spin(-5.0 + 0.5 - 0.002)
    assert s["collision_free"] is False
    assert s["first_collision_pair"] == "mobile_base::chassis_link vs room::base_link"
    assert 1 <= s["collision_steps"] <= 30                 # a few ms
    (p,) = s["pairs"]
    assert p["last_t"] - p["first_t"] < 0.03 and p["max_depth_m"] < 0.003
    s = spin(-5.0 + 0.5 + 0.010)
    assert s["collision_free"] is True and s["pairs"] == []


@drake
def test_default_phone_matches_the_planning_scene():
    from wimp import scene
    from wimp.fetch_trial import DEFAULT_PHONE, true_phone_pose
    from wimp.planning.planning_scene import PlanningScene

    X = PlanningScene().phone_pose()
    np.testing.assert_allclose(true_phone_pose(None).translation(), X.translation(), atol=1e-9)
    np.testing.assert_allclose(scene.phone_on_table(*DEFAULT_PHONE).translation(),
                               X.translation(), atol=1e-9)


@pytest.fixture(scope="module")
def planning_scene():
    from wimp.planning.planning_scene import PlanningScene

    return PlanningScene()


@drake
def test_random_starts_are_collision_free_in_the_room_and_deterministic(planning_scene):
    from wimp.fetch_trial import random_start_pose

    ps = planning_scene

    def free(q):
        return ps.is_free(ps.full_q(q_base=q, q_arm=ps.arm_stow()))

    starts = [random_start_pose(seed, free) for seed in range(20)]
    for q in starts:
        assert free(q)
        assert np.all(np.abs(q[:2]) <= 5.0) and -np.pi <= q[2] < np.pi
    # Same seed -> same start (paired across methods and smoke levels);
    # different seeds -> different starts.
    for seed in (0, 7):
        np.testing.assert_array_equal(random_start_pose(seed, free), starts[seed])
    assert len({tuple(np.round(q, 6)) for q in starts}) == 20
    # Independent of every other random stream (e.g. np.random's global state).
    np.random.seed(123)
    np.testing.assert_array_equal(random_start_pose(3, free), starts[3])


@drake
def test_both_fetch_scripts_resolve_the_same_start(planning_scene):
    """D-032.4 pairing: both methods draw the start with the same function
    from the same seed; --start gives an exact pose (yaw in degrees)."""
    import argparse
    import inspect

    from wimp import audio_visual_fetch, fetch_trial, visual_fetch

    for module in (visual_fetch, audio_visual_fetch):
        assert module.resolve_start is fetch_trial.resolve_start
        assert "resolve_start(args, ps)" in inspect.getsource(module)

    def args(**kw):
        ns = argparse.Namespace(start=None, random_start=False, seed=4)
        ns.__dict__.update(kw)
        return ns

    q, src = fetch_trial.resolve_start(args(random_start=True), planning_scene)
    q2, _ = fetch_trial.resolve_start(args(random_start=True), planning_scene)
    assert src == "random"
    np.testing.assert_array_equal(q, q2)
    q, src = fetch_trial.resolve_start(args(start=[-3.5, 0.0, 90.0]), planning_scene)
    assert src == "given"
    np.testing.assert_allclose(q, [-3.5, 0.0, np.pi / 2])
    q, src = fetch_trial.resolve_start(args(), planning_scene)
    assert src == "default"
    np.testing.assert_allclose(q, planning_scene.default_base_q())
    with pytest.raises(SystemExit, match="in collision"):
        fetch_trial.resolve_start(args(start=[2.85, -0.3, 0.0]), planning_scene)  # in the table


@drake
def test_turn_in_place_respects_the_skid_steer_limits(planning_scene):
    from wimp.planning.base_planner import W_MAX, BasePlanner, base_motion_report
    from wimp.search_loop import turn_in_place

    q = np.array([-3.5, 0.0, 0.3 + 4 * np.pi])        # unwrapped yaw is kept continuous
    turn, status, d = turn_in_place(planning_scene, BasePlanner(planning_scene), q, 2.8)
    assert status == "turned" and d == pytest.approx(2.5)
    traj = turn.trajectory
    np.testing.assert_allclose(traj.value(traj.start_time()).ravel(), q)
    end = traj.value(traj.end_time()).ravel()
    np.testing.assert_allclose(end[:2], q[:2])
    assert end[2] == pytest.approx(q[2] + 2.5)
    report = base_motion_report(traj)
    assert report["ok"] and report["max_w"] <= W_MAX * 1.01 and report["max_v"] < 1e-9
    assert report["duration"] >= 2.5 / W_MAX
    # Shorter direction first: from 0.3 to -2.8 rad is -3.1 rad, not +3.18.
    _, _, d = turn_in_place(planning_scene, BasePlanner(planning_scene),
                            np.array([-3.5, 0.0, 0.3]), -2.8)
    assert d == pytest.approx(-3.1)


@drake
def test_turn_in_place_status_cases(planning_scene):
    from wimp.search_loop import turn_in_place

    q = np.array([-3.5, 0.0, 0.3])
    assert turn_in_place(planning_scene, object(), q, 0.3 + 2 * np.pi)[1] == "facing"
    car = types.SimpleNamespace(can_turn_in_place=False)
    assert turn_in_place(planning_scene, car, q, 2.0)[1:] == ("no turn in place", 0.0)

    class Blocked:
        def arm_stow(self):
            return planning_scene.arm_stow()

        def full_q(self, q_base, q_arm):
            return planning_scene.full_q(q_base=q_base, q_arm=q_arm)

        def is_free(self, q):
            return False

    assert turn_in_place(Blocked(), object(), q, 2.0) == (None, "blocked", 0.0)


@drake
def test_trial_runs_never_open_meshcat():
    """K-4: Meshcat is only started without --no-meshcat (run_trials always
    passes it)."""
    import inspect

    from wimp import audio_visual_fetch, visual_fetch

    for module in (visual_fetch, audio_visual_fetch):
        lines = [l for l in inspect.getsource(module).splitlines() if "start_meshcat(" in l]
        assert lines and all("args.no_meshcat" in l for l in lines), lines


def test_filmstrip_tiles_look_images(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    from wimp.filmstrip import look_images, make_filmstrip

    for k in (1, 2, 10):
        PIL.new("RGB", (32, 24), (k * 20, 0, 0)).save(tmp_path / f"look_{k:02d}.png")
    assert [k for k, _ in look_images(tmp_path)] == [1, 2, 10]
    looks = [{"look": 2, "red_pixels": 30, "threshold_px": 50, "partial": True,
              "detected": False}]
    out = make_filmstrip(str(tmp_path), looks=looks, cols=2, scale=1.0,
                         gif=str(tmp_path / "a.gif"))
    im = PIL.open(out)
    assert im.size[0] > 2 * 32 and im.size[1] > 2 * 24       # 2 x 2 grid
    assert (tmp_path / "a.gif").exists()
    (tmp_path / "empty").mkdir()
    assert make_filmstrip(str(tmp_path / "empty")) is None
