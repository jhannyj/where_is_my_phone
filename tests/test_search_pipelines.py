"""Both fetch pipelines run the same search loop (wimp/search_loop.py, D-031:
greedy D-020 over the whole room, no room quarters; failed base plans do not
use search steps), build the search voxel map at every visited viewpoint
(D-023), update the belief with the count-aware likelihood after every look
that does not detect the phone (D-030), hand off to Phase 2 on detection,
and the visual-only pipeline never touches audio.

Phase 1 (search) of each fetch demo's main() runs for real, with the slow or
privileged parts replaced by small fakes: the planning scene, the base
planner (step_toward teleports to the chosen viewpoint), the NBV cache (a
coarse grid of floor cells) and the search camera (a fixed synthetic depth
image that never sees the phone). The search then ends with "did not detect"
after --steps steps, before any grasp planning.
"""

import json
import sys

import numpy as np
import pytest
from pydrake.all import CameraInfo, RigidTransform, RotationMatrix

from wimp import NBV_Selection as nbv
from wimp import search_loop
from wimp.planning import diff_drive
from wimp.planning.base_planner import time_parameterize
from wimp.search_voxel_map import SearchView, SearchVoxelMap

STEPS = 4


class FakePlanningScene:
    def __init__(self, *args, **kwargs):
        pass

    def default_base_q(self):
        return np.array([-3.5, 0.0, 0.0])

    def arm_stow(self):
        return np.zeros(7)

    def full_q(self, q_base, q_arm):
        return np.concatenate([np.asarray(q_base, float), np.asarray(q_arm, float)])

    def gripper_pose(self, q):
        return RigidTransform([q[0], q[1], 1.0])

    def is_free(self, q):
        return True


class FakePlan:
    """Straight turn-drive-turn motion start -> goal (no collision checks),
    timed like the real skid-steer planner, so the pipeline's base-motion
    report runs on a real trajectory."""

    def __init__(self, start, goal):
        self.path = diff_drive.expand_to_primitives([start, goal])
        if len(self.path) < 2:  # already there: hold
            self.path = [np.asarray(start, float)] * 2
        self.trajectory = time_parameterize(self.path)


class FakeMover:
    """step_toward stand-in: teleport-like plan to the goal, except that the
    calls listed in ``fail_calls`` (0-based) find no motion (None)."""

    fail_calls = frozenset()
    calls = []   # (goal, succeeded)

    def __call__(self, ps, planner, q_base, goal_pose, rng, step_dist=1.8):
        i = len(FakeMover.calls)
        ok = i not in FakeMover.fail_calls
        FakeMover.calls.append((np.asarray(goal_pose, float).copy(), ok))
        return FakePlan(q_base, goal_pose) if ok else None


fake_step_toward = FakeMover()


def _camera_pose(q_base):
    pos, fwd, right, up = nbv.camera_frames(q_base)
    R = np.column_stack([right[0], -up[0], fwd[0]])  # optical x, y, z
    return RigidTransform(RotationMatrix(R), pos[0])


class FakeDetector:
    """Search camera with a wall 2 m ahead that never sees the phone, or
    sees the red-pixel counts in ``script`` (one per look, then 0)."""

    instances = []
    script = ()

    def __init__(self, phone_pose=None, seed=0, blur=None, smoke=None, layout=None):
        self.minimum_red_pixels = 50
        self.looks = []
        self.smoke = smoke
        FakeDetector.instances.append(self)

    def look(self, q_base, q_arm):
        i = len(self.looks)
        n = FakeDetector.script[i] if i < len(FakeDetector.script) else 0
        view = SearchView(
            found=n >= self.minimum_red_pixels, red_pixels=n,
            depth=np.full((24, 32), 2.0),
            X_WC=_camera_pose(np.asarray(q_base, float)),
            info=CameraInfo(width=32, height=24, fov_y=np.pi / 3),
            robot_geometry_poses=[],
        )
        self.looks.append(view)
        return view

    def detects_phone(self, q_base, q_arm):  # pragma: no cover - must not be used
        raise AssertionError("search must use look() so the map gets the depth")

    def red_points_world(self, q_base, q_arm):
        """Phase 2 handoff (D-017): no red depth points here, so the demo
        stops right after the handoff."""
        return np.empty((0, 3)), None


class SpyMap(SearchVoxelMap):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.integrated = []
        SpyMap.instances.append(self)

    def integrate_view(self, view, *args, **kwargs):
        self.integrated.append(view)
        return super().integrate_view(view, *args, **kwargs)


@pytest.fixture(scope="module")
def small_nbv():
    xs = np.arange(-4.5, 4.51, 0.5)
    cells = np.array([[x, y, 0.0] for x in xs for y in xs])
    g = np.arange(-4.0, 4.01, 1.0)
    vps = np.array([[x, y, yaw] for x in g for y in g
                    for yaw in np.linspace(-np.pi, np.pi, 8, endpoint=False)])
    P = nbv.visibility_matrix(vps, cells).astype(np.float32)
    seen = P.max(axis=0) > 0
    return cells[seen], vps, P[:, seen]


loaded = []  # detection models the pipeline asked load_or_build_nbv for


def _patch_pipeline(module, monkeypatch, small_nbv, extra_args=(), script=(),
                    fail_calls=(), steps=STEPS):
    FakeDetector.instances.clear()
    FakeDetector.script = tuple(script)
    SpyMap.instances.clear()
    FakeMover.calls.clear()
    FakeMover.fail_calls = frozenset(fail_calls)
    monkeypatch.setattr(module, "PlanningScene", FakePlanningScene)
    monkeypatch.setattr(module, "CarBasePlanner", lambda *a, **k: object())
    monkeypatch.setattr(module, "BasePlanner", lambda *a, **k: object())
    loaded.clear()

    def fake_load(path, detection=None, layout=None):
        loaded.append(detection)
        return small_nbv

    monkeypatch.setattr(module, "load_or_build_nbv", fake_load)
    monkeypatch.setattr(module, "VirtualZedRedPixelDetector", FakeDetector)
    monkeypatch.setattr(module, "SearchVoxelMap", SpyMap)
    # The search loop (shared by both pipelines, D-031) moves the base.
    monkeypatch.setattr(search_loop, "step_toward", fake_step_toward)
    steps_args = [] if steps is None else ["--steps", str(steps)]
    monkeypatch.setattr(sys, "argv", [
        module.__name__, "--seed", "0", *steps_args,
        "--phone", "2.85", "-0.3", "20", "--html", "", *extra_args,
    ])


def _run_search(module, capsys):
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert "did not detect the phone" in str(exc.value)
    return capsys.readouterr().out


def _check_map_updated_every_look(out):
    (detector,) = FakeDetector.instances
    (search_map,) = SpyMap.instances
    n_looks = out.count("(look)")
    assert n_looks >= 2
    assert len(detector.looks) == n_looks
    # Every rendered view went into the map, in order, and nothing else did.
    assert [id(v) for v in search_map.integrated] == [id(v) for v in detector.looks]
    assert search_map.n_views == n_looks
    assert search_map.counts()["occupied"] > 0
    # The search's executed base motion is reported (K-1/K-2) and stays
    # continuous and within the D-006 speed limits.
    (line,) = [l for l in out.splitlines() if l.startswith("BASE_MOTION ")]
    report = json.loads(line[len("BASE_MOTION "):])
    assert report["phase"] == "search" and report["ok"] is True
    assert report["distance"] > 0


def test_visual_pipeline_updates_map_every_step_without_audio(monkeypatch, capsys, small_nbv):
    from wimp import visual_fetch
    from wimp.perception import audio_sensor

    _patch_pipeline(visual_fetch, monkeypatch, small_nbv)

    def no_audio(*args, **kwargs):
        raise AssertionError("visual-only search must not use audio")

    monkeypatch.setattr(audio_sensor.AudioEnvironment, "__init__", no_audio)
    monkeypatch.setattr(audio_sensor.AudioEnvironment, "listen", no_audio)
    monkeypatch.setattr(nbv, "apply_audio_likelihood", no_audio)
    # Not even imported: the visual-only pipeline has no audio names at all.
    for name in ("AudioEnvironment", "apply_audio_likelihood", "audio_cell_likelihood"):
        assert not hasattr(visual_fetch, name)

    out = _run_search(visual_fetch, capsys)
    _check_map_updated_every_look(out)
    assert "(audio)" not in out


def test_audio_visual_pipeline_updates_map_every_step_and_keeps_audio(
        monkeypatch, capsys, small_nbv):
    from wimp import audio_visual_fetch
    from wimp.perception.audio_sensor import AudioEnvironment

    _patch_pipeline(audio_visual_fetch, monkeypatch, small_nbv)
    listens = []
    real_listen = AudioEnvironment.listen

    def spy_listen(self, X_WM):
        listens.append(X_WM)
        return real_listen(self, X_WM)

    monkeypatch.setattr(AudioEnvironment, "listen", spy_listen)

    out = _run_search(audio_visual_fetch, capsys)
    _check_map_updated_every_look(out)
    # Audio update unchanged: one TDOA measurement at the start of every step.
    assert len(listens) == STEPS
    assert out.count("(audio)") == STEPS


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
@pytest.mark.parametrize("cond_args, blur, smoke", [
    ([], ("none", 0.0, 5), 0.0),
    (["--blur-mode", "both", "--blur-sigma", "1.5", "--blur-kernel-size", "5"], ("both", 1.5, 5), 0.0),
    (["--blur-mode", "color", "--blur-sigma", "0.5"], ("color", 0.5, 5), 0.0),
    (["--blur-mode", "depth", "--blur-sigma", "1.0"], ("depth", 1.0, 5), 0.0),
    (["--smoke", "0.6"], ("none", 0.0, 5), 0.6),
    (["--smoke", "0.9"], ("none", 0.0, 5), 0.9),
])
def test_pipeline_uses_models_of_its_sensor_condition(
        module_name, cond_args, blur, smoke, monkeypatch, capsys, small_nbv):
    """D-024 / D-029 / D-030: the planner's P (load_or_build_nbv) uses the
    calibrated range model of the trial's condition, the camera gets the
    trial's smoke, and every non-detecting look updates the belief with the
    count model of the same condition."""
    import importlib

    from wimp.adding_noise.blur import RgbdBlurConfig
    from wimp.adding_noise.smoke import SmokeConfig

    module = importlib.import_module(module_name)
    _patch_pipeline(module, monkeypatch, small_nbv, extra_args=cond_args)
    seen = []
    real_update = nbv.update_after_look

    def spy_update(b, n, pose, cells, view, model):
        seen.append((n, model))
        return real_update(b, n, pose, cells, view, model)

    monkeypatch.setattr(search_loop, "update_after_look", spy_update)
    out = _run_search(module, capsys)
    mode, sigma, k = blur
    config = RgbdBlurConfig() if mode == "none" else RgbdBlurConfig(mode, sigma, k)
    expected = nbv.detection_model(config, smoke=smoke)
    assert loaded == [expected]
    (detector,) = FakeDetector.instances
    assert detector.smoke == SmokeConfig(smoke)
    # One count-aware update per look, all with the condition's count model.
    counts = nbv.count_model(config, smoke=smoke)
    assert len(seen) == out.count("(look)") >= 2
    assert all(m == counts for _, m in seen)
    assert f"blur {nbv.blur_condition_key(config)}, smoke {smoke:g}" in out


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_partial_sighting_updates_belief_and_detection_hands_off(
        module_name, monkeypatch, capsys, small_nbv):
    """D-030: a look with 0 < n < threshold is a partial sighting: the
    belief is updated with its count (not as a miss) and the search goes
    on; reaching the threshold stops the search without a belief update and
    hands off to the D-017 Phase 2 (here it stops there: no red depth)."""
    import importlib

    module = importlib.import_module(module_name)
    _patch_pipeline(module, monkeypatch, small_nbv, script=(0, 30, 80))
    seen = []
    real_update = nbv.update_after_look

    def spy_update(b, n, pose, cells, view, model):
        seen.append(n)
        return real_update(b, n, pose, cells, view, model)

    monkeypatch.setattr(search_loop, "update_after_look", spy_update)
    with pytest.raises(SystemExit) as exc:
        module.main()
    out = capsys.readouterr().out
    assert "red depth points" in str(exc.value)          # reached Phase 2
    assert "Red-pixel threshold reached" in out
    assert out.count("(look)") == 3
    assert seen == [0, 30]                                # no update for the detecting look
    assert out.count("PARTIAL SIGHTING") == 1
    assert "1 partial sightings" in out


# ------------------------------------------------------------- D-031 loop
def _search_stats(out):
    (line,) = [l for l in out.splitlines() if l.startswith("SEARCH_STATS ")]
    return json.loads(line[len("SEARCH_STATS "):])


def test_both_methods_call_the_same_search_loop(monkeypatch, capsys, small_nbv):
    """D-031: one loop for both methods. Each pipeline's Phase 1 is a call to
    wimp.search_loop.run_search with the same arguments, except that only the
    audio-visual pipeline passes an audio update (before_step)."""
    import importlib

    calls = {}
    for name in ("wimp.visual_fetch", "wimp.audio_visual_fetch"):
        module = importlib.import_module(name)
        assert module.run_search is search_loop.run_search
        _patch_pipeline(module, monkeypatch, small_nbv)

        def spy(_name=name, **kwargs):
            calls[_name] = dict(kwargs, n_banned_at_start=len(kwargs["bans"].banned))
            return search_loop.run_search(**kwargs)

        monkeypatch.setattr(module, "run_search", spy)
        _run_search(module, capsys)
    vis, av = calls["wimp.visual_fetch"], calls["wimp.audio_visual_fetch"]
    assert vis["before_step"] is None
    assert callable(av["before_step"])
    assert set(vis) == set(av)
    for key in ("steps", "cells", "viewpoints", "P", "q_base", "belief"):
        np.testing.assert_array_equal(np.asarray(vis[key]), np.asarray(av[key]), err_msg=key)
    assert vis["steps"] == STEPS
    assert type(vis["bans"]) is type(av["bans"]) is nbv.ViewBans
    assert vis["n_banned_at_start"] == av["n_banned_at_start"] == 0


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_no_room_quarter_logic_remains(module_name, monkeypatch, capsys, small_nbv):
    """D-031: plain greedy D-020 over the whole room. The quarter helpers are
    gone, and every view selection sees the full belief (the old quarter
    focus zeroed the belief outside the active quarter)."""
    import importlib
    import inspect

    module = importlib.import_module(module_name)
    for name in ("assign_room_grids", "MAX_STEPS_PER_GRID", "step_toward"):
        assert not hasattr(module, name), name
    for source in (inspect.getsource(module), inspect.getsource(search_loop)):
        assert "grid_ids" not in source and "active_grid" not in source
        assert "MAX_STEPS_PER_GRID" not in source
    _patch_pipeline(module, monkeypatch, small_nbv)
    seen = []
    real_select = search_loop.select_next_viewpoint

    def spy_select(b, *args, **kwargs):
        seen.append(np.array(b, dtype=float))
        return real_select(b, *args, **kwargs)

    monkeypatch.setattr(search_loop, "select_next_viewpoint", spy_select)
    out = _run_search(module, capsys)
    assert "Grid" not in out and "(grid)" not in out
    assert len(seen) == STEPS
    for b in seen:
        assert b.sum() == pytest.approx(1.0)
        assert np.all(b > 0)       # nothing masked out


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_failed_plans_do_not_use_steps_and_are_counted(
        module_name, monkeypatch, capsys, small_nbv):
    """D-031: a view the base cannot plan to is banned and the next-best view
    is tried in the same step; every step still ends with a look, and the
    failed plans are counted (SEARCH_STATS). Audio-visual listens once per
    step, not once per try."""
    import importlib

    from wimp.perception.audio_sensor import AudioEnvironment

    module = importlib.import_module(module_name)
    fail = {0, 2, 3}
    _patch_pipeline(module, monkeypatch, small_nbv, fail_calls=fail)
    listens = []
    real_listen = AudioEnvironment.listen
    monkeypatch.setattr(AudioEnvironment, "listen",
                        lambda self, X: listens.append(X) or real_listen(self, X))
    out = _run_search(module, capsys)
    stats = _search_stats(out)
    assert stats["looks"] == out.count("(look)") == STEPS
    assert stats["failed_plans"] == len(fail) == out.count("(plan)")
    assert stats["capped_steps"] == 0
    assert stats["steps_limit"] == STEPS and stats["stop_reason"] == "step limit"
    assert len(FakeMover.calls) == STEPS + len(fail)
    # A view that failed once is never chosen again (banned, D-020).
    failed_goals = [g for g, ok in FakeMover.calls if not ok]
    later = [g for i, (g, ok) in enumerate(FakeMover.calls) if ok]
    for g in failed_goals:
        assert not any(np.allclose(g, h) for h in later)
    if module_name.endswith("audio_visual_fetch"):
        assert len(listens) == STEPS
    else:
        assert not listens


def test_capped_step_ends_without_a_look(monkeypatch, capsys, small_nbv):
    """D-031 cap: after max_plan_retries failed plans in one step the step
    ends without a look (counted as a capped step); the search goes on."""
    cells, viewpoints, P = small_nbv
    FakeMover.calls.clear()
    FakeMover.fail_calls = frozenset({0, 1})
    monkeypatch.setattr(search_loop, "step_toward", fake_step_toward)
    detector = FakeDetector()
    FakeDetector.script = ()
    res = search_loop.run_search(
        ps=FakePlanningScene(), planner=None, cells=cells, viewpoints=viewpoints, P=P,
        detector=detector, counts=nbv.count_model(), bans=nbv.ViewBans(viewpoints),
        search_map=SearchVoxelMap(), q_base=np.array([-3.5, 0.0, 0.0]),
        belief=np.full(len(cells), 1.0 / len(cells)), steps=3,
        rng=np.random.default_rng(0), max_plan_retries=2)
    out = capsys.readouterr().out
    assert res.capped_steps == 1 and res.failed_plans == 2
    assert res.looks == 2 == len(detector.looks)
    assert not res.found and res.stop_reason == "step limit"
    assert "this step ends without a look" in out
    assert len(res.belief_history) == 3


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_both_methods_default_to_the_same_step_limit(module_name, monkeypatch, capsys,
                                                     small_nbv):
    """D-031 / D-032.1: same default --steps for both methods (60 since
    D-032.1; was 30, and before D-031 30 vision-only, 15 audio-visual;
    run_trials passes --steps 60 to both, see test_run_trials.py)."""
    import importlib

    module = importlib.import_module(module_name)
    _patch_pipeline(module, monkeypatch, small_nbv, steps=None)
    stats = _search_stats(_run_search(module, capsys))
    assert stats["steps_limit"] == search_loop.DEFAULT_SEARCH_STEPS == 60
    # In this small fake world the audio-visual belief can run out of views
    # before 60 looks (stop reason "no view left"); otherwise all 60 are used.
    assert stats["looks"] == 60 or (stats["looks"] < 60
                                    and stats["stop_reason"] == "no view left")
    if module_name == "wimp.visual_fetch":
        assert stats["looks"] == 60 and stats["stop_reason"] == "step limit"


# ------------------------------------------ trial logging (D-025/026/032)
def _metrics(out):
    lines = [l for l in out.splitlines() if l.startswith("TRIAL_METRICS ")]
    assert len(lines) == 1, f"expected one TRIAL_METRICS line, got {len(lines)}"
    return json.loads(lines[0][len("TRIAL_METRICS "):])


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_failed_search_prints_trial_metrics_and_writes_raw_log(
        module_name, monkeypatch, capsys, small_nbv, tmp_path):
    """TRIAL_METRICS is printed also when the search fails (failure_stage
    not_detected), and --trial-log writes one record per look."""
    import importlib

    from wimp.trial_log import LOOK_KEYS, METRIC_KEYS, RAW_LOG_SCHEMA

    module = importlib.import_module(module_name)
    log = tmp_path / "run.json"
    _patch_pipeline(module, monkeypatch, small_nbv, extra_args=["--trial-log", str(log)])
    out = _run_search(module, capsys)
    m = _metrics(out)
    assert set(m) == set(METRIC_KEYS)
    assert m["success"] is False and m["phone_detected"] is False
    assert m["failure_stage"] == "not_detected" and "did not detect" in m["failure_reason"]
    assert m["looks"] == m["viewpoints_visited"] == STEPS and m["steps_limit"] == STEPS
    assert m["detection_look"] is None and m["stop_reason"] == "step limit"
    assert m["start_source"] == "default" and m["seed"] == 0
    assert 0.0 <= m["coverage_before_detection"] <= 1.0
    assert m["coverage_before_detection"] == m["coverage_at_detection"]  # never detected
    assert m["collision_free"] is None          # not simulated
    raw = json.loads(log.read_text())
    assert raw["schema"] == RAW_LOG_SCHEMA and raw["metrics"] == m
    assert [r["look"] for r in raw["looks"]] == list(range(1, STEPS + 1))
    for r in raw["looks"]:
        assert set(r) == set(LOOK_KEYS)
    # Coverage per look is a non-decreasing curve ending at the metric.
    cov = [r["coverage"] for r in raw["looks"]]
    assert cov == sorted(cov) and cov[-1] == m["coverage_before_detection"]
    arrays = np.load(tmp_path / "run.npz")
    assert arrays["belief_before"].shape == (STEPS, m["n_cells"])
    assert len(arrays["obs_offsets"]) == STEPS + 1
    if module_name.endswith("audio_visual_fetch"):
        assert all(r["audio"] is not None for r in raw["looks"])
    else:
        assert all(r["audio"] is None for r in raw["looks"])


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_handoff_failure_prints_trial_metrics_with_detection(
        module_name, monkeypatch, capsys, small_nbv):
    """Detection at look 3, then Phase 2 stops (no red depth points): the
    metrics say where (handoff), when the phone was detected and how much
    was covered before (looks 1-2) and at detection (looks 1-3)."""
    import importlib

    module = importlib.import_module(module_name)
    _patch_pipeline(module, monkeypatch, small_nbv, script=(0, 0, 80))
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert "red depth points" in str(exc.value)
    m = _metrics(capsys.readouterr().out)
    assert m["failure_stage"] == "handoff" and m["success"] is False
    assert m["phone_detected"] is True and m["detection_look"] == 3
    assert m["detection_time_s"] > 0 and m["detection_red_pixels"] == 80
    assert m["coverage_before_detection"] <= m["coverage_at_detection"]


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_exception_prints_trial_metrics(module_name, monkeypatch, capsys, small_nbv):
    """An unexpected error still prints TRIAL_METRICS (failure_stage
    exception) and is re-raised."""
    import importlib

    module = importlib.import_module(module_name)
    _patch_pipeline(module, monkeypatch, small_nbv)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(module, "run_search", boom)
    with pytest.raises(RuntimeError, match="boom"):
        module.main()
    m = _metrics(capsys.readouterr().out)
    assert m["failure_stage"] == "exception" and "RuntimeError: boom" in m["failure_reason"]
    assert m["success"] is False and m["looks"] is None


class ShortMover(FakeMover):
    """step_toward stand-in that stops halfway to views more than 0.2 m
    away, facing its driving direction (as a real stride that stops short
    of the view does)."""

    def __call__(self, ps, planner, q_base, goal_pose, rng, step_dist=1.8):
        FakeMover.calls.append((np.asarray(goal_pose, float).copy(), True))
        q_base = np.asarray(q_base, float)
        d = goal_pose[:2] - q_base[:2]
        dist = float(np.linalg.norm(d))
        if dist <= 0.2:
            return FakePlan(q_base, goal_pose)
        xy = q_base[:2] + 0.5 * d
        return FakePlan(q_base, np.array([xy[0], xy[1], np.arctan2(d[1], d[0])]))


@pytest.mark.parametrize("module_name", ["wimp.visual_fetch", "wimp.audio_visual_fetch"])
def test_turn_before_look_when_a_move_stops_short(module_name, monkeypatch, capsys,
                                                  small_nbv, tmp_path):
    """D-032.2: when a move stops short of the chosen view, the robot turns
    in place to the view's heading before looking; the turn is part of the
    executed (continuous, speed-limited) base motion."""
    import importlib

    module = importlib.import_module(module_name)
    log = tmp_path / "run.json"
    _patch_pipeline(module, monkeypatch, small_nbv, extra_args=["--trial-log", str(log)])
    monkeypatch.setattr(search_loop, "step_toward", ShortMover())
    out = _run_search(module, capsys)
    stats = _search_stats(out)
    assert stats["turns_before_look"] >= 1 and out.count("(turn)") >= 1
    looks = json.loads(log.read_text())["looks"]
    for r in looks:
        # Every look faces its view's heading, unless the turn was not needed.
        dyaw = (r["pose"][2] - r["view_pose"][2] + np.pi) % (2 * np.pi) - np.pi
        assert abs(dyaw) < 1e-3, r
    assert sum(r["turn_status"] == "turned" for r in looks) == stats["turns_before_look"]
    (line,) = [l for l in out.splitlines() if l.startswith("BASE_MOTION ")]
    report = json.loads(line[len("BASE_MOTION "):])
    assert report["ok"] is True       # within W_MAX / V_MAX, no jumps


def test_look_times_lie_on_the_executed_base_timeline(monkeypatch, capsys, small_nbv):
    """D-032.1: each look's simulated time (look_times, the observer's t_sim,
    detection_time_s) is the time on the executed base reference (the search
    trajectories joined with sim.concat_base, as Phase 3 simulates them) at
    which the robot stands at the pose it looked from. Moves that stop short
    and D-032.2 turns included; a capped step adds no time."""
    from wimp import sim

    class PoseDetector(FakeDetector):
        def look(self, q_base, q_arm):
            self.poses = getattr(self, "poses", []) + [np.asarray(q_base, float).copy()]
            return super().look(q_base, q_arm)

    class Observer:
        def __init__(self):
            self.t = []

        def on_look(self, **kw):
            self.t.append(kw["t_sim"])

    class FailingShortMover(ShortMover):
        def __call__(self, ps, planner, q_base, goal_pose, rng, step_dist=1.8):
            if len(FakeMover.calls) in FakeMover.fail_calls:
                FakeMover.calls.append((np.asarray(goal_pose, float).copy(), False))
                return None
            return super().__call__(ps, planner, q_base, goal_pose, rng, step_dist)

    cells, viewpoints, P = small_nbv
    FakeMover.calls.clear()
    FakeMover.fail_calls = frozenset({2, 3})        # step 2 is capped (2 failed plans)
    monkeypatch.setattr(search_loop, "step_toward", FailingShortMover())
    FakeDetector.script = (0, 20, 0, 0, 90)          # detection at the 5th look
    detector = PoseDetector()
    obs = Observer()
    res = search_loop.run_search(
        ps=FakePlanningScene(), planner=None, cells=cells, viewpoints=viewpoints, P=P,
        detector=detector, counts=nbv.count_model(), bans=nbv.ViewBans(viewpoints),
        search_map=SearchVoxelMap(), q_base=np.array([-3.5, 0.0, 0.3 + 2 * np.pi]),
        belief=np.full(len(cells), 1.0 / len(cells)), steps=8,
        rng=np.random.default_rng(0), max_plan_retries=2, observer=obs)
    assert res.found and res.capped_steps == 1 and res.looks == 5
    assert res.turns_before_look >= 1
    base = sim.concat_base(res.base_trajs)
    assert res.search_time_s == pytest.approx(base.end_time() - base.start_time())
    assert obs.t == res.look_times and len(res.look_times) == 5
    assert res.detection_look == 5 and res.detection_time_s == res.look_times[-1]
    assert res.look_times == sorted(res.look_times) and res.look_times[0] > 0
    for t, q in zip(res.look_times, detector.poses):
        np.testing.assert_allclose(base.value(t).ravel(), q, atol=1e-9)
    capsys.readouterr()
