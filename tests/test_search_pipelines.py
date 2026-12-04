"""Both fetch pipelines build the search voxel map at every visited viewpoint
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


def fake_step_toward(ps, planner, q_base, goal_pose, rng, step_dist=1.8):
    return FakePlan(q_base, goal_pose)


def _camera_pose(q_base):
    pos, fwd, right, up = nbv.camera_frames(q_base)
    R = np.column_stack([right[0], -up[0], fwd[0]])  # optical x, y, z
    return RigidTransform(RotationMatrix(R), pos[0])


class FakeDetector:
    """Search camera with a wall 2 m ahead that never sees the phone, or
    sees the red-pixel counts in ``script`` (one per look, then 0)."""

    instances = []
    script = ()

    def __init__(self, phone_pose=None, seed=0, blur=None, smoke=None):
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


def _patch_pipeline(module, monkeypatch, small_nbv, extra_args=(), script=()):
    FakeDetector.instances.clear()
    FakeDetector.script = tuple(script)
    SpyMap.instances.clear()
    monkeypatch.setattr(module, "PlanningScene", FakePlanningScene)
    monkeypatch.setattr(module, "CarBasePlanner", lambda *a, **k: object())
    monkeypatch.setattr(module, "BasePlanner", lambda *a, **k: object())
    loaded.clear()

    def fake_load(path, detection=None):
        loaded.append(detection)
        return small_nbv

    monkeypatch.setattr(module, "load_or_build_nbv", fake_load)
    monkeypatch.setattr(module, "VirtualZedRedPixelDetector", FakeDetector)
    monkeypatch.setattr(module, "SearchVoxelMap", SpyMap)
    monkeypatch.setattr(module, "step_toward", fake_step_toward)
    monkeypatch.setattr(sys, "argv", [
        module.__name__, "--seed", "0", "--steps", str(STEPS),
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

    monkeypatch.setattr(module, "update_after_look", spy_update)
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

    monkeypatch.setattr(module, "update_after_look", spy_update)
    with pytest.raises(SystemExit) as exc:
        module.main()
    out = capsys.readouterr().out
    assert "red depth points" in str(exc.value)          # reached Phase 2
    assert "Red-pixel threshold reached" in out
    assert out.count("(look)") == 3
    assert seen == [0, 30]                                # no update for the detecting look
    assert out.count("PARTIAL SIGHTING") == 1
    assert "1 partial sightings" in out
