"""Both fetch pipelines build the search voxel map at every visited viewpoint
(D-023), and the visual-only pipeline never touches audio.

Phase 1 (search) of each fetch demo's main() runs for real, with the slow or
privileged parts replaced by small fakes: the planning scene, the base
planner (step_toward teleports to the chosen viewpoint), the NBV cache (a
coarse grid of floor cells) and the search camera (a fixed synthetic depth
image that never sees the phone). The search then ends with "did not detect"
after --steps steps, before any grasp planning.
"""

import sys

import numpy as np
import pytest
from pydrake.all import CameraInfo, RigidTransform, RotationMatrix

from wimp import NBV_Selection as nbv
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


class FakeTrajectory:
    def __init__(self, end):
        self._end = np.asarray(end, float)

    def value(self, t):
        return self._end[:, None]

    def end_time(self):
        return 1.0


class FakePlan:
    def __init__(self, start, goal):
        self.trajectory = FakeTrajectory(goal)
        self.path = [np.asarray(start, float), np.asarray(goal, float)]


def fake_step_toward(ps, planner, q_base, goal_pose, rng, step_dist=1.8):
    return FakePlan(q_base, goal_pose)


def _camera_pose(q_base):
    pos, fwd, right, up = nbv.camera_frames(q_base)
    R = np.column_stack([right[0], -up[0], fwd[0]])  # optical x, y, z
    return RigidTransform(RotationMatrix(R), pos[0])


class FakeDetector:
    """Search camera that never sees the phone; a wall 2 m ahead."""

    instances = []

    def __init__(self, phone_pose=None, seed=0, blur=None):
        self.minimum_red_pixels = 50
        self.looks = []
        FakeDetector.instances.append(self)

    def look(self, q_base, q_arm):
        view = SearchView(
            found=False, red_pixels=0,
            depth=np.full((24, 32), 2.0),
            X_WC=_camera_pose(np.asarray(q_base, float)),
            info=CameraInfo(width=32, height=24, fov_y=np.pi / 3),
            robot_geometry_poses=[],
        )
        self.looks.append(view)
        return view

    def detects_phone(self, q_base, q_arm):  # pragma: no cover - must not be used
        raise AssertionError("search must use look() so the map gets the depth")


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


def _patch_pipeline(module, monkeypatch, small_nbv):
    FakeDetector.instances.clear()
    SpyMap.instances.clear()
    monkeypatch.setattr(module, "PlanningScene", FakePlanningScene)
    monkeypatch.setattr(module, "CarBasePlanner", lambda *a, **k: object())
    monkeypatch.setattr(module, "BasePlanner", lambda *a, **k: object())
    monkeypatch.setattr(module, "load_or_build_nbv", lambda path: small_nbv)
    monkeypatch.setattr(module, "VirtualZedRedPixelDetector", FakeDetector)
    monkeypatch.setattr(module, "SearchVoxelMap", SpyMap)
    monkeypatch.setattr(module, "step_toward", fake_step_toward)
    monkeypatch.setattr(sys, "argv", [
        module.__name__, "--seed", "0", "--steps", str(STEPS),
        "--phone", "2.85", "-0.3", "20", "--html", "",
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
