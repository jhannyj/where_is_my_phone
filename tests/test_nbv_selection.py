"""Regression tests for wimp/NBV_Selection.py (D-019, D-020).

These pin properties that must keep holding after the planned changes:
  * a real ray-cast `occluded()` (done in D-023: ray casts through the search
    voxel map; without a map nothing is occluded, see test_search_voxel_map.py),
  * linking the detection model to the blur level (done in D-024: the range
    falloff is calibrated per blur condition, see
    test_detection_calibration.py; the old SMOKE multiplier is gone).
So they never assert that nothing is occluded; they assert shapes, bounds,
frustum/range behaviour, and that cells in plain view with nothing in between
follow the (calibrated) linear range model.
"""

import os

import numpy as np
import pytest

from wimp import NBV_Selection as nbv

# Default robot start (-3.5, 0, 0): open floor in front (+x) up to the couch
# at x ~ 1.05; facing +y (yaw = pi/2) there is open space up to the north
# wall at y = 5 (bookshelves start at x ~ 0.1, lamp at x ~ 4.6).
POSE_EAST = np.array([-3.5, 0.0, 0.0])
POSE_NORTH = np.array([-3.5, 0.0, np.pi / 2])
# The uncalibrated D-020 model (full 2 m, zero 5 m), for tests of the
# frustum / falloff mechanics that need detection out to 5 m.
D020 = nbv.DetectionModel(2.0, 5.0, 0.95)


def _expected_clear(range_m):
    m = nbv.detection_model()
    return m.max_detect * np.clip(
        (m.zero_range - range_m) / (m.zero_range - m.full_range), 0.0, 1.0
    )


# ------------------------------------------------------------------ wrap
def test_wrap_maps_into_minus_pi_pi_and_preserves_angle():
    a = np.linspace(-20, 20, 401)
    w = nbv.wrap(a)
    assert np.all(w >= -np.pi) and np.all(w < np.pi)
    np.testing.assert_allclose(np.cos(w), np.cos(a), atol=1e-12)
    np.testing.assert_allclose(np.sin(w), np.sin(a), atol=1e-12)
    assert nbv.wrap(0.0) == pytest.approx(0.0)
    assert nbv.wrap(2 * np.pi + 0.1) == pytest.approx(0.1)


# --------------------------------------------------------- camera_frames
def test_camera_frames_are_orthonormal_and_pitched_down():
    rng = np.random.default_rng(0)
    vps = np.column_stack([
        rng.uniform(-4, 4, 50), rng.uniform(-4, 4, 50), rng.uniform(-np.pi, np.pi, 50)
    ])
    pos, fwd, right, up = nbv.camera_frames(vps)
    for arr in (pos, fwd, right, up):
        assert arr.shape == (50, 3)
    for axis in (fwd, right, up):
        np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ij->i", fwd, right), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ij->i", fwd, up), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ij->i", right, up), 0.0, atol=1e-12)
    # Right-handed: right x forward = up, up points upward.
    np.testing.assert_allclose(np.cross(right, fwd), up, atol=1e-12)
    assert np.all(up[:, 2] > 0)
    # Right axis is horizontal; forward is pitched down by CAM_PITCH.
    np.testing.assert_allclose(right[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(fwd[:, 2], -np.sin(nbv.CAM_PITCH), atol=1e-12)
    # Heading of forward matches yaw.
    np.testing.assert_allclose(
        nbv.wrap(np.arctan2(fwd[:, 1], fwd[:, 0]) - vps[:, 2]), 0.0, atol=1e-9
    )
    # Camera sits CAM_OFFSET_XY ahead of the base at CAM_HEIGHT.
    np.testing.assert_allclose(pos[:, 2], nbv.CAM_HEIGHT)
    np.testing.assert_allclose(
        np.linalg.norm(pos[:, :2] - vps[:, :2], axis=1),
        np.hypot(*nbv.CAM_OFFSET_XY),
        atol=1e-12,
    )


def test_camera_frames_accepts_single_pose():
    pos, fwd, right, up = nbv.camera_frames(POSE_EAST)
    np.testing.assert_allclose(pos, [[-3.2, 0.0, nbv.CAM_HEIGHT]], atol=1e-12)
    assert fwd[0, 0] > 0 and right[0, 1] < 0  # facing +x, right is -y


# --------------------------------------------------------------- occluded
def test_occluded_returns_bool_matrix_of_expected_shape():
    pos, *_ = nbv.camera_frames(np.array([POSE_EAST, POSE_NORTH]))
    cells = np.array([[-2.0, 0.0, 0.0], [-3.5, 2.0, 0.9], [0.0, 0.0, 0.0]])
    occ = np.asarray(nbv.occluded(pos, cells))
    assert occ.shape == (2, 3)
    assert occ.dtype == bool


def test_cells_in_plain_view_are_not_occluded():
    # Open floor directly ahead and open air above it: nothing in between.
    pos, *_ = nbv.camera_frames(POSE_EAST[None, :])
    cells = np.array([
        [-2.0, 0.0, 0.0],
        [-2.3, 0.2, 0.0],
        [-1.5, 0.0, 0.5],
    ])
    assert not np.any(nbv.occluded(pos, cells))


# ------------------------------------------------------ visibility_matrix
def test_visibility_matrix_shape_dtype_and_bounds(surface_cells):
    rng = np.random.default_rng(1)
    vps = np.column_stack([
        rng.uniform(-4.5, 4.5, 30), rng.uniform(-4.5, 4.5, 30), rng.uniform(-np.pi, np.pi, 30)
    ])
    cells = surface_cells[rng.choice(len(surface_cells), 2000, replace=False)]
    P = nbv.visibility_matrix(vps, cells)
    assert P.shape == (30, 2000)
    assert np.issubdtype(np.asarray(P).dtype, np.floating)
    assert np.all(np.isfinite(P))
    assert P.min() >= 0.0
    assert P.max() <= nbv.MAX_DETECT + 1e-12
    assert nbv.MAX_DETECT == pytest.approx(0.95)
    assert P.max() > 0  # some cell is visible from some random pose


def test_plain_view_floor_cells_have_full_detection_probability():
    # Floor 1.3-1.5 m from the camera: in frustum, range < full_range (of
    # the D-020 model given here; the calibrated clear-air value is tested
    # in test_range_falloff_in_open_air_matches_linear_model).
    cells = np.array([[-2.0, 0.0, 0.0], [-2.3, 0.2, 0.0]])
    P = nbv.visibility_matrix(POSE_EAST, cells, detection=D020)
    np.testing.assert_allclose(P, D020.max_detect, atol=1e-12)


def test_range_falloff_in_open_air_matches_linear_model():
    # Points straight ahead (+y) at camera height: 20 deg above the optical
    # axis (inside VFOV/2 = 30 deg), nothing between camera and point.
    cam = nbv.camera_frames(POSE_NORTH)[0][0]
    ranges = np.array([0.6, 1.0, 1.5, 1.9, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    cells = np.column_stack([
        np.full(len(ranges), cam[0]), cam[1] + ranges, np.full(len(ranges), cam[2])
    ])
    m = nbv.detection_model()          # calibrated clear air (D-024)
    P = nbv.visibility_matrix(POSE_NORTH, cells)[0]
    np.testing.assert_allclose(P, _expected_clear(ranges), atol=1e-9)
    # Full detection up to full_range, strictly decreasing until zero_range,
    # zero after, never negative.
    assert np.all(P[ranges <= m.full_range] == pytest.approx(m.max_detect))
    ramp = P[(ranges > m.full_range) & (ranges < m.zero_range)]
    assert np.all(np.diff(ramp) < 0) and np.all(ramp > 0)
    assert np.all(P[ranges >= m.zero_range] == 0)
    # The same mechanics with the D-020 model (detection out to 5 m).
    P_old = nbv.visibility_matrix(POSE_NORTH, cells, detection=D020)[0]
    np.testing.assert_allclose(P_old, D020.p_range(ranges), atol=1e-9)
    assert np.all(P_old[ranges > 2.0] > 0)


def test_zero_outside_frustum_and_range():
    cam = nbv.camera_frames(POSE_NORTH)[0][0]
    cells = np.array([
        [cam[0], cam[1] - 1.0, 0.9],          # behind the camera
        [cam[0], cam[1] + 0.15, cam[2]],      # closer than NEAR
        [cam[0] + 2.0, cam[1] + 0.5, 0.9],    # ~76 deg to the side (> HFOV/2)
        [cam[0], cam[1] + 1.0, cam[2] + 1.5], # far above VFOV
        [cam[0], cam[1] + 5.5, cam[2]],       # beyond FAR
        [cam[0], cam[1] + 1.0, cam[2] - 5.0], # far below VFOV
    ])
    P = nbv.visibility_matrix(POSE_NORTH, cells, detection=D020)
    np.testing.assert_array_equal(P, 0.0)


def test_cells_beyond_zero_range_are_never_detected(surface_cells):
    rng = np.random.default_rng(2)
    vps = np.column_stack([
        rng.uniform(-4, 4, 20), rng.uniform(-4, 4, 20), rng.uniform(-np.pi, np.pi, 20)
    ])
    m = nbv.detection_model()
    P = nbv.visibility_matrix(vps, surface_cells)
    pos = nbv.camera_frames(vps)[0]
    rng_m = np.linalg.norm(surface_cells[None, :, :] - pos[:, None, :], axis=2)
    assert np.all(P[rng_m >= m.zero_range] == 0)
    assert np.all(nbv.visibility_matrix(vps, surface_cells, detection=D020)[rng_m >= 5.0] == 0)


def test_shorter_detection_range_never_increases_detection():
    cells = np.array([[-2.0, 0.0, 0.0], [-1.0, 0.3, 0.0], [-3.5, 3.0, 0.9]])
    vps = np.array([POSE_EAST, POSE_NORTH])
    long_range = nbv.visibility_matrix(vps, cells, detection=D020)
    short = nbv.visibility_matrix(vps, cells, detection=nbv.DetectionModel(1.0, 2.5, 0.95))
    assert np.all(short <= long_range + 1e-12)
    assert np.all(short >= 0)
    assert short.max() < long_range.max() or (short < long_range - 1e-9).any()


def test_default_detection_model_is_calibrated_clear_air():
    from wimp.adding_noise.blur import RgbdBlurConfig

    cells = np.array([[-2.0, 0.0, 0.0], [-1.0, 0.3, 0.0]])
    clear = nbv.detection_model(RgbdBlurConfig())
    assert nbv.detection_model() == clear
    np.testing.assert_allclose(
        nbv.visibility_matrix(POSE_EAST, cells),
        nbv.visibility_matrix(POSE_EAST, cells, detection=clear),
    )


def test_detection_model_validates_parameters():
    with pytest.raises(ValueError):
        nbv.DetectionModel(3.0, 2.0)
    with pytest.raises(ValueError):
        nbv.DetectionModel(1.0, 2.0, 0.0)
    m = nbv.DetectionModel(1.0, 3.0, 0.9)
    np.testing.assert_allclose(m.p_range(np.array([0.5, 1.0, 2.0, 3.0, np.inf])),
                               [0.9, 0.9, 0.45, 0.0, 0.0])


# ------------------------------------------------------------ travel_time
def test_travel_time_basic_motions():
    pose = np.array([0.0, 0.0, 0.0])
    vps = np.array([
        [0.0, 0.0, 0.0],          # stay
        [1.0, 0.0, 0.0],          # 1 m straight ahead
        [-1.0, 0.0, 0.0],         # 1 m straight back (reverse, no turn)
        [0.0, 0.0, np.pi / 2],    # turn in place 90 deg
        [0.0, 0.0, -np.pi / 2],
    ])
    t = nbv.travel_time(pose, vps)
    assert t.shape == (5,)
    np.testing.assert_allclose(
        t,
        [0.0, 1 / nbv.V_MAX, 1 / nbv.V_MAX, (np.pi / 2) / nbv.W_MAX, (np.pi / 2) / nbv.W_MAX],
        atol=1e-12,
    )


def test_travel_time_nonnegative_and_grows_with_distance():
    rng = np.random.default_rng(3)
    pose = np.array([0.5, -0.2, 0.3])
    vps = np.column_stack([
        rng.uniform(-4, 4, 200), rng.uniform(-4, 4, 200), rng.uniform(-np.pi, np.pi, 200)
    ])
    t = nbv.travel_time(pose, vps)
    assert np.all(t >= 0) and np.all(np.isfinite(t))
    dist = np.linalg.norm(vps[:, :2] - pose[:2], axis=1)
    assert np.all(t >= dist / nbv.V_MAX - 1e-12)
    # Turning is at most pi there and pi back (reverse option).
    assert np.all(t <= dist / nbv.V_MAX + 2 * np.pi / nbv.W_MAX + 1e-9)


# -------------------------------------------------- select_next_viewpoint
def _toy_problem():
    viewpoints = np.array([
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
    ])
    P = np.array([
        [0.9, 0.0, 0.0, 0.0],
        [0.0, 0.9, 0.9, 0.0],
        [0.0, 0.0, 0.0, 0.5],
    ])
    b = np.array([0.1, 0.4, 0.4, 0.1])
    return viewpoints, P, b


def test_select_next_viewpoint_maximizes_coverage_per_time():
    viewpoints, P, b = _toy_problem()
    pose = np.array([0.0, 0.0, 0.0])
    best, chance = nbv.select_next_viewpoint(b, P, pose, viewpoints)
    score = (P @ b) / (nbv.travel_time(pose, viewpoints) + nbv.LOOK_TIME)
    assert best == int(np.argmax(score))
    assert isinstance(best, int)
    assert chance == pytest.approx(float(P[best] @ b))


def test_select_next_viewpoint_respects_banned_views():
    viewpoints, P, b = _toy_problem()
    pose = np.array([0.0, 0.0, 0.0])
    first, _ = nbv.select_next_viewpoint(b, P, pose, viewpoints)
    second, _ = nbv.select_next_viewpoint(b, P, pose, viewpoints, banned={first})
    assert second != first
    third, _ = nbv.select_next_viewpoint(b, P, pose, viewpoints, banned={first, second})
    assert third not in (first, second)


def test_select_next_viewpoint_prefers_closer_view_for_equal_coverage():
    viewpoints = np.array([[4.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    P = np.array([[0.9, 0.0], [0.9, 0.0]])
    b = np.array([0.5, 0.5])
    best, _ = nbv.select_next_viewpoint(b, P, np.zeros(3), viewpoints)
    assert best == 1


# ------------------------------------------------------ update_after_miss
def test_update_after_miss_normalizes_and_decreases_seen_cells():
    rng = np.random.default_rng(4)
    C = 50
    b = rng.random(C)
    b /= b.sum()
    P = np.zeros((2, C))
    P[0, :20] = nbv.MAX_DETECT
    P[0, 20:30] = 0.3
    post = nbv.update_after_miss(b, P, 0)
    assert post.shape == b.shape
    assert post.sum() == pytest.approx(1.0)
    assert np.all(post >= 0)
    # Cells seen with the highest probability lose mass ...
    assert np.all(post[:20] < b[:20])
    # ... unseen cells gain (renormalization), never lose.
    assert np.all(post[30:] > b[30:])
    # Ratio post/b is monotone non-increasing in detection probability.
    ratio = post / b
    order = np.argsort(P[0])
    assert np.all(np.diff(ratio[order]) <= 1e-12)
    # Input is not modified.
    assert b.sum() == pytest.approx(1.0)


def test_update_after_miss_matches_bayes_rule():
    b = np.array([0.25, 0.25, 0.5])
    P = np.array([[0.95, 0.5, 0.0]])
    post = nbv.update_after_miss(b, P, 0)
    unnorm = b * (1 - P[0])
    np.testing.assert_allclose(post, unnorm / unnorm.sum())


def test_update_after_miss_with_no_coverage_is_identity():
    b = np.array([0.2, 0.3, 0.5])
    P = np.zeros((1, 3))
    np.testing.assert_allclose(nbv.update_after_miss(b, P, 0), b)


def test_update_after_miss_raises_when_belief_eliminated():
    b = np.array([0.5, 0.5, 0.0])
    P = np.array([[1.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        nbv.update_after_miss(b, P, 0)


def test_repeated_misses_keep_belief_positive_with_max_detect():
    b = np.full(4, 0.25)
    P = np.array([[nbv.MAX_DETECT] * 4])
    for _ in range(20):
        b = nbv.update_after_miss(b, P, 0)
    assert np.all(b > 0) and b.sum() == pytest.approx(1.0)


# -------------------------------------------------- apply_audio_likelihood
def test_apply_audio_likelihood_is_normalized_product():
    b = np.array([0.1, 0.2, 0.3, 0.4])
    lik = np.array([1.0, 0.5, 0.0, 2.0])
    post = nbv.apply_audio_likelihood(b, lik)
    expected = b * lik / (b * lik).sum()
    np.testing.assert_allclose(post, expected)
    assert post.sum() == pytest.approx(1.0)


def test_apply_audio_likelihood_uniform_likelihood_is_identity():
    b = np.array([0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(nbv.apply_audio_likelihood(b, np.full(4, 3.7)), b)


def test_apply_audio_likelihood_raises_when_belief_eliminated():
    with pytest.raises(ValueError):
        nbv.apply_audio_likelihood(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.0, 1.0]))


# --------------------------------------------------------------- red_mask
def test_red_mask_thresholds():
    img = np.array([[
        [200, 50, 50],    # red
        [79, 0, 0],       # too dark
        [80, 0, 0],       # just bright enough
        [150, 100, 10],   # red not dominant over green (150 <= 1.5 * 100)
        [150, 10, 100],   # red not dominant over blue
        [151, 100, 100],  # 151 > 150: dominant
        [255, 255, 255],  # white
        [0, 0, 0],        # black
    ]], dtype=np.uint8)
    mask = nbv.red_mask(img)
    assert mask.shape == (1, 8)
    assert mask.dtype == bool
    assert mask[0].tolist() == [True, False, True, False, False, True, False, False]


def test_red_mask_parameters_and_rgba_input():
    img = np.zeros((2, 2, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[0, 0, :3] = [100, 60, 60]  # ratio 1.67
    assert nbv.red_mask(img)[0, 0]
    assert not nbv.red_mask(img, dominance_ratio=2.0)[0, 0]
    assert not nbv.red_mask(img, min_red=120)[0, 0]
    assert nbv.red_mask(img).sum() == 1


# --------------------------------------------------------- make_viewpoints
@pytest.fixture(scope="module")
def viewpoints():
    return nbv.make_viewpoints()


def test_make_viewpoints_grid_headings_and_room(viewpoints):
    assert viewpoints.ndim == 2 and viewpoints.shape[1] == 3
    assert len(viewpoints) > 100
    x, y, yaw = viewpoints.T
    assert np.all((x >= nbv.ROOM[0]) & (x <= nbv.ROOM[1]))
    assert np.all((y >= nbv.ROOM[2]) & (y <= nbv.ROOM[3]))
    np.testing.assert_allclose(
        np.round(x / nbv.VIEW_SPACING) * nbv.VIEW_SPACING, x, atol=1e-9
    )
    headings = np.unique(np.round(yaw, 6))
    assert len(headings) <= nbv.N_HEADINGS
    np.testing.assert_allclose(
        np.round(yaw / (2 * np.pi / nbv.N_HEADINGS)) * (2 * np.pi / nbv.N_HEADINGS),
        yaw,
        atol=1e-9,
    )
    # No duplicates.
    assert len(np.unique(np.round(viewpoints, 6), axis=0)) == len(viewpoints)


def test_make_viewpoints_are_collision_free(viewpoints, planning_scene):
    rng = np.random.default_rng(5)
    idx = rng.choice(len(viewpoints), size=min(150, len(viewpoints)), replace=False)
    ps = planning_scene
    for x, y, yaw in viewpoints[idx]:
        assert nbv.is_collision_free(x, y, yaw)
        # Also free in the phone-hidden scene the fetch demos plan in.
        assert ps.is_free(ps.full_q(q_base=[x, y, yaw], q_arm=ps.arm_stow()))
    # Poses inside furniture or walls are excluded.
    pts = {tuple(np.round(v[:2], 3)) for v in viewpoints}
    assert (1.5, 0.0) not in pts  # couch
    assert (5.0, 0.0) not in pts  # east wall
    assert (-3.5, 0.0) in pts     # default start is open floor


# ------------------------------------------------------- load_or_build_nbv
def test_load_or_build_nbv_builds_caches_and_reloads(tmp_path, monkeypatch):
    cells = np.array([[-2.0, 0.0, 0.0], [-3.5, 3.0, 0.9], [4.0, 4.0, 0.0]])
    vps = np.array([POSE_EAST, POSE_NORTH])
    calls = {"cells": 0, "vps": 0}

    def fake_cells():
        calls["cells"] += 1
        return cells

    def fake_vps():
        calls["vps"] += 1
        return vps

    monkeypatch.setattr(nbv, "make_cells", fake_cells)
    monkeypatch.setattr(nbv, "make_viewpoints", fake_vps)
    path = str(tmp_path / "sub" / "nbv.npz")
    c1, v1, P1 = nbv.load_or_build_nbv(path)
    assert os.path.exists(path)
    assert calls == {"cells": 1, "vps": 1}
    # Only cells inside some viewpoint's frustum (within camera range) are
    # kept, P columns match.
    assert P1.shape == (len(v1), len(c1))
    assert np.all(np.isfinite(nbv.frustum_range_matrix(v1, c1)).any(axis=0))
    assert len(c1) < len(cells)  # (4, 4, 0) is far outside both views
    assert P1.dtype == np.float32
    c2, v2, P2 = nbv.load_or_build_nbv(path)
    assert calls == {"cells": 1, "vps": 1}  # loaded, not rebuilt
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(P1, P2)


def test_on_disk_nbv_cache_matches_current_visibility_model():
    """outputs/nbv_cache.npz holds the in-frustum camera-to-cell distances R
    (D-024; the calibrated range falloff is applied on load, occlusion
    online, D-023). It is versioned: load_or_build_nbv only uses it if its
    stored key equals nbv_cache_key() (a hash of NBV_Selection.py, the cell
    generator, the collision model and the scene files), otherwise it
    rebuilds it. A cache with the current key must match the current model."""
    from wimp import scene

    path = os.path.join(scene.REPO_ROOT, "outputs", "nbv_cache.npz")
    if not os.path.exists(path):
        pytest.skip("no NBV cache on disk")
    data = np.load(path)
    if "key" not in data.files or str(data["key"]) != nbv.nbv_cache_key():
        pytest.skip("on-disk NBV cache is stale; load_or_build_nbv rebuilds it "
                    "(test_stale_or_legacy_nbv_cache_is_rebuilt_not_used)")
    cells, vps, R = data["cells"], data["viewpoints"], data["R"]
    assert "P" not in data.files  # no detection parameters in the cache
    rng = np.random.default_rng(6)
    idx = rng.choice(len(vps), size=min(40, len(vps)), replace=False)
    fresh = nbv.frustum_range_matrix(vps[idx], cells)
    np.testing.assert_array_equal(np.isinf(R[idx]), np.isinf(fresh))
    np.testing.assert_allclose(
        R[idx][np.isfinite(fresh)], fresh[np.isfinite(fresh)], atol=1e-5,
        err_msg=f"NBV cache {path} has the current key but a different R",
    )
    np.testing.assert_allclose(
        nbv._apply_detection(R[idx], nbv.detection_model()),
        nbv.visibility_matrix(vps[idx], cells), atol=1e-6)


@pytest.mark.parametrize("stored_key", [None, "not-the-current-key"])
def test_stale_or_legacy_nbv_cache_is_rebuilt_not_used(tmp_path, monkeypatch, stored_key):
    cells = np.array([[-2.0, 0.0, 0.0], [-3.5, 3.0, 0.9]])
    vps = np.array([POSE_EAST, POSE_NORTH])
    calls = {"n": 0}

    def fake_cells():
        calls["n"] += 1
        return cells

    monkeypatch.setattr(nbv, "make_cells", fake_cells)
    monkeypatch.setattr(nbv, "make_viewpoints", lambda: vps)
    path = str(tmp_path / "nbv.npz")
    stale = dict(cells=np.zeros((1, 3)), viewpoints=np.zeros((1, 3)),
                 P=np.ones((1, 1), np.float32))
    if stored_key is not None:
        stale["key"] = np.array(stored_key)
    np.savez(path, **stale)
    c, v, P = nbv.load_or_build_nbv(path)
    assert calls["n"] == 1  # rebuilt
    np.testing.assert_array_equal(v, vps)
    np.testing.assert_allclose(P, nbv.visibility_matrix(v, c), atol=1e-6)
    assert str(np.load(path)["key"]) == nbv.nbv_cache_key()
    nbv.load_or_build_nbv(path)
    assert calls["n"] == 1  # now current: loaded, not rebuilt


def test_load_or_build_nbv_applies_the_given_detection_model(tmp_path, monkeypatch):
    """D-024: one cache serves every blur condition, and P always reflects
    the detection model passed in (never parameters stored in the cache)."""
    cells = np.array([[-2.0, 0.0, 0.0], [-3.5, 3.0, 0.9], [-1.0, 0.3, 0.0]])
    vps = np.array([POSE_EAST, POSE_NORTH])
    calls = {"n": 0}

    def fake_cells():
        calls["n"] += 1
        return cells

    monkeypatch.setattr(nbv, "make_cells", fake_cells)
    monkeypatch.setattr(nbv, "make_viewpoints", lambda: vps)
    path = str(tmp_path / "nbv.npz")
    short = nbv.DetectionModel(0.5, 2.0, 0.9)
    c1, v1, P_long = nbv.load_or_build_nbv(path, detection=D020)
    c2, v2, P_short = nbv.load_or_build_nbv(path, detection=short)
    assert calls["n"] == 1                       # built once, reused
    assert "P" not in np.load(path).files and "R" in np.load(path).files
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_allclose(P_long, nbv.visibility_matrix(v1, c1, detection=D020), atol=1e-6)
    np.testing.assert_allclose(P_short, nbv.visibility_matrix(v1, c1, detection=short), atol=1e-6)
    assert (P_short < P_long - 1e-3).any()


def test_nbv_cache_key_depends_on_model_files(tmp_path, monkeypatch):
    f = tmp_path / "model.sdf"
    f.write_text("<sdf/>")
    monkeypatch.setattr(nbv, "_nbv_cache_inputs", lambda: [str(f)])
    k1 = nbv.nbv_cache_key()
    assert nbv.nbv_cache_key() == k1
    f.write_text("<sdf><model/></sdf>")
    assert nbv.nbv_cache_key() != k1
    # The real key covers this module and the scene files.
    monkeypatch.undo()
    inputs = nbv._nbv_cache_inputs()
    assert os.path.abspath(nbv.__file__) in inputs
    assert any(p.endswith("living_room_scene.dmd.yaml") for p in inputs)


# ------------------------------------------------------- view banning (D-020)
def test_views_looked_from_needs_position_and_heading():
    vps = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, np.pi / 2],
        [0.5, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 0.0, -np.pi],
    ])
    assert set(nbv.views_looked_from(np.array([0.05, 0.0, 0.1]), vps)) == {0, 3}
    assert set(nbv.views_looked_from(np.array([0.05, 0.0, np.pi / 2 + 0.1]), vps)) == {1}
    # Yaw is compared modulo 2 pi (the executed yaw is unwrapped).
    assert set(nbv.views_looked_from(np.array([0.05, 0.0, 0.1 - 4 * np.pi]), vps)) == {0, 3}
    assert set(nbv.views_looked_from(np.array([0.0, 0.0, np.pi - 0.1]), vps)) == {4}
    # Same position, heading off by more than the tolerance: not looked from.
    off = nbv.LOOKED_FROM_YAW_TOL + 0.05
    assert len(nbv.views_looked_from(np.array([0.0, 0.0, off]), vps[:1])) == 0


def test_view_bans_only_views_actually_looked_from_or_unreachable():
    vps = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, np.pi / 2], [3.0, 0.0, 0.0]])
    bans = nbv.ViewBans(vps)
    # The robot stopped 0.2 m from view 1 but facing +x: view 1 (facing +y)
    # was not looked from, so it stays available (the old rule banned it);
    # view 0 (facing +x) was looked from.
    looked = bans.looked(np.array([1.2, 0.0, 0.0]), target=1, tried_to_reach=True)
    assert set(looked) == {0}
    assert bans.banned == {0}
    # A second failed try to reach view 1 marks it unreachable.
    bans.looked(np.array([1.2, 0.1, 0.0]), target=1, tried_to_reach=True)
    assert bans.banned == {0, 1}
    # Moving toward a far view (not yet within one move) is not a failed try.
    bans = nbv.ViewBans(vps)
    for _ in range(5):
        bans.looked(np.array([-2.0, 0.0, 0.0]), target=2, tried_to_reach=False)
    assert bans.banned == set()
    # Arriving at the view bans it at once; planning failure bans it too.
    bans.looked(np.array([3.0, 0.0, 2 * np.pi]), target=2, tried_to_reach=True)
    assert bans.banned == {2}
    bans.unreachable(0)
    assert bans.banned == {0, 2}
