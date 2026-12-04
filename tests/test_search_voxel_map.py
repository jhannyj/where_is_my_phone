"""Search voxel map and occlusion-aware viewpoint selection (D-023).

* expected transmission (planning): occupied voxels block, free voxels pass,
  unknown voxels pass with probability UNKNOWN_PASS_PROB each;
* observed visibility (belief update): only cells the depth image reached
  lose belief after a miss; a cell hidden behind furniture keeps it;
* the map built from a real rendered search-camera view;
* the lazy (best-bound-first) viewpoint selection returns the exact argmax.
"""

import numpy as np
import pytest
from pydrake.all import CameraInfo, RigidTransform, RotationMatrix

from wimp import NBV_Selection as nbv
from wimp import search_voxel_map as svm
from wimp.search_voxel_map import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    SearchView,
    SearchVoxelMap,
    cells_reached_by_depth,
)

S = svm.SEARCH_VOXEL_SIZE
P_U = svm.UNKNOWN_PASS_PROB
LIFT = svm.RAY_TARGET_LIFT
# Optical frame (x right, y down, z forward) looking along world +x.
R_LOOK_X = RotationMatrix(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]))


def _corridor_map():
    """Map with free space carved along +x at y = 0.05, z = 1.05 from
    x = 0.05 to a wall voxel at x in [2.0, 2.1)."""
    m = SearchVoxelMap()
    origin = np.array([0.05, 0.05, 1.05])
    m.integrate(origin, np.array([[2.05, 0.05, 1.05]]))
    return m


# ------------------------------------------------- expected transmission
def test_free_voxels_pass_the_ray():
    m = _corridor_map()
    cam = np.array([0.55, 0.05, 1.05])
    cell = np.array([[1.55, 0.05, 1.05 - LIFT]])  # ray target lands in the corridor
    assert m.state_at(cell + [0, 0, LIFT])[0] == FREE
    np.testing.assert_allclose(m.expected_transmission(cam, cell), [1.0])
    assert not m.occluded(cam, cell)[0]


def test_occupied_voxel_blocks_the_ray():
    m = _corridor_map()
    assert m.state_at([[2.05, 0.05, 1.05]])[0] == OCCUPIED
    cam = np.array([0.55, 0.05, 1.05])
    behind_wall = np.array([[3.05, 0.05, 1.05 - LIFT]])
    np.testing.assert_array_equal(m.expected_transmission(cam, behind_wall), [0.0])
    assert m.occluded(cam, behind_wall)[0]


def test_unknown_voxels_pass_with_probability_per_voxel_length():
    m = SearchVoxelMap()  # nothing observed: every voxel unknown
    cam = np.array([0.05, 0.05, 1.05])
    for length in (0.5, 1.0, 2.0, 3.7):
        cell = np.array([[0.05 + length, 0.05, 1.05 - LIFT]])
        np.testing.assert_allclose(
            m.expected_transmission(cam, cell), [P_U ** (length / S)], rtol=1e-9)
    assert not m.occluded(cam, cell)[0]  # unknown never blocks outright


def test_partly_unknown_ray_is_discounted_by_its_unknown_part_only():
    m = _corridor_map()
    # From inside the corridor turning to +y: first voxel free, then unknown.
    cam = np.array([1.05, 0.05, 1.05])
    cell = np.array([[1.05, 1.05, 1.05 - LIFT]])
    t = m.expected_transmission(cam, cell)[0]
    # Unknown from y = 0.1 to y = 1.05 (0.95 m), up to one sample segment.
    assert P_U ** (1.0 / S) - 1e-9 <= t <= P_U ** (0.9 / S) + 1e-9
    assert 0.0 < t < 1.0


def test_transmission_is_monotone_in_unknown_pass_probability():
    cam = np.array([0.05, 0.05, 1.05])
    cell = np.array([[2.05, 0.05, 1.05 - LIFT]])
    values = [SearchVoxelMap(unknown_pass_prob=p).expected_transmission(cam, cell)[0]
              for p in (0.0, 0.5, 0.9, 0.98, 1.0)]
    assert values[0] == 0.0 and values[-1] == 1.0
    assert np.all(np.diff(values) > 0)
    with pytest.raises(ValueError):
        SearchVoxelMap(unknown_pass_prob=1.5)


def test_nbv_wrappers_use_the_map():
    m = _corridor_map()
    cams = np.array([[0.55, 0.05, 1.05], [0.05, 0.05, 1.05]])
    cells = np.array([[1.55, 0.05, 1.05 - LIFT], [3.05, 0.05, 1.05 - LIFT]])
    T = nbv.expected_transmission(cams, cells, m)
    assert T.shape == (2, 2)
    np.testing.assert_allclose(T[:, 1], 0.0)        # behind the wall
    assert T[0, 0] == pytest.approx(1.0)
    occ = nbv.occluded(cams, cells, m)
    assert occ.dtype == bool and occ.tolist() == [[False, True], [False, True]]
    # Without a map nothing is occluded and transmission is 1 (old model).
    assert not nbv.occluded(cams, cells).any()
    np.testing.assert_array_equal(nbv.expected_transmission(cams, cells), 1.0)


def test_visibility_matrix_with_map_is_frustum_term_times_transmission(surface_cells):
    rng = np.random.default_rng(0)
    m = SearchVoxelMap()
    m.integrate(np.array([-3.2, 0.0, 0.9]),
                rng.uniform([-1, -2, 0], [1, 2, 1.5], (300, 3)))
    vps = np.array([[-3.5, 0.0, 0.0], [-3.5, 0.0, 0.5], [0.0, -3.0, 1.5]])
    cells = surface_cells[rng.choice(len(surface_cells), 1500, replace=False)]
    P0 = nbv.visibility_matrix(vps, cells)
    P = nbv.visibility_matrix(vps, cells, voxel_map=m)
    pos = nbv.camera_frames(vps)[0]
    T = nbv.expected_transmission(pos, cells, m)
    np.testing.assert_allclose(P, P0 * T, atol=1e-12)
    assert np.all(P <= P0 + 1e-12)
    assert (P < P0 - 1e-6).any() and (P0 > 0).any()


# ---------------------------------------------------- observed visibility
W, H = 32, 24
INFO = CameraInfo(width=W, height=H, fov_y=np.pi / 3)
CAM = np.array([0.0, 0.0, 1.0])
X_WC = RigidTransform(R_LOOK_X, CAM)


def _depth(value=3.0):
    return np.full((H, W), value, dtype=float)


def test_cells_reached_by_depth_basic_cases():
    depth = _depth(3.0)                 # a wall 3 m ahead
    depth[9:15, 13:19] = 1.0            # an obstacle 1 m ahead, image centre
    cells = np.array([
        [2.0, 0.0, 1.0],    # 0 straight ahead behind the obstacle -> hidden
        [2.0, 0.9, 1.0],    # 1 to the left, clear line of sight -> reached
        [3.0, 0.9, 1.0],    # 2 on the wall itself -> reached (within tol)
        [3.2, 0.9, 1.0],    # 3 behind the wall -> hidden
        [-1.0, 0.0, 1.0],   # 4 behind the camera -> not in image
        [1.0, 3.0, 1.0],    # 5 far outside the field of view
        [0.9, 0.0, 1.0],    # 6 in front of the obstacle -> reached
    ])
    reached = cells_reached_by_depth(depth, X_WC, INFO, cells)
    assert reached.tolist() == [False, True, True, False, False, False, True]


def test_depth_beyond_range_counts_as_reached_invalid_does_not():
    cells = np.array([[2.0, 0.0, 1.0]])
    assert cells_reached_by_depth(_depth(np.inf), X_WC, INFO, cells)[0]
    assert not cells_reached_by_depth(_depth(0.0), X_WC, INFO, cells)[0]
    assert not cells_reached_by_depth(_depth(np.nan), X_WC, INFO, cells)[0]


def test_observed_miss_keeps_hidden_cell_and_lowers_visible_cell():
    depth = _depth(3.0)
    depth[9:15, 13:19] = 1.0
    cells = np.array([[2.0, 0.0, 1.0], [2.0, 0.9, 1.0], [-1.0, 0.0, 1.0]])
    p_seen = nbv.MAX_DETECT * cells_reached_by_depth(depth, X_WC, INFO, cells)
    b = np.full(3, 1 / 3)
    post = nbv.update_after_observed_miss(b, p_seen)
    assert post.sum() == pytest.approx(1.0)
    assert post[0] > b[0]        # hidden: never crossed off, gains by normalization
    assert post[1] < 0.1 * b[1]  # visible: crossed off
    assert post[0] == pytest.approx(post[2])  # hidden == never in view
    with pytest.raises(ValueError):
        nbv.update_after_observed_miss(np.array([1.0, 0.0]), np.array([1.0, 0.0]))


# ------------------------------------------------ map from a rendered view
POSE_WEST_OF_COUCH = np.array([-1.0, 0.0, 0.0])  # facing the couch back (+x)


@pytest.fixture(scope="module")
def detector():
    from wimp import scene
    from wimp.perception.zed_detector import VirtualZedRedPixelDetector

    return VirtualZedRedPixelDetector(phone_pose=scene.phone_on_table(2.85, -0.3, 20), seed=0)


@pytest.fixture(scope="module")
def rendered(detector):
    q_arm = detector.q_template[detector.robot_indices.arm_q]
    view = detector.look(POSE_WEST_OF_COUCH, q_arm)
    m = SearchVoxelMap()
    m.integrate_view(view)
    return view, m


def _nearest(cells, p):
    return cells[np.argmin(np.linalg.norm(cells - np.asarray(p), axis=1))]


def test_look_returns_depth_pose_and_detection(rendered, detector):
    view, _ = rendered
    assert isinstance(view, SearchView)
    assert view.depth.shape == (nbv.IMG_H, nbv.IMG_W)
    np.testing.assert_allclose(view.X_WC.translation(),
                               nbv.camera_frames(POSE_WEST_OF_COUCH)[0][0], atol=1e-9)
    found, red = detector.detects_phone(POSE_WEST_OF_COUCH,
                                        detector.q_template[detector.robot_indices.arm_q])
    assert (view.found, view.red_pixels) == (found, red)
    assert view.robot_geometry_poses


def test_rendered_view_maps_couch_free_floor_space_and_unknown_behind(rendered):
    view, m = rendered
    counts = m.counts()
    assert counts["occupied"] > 100 and counts["free"] > 1000
    # Couch back / seat front face at x = 1.05 is occupied.
    assert m.state_at([[1.05, 0.05, 0.65]])[0] == OCCUPIED
    # Air between the camera and the couch is free.
    assert m.state_at([[0.0, 0.05, 0.55]])[0] == FREE
    # Behind the couch was never seen.
    assert m.state_at([[2.0, 0.05, 0.3]])[0] == UNKNOWN
    # The robot's own (stowed) arm and gripper are not mapped as obstacles.
    x, y, _ = POSE_WEST_OF_COUCH
    near_robot = np.array([[x + dx, y + dy, z]
                           for dx in np.arange(-0.4, 0.45, 0.1)
                           for dy in np.arange(-0.4, 0.45, 0.1)
                           for z in np.arange(0.25, 1.3, 0.1)])
    assert not np.any(m.state_at(near_robot) == OCCUPIED)


def test_rendered_view_occludes_table_and_keeps_its_belief(rendered, surface_cells):
    view, m = rendered
    table = _nearest(surface_cells, [2.75, -0.25, 0.45])
    floor = _nearest(surface_cells, [0.45, 0.05, 0.0])
    cells = np.array([table, floor])
    cam = view.X_WC.translation()
    # Planning: the couch now blocks the table; the floor in front is open.
    assert m.occluded(cam, cells).tolist() == [True, False]
    assert m.expected_transmission(cam, cells)[1] > 0.9
    # The old model (no occlusion) would cross the table cell off. The table
    # is 3.5 m away, so this uses the D-020 range model (detection out to
    # 5 m): the calibrated clear-air range (D-024) is shorter.
    d020 = nbv.DetectionModel(2.0, 5.0, 0.95)
    p_old = nbv.visibility_matrix(POSE_WEST_OF_COUCH[None], cells, detection=d020)[0]
    assert p_old[0] > 0.3 and p_old[1] > 0.9
    # Observed visibility: only the floor cell was reached by the depth image.
    p_seen = nbv.observed_visibility(POSE_WEST_OF_COUCH, cells, view, detection=d020)
    assert p_seen[0] == 0.0
    assert p_seen[1] == pytest.approx(p_old[1])
    b = np.array([0.5, 0.5])
    post = nbv.update_after_observed_miss(b, p_seen)
    assert post[0] > b[0] and post[1] < b[1]


def test_map_updates_accumulate_over_views(detector):
    q_arm = detector.q_template[detector.robot_indices.arm_q]
    m = SearchVoxelMap()
    known = []
    for yaw in (0.0, np.pi / 2, np.pi):
        m.integrate_view(detector.look(np.array([-3.5, 0.0, yaw]), q_arm))
        c = m.counts()
        known.append(c["occupied"] + c["free"])
    assert m.n_views == 3 and m.version == 3
    assert known[0] < known[1] < known[2]


# ---------------------------------------------- lazy viewpoint selection
def test_lazy_selection_with_map_matches_dense_argmax(surface_cells):
    rng = np.random.default_rng(3)
    m = SearchVoxelMap()
    # Some obstacles and carved space around the room.
    for origin in ([-3.2, 0.0, 0.9], [0.0, 3.0, 0.9], [2.5, -2.5, 0.9]):
        m.integrate(np.array(origin), rng.uniform([-4, -4, 0], [4, 4, 1.5], (400, 3)))
    xs = np.arange(-4.0, 4.01, 1.0)
    vps = np.array([[x, y, yaw] for x in xs for y in xs
                    for yaw in np.linspace(-np.pi, np.pi, 4, endpoint=False)])
    cells = surface_cells[rng.choice(len(surface_cells), 1200, replace=False)]
    P0 = nbv.visibility_matrix(vps, cells)
    P_dense = nbv.visibility_matrix(vps, cells, voxel_map=m)
    for trial in range(4):
        b = rng.random(len(cells)) ** 3
        b[rng.random(len(cells)) < 0.5] = 0.0  # like b_focus: some cells off
        b /= b.sum()
        pose = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-np.pi, np.pi)])
        banned = set(rng.choice(len(vps), 10, replace=False).tolist())
        stats = {}
        best, chance = nbv.select_next_viewpoint(
            b, P0, pose, vps, banned=banned, voxel_map=m, cells=cells, stats=stats)
        dense_best, dense_chance = nbv.select_next_viewpoint(b, P_dense, pose, vps, banned=banned)
        score = (P_dense @ b) / (nbv.travel_time(pose, vps) + nbv.LOOK_TIME)
        assert best not in banned
        assert score[best] == pytest.approx(score[dense_best], rel=1e-9)
        assert chance == pytest.approx(float(P_dense[best] @ b), rel=1e-9)
        assert 1 <= stats["evaluated_views"] <= len(vps)


def test_selection_with_map_needs_cells():
    with pytest.raises(ValueError):
        nbv.select_next_viewpoint(np.ones(2) / 2, np.ones((1, 2)), np.zeros(3),
                                  np.zeros((1, 3)), voxel_map=SearchVoxelMap())


# ------------------------------------------------------ voxel helpers
def test_unique_rows_matches_numpy_and_rows_in():
    from wimp import voxel_map_functions as vmf

    rng = np.random.default_rng(1)
    idx = rng.integers(-60, 60, (5000, 3))
    np.testing.assert_array_equal(vmf._unique_rows(idx), np.unique(idx, axis=0))
    big = np.array([[1 << 22, 0, 0], [1 << 22, 0, 0], [-5, 2, 1]])
    np.testing.assert_array_equal(vmf._unique_rows(big), np.unique(big, axis=0))
    a = np.array([[0, 0, 0], [1, 2, 3], [-1, -2, -3]])
    b = np.array([[1, 2, 3], [9, 9, 9]])
    assert vmf._rows_in(a, b).tolist() == [False, True, False]
    assert vmf._rows_in(a, np.empty((0, 3), int)).tolist() == [False] * 3


def test_integrate_rays_returns_the_scan_voxels():
    from wimp.voxel_map_functions import VoxelMap

    m = VoxelMap(voxel_size=1.0)
    free, hits = m.integrate_rays(np.array([0.5, 0.5, 0.5]), np.array([[3.5, 0.5, 0.5]]))
    assert {tuple(k) for k in free.tolist()} == {(1, 0, 0), (2, 0, 0)}
    assert hits.tolist() == [[3, 0, 0]]
    free, hits = m.integrate_rays(np.zeros(3), np.empty((0, 3)))
    assert free.shape == hits.shape == (0, 3)


def test_mesh_collision_shapes_use_enclosing_hull_box(detector):
    """The iiwa's links 6 and 7 have mesh collision geometry; self-masking
    and voxel collision checks must handle them conservatively."""
    from pydrake.geometry import Mesh

    from wimp import voxel_map_functions as vmf

    meshes = [g for g in detector.robot_geometries if isinstance(g.shape, Mesh)]
    assert meshes
    for g in meshes:
        hull = g.shape.GetConvexHull()
        verts = np.array([hull.vertex(i) for i in range(hull.num_vertices())])
        # Every hull vertex is inside (or on) the conservative shape ...
        assert np.all(vmf._signed_distance_to_shape(verts, g.shape) <= 1e-9)
        # ... and inside the bounding radius.
        assert np.linalg.norm(verts, axis=1).max() <= vmf._shape_bounding_radius(g.shape) + 1e-9
