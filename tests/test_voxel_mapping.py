"""Voxel mapping from depth: free / occupied / unknown labelling (OPEN-1).

The voxel map (wimp/voxel_map_functions.py, wimp/voxel_map_generation.py) is
going to be wired into the search loop for camera-to-cell occlusion and the
"fraction of room explored" metric. These tests pin its contract using
synthetic depth images with known geometry, pushed through the same Drake
pipeline the mapper uses (DepthImageToPointCloud -> VoxelMapper).

Labels (there is no explicit "unknown" store; unknown = in neither dict):
  occupied  key in VoxelMap.hits             (occupied_centers(min_hits))
  free      key in VoxelMap.free_hits and not in hits (observed_free_centers)
  unknown   key in neither
Index convention: key = floor(p / s); centre = (key + 0.5) * s.
"""

import numpy as np
import pytest
from pydrake.all import (
    AbstractValue,
    BaseField,
    CameraInfo,
    DepthImageToPointCloud,
    DiagramBuilder,
    Fields,
    ImageDepth32F,
    PointCloud,
    RigidTransform,
    RotationMatrix,
    Simulator,
)
from pydrake.geometry import Sphere

from wimp import voxel_map_functions as vmf
from wimp.voxel_map_functions import (
    RobotCollisionGeometry,
    VoxelMap,
    VoxelMapper,
    in_collision,
)

S = 0.1  # voxel size for synthetic scenes
W, H = 32, 24
INFO = CameraInfo(width=W, height=H, fov_y=np.pi / 3)
# Optical frame (x right, y down, z forward) looking along world +x.
R_LOOK_X = RotationMatrix(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]))
CAM = np.array([0.05, 0.05, 1.05])  # centre of voxel (0, 0, 10)
X_WC = RigidTransform(R_LOOK_X, CAM)
WALL_DEPTH = 2.0  # optical-axis depth -> wall plane at world x = 2.05

# Fixed 2026-12-03 (D-023 work), formerly strict xfails: integrate_rays kept
# a ray sample only if ALL its index components differed from the
# origin/endpoint voxel (np.all where np.any was needed), and
# voxel_map_generation.build() called RenderCameraCore without the renderer
# name and could not self-mask the iiwa's mesh collision shapes.


def _key(p, s=S):
    return tuple(int(i) for i in np.floor(np.asarray(p) / s))


def _keys(points, s=S):
    return {_key(p, s) for p in np.asarray(points).reshape(-1, 3)}


def _depth_image(value=WALL_DEPTH):
    img = ImageDepth32F(W, H)
    img.mutable_data[:] = value
    return img


def _cloud(depth_img, X=X_WC):
    d2c = DepthImageToPointCloud(INFO, fields=BaseField.kXYZs)
    ctx = d2c.CreateDefaultContext()
    d2c.GetInputPort("depth_image").FixValue(ctx, depth_img)
    d2c.GetInputPort("camera_pose").FixValue(ctx, X)
    xyz = np.asarray(d2c.GetOutputPort("point_cloud").Eval(ctx).xyzs()).T.copy()
    return xyz


def _dense_free_expectation(origin, endpoints, s=S, n=400):
    """Voxels crossed by the open segments origin->endpoint, minus the origin
    voxel and every endpoint voxel of the scan (the documented contract)."""
    endpoints = endpoints[np.isfinite(endpoints).all(axis=1)]
    t = np.linspace(0, 1, n + 1)[1:-1]
    pts = origin + t[None, :, None] * (endpoints - origin)[:, None, :]
    keys = _keys(pts.reshape(-1, 3), s)
    return keys - {_key(origin, s)} - _keys(endpoints, s)


@pytest.fixture(scope="module")
def wall_scan():
    xyz = _cloud(_depth_image())
    m = VoxelMap(voxel_size=S)
    m.integrate_rays(CAM, xyz)
    return m, xyz


# ------------------------------------------------ index/centre conventions
@pytest.mark.parametrize("s", [0.03, 0.1, 0.25, 1.0])
def test_index_and_centre_round_trip(s):
    m = VoxelMap(voxel_size=s)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-7, 7, (500, 3))
    idx = m._voxel_indices(pts)
    np.testing.assert_array_equal(idx, np.floor(pts / s).astype(int))
    centres = (idx + 0.5) * s
    np.testing.assert_array_equal(m._voxel_indices(centres), idx)
    assert np.all(np.abs(pts - centres) <= s / 2 + 1e-12)


def test_negative_coordinates_floor_not_truncate():
    m = VoxelMap(voxel_size=0.1)
    np.testing.assert_array_equal(m._voxel_indices(np.array([[-0.05, -0.15, 0.05]])),
                                  [[-1, -2, 0]])
    m.integrate(np.array([[-0.05, -0.15, 0.05]]))
    m.integrate(np.array([[-0.05, -0.15, 0.05]]))
    np.testing.assert_allclose(m.occupied_centers(), [[-0.05, -0.15, 0.05]])


def test_map_is_unbounded():
    m = VoxelMap(voxel_size=0.5)
    far = np.array([[1e4, -1e4, 250.2], [-3.3e3, 7.1, -9.9]])
    for _ in range(2):
        m.integrate(far)
    assert _keys(m.occupied_centers(), 0.5) == _keys(far, 0.5)


def test_default_voxel_size_and_thresholds():
    assert vmf.VOXEL_SIZE == pytest.approx(0.03)
    assert vmf.MIN_HITS == 2
    assert VoxelMap().s == pytest.approx(vmf.VOXEL_SIZE)


# ------------------------------------------ synthetic depth -> point cloud
def test_synthetic_depth_cloud_is_a_wall_plane():
    xyz = _cloud(_depth_image())
    assert xyz.shape == (W * H, 3)
    np.testing.assert_allclose(xyz[:, 0], CAM[0] + WALL_DEPTH, atol=1e-5)
    # Spread over the field of view, centred on the optical axis.
    assert xyz[:, 1].min() < CAM[1] - 1.0 and xyz[:, 1].max() > CAM[1] + 1.0
    assert xyz[:, 2].min() < CAM[2] - 0.8 and xyz[:, 2].max() > CAM[2] + 0.8


def test_wall_hits_are_occupied(wall_scan):
    m, xyz = wall_scan
    occ = m.occupied_centers(min_hits=1)
    assert len(occ) > 0
    assert _keys(occ) == _keys(xyz)
    wall_ix = _key([CAM[0] + WALL_DEPTH, 0, 0])[0]
    assert {k[0] for k in m.hits} == {wall_ix}
    # One scan = one observation per voxel, however many pixels land in it.
    assert set(m.hits.values()) == {1}
    assert len(m.occupied_centers()) == 0  # MIN_HITS = 2 not reached yet


def test_space_behind_the_wall_stays_unknown(wall_scan):
    m, _ = wall_scan
    wall_ix = _key([CAM[0] + WALL_DEPTH, 0, 0])[0]
    labelled = set(m.hits) | set(m.free_hits)
    assert all(k[0] <= wall_ix for k in labelled)
    assert all(k[0] < wall_ix for k in m.free_hits)


def test_free_voxels_lie_on_rays_in_front_of_hits(wall_scan):
    """Soundness: nothing is carved outside the viewing frustum or past a hit."""
    m, xyz = wall_scan
    expected = _dense_free_expectation(CAM, xyz)
    free = set(m.free_hits)
    assert free, "no free space recorded at all"
    assert free <= expected
    assert not free & set(m.hits)
    assert _key(CAM) not in free  # camera voxel is never carved


def test_space_outside_frustum_stays_unknown(wall_scan):
    m, _ = wall_scan
    labelled = set(m.hits) | set(m.free_hits)
    for k in [(5, 15, 10), (5, -15, 10), (5, 0, 25), (5, 0, -5), (-3, 0, 10)]:
        assert k not in labelled


def test_ray_carving_covers_space_between_camera_and_wall(wall_scan):
    m, xyz = wall_scan
    expected = _dense_free_expectation(CAM, xyz)
    free = set(m.free_hits)
    coverage = len(free & expected) / len(expected)
    assert coverage >= 0.9, f"only {coverage:.0%} of the swept voxels were marked free"


def test_optical_axis_voxels_are_free(wall_scan):
    m, _ = wall_scan
    wall_ix = _key([CAM[0] + WALL_DEPTH, 0, 0])[0]
    axis = {(i, 0, 10) for i in range(1, wall_ix)}
    assert axis <= set(m.free_hits)


@pytest.mark.parametrize("direction", [(1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                       (0, -1, 0), (0, 0, 1), (0, 0, -1)])
def test_axis_aligned_ray_carves_every_voxel_between(direction):
    m = VoxelMap(voxel_size=1.0)
    origin = np.array([0.5, 0.5, 0.5])
    end = origin + 4.0 * np.asarray(direction, float)
    m.integrate_rays(origin, end[None, :])
    between = {tuple(int(v) for v in np.floor(origin + k * np.asarray(direction)))
               for k in (1, 2, 3)}
    assert between <= set(m.free_hits)
    assert set(m.hits) == {_key(end, 1.0)}


def test_invalid_depth_pixels_label_nothing():
    """Missing returns (inf / NaN / 0) are not evidence of free space."""
    img = _depth_image()
    img.mutable_data[:, : W // 2] = np.inf
    img.mutable_data[: H // 2, W // 2:] = np.nan
    img.mutable_data[H // 2:, W // 2:] = 0.0
    xyz = _cloud(img)
    m = VoxelMap(voxel_size=S)
    m.integrate_rays(CAM, xyz)
    assert m.hits == {} and m.free_hits == {}


def test_partial_invalid_depth_only_labels_valid_half():
    img = _depth_image()
    img.mutable_data[:, : W // 2] = np.inf  # left half of image = world +y
    xyz = _cloud(img)
    m = VoxelMap(voxel_size=S)
    m.integrate_rays(CAM, xyz)
    assert m.hits
    cam_iy = _key(CAM)[1]
    assert all(k[1] <= cam_iy for k in m.hits)


def test_near_obstacle_shadows_wall():
    """A box in front of part of the wall: its face is occupied, the wall
    behind it is never labelled."""
    img = _depth_image()
    img.mutable_data[8:16, 12:20] = 1.0  # central patch at 1 m
    xyz = _cloud(img)
    m = VoxelMap(voxel_size=S)
    m.integrate_rays(CAM, xyz)
    near_ix = _key([CAM[0] + 1.0, 0, 0])[0]
    wall_ix = _key([CAM[0] + WALL_DEPTH, 0, 0])[0]
    assert {k[0] for k in m.hits} == {near_ix, wall_ix}
    # Wall voxels directly behind the box (on the optical axis) are unknown.
    assert (wall_ix, 0, 10) not in m.hits and (wall_ix, 0, 10) not in m.free_hits
    # Nothing between the box and the wall along the axis is free.
    assert all((i, 0, 10) not in m.free_hits for i in range(near_ix + 1, wall_ix + 1))


# ------------------------------------------------- repeated / mixed updates
def test_repeated_scans_accumulate_consistently():
    xyz = _cloud(_depth_image())
    once, thrice = VoxelMap(S), VoxelMap(S)
    once.integrate_rays(CAM, xyz)
    for _ in range(3):
        thrice.integrate_rays(CAM, xyz)
    assert set(thrice.hits) == set(once.hits)
    assert set(thrice.free_hits) == set(once.free_hits)
    assert all(v == 3 for v in thrice.hits.values())
    assert all(v == 3 for v in thrice.free_hits.values())
    assert _keys(thrice.occupied_centers(min_hits=3)) == _keys(once.occupied_centers(min_hits=1))
    assert len(thrice.occupied_centers(min_hits=4)) == 0
    assert _keys(thrice.observed_free_centers(min_hits=3)) == _keys(once.observed_free_centers())


def test_scan_order_does_not_matter():
    a = _cloud(_depth_image(2.0))
    b = _cloud(_depth_image(1.4), RigidTransform(R_LOOK_X, CAM + [0.0, 0.3, 0.0]))
    m1, m2 = VoxelMap(S), VoxelMap(S)
    m1.integrate_rays(CAM, a)
    m1.integrate_rays(CAM + [0.0, 0.3, 0.0], b)
    m2.integrate_rays(CAM + [0.0, 0.3, 0.0], b)
    m2.integrate_rays(CAM, a)
    assert m1.hits == m2.hits and m1.free_hits == m2.free_hits


def test_occupied_evidence_always_overrides_free_evidence():
    xyz_far = _cloud(_depth_image(2.0))
    xyz_near = _cloud(_depth_image(1.0))
    near_keys = _keys(xyz_near)
    for order in ((xyz_far, xyz_near), (xyz_near, xyz_far)):
        m = VoxelMap(S)
        for xyz in order:
            m.integrate_rays(CAM, xyz)
        free = _keys(m.observed_free_centers())
        assert not free & near_keys
        assert not free & set(m.hits)
    # A single hit withholds a voxel from free space even after many free scans.
    m = VoxelMap(S)
    m.integrate_rays(CAM, xyz_near)
    for _ in range(10):
        m.integrate_rays(CAM, xyz_far)
    assert not _keys(m.observed_free_centers()) & near_keys


def test_moving_camera_extends_known_space():
    m = VoxelMap(S)
    m.integrate_rays(CAM, _cloud(_depth_image()))
    n_known = len(set(m.hits) | set(m.free_hits))
    X2 = RigidTransform(R_LOOK_X, CAM + [0.0, 1.0, 0.0])
    m.integrate_rays(X2.translation(), _cloud(_depth_image(), X2))
    assert len(set(m.hits) | set(m.free_hits)) > n_known


def test_occupied_query_helpers_and_collision_threshold():
    m = VoxelMap(S)
    xyz = _cloud(_depth_image())
    m.integrate_rays(CAM, xyz)
    probe = [(Sphere(0.05), RigidTransform([CAM[0] + WALL_DEPTH, CAM[1], CAM[2]]))]
    free_probe = [(Sphere(0.05), RigidTransform([CAM[0] + 1.0, CAM[1], CAM[2]]))]
    assert not in_collision(m, probe)  # 1 scan < MIN_HITS
    assert in_collision(m, probe, min_hits=1)
    m.integrate_rays(CAM, xyz)
    assert in_collision(m, probe)
    assert not in_collision(m, free_probe)  # free space is not an obstacle
    np.testing.assert_allclose(m._occupied_centers_cached(), m.occupied_centers())
    assert m.tree().n == len(m.occupied_centers())


# ----------------------------------------------- VoxelMapper LeafSystem
def _mapper_with_inputs(xyz, geoms=(), body_poses=(RigidTransform(),), period=0.1):
    m = VoxelMap(S)
    mapper = VoxelMapper(m, list(geoms), period=period)
    ctx = mapper.CreateDefaultContext()
    pc = PointCloud(len(xyz), Fields(BaseField.kXYZs))
    pc.mutable_xyzs()[:] = xyz.T
    mapper.GetInputPort("point_cloud").FixValue(ctx, AbstractValue.Make(pc))
    mapper.GetInputPort("body_poses").FixValue(ctx, AbstractValue.Make(list(body_poses)))
    mapper.GetInputPort("camera_pose").FixValue(ctx, AbstractValue.Make(X_WC))
    return m, mapper, ctx


def test_voxel_mapper_integrates_once_per_period():
    xyz = _cloud(_depth_image())
    m, mapper, ctx = _mapper_with_inputs(xyz)
    sim = Simulator(mapper, ctx)
    sim.AdvanceTo(0.25)  # publishes at t = 0, 0.1, 0.2
    assert set(m.hits.values()) == {3}
    direct = VoxelMap(S)
    direct.integrate_rays(CAM, xyz)
    assert set(m.hits) == set(direct.hits)
    assert set(m.free_hits) == set(direct.free_hits)


def test_voxel_mapper_masks_robot_self_returns():
    xyz = _cloud(_depth_image())
    # A robot body (sphere) sitting on the wall around the optical axis.
    centre = np.array([CAM[0] + WALL_DEPTH, CAM[1], CAM[2]])
    geom = RobotCollisionGeometry(0, Sphere(0.3), RigidTransform())
    m, mapper, ctx = _mapper_with_inputs(xyz, [geom], [RigidTransform(centre)])
    Simulator(mapper, ctx).AdvanceTo(0.05)
    occ = m.occupied_centers(min_hits=1)
    assert len(occ) > 0
    # No occupied voxel within the sphere + self-mask margin.
    d = np.linalg.norm(occ - centre, axis=1)
    assert d.min() > 0.3 + vmf.SELF_MASK_MARGIN - np.sqrt(3) * S
    # Wall away from the robot is still mapped.
    assert d.max() > 1.0


def test_voxel_mapper_ignores_empty_or_invalid_cloud():
    xyz = np.full((10, 3), np.nan)
    m, mapper, ctx = _mapper_with_inputs(xyz)
    Simulator(mapper, ctx).AdvanceTo(0.15)
    assert m.hits == {} and m.free_hits == {}


# ------------------------------------------------ voxel_map_generation.py
def test_camera_pose_in_world_composes_body_and_extrinsic():
    from wimp.voxel_map_generation import X_BODY_CAM, _CameraPoseInWorld

    sys_ = _CameraPoseInWorld(X_BODY_CAM)
    ctx = sys_.CreateDefaultContext()
    X_WB = RigidTransform(RotationMatrix.MakeZRotation(0.4), [1.0, 2.0, 0.8])
    sys_.GetInputPort("body_pose").FixValue(ctx, AbstractValue.Make(X_WB))
    X = sys_.GetOutputPort("camera_pose").Eval(ctx)
    np.testing.assert_allclose(X.GetAsMatrix4(), (X_WB @ X_BODY_CAM).GetAsMatrix4(), atol=1e-12)
    # Optical +z is the camera body's +x (looking forward).
    np.testing.assert_allclose(X_BODY_CAM.rotation().matrix()[:, 2], [1, 0, 0])


def test_build_maps_floor_and_walls_from_rendered_depth():
    from wimp import voxel_map_generation as vg

    diagram, plant, scene_graph, voxel_map, robot_bodies = vg.build()
    assert robot_bodies
    sim = Simulator(diagram)
    sim.AdvanceTo(3 * vg.MAP_PERIOD)
    occ = voxel_map.occupied_centers()
    free = voxel_map.observed_free_centers()
    assert len(occ) > 0 and len(free) > 0
    # Everything observed is inside the room (walls are 0.1 m thick at +-5).
    assert np.all(np.abs(occ[:, :2]) <= 5.2)
    # No occupied voxel on the robot itself (self-mask): the base starts at
    # (-3.5, 0) with a 0.8 x 0.6 m chassis.
    on_robot = (np.abs(occ[:, 0] + 3.5) < 0.35) & (np.abs(occ[:, 1]) < 0.25) & (occ[:, 2] < 0.3)
    assert not on_robot.any()
