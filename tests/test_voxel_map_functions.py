"""Unit tests for voxel occupancy and camera-ray free-space recording."""

import numpy as np
import pytest

from wimp.voxel_map_functions import VoxelMap

# Fixed 2026-12-03 (D-023 work): integrate_rays dropped free voxels sharing
# ANY index with the origin/endpoint voxel (np.all where np.any was needed),
# so axis-aligned rays recorded no free space. These were strict xfails.


def test_integrate_rays_records_free_cells_and_occupied_endpoint():
    voxel_map = VoxelMap(voxel_size=1.0)
    voxel_map.integrate_rays(np.array([0.1, 0.1, 0.1]),
                             np.array([[3.1, 0.1, 0.1]]))

    free = {tuple(np.floor(p / voxel_map.s).astype(int))
            for p in voxel_map.observed_free_centers()}
    assert (0, 0, 0) not in free  # Camera-origin voxel is excluded.
    assert (1, 0, 0) in free
    assert (2, 0, 0) in free
    assert (3, 0, 0) not in free  # Endpoint is occupied, not free.
    assert (3, 0, 0) in {
        tuple(np.floor(p / voxel_map.s).astype(int))
        for p in voxel_map.occupied_centers(min_hits=1)
    }


def test_each_voxel_counts_once_per_scan_and_occupied_takes_precedence():
    voxel_map = VoxelMap(voxel_size=1.0)
    origin = np.array([0.1, 0.1, 0.1])
    voxel_map.integrate_rays(origin, np.array([
        [3.1, 0.1, 0.1],
        [3.2, 0.2, 0.1],
    ]))

    assert voxel_map.free_hits[(1, 0, 0)] == 1
    assert voxel_map.hits[(3, 0, 0)] == 1
    assert (3, 0, 0) not in {
        tuple(np.floor(p / voxel_map.s).astype(int))
        for p in voxel_map.observed_free_centers()
    }


def test_integrate_rays_ignores_nonfinite_endpoints():
    voxel_map = VoxelMap(voxel_size=1.0)
    voxel_map.integrate_rays(np.zeros(3), np.array([[np.nan, 0.0, 0.0]]))
    assert voxel_map.hits == {}
    assert voxel_map.free_hits == {}


# --- additional regression tests -------------------------------------------
from pydrake.all import RigidTransform, RotationMatrix  # noqa: E402
from pydrake.geometry import Box, Capsule, Cylinder, Ellipsoid, Sphere  # noqa: E402

from wimp import voxel_map_functions as vmf  # noqa: E402


def _keys(centers, s):
    return {tuple(np.floor(p / s).astype(int)) for p in centers}


def test_voxel_size_must_be_positive():
    with pytest.raises(ValueError):
        VoxelMap(voxel_size=0.0)


def test_integrate_counts_hits_per_scan_and_min_hits_threshold():
    m = VoxelMap(voxel_size=0.1)
    scan = np.array([[0.05, 0.05, 0.05], [0.06, 0.04, 0.05], [1.05, 0.05, 0.05]])
    m.integrate(scan)
    assert m.hits[(0, 0, 0)] == 1  # two points in one voxel count once
    assert len(m.occupied_centers(min_hits=2)) == 0
    m.integrate(scan[:1])
    occ = m.occupied_centers(min_hits=2)
    np.testing.assert_allclose(occ, [[0.05, 0.05, 0.05]])
    assert len(m.occupied_centers(min_hits=1)) == 2
    m.integrate(np.empty((0, 3)))
    m.integrate(np.array([[np.inf, 0.0, 0.0]]))
    assert len(m.hits) == 2
    with pytest.raises(ValueError):
        m.integrate(np.zeros((3, 2)))


def test_integrate_rays_free_space_on_diagonal_ray():
    # Unaffected by the axis-aligned bug: every index changes along the ray.
    m = VoxelMap(voxel_size=1.0)
    m.integrate_rays(np.array([0.5, 0.5, 0.5]), np.array([[3.4, 3.4, 3.4]]))
    free = _keys(m.observed_free_centers(), 1.0)
    assert (1, 1, 1) in free and (2, 2, 2) in free
    assert (0, 0, 0) not in free and (3, 3, 3) not in free
    assert m.hits == {(3, 3, 3): 1}


def test_integrate_rays_validates_inputs_and_skips_nonfinite():
    m = VoxelMap(voxel_size=0.5)
    with pytest.raises(ValueError):
        m.integrate_rays(np.zeros(2), np.ones((1, 3)))
    with pytest.raises(ValueError):
        m.integrate_rays(np.zeros(3), np.ones((1, 2)))
    m.integrate_rays(np.zeros(3), np.empty((0, 3)))
    assert m.hits == {} and m.free_hits == {}


def test_free_voxels_never_include_occupied_ones():
    m = VoxelMap(voxel_size=0.2)
    rng = np.random.default_rng(0)
    origin = np.array([0.1, 0.1, 1.0])
    for _ in range(3):
        m.integrate_rays(origin, rng.uniform(-2, 2, (200, 3)))
    free = _keys(m.observed_free_centers(), 0.2)
    assert free
    assert not (free & set(m.hits))


def test_tree_cache_invalidated_on_new_data():
    m = VoxelMap(voxel_size=0.1)
    assert m.tree() is None
    pt = np.array([[0.05, 0.05, 0.05]])
    m.integrate(pt)
    m.integrate(pt)
    t1 = m.tree()
    assert t1 is not None and t1.n == 1
    m.integrate(np.array([[1.05, 0.05, 0.05]]))
    m.integrate(np.array([[1.05, 0.05, 0.05]]))
    assert m.tree().n == 2


@pytest.mark.parametrize("shape, inside, outside", [
    (Sphere(0.2), [0.1, 0.0, 0.0], [0.3, 0.0, 0.0]),
    (Box(0.4, 0.2, 0.1), [0.19, 0.09, 0.04], [0.25, 0.0, 0.0]),
    (Cylinder(0.1, 0.4), [0.05, 0.0, 0.19], [0.0, 0.0, 0.25]),
    (Capsule(0.1, 0.4), [0.0, 0.0, 0.28], [0.0, 0.0, 0.32]),
])
def test_signed_distance_sign_and_bounding_radius(shape, inside, outside):
    d = vmf._signed_distance_to_shape(np.array([inside, outside]), shape)
    assert d[0] < 0 < d[1]
    # Bounding radius encloses the shape: points beyond it are outside.
    r = vmf._shape_bounding_radius(shape)
    dirs = np.random.default_rng(1).normal(size=(50, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    assert np.all(vmf._signed_distance_to_shape(1.01 * r * dirs, shape) > 0)


def test_signed_distance_values_for_box_and_sphere():
    box = Box(2.0, 2.0, 2.0)
    d = vmf._signed_distance_to_shape(np.array([[0.0, 0, 0], [3.0, 0, 0], [2.0, 2.0, 1.0]]), box)
    np.testing.assert_allclose(d, [-1.0, 2.0, np.sqrt(2.0)])
    d = vmf._signed_distance_to_shape(np.array([[0.0, 0, 0], [0, 0, 2.0]]), Sphere(0.5))
    np.testing.assert_allclose(d, [-0.5, 1.5])


def test_unsupported_shape_raises():
    with pytest.raises(TypeError):
        vmf._shape_bounding_radius(Ellipsoid(0.1, 0.2, 0.3))
    with pytest.raises(TypeError):
        vmf._signed_distance_to_shape(np.zeros((1, 3)), Ellipsoid(0.1, 0.2, 0.3))


def test_in_collision_uses_pose_and_ignores_free_space():
    m = VoxelMap(voxel_size=0.05)
    obstacle = np.array([[1.0, 0.0, 0.5]])
    m.integrate(obstacle)
    sphere = Sphere(0.1)
    assert not vmf.in_collision(m, [(sphere, RigidTransform([1.0, 0.0, 0.5]))])  # 1 hit < MIN_HITS
    m.integrate(obstacle)
    assert vmf.in_collision(m, [(sphere, RigidTransform([1.0, 0.0, 0.5]))])
    assert vmf.in_collision(m, [(sphere, RigidTransform([1.1, 0.0, 0.5]))])
    assert not vmf.in_collision(m, [(sphere, RigidTransform([1.5, 0.0, 0.5]))])
    assert vmf.in_collision(m, [(sphere, RigidTransform([1.0, 0.0, 0.5]))], min_hits=1)
    # A long thin box only collides when rotated to point at the voxel.
    box = Box(1.0, 0.02, 0.02)
    X_along = RigidTransform([0.6, 0.0, 0.5])
    X_across = RigidTransform(RotationMatrix.MakeZRotation(np.pi / 2), [0.6, 0.0, 0.5])
    assert vmf.in_collision(m, [(box, X_along)])
    assert not vmf.in_collision(m, [(box, X_across)])
    # Free-space evidence alone is never a collision.
    free_only = VoxelMap(voxel_size=0.05)
    free_only.free_hits[(20, 0, 10)] = 5
    assert not vmf.in_collision(free_only, [(sphere, RigidTransform([1.0, 0.0, 0.5]))])


def test_points_inside_robot_geometry_masks_self_returns():
    poses = [(Sphere(0.1), RigidTransform([0.0, 0.0, 1.0]))]
    pts = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.14], [0.0, 0.0, 1.2], [2.0, 0, 0]])
    mask = vmf.points_inside_robot_geometry(pts, poses, margin=0.05)
    assert mask.tolist() == [True, True, False, False]
    assert vmf.points_inside_robot_geometry(np.empty((0, 3)), poses).shape == (0,)


def test_robot_geometry_poses_compose_body_and_geometry_frames():
    geom = vmf.RobotCollisionGeometry(1, Sphere(0.1), RigidTransform([0.0, 0.0, 0.2]))
    body_poses = [RigidTransform(), RigidTransform([1.0, 2.0, 3.0])]
    ((shape, X_WG),) = vmf.robot_geometry_poses(body_poses, [geom])
    assert isinstance(shape, Sphere)
    np.testing.assert_allclose(X_WG.translation(), [1.0, 2.0, 3.2])
