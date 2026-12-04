"""World-frame voxel mapping and collision checks against robot collision geometry.

Occupied voxels are conservatively checked against the robot's registered
Drake collision shapes. This module deliberately has no scene/model loading at
import time; callers provide the plant, scene graph, body poses, and point cloud.
"""

from typing import NamedTuple, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pydrake.all import AbstractValue, LeafSystem, PointCloud, RigidTransform
from pydrake.geometry import Box, Capsule, Convex, Cylinder, Mesh, Sphere

VOXEL_SIZE = 0.03
MIN_HITS = 2
MAP_PERIOD = 0.1
SELF_MASK_MARGIN = 0.05
# Rays per chunk in integrate_rays: bounds temporary arrays (about
# RAY_CHUNK x ray length / half a voxel samples); 2048 keeps them to a few
# MB and the per-chunk Python overhead low.
RAY_CHUNK = 2048


class RobotCollisionGeometry(NamedTuple):
    """A Drake collision shape attached to a body, with its body-frame pose."""

    body_index: int
    shape: object
    X_BG: RigidTransform


_PACK_BITS = 21
_PACK_OFFSET = 1 << (_PACK_BITS - 1)


def _unique_rows(idx):
    """np.unique(idx, axis=0) for (N, 3) int voxel indices, but fast.

    Row-wise unique sorts a structured view and dominated map-update time
    (~0.5 s per depth image); packing each index triple into one int64 sorts
    plain integers instead. Falls back to the row-wise version for indices
    beyond +-2^20 voxels.
    """
    idx = np.asarray(idx, dtype=np.int64).reshape((-1, 3))
    if len(idx) == 0:
        return idx
    shifted = idx + _PACK_OFFSET
    if shifted.min() < 0 or shifted.max() >= (1 << _PACK_BITS):
        return np.unique(idx, axis=0)
    codes = (shifted[:, 0] << (2 * _PACK_BITS)) | (shifted[:, 1] << _PACK_BITS) | shifted[:, 2]
    codes = np.unique(codes)
    mask = (1 << _PACK_BITS) - 1
    return np.column_stack((
        (codes >> (2 * _PACK_BITS)) & mask,
        (codes >> _PACK_BITS) & mask,
        codes & mask,
    )) - _PACK_OFFSET


def _rows_in(a, b):
    """(len(a),) bool: is each index row of ``a`` also a row of ``b``?"""
    a = np.asarray(a, dtype=np.int64).reshape((-1, 3))
    b = np.asarray(b, dtype=np.int64).reshape((-1, 3))
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), dtype=bool)
    both = np.vstack((a, b)) + _PACK_OFFSET
    if both.min() < 0 or both.max() >= (1 << _PACK_BITS):
        b_set = {tuple(k) for k in b.tolist()}
        return np.array([tuple(k) in b_set for k in a.tolist()], dtype=bool)
    codes = (both[:, 0] << (2 * _PACK_BITS)) | (both[:, 1] << _PACK_BITS) | both[:, 2]
    return np.isin(codes[:len(a)], codes[len(a):])


class VoxelMap:
    def __init__(self, voxel_size: float = VOXEL_SIZE):
        if voxel_size <= 0:
            raise ValueError("voxel_size must be positive")
        self.s = float(voxel_size)
        self.hits = {}  # (i, j, k) -> occupied endpoint observations
        self.free_hits = {}  # (i, j, k) -> free-space ray observations
        self._tree = None
        self._occupied = np.empty((0, 3))
        self._dirty = True

    def _voxel_indices(self, pts_W):
        return np.floor(pts_W / self.s).astype(int)

    def integrate(self, pts_W):
        """Integrate Nx3 world-frame occupied points into the hit map."""
        pts_W = np.asarray(pts_W)
        if pts_W.size == 0:
            return
        if pts_W.ndim != 2 or pts_W.shape[1] != 3:
            raise ValueError("pts_W must have shape (N, 3)")
        pts_W = pts_W[np.isfinite(pts_W).all(axis=1)]
        if len(pts_W) == 0:
            return
        idx = _unique_rows(self._voxel_indices(pts_W))
        for key in map(tuple, idx):
            self.hits[key] = self.hits.get(key, 0) + 1
        self._dirty = True

    def integrate_rays(self, origin_W, endpoints_W):
        """Record free voxels along rays and occupied endpoint observations.

        ``origin_W`` is the camera origin in world coordinates and
        ``endpoints_W`` is an Nx3 array of valid world-frame depth returns.
        The origin and endpoint voxels are not marked free. Each voxel is
        counted at most once per scan, even when many pixel rays cross it.
        Occupied returns take precedence over free-ray evidence when querying
        :meth:`observed_free_centers`.

        Returns ``(free_idx, endpoint_idx)``: the (K, 3) voxel indices this
        scan counted as free and as occupied (lets callers update derived
        maps incrementally).
        """
        none = (np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=int))
        origin_W = np.asarray(origin_W, dtype=float)
        if origin_W.shape != (3,):
            raise ValueError("origin_W must have shape (3,)")
        endpoints_W = np.asarray(endpoints_W, dtype=float)
        if endpoints_W.size == 0:
            return none
        if endpoints_W.ndim != 2 or endpoints_W.shape[1] != 3:
            raise ValueError("endpoints_W must have shape (N, 3)")
        endpoints_W = endpoints_W[np.isfinite(endpoints_W).all(axis=1)]
        if len(endpoints_W) == 0:
            return none

        endpoint_idx = _unique_rows(self._voxel_indices(endpoints_W))
        origin_idx = self._voxel_indices(origin_W[None, :])[0]
        free_parts = []
        # Sample at half-voxel spacing. Chunking keeps temporary arrays small
        # for full-resolution depth images.
        max_step = self.s * 0.5
        for start in range(0, len(endpoints_W), RAY_CHUNK):
            points = endpoints_W[start:start + RAY_CHUNK]
            delta = points - origin_W
            lengths = np.linalg.norm(delta, axis=1)
            counts = np.ceil(lengths / max_step).astype(int)
            valid = counts > 1
            if not np.any(valid):
                continue
            points, delta, counts = points[valid], delta[valid], counts[valid]
            # Samples at fractions k / count, k = 1 .. count - 1, of each ray
            # (the endpoint itself excluded). Ragged layout: each ray gets
            # exactly its own samples, no padding to the longest ray.
            per_ray = counts - 1
            rows = np.repeat(np.arange(len(points)), per_ray)
            k = (np.arange(len(rows))
                 - np.repeat(np.cumsum(per_ray) - per_ray, per_ray) + 1)
            fractions = k / counts[rows]
            samples = origin_W + fractions[:, None] * delta[rows]
            sample_idx = self._voxel_indices(samples)
            ray_ends = self._voxel_indices(points)
            # A sample is in a different voxel if ANY of its indices differs
            # (np.all here used to drop every sample sharing a row, column
            # or layer with the camera/hit voxel, so axis-aligned rays
            # carved nothing).
            keep = np.any(sample_idx != origin_idx, axis=1)
            keep &= np.any(sample_idx != ray_ends[rows], axis=1)
            if np.any(keep):
                free_parts.append(_unique_rows(sample_idx[keep]))

        # Deduplicate across pixels: one observation per voxel per scan.
        free_idx = none[0]
        if free_parts:
            free_idx = _unique_rows(np.concatenate(free_parts, axis=0))
            # Never let an endpoint from this scan also be counted as free.
            free_idx = free_idx[~_rows_in(free_idx, endpoint_idx)]
            for key in map(tuple, free_idx.tolist()):
                self.free_hits[key] = self.free_hits.get(key, 0) + 1

        for key in map(tuple, endpoint_idx.tolist()):
            self.hits[key] = self.hits.get(key, 0) + 1
        self._dirty = True
        return free_idx, endpoint_idx

    def occupied_centers(self, min_hits: int = MIN_HITS):
        keys = [k for k, n in self.hits.items() if n >= min_hits]
        if not keys:
            return np.empty((0, 3))
        return (np.asarray(keys, dtype=float) + 0.5) * self.s

    def observed_free_centers(self, min_hits: int = 1):
        """Return ray-observed free voxel centers, excluding hit voxels.

        Any voxel with an occupied endpoint observation is withheld from this
        result, even if it has not yet reached the occupied-hit threshold.
        """
        keys = [k for k, n in self.free_hits.items()
                if n >= min_hits and k not in self.hits]
        if not keys:
            return np.empty((0, 3))
        return (np.asarray(keys, dtype=float) + 0.5) * self.s

    def tree(self):
        """KD-tree of occupied voxel centers, cached until the map changes."""
        if self._dirty:
            self._occupied = self.occupied_centers()
            self._tree = cKDTree(self._occupied) if len(self._occupied) else None
            self._dirty = False
        return self._tree

    def _occupied_centers_cached(self):
        self.tree()
        return self._occupied


def robot_collision_geometries(plant, robot_body_indices, scene_graph):
    """Return each robot collision shape and its pose in its body frame."""
    inspector = scene_graph.model_inspector()
    geometries = []
    for body_index in robot_body_indices:
        body = plant.get_body(body_index)
        for geometry_id in plant.GetCollisionGeometriesForBody(body):
            geometries.append(RobotCollisionGeometry(
                int(body_index),
                inspector.GetShape(geometry_id),
                inspector.GetPoseInFrame(geometry_id),
            ))
    return geometries


def robot_geometry_poses(body_poses, geometries: Sequence[RobotCollisionGeometry]):
    """Evaluate world poses for registered robot collision geometries."""
    return [
        (geometry.shape, body_poses[geometry.body_index] @ geometry.X_BG)
        for geometry in geometries
    ]


_HULL_BOXES = {}  # id(shape) -> (shape, centre, half extents); keeps shape alive


def _hull_box(shape):
    """Axis-aligned box (centre, half extents) enclosing a Mesh/Convex shape.

    Computed in the shape's own frame from the convex hull's vertices (Drake
    applies the mesh scale). The box contains the mesh, so distances to it are
    conservative: they never report a point outside the robot when it is
    inside. The iiwa 14 links 6 and 7 use (convex) mesh collision geometry.
    """
    key = id(shape)
    if key not in _HULL_BOXES:
        hull = shape.GetConvexHull()
        vertices = np.array([hull.vertex(i) for i in range(hull.num_vertices())])
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        _HULL_BOXES[key] = (shape, (lo + hi) / 2, (hi - lo) / 2)
    _, centre, half = _HULL_BOXES[key]
    return centre, half


def _shape_bounding_radius(shape) -> float:
    """Return the radius of a sphere enclosing a supported Drake primitive."""
    if isinstance(shape, (Mesh, Convex)):
        centre, half = _hull_box(shape)
        return float(np.linalg.norm(centre) + np.linalg.norm(half))
    if isinstance(shape, Sphere):
        return float(shape.radius())
    if isinstance(shape, Box):
        return float(np.linalg.norm([
            shape.width() / 2, shape.depth() / 2, shape.height() / 2
        ]))
    if isinstance(shape, Cylinder):
        return float(np.hypot(shape.radius(), shape.length() / 2))
    if isinstance(shape, Capsule):
        return float(shape.radius() + shape.length() / 2)
    raise TypeError(
        f"Unsupported robot collision shape {type(shape).__name__}; "
        "add a conservative distance implementation before using it"
    )


def _signed_distance_to_shape(points_G, shape) -> np.ndarray:
    """Signed point-to-shape distance in the shape frame for Drake primitives.

    Negative values are inside. Cylinder and capsule axes are local z, as in
    Drake's geometry convention. Mesh and Convex shapes use the box enclosing
    their convex hull, so the result is never larger than the distance to the
    mesh itself (self-masks and collision checks err on the safe side).
    """
    p = np.asarray(points_G, dtype=float)
    if isinstance(shape, (Mesh, Convex)):
        # Conservative: distance to the enclosing box of the convex hull.
        centre, half = _hull_box(shape)
        q = np.abs(p - centre) - half
        return (np.linalg.norm(np.maximum(q, 0), axis=1)
                + np.minimum(np.max(q, axis=1), 0))
    if isinstance(shape, Sphere):
        return np.linalg.norm(p, axis=1) - shape.radius()
    if isinstance(shape, Box):
        q = np.abs(p) - np.array([
            shape.width(), shape.depth(), shape.height()
        ]) / 2
        return (np.linalg.norm(np.maximum(q, 0), axis=1)
                + np.minimum(np.max(q, axis=1), 0))
    if isinstance(shape, Cylinder):
        radial = np.linalg.norm(p[:, :2], axis=1) - shape.radius()
        axial = np.abs(p[:, 2]) - shape.length() / 2
        q = np.column_stack((radial, axial))
        return (np.linalg.norm(np.maximum(q, 0), axis=1)
                + np.minimum(np.max(q, axis=1), 0))
    if isinstance(shape, Capsule):
        z = np.clip(p[:, 2], -shape.length() / 2, shape.length() / 2)
        axis_points = np.column_stack((np.zeros(len(p)), np.zeros(len(p)), z))
        return np.linalg.norm(p - axis_points, axis=1) - shape.radius()
    raise TypeError(
        f"Unsupported robot collision shape {type(shape).__name__}; "
        "add a conservative distance implementation before using it"
    )


def _points_in_geometry_frame(points_W, X_WG):
    # Row-vector form of p_G = R_GW (p_W - p_WG).
    return (np.asarray(points_W) - X_WG.translation()) @ X_WG.rotation().matrix()


def _points_near_geometry(points_W, shape, X_WG, clearance):
    """Select points within clearance of a transformed collision shape."""
    points_W = np.asarray(points_W)
    if len(points_W) == 0:
        return np.zeros(0, dtype=bool)
    broad_radius = _shape_bounding_radius(shape) + clearance
    near = np.linalg.norm(points_W - X_WG.translation(), axis=1) <= broad_radius
    result = np.zeros(len(points_W), dtype=bool)
    if np.any(near):
        points_G = _points_in_geometry_frame(points_W[near], X_WG)
        result[near] = _signed_distance_to_shape(points_G, shape) <= clearance
    return result


def in_collision(voxel_map: VoxelMap, robot_geometry_poses_W,
                 min_hits: int = MIN_HITS) -> bool:
    """Check actual robot collision shapes against observed occupied voxels.

    The center of a voxel is checked with a radius of sqrt(3)*voxel_size/2,
    enclosing the voxel cube. This is conservative and may report a collision
    near a voxel corner. Unknown and ray-observed free space are not collision
    evidence; only occupied endpoints are checked.
    """
    centers = (voxel_map._occupied_centers_cached() if min_hits == MIN_HITS
               else voxel_map.occupied_centers(min_hits=min_hits))
    if len(centers) == 0:
        return False

    tree = voxel_map.tree() if min_hits == MIN_HITS else cKDTree(centers)
    voxel_radius = np.sqrt(3) * voxel_map.s / 2
    for shape, X_WG in robot_geometry_poses_W:
        candidates = tree.query_ball_point(
            X_WG.translation(), _shape_bounding_radius(shape) + voxel_radius
        )
        if not candidates:
            continue
        points_G = _points_in_geometry_frame(centers[candidates], X_WG)
        if np.any(_signed_distance_to_shape(points_G, shape) <= voxel_radius):
            return True
    return False


def points_inside_robot_geometry(points_W, robot_geometry_poses_W,
                                 margin: float = SELF_MASK_MARGIN):
    """Mask depth returns on or near the robot using its collision geometries."""
    points_W = np.asarray(points_W)
    masked = np.zeros(len(points_W), dtype=bool)
    for shape, X_WG in robot_geometry_poses_W:
        masked |= _points_near_geometry(points_W, shape, X_WG, margin)
    return masked


class VoxelMapper(LeafSystem):
    """Periodically integrate camera rays after masking robot self-returns."""

    def __init__(self, voxel_map: VoxelMap, robot_geometries,
                 period: float = MAP_PERIOD):
        super().__init__()
        self.map = voxel_map
        self.robot_geometries = list(robot_geometries)
        self.cloud_port = self.DeclareAbstractInputPort(
            "point_cloud", AbstractValue.Make(PointCloud()))
        self.poses_port = self.DeclareAbstractInputPort(
            "body_poses", AbstractValue.Make([RigidTransform()]))
        self.camera_pose_port = self.DeclareAbstractInputPort(
            "camera_pose", AbstractValue.Make(RigidTransform()))
        self.DeclarePeriodicPublishEvent(period, 0.0, self._update)

    def _update(self, context):
        cloud = self.cloud_port.Eval(context)
        body_poses = self.poses_port.Eval(context)
        X_WC = self.camera_pose_port.Eval(context)
        pts_W = np.asarray(cloud.xyzs()).T
        valid = np.isfinite(pts_W).all(axis=1)
        pts_W = pts_W[valid]
        if len(pts_W) == 0:
            return
        geometry_poses_W = robot_geometry_poses(body_poses, self.robot_geometries)
        pts_W = pts_W[~points_inside_robot_geometry(pts_W, geometry_poses_W)]
        if len(pts_W) == 0:
            return
        self.map.integrate_rays(X_WC.translation(), pts_W)
