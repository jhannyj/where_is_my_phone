"""Voxel map built during search from the search camera's depth (D-023).

At every visited viewpoint the search camera (D-016's virtual camera on the
base) renders a depth image. This module turns those images into a
free / occupied / unknown voxel map and answers two questions for viewpoint
selection (``wimp/NBV_Selection.py``):

* **Planning, expected visibility:** how likely is it that the ray from a
  candidate camera to a belief cell gets through? An occupied voxel on the ray
  blocks it, a free voxel lets it through, and each unknown voxel lets it
  through with probability ``UNKNOWN_PASS_PROB``
  (:meth:`SearchVoxelMap.expected_transmission`).
* **Belief update, observed visibility:** which cells did the actual depth
  image reach? Only those count as "looked at" after a miss
  (:func:`cells_reached_by_depth`), so a cell hidden behind furniture never
  loses belief.

The map itself is the team's :class:`wimp.voxel_map_functions.VoxelMap`
(endpoint hits + free-space ray carving). This module adds a dense lookup grid
over the room so rays can be marched with numpy.

Base and arm planning do NOT use this map; they stay on the known scene
(``PlanningScene``), a stated simplification (OPEN-1).

Parameters marked "provisional" are robot-level choices made while
implementing D-023 that still need team confirmation (see D-023 in
docs/DECISIONS.md).
"""

from dataclasses import dataclass, field

import numpy as np
from pydrake.all import CameraInfo, RigidTransform

from wimp.voxel_map_functions import VoxelMap, points_inside_robot_geometry

# Provisional (D-023): 0.10 m voxels, the same spacing as the belief cells
# (D-019). Finer voxels make thin furniture more exact but ray marching and
# map updates slower (cost ~ 1 / size per ray); coarser ones inflate
# furniture edges by up to one voxel and hide cells next to them.
SEARCH_VOXEL_SIZE = 0.10

# Provisional (D-023): probability that a ray gets through one voxel
# (0.10 m) of unknown space. 0.98 per 0.1 m is a mean free path of about
# 5 m (0.98 ** 50 = 0.36 = e^-1): in a furnished room a ray through unseen
# space usually travels a few metres before it meets furniture or a wall,
# and 5 m is also the camera's range. Unknown space then costs a cell at
# 2 m about a third of its value and a cell at 4 m about half, so seeing
# known-free space is preferred over guessing, but unexplored areas are
# still worth visiting. Applied per metre of unknown ray length
# (UNKNOWN_PASS_PROB ** (length / SEARCH_VOXEL_SIZE)), so the result does not
# depend on how finely the ray is sampled.
UNKNOWN_PASS_PROB = 0.98

# Provisional (D-023): planning rays aim this far above the cell. The cell
# lies on a surface whose own voxel is occupied (the depth image hit it), so
# a ray ending exactly at the cell would always be "blocked" by its own
# support. One voxel up keeps the ray out of the supporting surface's voxel
# layer; physically it asks "can the camera see the space just above the
# cell, where the phone would lie".
RAY_TARGET_LIFT = SEARCH_VOXEL_SIZE

# Provisional (D-023): a cell counts as reached by the depth image if the
# depth at its pixel is at least (cell depth - OBSERVED_DEPTH_TOL). Covers
# the depth change across one pixel on a floor seen at a grazing angle
# (~0.08 m at 4 m range) and the 1.5 cm phone itself; anything blocking the
# view by more than 10 cm in front of the cell counts as hiding it.
OBSERVED_DEPTH_TOL = 0.10

# Provisional (D-031): a cell counts as reached ("looked at") if ANY pixel in
# an OBSERVED_WINDOW_PX x OBSERVED_WINDOW_PX window centred on its projection
# (clipped to the image) has a depth return at least the cell's depth minus
# OBSERVED_DEPTH_TOL. With smoke (D-029) every depth return drops out on its
# own (probability 1 - t), so with the single pixel of D-023 a dropped pixel
# made its cell "not looked at" even though the colour image saw it; with 9
# pixels all must drop out (e.g. smoke 0.9 at 1.5 m: 26 % -> 93 % of cells
# reached). Cost: at an occluding edge a cell up to one pixel behind the edge
# counts as reached (one pixel is 1-2.5 cm at 1-2.5 m). Alternatives: 5 x 5
# (more robust to dropouts, more edge leakage); 1 (D-023's single pixel).
OBSERVED_WINDOW_PX = 3

# Provisional (D-023): one depth return makes a voxel occupied for occlusion
# (VoxelMap's collision default is 2). Rendered depth is noise-free and a
# voxel is seen only once or twice during a search; with 2, furniture seen
# once would count as unknown and be almost see-through. With depth blur
# (smoke proxy), blurred edge pixels can add spurious occupied voxels; that
# makes the planner more cautious, never over-confident.
SEARCH_MIN_HITS = 1

# Implementation details (no robotics choice): use every 2nd depth pixel
# for map updates (ray spacing at 5 m is then 4.8 cm, under half a voxel);
# march rays at half-voxel steps; dense lookup grid covering the room
# (x, y in [-5, 5] plus walls, z from below the floor to the wall tops).
DEPTH_STRIDE = 2
MARCH_STEP_FRACTION = 0.5
MAP_BOUNDS = ((-5.3, 5.3), (-5.3, 5.3), (-0.3, 2.7))
# The room interior (walls at |x|, |y| = 5, wall height 2.5 m): the volume of
# the D-025 voxel known-fraction metric (SearchVoxelMap.room_counts).
# Provisional, needs team confirmation (D-025): alternatives are only the
# space below 1.2 m, or a reachable-space denominator.
ROOM_INTERIOR = ((-5.0, 5.0), (-5.0, 5.0), (0.0, 2.5))
_MAX_SAMPLES_PER_CHUNK = 1_000_000

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


@dataclass
class SearchView:
    """One rendered search-camera frame at a visited viewpoint.

    ``depth`` is the optical-axis (z) depth image in metres, as rendered
    (inf = beyond range, 0 = too close), after any smoke (D-029: haze
    dropouts are NaN, "no data") or blur.
    ``robot_geometry_poses`` are the robot's collision shapes in world at
    that moment, used to remove the robot's own body from the depth returns.
    ``color`` is the RGB(A) frame the red pixels were counted on (for
    display only; None if not kept).
    """

    found: bool
    red_pixels: int
    depth: np.ndarray
    X_WC: RigidTransform
    info: CameraInfo
    robot_geometry_poses: list = field(default_factory=list)
    color: np.ndarray | None = None


def _depth_plane(depth):
    depth = np.asarray(depth, dtype=float)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    return depth


def depth_to_points(depth, X_WC: RigidTransform, info: CameraInfo,
                    stride: int = DEPTH_STRIDE) -> np.ndarray:
    """World-frame points of the valid depth pixels (every ``stride``-th)."""
    depth = _depth_plane(depth)
    sub = depth[::stride, ::stride]
    rows, cols = np.nonzero(np.isfinite(sub) & (sub > 0))
    if len(rows) == 0:
        return np.empty((0, 3))
    v, u = rows * stride, cols * stride
    z = depth[v, u]
    x = (u - info.center_x()) * z / info.focal_x()
    y = (v - info.center_y()) * z / info.focal_y()
    p_C = np.column_stack((x, y, z))
    return p_C @ X_WC.rotation().matrix().T + X_WC.translation()


def cells_reached_by_depth(depth, X_WC: RigidTransform, info: CameraInfo,
                           cells, tol: float = OBSERVED_DEPTH_TOL,
                           window: int = OBSERVED_WINDOW_PX) -> np.ndarray:
    """(C,) bool: did this depth image reach each cell (observed visibility)?

    A cell is reached if it projects inside the image, in front of the
    camera, and for at least one pixel in the ``window`` x ``window`` window
    around its projection (D-031; clipped to the image) the rendered ray did
    not stop more than ``tol`` in front of the cell. Pixels beyond the depth
    range (inf) pass; pixels too close (0) or invalid (NaN, e.g. a smoke
    dropout) do not (provisional, D-023: the planning model's range is the
    camera's 5 m, so a cell it counts is within range). ``window=1`` is
    D-023's single-pixel test.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd number of pixels")
    depth = _depth_plane(depth)
    cells = np.asarray(cells, dtype=float).reshape((-1, 3))
    X_CW = X_WC.inverse()
    p_C = cells @ X_CW.rotation().matrix().T + X_CW.translation()
    z = p_C[:, 2]
    reached = np.zeros(len(cells), dtype=bool)
    front = z > 1e-6
    if not np.any(front):
        return reached
    u = np.full(len(cells), -1.0)
    v = np.full(len(cells), -1.0)
    u[front] = info.focal_x() * p_C[front, 0] / z[front] + info.center_x()
    v[front] = info.focal_y() * p_C[front, 1] / z[front] + info.center_y()
    ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
    h, w = depth.shape
    in_image = front & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ui, vi, zc = ui[in_image], vi[in_image], z[in_image] - tol
    hit = np.zeros(len(ui), dtype=bool)
    half = window // 2
    for dv in range(-half, half + 1):
        for du in range(-half, half + 1):
            uu, vv = ui + du, vi + dv
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            measured = np.full(len(ui), np.nan)
            measured[inside] = depth[vv[inside], uu[inside]]
            with np.errstate(invalid="ignore"):
                hit |= measured >= zc
    reached[in_image] = hit
    return reached


class SearchVoxelMap:
    """Free / occupied / unknown voxel map grown from search-camera depth."""

    def __init__(self, voxel_size: float = SEARCH_VOXEL_SIZE,
                 bounds=MAP_BOUNDS, unknown_pass_prob: float = UNKNOWN_PASS_PROB,
                 min_hits: int = SEARCH_MIN_HITS):
        if not 0.0 <= unknown_pass_prob <= 1.0:
            raise ValueError("unknown_pass_prob must be in [0, 1]")
        self.voxels = VoxelMap(voxel_size)
        self.s = self.voxels.s
        self.unknown_pass_prob = float(unknown_pass_prob)
        self.min_hits = int(min_hits)
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        self._lo_idx = np.floor(lo / self.s).astype(int)
        self._shape = tuple(np.floor(hi / self.s).astype(int) - self._lo_idx + 1)
        self._grid = np.zeros(self._shape, dtype=np.int8)  # all unknown
        self.version = 0     # bumped on every update
        self.n_views = 0

    # ------------------------------------------------------------ updates
    def integrate(self, origin_W, points_W):
        """Carve free space along origin -> point rays and mark endpoints."""
        free_idx, hit_idx = self.voxels.integrate_rays(
            np.asarray(origin_W, float), points_W)
        if self.min_hits == 1:
            # Incremental: occupied overrides free, and one hit is enough, so
            # only this scan's voxels can change state.
            self._paint(self._grid, free_idx, FREE, keep=OCCUPIED)
            self._paint(self._grid, hit_idx, OCCUPIED)
        else:
            self._rebuild_grid()
        self.version += 1
        self.n_views += 1

    def integrate_view(self, view: SearchView, stride: int = DEPTH_STRIDE):
        """Add one rendered search view, without the robot's own body."""
        # Provisional (D-023): the robot is removed by dropping depth points
        # inside its collision geometry (alternatives: crop a fixed image
        # region, or render a robot-free depth image). Pixels with no return
        # (inf) carve no free space: no return is no evidence.
        points = depth_to_points(view.depth, view.X_WC, view.info, stride)
        if len(points) and view.robot_geometry_poses:
            points = points[~points_inside_robot_geometry(
                points, view.robot_geometry_poses)]
        self.integrate(view.X_WC.translation(), points)
        return len(points)

    def _paint(self, grid, keys, value, keep=None):
        """Set voxels ``keys`` to ``value``, except those already ``keep``."""
        keys = keys if isinstance(keys, np.ndarray) else list(keys)
        if len(keys) == 0:
            return
        idx = np.asarray(keys, dtype=int).reshape((-1, 3)) - self._lo_idx
        # The outermost layer stays unknown: march() clips samples into it.
        inside = np.all((idx >= 1) & (idx < np.asarray(self._shape) - 1), axis=1)
        idx = idx[inside]
        if keep is not None:
            idx = idx[grid[idx[:, 0], idx[:, 1], idx[:, 2]] != keep]
        grid[idx[:, 0], idx[:, 1], idx[:, 2]] = value

    def _rebuild_grid(self):
        grid = np.zeros(self._shape, dtype=np.int8)
        self._paint(grid, self.voxels.free_hits.keys(), FREE)
        # Occupied evidence overrides free evidence, as in VoxelMap.
        self._paint(grid, (k for k, n in self.voxels.hits.items()
                           if n >= self.min_hits), OCCUPIED)
        self._grid = grid

    # ------------------------------------------------------------ queries
    def state_at(self, points_W) -> np.ndarray:
        """UNKNOWN / FREE / OCCUPIED for each point (outside the grid: UNKNOWN)."""
        pts = np.asarray(points_W, dtype=float).reshape((-1, 3))
        idx = np.floor(pts / self.s).astype(np.int64) - self._lo_idx
        shape = self._shape
        inside = ((idx[:, 0] >= 0) & (idx[:, 0] < shape[0])
                  & (idx[:, 1] >= 0) & (idx[:, 1] < shape[1])
                  & (idx[:, 2] >= 0) & (idx[:, 2] < shape[2]))
        if inside.all():
            return self._grid[idx[:, 0], idx[:, 1], idx[:, 2]]
        out = np.full(len(pts), UNKNOWN, dtype=np.int8)
        idx = idx[inside]
        out[inside] = self._grid[idx[:, 0], idx[:, 1], idx[:, 2]]
        return out

    def counts(self) -> dict:
        """Number of occupied / free voxels in the room grid."""
        return {
            "occupied": int(np.count_nonzero(self._grid == OCCUPIED)),
            "free": int(np.count_nonzero(self._grid == FREE)),
            "total": int(self._grid.size),
        }

    def room_counts(self, bounds=ROOM_INTERIOR) -> dict:
        """Occupied / free / total voxels whose centres lie inside ``bounds``
        (default: the room interior, x, y in [-5, 5], z in [0, 2.5] m), and
        ``known_fraction`` = (occupied + free) / total: the D-025 voxel
        "explored" metric (evaluation only). Unlike counts(), this leaves out
        the walls, the space under the floor and the grid's border, which can
        never be seen; voxels inside furniture or above the camera's view
        still count in the total, so 1.0 is not reachable."""
        sl = []
        for axis, (lo, hi) in enumerate(bounds):
            centres = (np.arange(self._shape[axis]) + self._lo_idx[axis] + 0.5) * self.s
            inside = np.flatnonzero((centres > lo) & (centres < hi))
            sl.append(slice(int(inside[0]), int(inside[-1]) + 1))
        sub = self._grid[tuple(sl)]
        occ = int(np.count_nonzero(sub == OCCUPIED))
        free = int(np.count_nonzero(sub == FREE))
        return {"occupied": occ, "free": free, "total": int(sub.size),
                "known_fraction": (occ + free) / sub.size if sub.size else 0.0}

    def march(self, start, ends):
        """March straight segments from one point ``start`` to each of ``ends``.

        Returns ``(blocked, unknown_length)``: whether any sample lies in an
        occupied voxel, and the length (m) of the segment inside unknown
        voxels. Samples are the midpoints of equal sub-segments no longer
        than half a voxel, so a ray cannot cross a voxel layer unseen.
        Points outside the grid count as unknown.
        """
        start = np.asarray(start, dtype=float).reshape(3)
        ends = np.asarray(ends, dtype=float).reshape((-1, 3))
        n = len(ends)
        blocked = np.zeros(n, dtype=bool)
        unknown_len = np.zeros(n)
        if n == 0:
            return blocked, unknown_len
        delta = ends - start
        length = np.linalg.norm(delta, axis=1)
        counts = np.maximum(
            np.ceil(length / (self.s * MARCH_STEP_FRACTION)).astype(np.int64), 1)
        # Work in voxel units relative to the grid corner, in float32.
        origin_v = (start / self.s - self._lo_idx).astype(np.float32)
        delta_v = (delta / self.s).astype(np.float32)
        flat = self._grid.reshape(-1)
        strides = np.array([self._shape[1] * self._shape[2], self._shape[2], 1])
        upper = np.array(self._shape) - 1
        # Ragged sampling (each ray gets exactly its own number of samples),
        # in chunks of whole rays to bound memory.
        ends_cum = np.cumsum(counts)
        first = 0
        while first < n:
            base = ends_cum[first - 1] if first else 0
            stop = int(np.searchsorted(ends_cum, base + _MAX_SAMPLES_PER_CHUNK,
                                       side="right"))
            stop = max(stop, first + 1)
            c = counts[first:stop]
            ray = np.repeat(np.arange(stop - first), c)
            k = np.arange(len(ray)) - np.repeat(np.cumsum(c) - c, c)
            frac = ((k + 0.5) / np.repeat(c, c)).astype(np.float32)
            idx = np.floor(origin_v + frac[:, None] * delta_v[first:stop][ray]).astype(np.int64)
            # Out-of-grid samples land on the never-painted border (unknown).
            np.clip(idx, 0, upper, out=idx)
            state = flat[idx @ strides]
            m = stop - first
            blocked[first:stop] = np.bincount(
                ray, weights=(state == OCCUPIED), minlength=m) > 0
            unknown_len[first:stop] = np.bincount(
                ray, weights=(state == UNKNOWN), minlength=m) * (length[first:stop] / c)
            first = stop
        return blocked, unknown_len

    def expected_transmission(self, cam_pos, cells) -> np.ndarray:
        """(C,) expected probability that the ray camera -> cell gets through.

        0 if an occupied voxel is on the ray, otherwise
        UNKNOWN_PASS_PROB ** (unknown length / voxel size). The ray ends
        RAY_TARGET_LIFT above the cell (see there).
        """
        cells = np.asarray(cells, dtype=float).reshape((-1, 3))
        targets = cells + np.array([0.0, 0.0, RAY_TARGET_LIFT])
        blocked, unknown_len = self.march(cam_pos, targets)
        trans = self.unknown_pass_prob ** (unknown_len / self.s)
        trans[blocked] = 0.0
        return trans

    def occluded(self, cam_pos, cells) -> np.ndarray:
        """(C,) bool: an occupied voxel lies on the ray camera -> cell."""
        cells = np.asarray(cells, dtype=float).reshape((-1, 3))
        targets = cells + np.array([0.0, 0.0, RAY_TARGET_LIFT])
        blocked, _ = self.march(cam_pos, targets)
        return blocked
