"""Conservative 2D base-position safety checks on observed map cells.

This module is deliberately independent of the 3D voxel mapper and the
privileged PlanningScene collision checker. The map receives 2D free/occupied
observations from a caller; unobserved cells remain unknown and are not
traversable. A base position is safe only when every map cell intersecting the
circumscribed stowed-robot footprint plus clearance has been observed free.

The footprint radius is an explicit input and should be measured from the
stowed robot's collision geometry about the base reference point. This module
does not guess that radius or load the robot model.
"""

from enum import IntEnum
from typing import Iterable

import numpy as np


class CellState(IntEnum):
    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2


class ConservativeBaseMap:
    """2D observed-space grid with circular, footprint-aware safety queries.

    Args:
        resolution: Square cell width in meters.
        footprint_radius: Circumscribed radius (meters) of the entire robot in
            its stowed configuration, measured from the base's (x, y) reference
            point. Include chassis, stowed arm, gripper, and camera.
        clearance: Extra radial safety margin in meters, added around the
            footprint. Defaults to 5 cm.
        origin_xy: World coordinate of the lower-left corner of cell (0, 0).

    Cells start UNKNOWN. Occupied observations take precedence over free ones;
    an occupied cell remains occupied for this static-scene map.
    """

    def __init__(self, resolution: float, footprint_radius: float,
                 clearance: float = 0.05, origin_xy=(0.0, 0.0)):
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        if footprint_radius < 0:
            raise ValueError("footprint_radius must be non-negative")
        if clearance < 0:
            raise ValueError("clearance must be non-negative")
        origin_xy = np.asarray(origin_xy, dtype=float)
        if origin_xy.shape != (2,) or not np.isfinite(origin_xy).all():
            raise ValueError("origin_xy must be a finite pair")

        self.resolution = float(resolution)
        self.footprint_radius = float(footprint_radius)
        self.clearance = float(clearance)
        self.radius = self.footprint_radius + self.clearance
        self.origin_xy = origin_xy
        self._states = {}  # (i, j) -> CellState; absent cells are UNKNOWN

    def world_to_cell(self, xy) -> tuple[int, int]:
        """Return the cell containing the world-frame point ``xy``."""
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("xy must be a finite pair")
        ij = np.floor((xy - self.origin_xy) / self.resolution).astype(int)
        return int(ij[0]), int(ij[1])

    def cell_state(self, cell) -> CellState:
        """Return a cell's state; cells with no observation are UNKNOWN."""
        key = tuple(map(int, cell))
        if len(key) != 2:
            raise ValueError("cell must contain two integer indices")
        return self._states.get(key, CellState.UNKNOWN)

    def observe_free_cells(self, cells: Iterable[tuple[int, int]]) -> None:
        """Mark cells free unless an occupied observation already exists."""
        for cell in cells:
            key = tuple(map(int, cell))
            if len(key) != 2:
                raise ValueError("each cell must contain two integer indices")
            if self._states.get(key) != CellState.OCCUPIED:
                self._states[key] = CellState.FREE

    def observe_occupied_cells(self, cells: Iterable[tuple[int, int]]) -> None:
        """Mark cells occupied; occupied evidence overrides free evidence."""
        for cell in cells:
            key = tuple(map(int, cell))
            if len(key) != 2:
                raise ValueError("each cell must contain two integer indices")
            self._states[key] = CellState.OCCUPIED

    def observe_free_points(self, points_xy) -> None:
        """Mark the cells containing observed-free world-frame XY points."""
        points_xy = np.asarray(points_xy, dtype=float)
        if points_xy.size == 0:
            return
        if points_xy.ndim != 2 or points_xy.shape[1] != 2:
            raise ValueError("points_xy must have shape (N, 2)")
        for point in points_xy[np.isfinite(points_xy).all(axis=1)]:
            self.observe_free_cells([self.world_to_cell(point)])

    def observe_occupied_points(self, points_xy) -> None:
        """Mark the cells containing observed-occupied world-frame XY points."""
        points_xy = np.asarray(points_xy, dtype=float)
        if points_xy.size == 0:
            return
        if points_xy.ndim != 2 or points_xy.shape[1] != 2:
            raise ValueError("points_xy must have shape (N, 2)")
        for point in points_xy[np.isfinite(points_xy).all(axis=1)]:
            self.observe_occupied_cells([self.world_to_cell(point)])

    def footprint_cells(self, base_xy) -> set[tuple[int, int]]:
        """Return all grid cells touched by the footprint disk at ``base_xy``.

        Cell-square intersection is tested geometrically, rather than sampling
        only cell centers, so cells partially touched by the footprint are
        conservatively included.
        """
        base_xy = np.asarray(base_xy, dtype=float)
        if base_xy.shape != (2,) or not np.isfinite(base_xy).all():
            raise ValueError("base_xy must be a finite pair")

        lower = np.floor(
            (base_xy - self.radius - self.origin_xy) / self.resolution
        ).astype(int)
        upper = np.floor(
            (base_xy + self.radius - self.origin_xy) / self.resolution
        ).astype(int)
        touched = set()
        for i in range(int(lower[0]), int(upper[0]) + 1):
            x0 = self.origin_xy[0] + i * self.resolution
            x1 = x0 + self.resolution
            dx = max(x0 - base_xy[0], 0.0, base_xy[0] - x1)
            for j in range(int(lower[1]), int(upper[1]) + 1):
                y0 = self.origin_xy[1] + j * self.resolution
                y1 = y0 + self.resolution
                dy = max(y0 - base_xy[1], 0.0, base_xy[1] - y1)
                if dx * dx + dy * dy <= self.radius * self.radius:
                    touched.add((i, j))
        return touched

    def is_safe(self, base_xy) -> bool:
        """True only if every cell touched by the stowed footprint is FREE.

        This intentionally returns False for footprints touching UNKNOWN cells.
        It checks a static base position, not the swept path between positions.
        """
        return all(self.cell_state(cell) == CellState.FREE
                   for cell in self.footprint_cells(base_xy))
