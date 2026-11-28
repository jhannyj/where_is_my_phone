"""Conservative 2D base safety checks, independent of voxel mapping/planning.

Callers provide observed-free/occupied 2D cells. Unknown cells are blocked.
A position is safe only when every cell touched by the circular, circumscribed
stowed-robot footprint plus clearance is known free. Supply a footprint radius
measured about the base reference point; this module does not load robot models.
"""

import numpy as np

UNKNOWN = 0
FREE = 1
OCCUPIED = 2


class ConservativeBaseMap:
    def __init__(self, resolution, footprint_radius, clearance=0.05,
                 origin_xy=(0.0, 0.0)):
        if resolution <= 0 or footprint_radius < 0 or clearance < 0:
            raise ValueError("resolution must be positive; radii non-negative")
        self.resolution = float(resolution)
        self.radius = float(footprint_radius + clearance)
        self.origin_xy = np.asarray(origin_xy, dtype=float)
        if self.origin_xy.shape != (2,) or not np.isfinite(self.origin_xy).all():
            raise ValueError("origin_xy must be a finite pair")
        self.free = set()
        self.occupied = set()

    def world_to_cell(self, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("xy must be a finite pair")
        return tuple(np.floor((xy - self.origin_xy) / self.resolution).astype(int))

    def cell_state(self, cell):
        cell = tuple(map(int, cell))
        if cell in self.occupied:
            return OCCUPIED
        return FREE if cell in self.free else UNKNOWN

    def observe_free(self, cells):
        """Record free cells; occupied evidence always takes precedence."""
        self.free.update(tuple(map(int, cell)) for cell in cells)

    def observe_occupied(self, cells):
        """Record occupied cells, overriding any free observations."""
        self.occupied.update(tuple(map(int, cell)) for cell in cells)
        self.free.difference_update(self.occupied)

    def observe_free_points(self, points_xy):
        self.observe_free(self.world_to_cell(p) for p in self._points(points_xy))

    def observe_occupied_points(self, points_xy):
        self.observe_occupied(self.world_to_cell(p) for p in self._points(points_xy))

    @staticmethod
    def _points(points_xy):
        points_xy = np.asarray(points_xy, dtype=float)
        if points_xy.size == 0:
            return np.empty((0, 2))
        if points_xy.ndim != 2 or points_xy.shape[1] != 2:
            raise ValueError("points_xy must have shape (N, 2)")
        return points_xy[np.isfinite(points_xy).all(axis=1)]

    def footprint_cells(self, base_xy):
        """Grid cells intersecting the footprint disk plus clearance."""
        base_xy = np.asarray(base_xy, dtype=float)
        if base_xy.shape != (2,) or not np.isfinite(base_xy).all():
            raise ValueError("base_xy must be a finite pair")
        lo = np.floor((base_xy - self.radius - self.origin_xy) / self.resolution).astype(int)
        hi = np.floor((base_xy + self.radius - self.origin_xy) / self.resolution).astype(int)
        cells = set()
        for i in range(lo[0], hi[0] + 1):
            x0 = self.origin_xy[0] + i * self.resolution
            dx = max(x0 - base_xy[0], 0.0, base_xy[0] - x0 - self.resolution)
            for j in range(lo[1], hi[1] + 1):
                y0 = self.origin_xy[1] + j * self.resolution
                dy = max(y0 - base_xy[1], 0.0, base_xy[1] - y0 - self.resolution)
                if dx * dx + dy * dy <= self.radius * self.radius:
                    cells.add((int(i), int(j)))
        return cells

    def is_safe(self, base_xy):
        """Only a wholly observed-free footprint is considered safe."""
        return all(cell in self.free and cell not in self.occupied
                   for cell in self.footprint_cells(base_xy))
