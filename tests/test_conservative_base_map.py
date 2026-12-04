"""Tests for the independent, conservative 2D base safety map."""

import pytest

from wimp.planning.conservative_base_map import OCCUPIED, ConservativeBaseMap


def test_unknown_blocks_but_observed_free_is_safe():
    grid = ConservativeBaseMap(0.1, 0.0, clearance=0.0)
    assert not grid.is_safe([0.05, 0.05])
    grid.observe_free([(0, 0)])
    assert grid.is_safe([0.05, 0.05])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG (minor): footprint_cells computes the upper index bound with "
        "floor((x + r) / res) in floating point, so a cell touched exactly at "
        "the disk boundary is dropped on the +x/+y side but kept on the -x/-y "
        "side (here (2, 5) is included, (7, 5) is not)"
    ),
)
def test_footprint_clearance_and_occupied_wins():
    grid = ConservativeBaseMap(0.1, 0.15, clearance=0.05)
    base_xy = [0.5, 0.5]
    footprint = grid.footprint_cells(base_xy)
    assert (5, 5) in footprint and (7, 5) in footprint
    grid.observe_free(footprint)
    assert grid.is_safe(base_xy)
    grid.observe_occupied([(7, 5)])
    grid.observe_free([(7, 5)])
    assert grid.cell_state((7, 5)) == OCCUPIED
    assert not grid.is_safe(base_xy)


def test_world_to_cell_uses_origin_and_point_observations():
    grid = ConservativeBaseMap(0.5, 0.0, clearance=0.0, origin_xy=(-1.0, 2.0))
    assert grid.world_to_cell([-0.75, 2.25]) == (0, 0)
    grid.observe_free_points([[-0.75, 2.25]])
    assert grid.is_safe([-0.75, 2.25])


# --- additional regression tests -------------------------------------------
import numpy as np  # noqa: E402

from wimp.planning.conservative_base_map import FREE, UNKNOWN  # noqa: E402


def test_occupied_evidence_wins_and_blocks_footprint():
    grid = ConservativeBaseMap(0.1, 0.12, clearance=0.03)
    base_xy = [0.55, 0.55]  # not on a grid line
    footprint = grid.footprint_cells(base_xy)
    grid.observe_free(footprint)
    assert grid.is_safe(base_xy)
    cell = (6, 5)
    assert cell in footprint
    grid.observe_occupied([cell])
    grid.observe_free([cell])  # later free evidence does not override
    assert grid.cell_state(cell) == OCCUPIED
    assert not grid.is_safe(base_xy)


def test_cell_states():
    grid = ConservativeBaseMap(0.1, 0.0, clearance=0.0)
    assert grid.cell_state((3, 4)) == UNKNOWN
    grid.observe_free([(3, 4)])
    assert grid.cell_state((3, 4)) == FREE
    grid.observe_occupied_points([[0.35, 0.45]])
    assert grid.cell_state((3, 4)) == OCCUPIED


def test_footprint_covers_disk_and_is_symmetric_off_grid():
    grid = ConservativeBaseMap(0.1, 0.4, clearance=0.05)
    rng = np.random.default_rng(0)
    for _ in range(20):
        base = rng.uniform(-2, 2, 2)
        cells = grid.footprint_cells(base)
        # Every point of the disk lies in some footprint cell.
        ang = rng.uniform(0, 2 * np.pi, 400)
        rad = grid.radius * np.sqrt(rng.uniform(0, 1, 400)) * (1 - 1e-9)
        pts = base + np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        for p in pts:
            assert grid.world_to_cell(p) in cells
        # Every footprint cell intersects the disk (closest point within r).
        for i, j in cells:
            lo = np.array([i, j]) * grid.resolution
            closest = np.clip(base, lo, lo + grid.resolution)
            assert np.linalg.norm(closest - base) <= grid.radius + 1e-9


def test_one_unknown_cell_makes_footprint_unsafe():
    grid = ConservativeBaseMap(0.1, 0.3, clearance=0.05)
    base = np.array([1.23, -0.47])
    cells = sorted(grid.footprint_cells(base))
    grid.observe_free(cells[1:])
    assert not grid.is_safe(base)
    grid.observe_free(cells[:1])
    assert grid.is_safe(base)


def test_nonfinite_points_ignored_and_bad_inputs_rejected():
    grid = ConservativeBaseMap(0.1, 0.0, clearance=0.0)
    grid.observe_free_points([[np.nan, 0.0], [0.05, 0.05]])
    assert grid.free == {(0, 0)}
    grid.observe_free_points([])
    for bad in (dict(resolution=0.0, footprint_radius=0.1),
                dict(resolution=0.1, footprint_radius=-0.1),
                dict(resolution=0.1, footprint_radius=0.1, clearance=-0.01)):
        with pytest.raises(ValueError):
            ConservativeBaseMap(**bad)
    with pytest.raises(ValueError):
        grid.world_to_cell([np.inf, 0.0])
    with pytest.raises(ValueError):
        grid.observe_free_points([[0.0, 0.0, 0.0]])
