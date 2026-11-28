"""Tests for the independent, conservative 2D base safety map."""

import numpy as np

from wimp.planning.conservative_base_map import (
    CellState,
    ConservativeBaseMap,
)


def test_unknown_cells_are_not_safe():
    grid = ConservativeBaseMap(resolution=0.1, footprint_radius=0.0,
                               clearance=0.0)
    assert not grid.is_safe([0.05, 0.05])

    grid.observe_free_cells([(0, 0)])
    assert grid.is_safe([0.05, 0.05])


def test_footprint_and_clearance_block_nearby_occupied_cell():
    grid = ConservativeBaseMap(resolution=0.1, footprint_radius=0.15,
                               clearance=0.05)
    base_xy = np.array([0.5, 0.5])
    cells = grid.footprint_cells(base_xy)
    assert (5, 5) in cells
    assert (7, 5) in cells  # 20 cm from center: radius + clearance.
    grid.observe_free_cells(cells)
    assert grid.is_safe(base_xy)

    grid.observe_occupied_cells([(7, 5)])
    assert grid.cell_state((7, 5)) == CellState.OCCUPIED
    assert not grid.is_safe(base_xy)


def test_occupied_observation_overrides_free_and_stays_occupied():
    grid = ConservativeBaseMap(resolution=1.0, footprint_radius=0.0,
                               clearance=0.0)
    grid.observe_free_cells([(0, 0)])
    grid.observe_occupied_cells([(0, 0)])
    grid.observe_free_cells([(0, 0)])
    assert grid.cell_state((0, 0)) == CellState.OCCUPIED


def test_world_to_cell_honors_grid_origin():
    grid = ConservativeBaseMap(resolution=0.5, footprint_radius=0.0,
                               clearance=0.0, origin_xy=(-1.0, 2.0))
    assert grid.world_to_cell([-0.75, 2.25]) == (0, 0)
