"""Tests for the independent, conservative 2D base safety map."""

from wimp.planning.conservative_base_map import OCCUPIED, ConservativeBaseMap


def test_unknown_blocks_but_observed_free_is_safe():
    grid = ConservativeBaseMap(0.1, 0.0, clearance=0.0)
    assert not grid.is_safe([0.05, 0.05])
    grid.observe_free([(0, 0)])
    assert grid.is_safe([0.05, 0.05])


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
