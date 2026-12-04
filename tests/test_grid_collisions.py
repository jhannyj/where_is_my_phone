"""Belief cells on upward-facing surfaces (wimp/grid_collisions.py, D-019)."""

import numpy as np
import pytest

from wimp.grid_collisions import generate_top_surface_grid


@pytest.fixture(scope="module")
def grid():
    return generate_top_surface_grid()


def test_returns_diagram_builder_and_unique_cells(grid):
    diagram, builder, cells = grid
    assert diagram is not None and builder is not None
    assert cells.ndim == 2 and cells.shape[1] == 3
    assert len(np.unique(np.round(cells, 6), axis=0)) == len(cells)
    assert np.all(np.isfinite(cells))


def test_floor_cells_cover_room_on_regular_grid_with_inset(grid):
    _, _, cells = grid
    floor = cells[np.abs(cells[:, 2]) < 1e-6]
    # 10 m x 10 m floor, 0.1 m spacing, 0.05 m inset: 100 x 100 cells.
    assert len(floor) == 10000
    assert floor[:, 0].min() == pytest.approx(-4.95)
    assert floor[:, 0].max() == pytest.approx(4.95)
    np.testing.assert_allclose((floor[:, :2] + 0.05) / 0.1,
                               np.round((floor[:, :2] + 0.05) / 0.1), atol=1e-6)


def test_coffee_table_top_cells(grid):
    _, _, cells = grid
    table = cells[(np.abs(cells[:, 2] - 0.45) < 1e-6)
                  & (cells[:, 0] > 2.4) & (cells[:, 0] < 3.2)
                  & (np.abs(cells[:, 1]) < 0.7)]
    # Table top x 2.5..3.1, y -0.6..0.6, inset 0.05.
    assert len(table) > 50
    assert table[:, 0].min() >= 2.55 - 1e-6 and table[:, 0].max() <= 3.05 + 1e-6
    assert table[:, 1].min() >= -0.55 - 1e-6 and table[:, 1].max() <= 0.55 + 1e-6


def test_custom_spacing_changes_density(grid):
    _, _, cells = grid
    _, _, coarse = generate_top_surface_grid(grid_size=0.2, edge_inset=0.05)
    assert 0.2 * len(cells) < len(coarse) < 0.35 * len(cells)


def test_phone_is_not_a_surface(grid):
    _, _, cells = grid
    # Default phone pose: (2.85, -0.3), top at z ~ 0.466.
    near_phone = np.linalg.norm(cells[:, :2] - [2.85, -0.3], axis=1) < 0.1
    assert not np.any(near_phone & (np.abs(cells[:, 2] - 0.466) < 0.01))


def test_surface_heights_are_known_furniture_tops(grid):
    _, _, cells = grid
    zs = set(np.round(np.unique(cells[:, 2]), 3))
    assert 0.0 in zs and 0.45 in zs
    assert all(0.0 <= z <= 2.5 + 1e-6 for z in zs)
