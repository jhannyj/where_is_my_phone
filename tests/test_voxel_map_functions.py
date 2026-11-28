"""Unit tests for voxel occupancy and camera-ray free-space recording."""

import numpy as np

from wimp.voxel_map_functions import VoxelMap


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
