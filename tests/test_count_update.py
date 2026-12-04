"""D-030: count-aware Bayes update for looks that do not trigger detection,
with the D-031 zero-count (hurdle) term and the D-031 pixel window for
"looked at".

Synthetic camera and depth images (no rendering): the search camera of
NBV_Selection at a base pose looking along +x over a floor grid.
"""

import numpy as np
import pytest
from pydrake.all import CameraInfo, RigidTransform, RotationMatrix

from wimp import NBV_Selection as nbv
from wimp.search_voxel_map import SearchView

MODEL = nbv.CountModel(k=350.0, alpha=2.4, sigma=0.45)   # about the clear-air fit
POSE = np.array([-4.0, 0.0, 0.0])                         # facing +x


def _camera_pose(q_base):
    pos, fwd, right, up = nbv.camera_frames(q_base)
    return RigidTransform(RotationMatrix(np.column_stack([right[0], -up[0], fwd[0]])), pos[0])


def _view(depth=None, n=0):
    info = CameraInfo(width=nbv.IMG_W, height=nbv.IMG_H, fov_y=nbv.FOV_Y)
    if depth is None:
        depth = np.full((nbv.IMG_H, nbv.IMG_W), np.inf)   # nothing in the way
    return SearchView(found=False, red_pixels=n, depth=depth, X_WC=_camera_pose(POSE),
                      info=info)


@pytest.fixture(scope="module")
def cells():
    xs = np.arange(-4.5, 4.51, 0.25)
    return np.array([[x, y, 0.0] for x in xs for y in xs])


@pytest.fixture(scope="module")
def geometry(cells):
    rng_m, observed = nbv.observed_cells(POSE, cells, _view())
    return rng_m, observed


# ------------------------------------------------------------ count model
def test_count_pmf_is_a_distribution_with_the_fitted_median():
    n = np.arange(0, 20000)
    for d in (0.8, 1.5, 3.0, 5.0):
        p = np.array([MODEL.pmf(k, d) for k in n])
        assert np.all(p >= 0)
        assert p.sum() == pytest.approx(1.0, abs=1e-6)
        cdf = np.cumsum(p)
        median = n[np.searchsorted(cdf, 0.5)]
        assert median == pytest.approx(MODEL.median(d), rel=0.03, abs=1)
    # P(0) grows with distance; vectorised over distance.
    p0 = MODEL.pmf(0, np.array([1.0, 3.0, 6.0, 12.0]))
    assert np.all(np.diff(p0) > 0)
    with pytest.raises(ValueError):
        nbv.CountModel(k=0.0, alpha=2.0, sigma=0.5)


def test_false_red_model():
    assert nbv.false_red_pmf(0) == pytest.approx(1 - nbv.FALSE_RED_RATE)
    total = sum(nbv.false_red_pmf(k) for k in range(0, nbv.FALSE_RED_MAX_COUNT + 50))
    assert total == pytest.approx(1.0)
    assert nbv.false_red_pmf(nbv.FALSE_RED_MAX_COUNT + 1) == 0.0


# ------------------------------------------------------------ update
def test_partial_sighting_raises_the_plausible_distance_band_and_lowers_the_rest(cells, geometry):
    rng_m, observed = geometry
    n = int(round(MODEL.median(3.0)))                 # what a phone 3 m away gives
    b0 = np.full(len(cells), 1.0 / len(cells))
    b1, info = nbv.update_after_look(b0, n, POSE, cells, _view(n=n), MODEL)
    ratio = b1 / b0
    band = observed & (np.abs(rng_m - 3.0) < 0.3)
    near = observed & (rng_m < 1.55)                  # median count there >= 2x n
    out_of_view = ~np.isfinite(rng_m)
    assert band.sum() > 10 and near.sum() > 3 and out_of_view.sum() > 100
    assert np.all(ratio[band] > 1.0)                  # raised
    assert np.all(ratio[out_of_view] < 1.0)           # lowered
    assert ratio[near].max() < ratio[out_of_view].min()  # a near phone would give far more px
    assert info["mass_observed_after"] > info["mass_observed_before"]
    # The best-explaining cells are at the distance whose median count is n.
    best = np.argmax(b1)
    assert rng_m[best] == pytest.approx(3.0, abs=0.35)
    assert b1.sum() == pytest.approx(1.0)


def test_zero_count_matches_the_previous_miss_update_for_near_cells(cells, geometry):
    """n = 0: a reached cell well inside the calibrated full range loses
    belief by the factor 1 - MAX_DETECT relative to unseen cells, exactly
    as the D-023/D-024 miss update did."""
    rng_m, observed = geometry
    b0 = np.full(len(cells), 1.0 / len(cells))
    b_new, _ = nbv.update_after_look(b0, 0, POSE, cells, _view(), MODEL)
    old_model = nbv.DetectionModel(1.57, 3.06, nbv.MAX_DETECT)
    b_old = nbv.update_after_observed_miss(
        b0, nbv.observed_visibility(POSE, cells, _view(), detection=old_model))
    near = observed & (rng_m < 1.5)
    unseen = ~observed
    assert near.sum() > 3
    ref_new = b_new[unseen][0]
    ref_old = b_old[unseen][0]
    np.testing.assert_allclose(b_new[near] / ref_new, b_old[near] / ref_old, rtol=1e-3)
    np.testing.assert_allclose(b_new[near] / ref_new, 1 - nbv.MAX_DETECT, rtol=1e-3)
    # Unseen cells are all treated alike, as before.
    assert np.allclose(b_new[unseen], ref_new)


def test_cells_hidden_or_dropped_out_are_not_updated_as_observed(cells, geometry):
    rng_m, observed = geometry
    depth = np.full((nbv.IMG_H, nbv.IMG_W), np.inf)
    depth[:, : nbv.IMG_W // 2] = 0.5           # something 0.5 m in front of the left half
    # Smoke dropouts (D-029) in 4-row bands on the right half: cells whose
    # whole 3 x 3 pixel window dropped out are not observed (D-031 window).
    depth[(np.arange(nbv.IMG_H) // 4) % 2 == 0, nbv.IMG_W // 2:] = np.nan
    view = _view(depth)
    _, obs2 = nbv.observed_cells(POSE, cells, view)
    assert obs2.sum() < observed.sum() and not np.any(obs2 & ~observed)
    n = int(round(MODEL.median(3.0)))
    b0 = np.full(len(cells), 1.0 / len(cells))
    b1, _ = nbv.update_after_look(b0, n, POSE, cells, _view(depth, n), MODEL)
    lost = observed & ~obs2
    # Hidden or dropped-out cells get the same likelihood as unseen cells.
    unseen = ~observed
    assert np.allclose(b1[lost], b1[unseen][0])


def test_likelihood_is_floored_so_no_cell_is_ever_eliminated(cells, geometry):
    rng_m, observed = geometry
    b = np.full(len(cells), 1.0 / len(cells))
    for n in (0, 0, 0, 5, 60, 0, 99):
        b, _ = nbv.update_after_look(b, n, POSE, cells, _view(n=n), MODEL)
        assert np.all(b > 0) and b.sum() == pytest.approx(1.0)
    lik = nbv.count_likelihood(60, rng_m, observed, MODEL)
    floor = nbv.COUNT_MODEL_FLOOR * nbv.false_red_pmf(60)
    assert lik[observed].min() >= floor * (1 - 1e-9)


# ------------------------------------------------------------ D-031 window
def _pixel_of(cell):
    view = _view()
    p_C = view.X_WC.inverse().multiply(np.asarray(cell, float))
    u = view.info.focal_x() * p_C[0] / p_C[2] + view.info.center_x()
    v = view.info.focal_y() * p_C[1] / p_C[2] + view.info.center_y()
    return int(np.rint(u)), int(np.rint(v))


def test_dropped_out_centre_pixel_with_reached_neighbours_still_counts_as_observed(
        cells, geometry):
    """D-031: a cell counts as looked at if any pixel in the 3 x 3 window
    around its projection reached it, so one dropped-out pixel (smoke, NaN)
    no longer turns the phone's cell into an unseen cell. If the whole window
    dropped out, the cell is not observed."""
    from wimp.search_voxel_map import OBSERVED_WINDOW_PX, cells_reached_by_depth

    assert OBSERVED_WINDOW_PX == 3
    rng_m, observed = geometry
    i = int(np.flatnonzero(observed & (np.abs(rng_m - 2.0) < 0.15))[0])
    u, v = _pixel_of(cells[i])
    view = _view()
    centre_out = np.full((nbv.IMG_H, nbv.IMG_W), np.inf)
    centre_out[v, u] = np.nan
    window_out = np.full((nbv.IMG_H, nbv.IMG_W), np.inf)
    window_out[v - 1:v + 2, u - 1:u + 2] = np.nan
    cell = cells[i:i + 1]
    assert cells_reached_by_depth(centre_out, view.X_WC, view.info, cell)[0]
    assert not cells_reached_by_depth(centre_out, view.X_WC, view.info, cell, window=1)[0]
    assert not cells_reached_by_depth(window_out, view.X_WC, view.info, cell)[0]
    # A neighbour that sees a surface in front of the cell does not count.
    blocked = window_out.copy()
    blocked[v, u + 1] = 0.5
    assert not cells_reached_by_depth(blocked, view.X_WC, view.info, cell)[0]
    blocked[v + 1, u] = np.inf
    assert cells_reached_by_depth(blocked, view.X_WC, view.info, cell)[0]
    # The count-aware update uses the same test: the cell with a dropped
    # centre pixel gets the count likelihood, like any observed cell.
    _, obs = nbv.observed_cells(POSE, cells, _view(centre_out))
    assert obs[i]
    _, obs = nbv.observed_cells(POSE, cells, _view(window_out))
    assert not obs[i]
    with pytest.raises(ValueError):
        cells_reached_by_depth(centre_out, view.X_WC, view.info, cell, window=2)


# ------------------------------------------------------------ D-031 hurdle
HURDLE = nbv.CountModel(k=170.0, alpha=3.3, sigma=0.45, zero_a=-100.0, zero_b=40.0)


def test_hurdle_pmf_is_a_distribution_with_a_logistic_zero_mass():
    n = np.arange(0, 20000)
    for d in (0.8, 1.5, 2.4, 2.5, 2.6, 4.0):
        p = np.array([float(HURDLE.pmf(k, d)) for k in n])
        p0 = 1.0 / (1.0 + np.exp(-(HURDLE.zero_a + HURDLE.zero_b * d)))
        assert p[0] == pytest.approx(p0, rel=1e-9, abs=1e-300)
        assert float(HURDLE.p_zero(d)) == pytest.approx(p0, rel=1e-9, abs=1e-300)
        assert np.all(p >= 0) and p.sum() == pytest.approx(1.0, abs=1e-6)
        cdf = np.cumsum(p)
        median = n[np.searchsorted(cdf, 0.5)]
        assert median == pytest.approx(float(np.rint(HURDLE.median(d))), abs=1)
    assert float(HURDLE.median(4.0)) == 0.0            # P(0) ~ 1 there
    # Without the zero term the model is D-030's (median k d^-alpha).
    plain = nbv.CountModel(170.0, 3.3, 0.45)
    assert not plain.hurdle and HURDLE.hurdle
    assert float(plain.median(2.0)) == pytest.approx(170.0 * 2.0 ** -3.3)
    with pytest.raises(ValueError):
        nbv.CountModel(170.0, 3.3, 0.45, zero_a=-1.0)


def test_hurdle_blank_look_rules_out_near_cells_and_spares_cells_beyond_its_range(
        cells, geometry):
    """D-031: with the zero term, a blank look (n = 0) lowers observed cells
    the camera would have seen (P(0) ~ 0) by the old miss factor, and leaves
    observed cells beyond the range where the phone always gives 0 px
    (P(0) ~ 1) as they were: in smoke a blank far look says nothing."""
    rng_m, observed = geometry
    b0 = np.full(len(cells), 1.0 / len(cells))
    b1, _ = nbv.update_after_look(b0, 0, POSE, cells, _view(), HURDLE)
    ref = b1[~observed][0]                     # unseen cells
    near = observed & (rng_m < 2.0)
    far = observed & (rng_m > 3.0)
    assert near.sum() > 3 and far.sum() > 3
    np.testing.assert_allclose(b1[near] / ref, 1 - nbv.MAX_DETECT, rtol=0.02)
    np.testing.assert_allclose(b1[far] / ref, 1.0, atol=0.02)
