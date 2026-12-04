"""D-030: count-aware Bayes update for looks that do not trigger detection.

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
    depth[:, nbv.IMG_W // 2:][::2] = np.nan    # smoke dropouts on every other row (D-029)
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
