"""D-029 smoke model: distance-based haze on colour, seeded depth dropouts.

Pure numpy tests of wimp/adding_noise/smoke.py and the run_trials smoke
conditions. The two rendered cameras with smoke are tested in
tests/test_perception.py.
"""

import numpy as np
import pytest

from wimp.adding_noise import smoke as sm
from wimp.adding_noise.smoke import (
    SMOKE_GREY,
    SmokeConfig,
    apply_smoke,
    drop_depth,
    haze_color,
    transmission,
)
from wimp.NBV_Selection import red_mask


def _frame(depth_value, h=40, w=50, rgb=(140, 10, 10)):
    color = np.zeros((h, w, 4), dtype=np.uint8)
    color[:, :, :3] = rgb
    color[:, :, 3] = 255
    depth = np.full((h, w, 1), depth_value, dtype=np.float32)
    return color, depth


# ------------------------------------------------------------- haze math
def test_transmission_is_one_at_zero_distance_and_exp_of_density_times_distance():
    d = np.array([[0.0, 0.5, 1.0, 2.0, 4.0]])
    t = transmission(d, 0.9)
    assert t[0, 0] == 1.0
    np.testing.assert_allclose(t[0], np.exp(-0.9 * d[0]))
    assert np.all(np.diff(t[0]) < 0)               # strictly decreasing with distance
    # No return (beyond range) or invalid: pure smoke; no smoke: t = 1 everywhere.
    assert transmission(np.array([[np.inf, np.nan]]), 0.3).tolist() == [[0.0, 0.0]]
    assert np.all(transmission(np.array([[np.inf, 3.0]]), 0.0) == 1.0)


def test_ray_length_factor_uses_distance_along_the_pixel_ray():
    from pydrake.all import CameraInfo

    info = CameraInfo(width=320, height=240, fov_y=np.pi / 3)
    f = sm.ray_length_factor(info)
    assert f.shape == (240, 320)
    assert f.min() == pytest.approx(1.0, abs=1e-3)   # optical centre
    corner = np.hypot(np.hypot(160 / info.focal_x(), 120 / info.focal_y()), 1.0)
    assert f[0, 0] == pytest.approx(corner, rel=1e-2)


def test_colour_moves_toward_smoke_grey_with_distance():
    s = SmokeConfig(0.6)
    reds = []
    for d in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        color, depth = _frame(d)
        out = haze_color(color, depth, s)
        assert out.dtype == color.dtype and out.shape == color.shape
        assert np.all(out[:, :, 3] == 255)          # alpha untouched
        t = np.exp(-s.density * d)
        expect = np.rint(t * np.array([140, 10, 10]) + (1 - t) * SMOKE_GREY)
        np.testing.assert_array_equal(out[0, 0, :3], expect)
        reds.append(out[0, 0, :3].astype(float))
    dist_to_grey = [np.abs(c - SMOKE_GREY).sum() for c in reds]
    assert all(a > b for a, b in zip(dist_to_grey, dist_to_grey[1:]))
    assert dist_to_grey[-1] < 5                      # 8 m in smoke 0.6: almost all grey


def test_smoke_zero_is_the_identity():
    rng = np.random.default_rng(0)
    color = rng.integers(0, 256, (30, 40, 4), dtype=np.uint8)
    depth = rng.uniform(0.2, 5.0, (30, 40, 1)).astype(np.float32)
    depth[0, 0, 0] = np.inf
    gen = np.random.default_rng(1)
    state = gen.bit_generator.state
    c2, d2 = apply_smoke(color, depth, SmokeConfig(0.0), gen)
    np.testing.assert_array_equal(c2, color)
    np.testing.assert_array_equal(d2, depth)
    assert c2 is not color and d2 is not depth
    assert gen.bit_generator.state == state        # no random draws at smoke 0


def test_depth_dropout_rate_is_one_minus_t_and_seeded():
    s = SmokeConfig(0.9)
    for d in (0.5, 1.0, 2.0):
        _, depth = _frame(d, h=200, w=200)
        out = drop_depth(depth, s, np.random.default_rng(7))
        assert out.shape == depth.shape and out.dtype == depth.dtype
        dropped = np.isnan(out)
        expected = 1.0 - np.exp(-s.density * d)
        assert dropped.mean() == pytest.approx(expected, abs=0.01)
        # Kept returns are exact: smoke never moves a depth value.
        np.testing.assert_array_equal(out[~dropped], depth[~dropped])
        # Same seed, same dropouts; another seed, other dropouts.
        again = drop_depth(depth, s, np.random.default_rng(7))
        np.testing.assert_array_equal(np.isnan(again), dropped)
        other = drop_depth(depth, s, np.random.default_rng(8))
        assert not np.array_equal(np.isnan(other), dropped)


def test_no_return_and_too_close_pixels_are_kept():
    depth = np.array([[np.inf, 0.0, 3.0]] * 500, dtype=np.float32)
    out = drop_depth(depth, SmokeConfig(0.9), np.random.default_rng(0))
    assert np.all(np.isinf(out[:, 0])) and np.all(out[:, 1] == 0.0)
    assert np.isnan(out[:, 2]).mean() > 0.9


def test_haze_never_creates_red_and_removes_far_red():
    """Grey smoke (A = SMOKE_GREY < RED_MIN_INTENSITY) can only take pixels
    out of the red mask: a pixel's red test is monotone in t."""
    rng = np.random.default_rng(3)
    color = rng.integers(0, 256, (60, 60, 3), dtype=np.uint8)
    color[:20, :, :] = (92, 8, 8)                  # the rendered phone's typical colour
    depth = rng.uniform(0.1, 5.0, (60, 60)).astype(np.float32)
    before = red_mask(color)
    for level in (0.3, 0.6, 0.9):
        after = red_mask(haze_color(color, depth, SmokeConfig(level)))
        assert not np.any(after & ~before)
    near, far = color.copy(), color.copy()
    near_d = np.full((60, 60), 0.3, dtype=np.float32)
    far_d = np.full((60, 60), 4.0, dtype=np.float32)
    assert red_mask(haze_color(near, near_d, SmokeConfig(0.9)))[:20].all()
    assert not red_mask(haze_color(far, far_d, SmokeConfig(0.9)))[:20].any()


@pytest.mark.parametrize("level", [-0.1, 1.5, float("nan")])
def test_smoke_config_rejects_bad_levels(level):
    with pytest.raises(ValueError):
        SmokeConfig(level)


def test_density_is_linear_in_the_smoke_level():
    densities = [SmokeConfig(l).density for l in sm.SMOKE_LEVELS]
    assert densities[0] == 0.0
    np.testing.assert_allclose(densities, np.array(sm.SMOKE_LEVELS) * sm.DENSITY_PER_LEVEL)
    assert sm.as_smoke(None) == SmokeConfig() and sm.as_smoke(0.3) == SmokeConfig(0.3)


# ------------------------------------------------------------- run_trials
def test_run_trials_default_conditions_are_the_smoke_levels():
    from wimp.adding_noise import run_trials as rt

    conds = rt.build_smoke_conditions(rt.DEFAULT_SMOKE_LEVELS)
    assert [c.smoke for c in conds] == [0.0, 0.3, 0.6, 0.9]
    assert all(c.mode == "none" and c.sigma == 0.0 for c in conds)
    for bad in ([], [1.2], [0.3, 0.3], [float("nan")]):
        with pytest.raises(ValueError):
            rt.build_smoke_conditions(bad)
