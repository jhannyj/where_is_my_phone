"""Reeds-Shepp car steering (D-022). Pure geometry, no collision checks."""

import numpy as np
import pytest

from wimp.planning import reeds_shepp as rs

R = rs.TURNING_RADIUS


def _random_pairs(n, seed, spread=3.0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        a = np.array([*rng.uniform(-spread, spread, 2), rng.uniform(-np.pi, np.pi)])
        b = np.array([*rng.uniform(-spread, spread, 2), rng.uniform(-np.pi, np.pi)])
        yield a, b


def _assert_pose_close(p, q, atol=1e-6):
    np.testing.assert_allclose(p[:2], q[:2], atol=atol)
    assert abs(rs.wrap_angle(p[2] - q[2])) < atol


def test_segments_are_well_formed():
    for a, b in _random_pairs(100, 0):
        segs = rs.shortest_path(a, b)
        assert 1 <= len(segs) <= 3
        for kind, length in segs:
            assert kind in ("L", "R", "S")
            assert np.isfinite(length) and abs(length) > 0


@pytest.mark.parametrize("radius", [0.45, R, 0.8])
def test_path_reaches_goal(radius):
    for a, b in _random_pairs(300, 1):
        cur = a.copy()
        for kind, length in rs.shortest_path(a, b, radius):
            cur = rs._advance(cur, kind, length, radius)
        _assert_pose_close(cur, b)
        _assert_pose_close(rs.interpolate(a, b, 1.0, radius), b)
        _assert_pose_close(rs.interpolate(a, b, 0.0, radius), a, atol=1e-12)
        _assert_pose_close(rs.sample_path([a, b], r=radius)[-1], b)


def test_sample_path_respects_curvature_bound_and_never_spins_in_place():
    for a, b in _random_pairs(150, 2):
        pts = np.array(rs.sample_path([a, b], step=0.05))
        np.testing.assert_allclose(pts[0], a)
        chord = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        dyaw = np.abs(np.diff(pts[:, 2]))  # yaw is unwrapped
        # |d yaw| <= arc / r, and chord ~ arc for small steps.
        assert np.all(dyaw <= chord / R * 1.002 + 1e-9)
        # Each step is short (dense sampling for collision checks).
        assert np.all(chord <= 0.05 + 1e-9)


def test_motion_is_tangent_to_heading():
    """Car-like: no sideways slip (velocity along +-heading)."""
    for a, b in _random_pairs(60, 3):
        pts = np.array(rs.sample_path([a, b], step=0.01))
        d = np.diff(pts[:, :2], axis=0)
        mid_yaw = 0.5 * (pts[1:, 2] + pts[:-1, 2])
        lateral = -np.sin(mid_yaw) * d[:, 0] + np.cos(mid_yaw) * d[:, 1]
        assert np.all(np.abs(lateral) <= 1e-3 * np.linalg.norm(d, axis=1) + 1e-9)


def test_distance_properties():
    for a, b in _random_pairs(200, 4):
        d_ab, d_ba = rs.distance(a, b), rs.distance(b, a)
        assert d_ab >= 0
        # Never shorter than the straight line, and every radian of heading
        # change costs at least r metres of arc.
        assert d_ab >= np.hypot(*(b[:2] - a[:2])) - 1e-9
        assert d_ab >= R * abs(rs.wrap_angle(b[2] - a[2])) - 1e-9
        # Symmetric-ish: driving the reverse path is always possible.
        assert d_ba == pytest.approx(d_ab, rel=0.05, abs=1e-6)
        # Matches the summed segment lengths.
        assert d_ab == pytest.approx(sum(abs(l) for _, l in rs.shortest_path(a, b)))
    a = np.array([1.0, -2.0, 0.3])
    assert rs.distance(a, a) == pytest.approx(0.0, abs=1e-9)


def test_straight_and_reverse_are_pure_lines():
    a = np.array([0.0, 0.0, 0.0])
    fwd = rs.shortest_path(a, np.array([2.0, 0.0, 0.0]))
    assert fwd == [("S", pytest.approx(2.0))]
    back = rs.shortest_path(a, np.array([-1.5, 0.0, 0.0]))
    assert back == [("S", pytest.approx(-1.5))]


def test_interpolate_travels_along_the_returned_path():
    for a, b in _random_pairs(30, 5):
        total = rs.distance(a, b)
        segs = rs.shortest_path(a, b)
        # Pose after the first segment = interpolate at that arc fraction.
        if total > 1e-6:
            kind, length = segs[0]
            first = rs._advance(np.asarray(a, float), kind, length, R)
            _assert_pose_close(rs.interpolate(a, b, abs(length) / total), first, atol=1e-9)
        # Clamped outside [0, 1].
        _assert_pose_close(rs.interpolate(a, b, -0.5), a, atol=1e-12)
        _assert_pose_close(rs.interpolate(a, b, 1.5), b)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: shortest_path is not always the shortest Reeds-Shepp path. It only "
        "tries the LSL / LSR / LRL families (+ time-flip/reflection), not the "
        "full 48-word set (CCCC, CCSC, CCSCC, ...). E.g. a=(-2.957,-1.97,-2.078), "
        "b=(0.02,2.36,-2.79): the point halfway along the returned path is 2.64 m "
        "away along that path, but distance(a, midpoint) returns 6.32 m. "
        "The planner's metric and edges are then longer than necessary"
    ),
)
def test_prefix_of_returned_path_is_never_longer_than_path_itself():
    for a, b in _random_pairs(300, 5):
        total = rs.distance(a, b)
        for t in np.linspace(0.05, 0.95, 19):
            p = rs.interpolate(a, b, t)
            assert rs.distance(a, p) <= t * total + 1e-6


def test_time_parameterization_hits_endpoints_and_limits():
    v_max, w_max = 0.5, 0.8
    for a, b in _random_pairs(15, 6):
        traj = rs.time_parameterize([a, b], v_max=v_max, w_max=w_max)
        start = traj.value(traj.start_time()).ravel()
        end = traj.value(traj.end_time()).ravel()
        _assert_pose_close(start, a, atol=1e-9)
        _assert_pose_close(end, b, atol=1e-6)
        ts = np.linspace(traj.start_time(), traj.end_time(), 400)
        vel = np.array([traj.EvalDerivative(t, 1).ravel() for t in ts])
        assert np.max(np.hypot(vel[:, 0], vel[:, 1])) <= 1.15 * v_max
        assert np.max(np.abs(vel[:, 2])) <= 1.15 * w_max
        np.testing.assert_allclose(traj.EvalDerivative(traj.end_time(), 1).ravel(), 0, atol=1e-9)


def test_time_parameterization_of_zero_length_path():
    a = np.array([0.5, 0.5, 0.2])
    traj = rs.time_parameterize([a, a.copy()])
    assert traj.end_time() > traj.start_time()
    np.testing.assert_allclose(traj.value(traj.end_time()).ravel(), a)
