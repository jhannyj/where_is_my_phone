"""RRT-Connect sanity checks on a 2D toy problem (no Drake needed).

    python -m pytest tests            # or: python tests/test_rrt_connect.py
"""

import os
import time
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wimp.planning.rrt_connect import ConfigSpace, path_length, rrt_connect, shortcut  # noqa: E402


def wall_with_gap_cspace():
    """Unit square with a vertical wall at x = 0.5 and a gap at y in [0.8, 0.9]."""

    def is_free(q):
        x, y = q
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return False
        return not (0.45 <= x <= 0.55 and not 0.8 <= y <= 0.9)

    return ConfigSpace(
        sample=lambda rng: rng.uniform(0, 1, size=2),
        distance=lambda a, b: float(np.linalg.norm(b - a)),
        interpolate=lambda a, b, t: a + t * (b - a),
        is_free=is_free,
        edge_resolution=0.005,
    )


def test_finds_path_through_gap_and_shortcut_helps():
    cs = wall_with_gap_cspace()
    start, goal = np.array([0.1, 0.1]), np.array([0.9, 0.1])
    for seed in range(5):
        rng = np.random.default_rng(seed)
        res = rrt_connect(start, goal, cs, step=0.05, max_iterations=20000, rng=rng)
        assert res.path is not None, f"seed {seed}: no path"
        assert np.allclose(res.path[0], start) and np.allclose(res.path[-1], goal)
        for a, b in zip(res.path[:-1], res.path[1:]):
            assert cs.check_edge(a, b)
        short = shortcut(res.path, cs, iterations=300, rng=rng)
        for a, b in zip(short[:-1], short[1:]):
            assert cs.check_edge(a, b)
        assert path_length(short, cs.distance) <= path_length(res.path, cs.distance) + 1e-9
        # Must go up through the gap: any valid path is at least this long.
        assert path_length(short, cs.distance) > 2 * np.hypot(0.4, 0.7) - 0.05


def test_straight_line_when_free():
    cs = wall_with_gap_cspace()
    res = rrt_connect(np.array([0.1, 0.1]), np.array([0.3, 0.9]), cs, step=0.05,
                      rng=np.random.default_rng(0))
    short = shortcut(res.path, cs, iterations=300, rng=np.random.default_rng(0))
    assert len(short) == 2


# --- additional regression tests -------------------------------------------
import pytest  # noqa: E402


def closed_wall_cspace():
    """Unit square with a full vertical wall at x = 0.5 (no path)."""

    def is_free(q):
        x, y = q
        return 0 <= x <= 1 and 0 <= y <= 1 and not (0.45 <= x <= 0.55)

    return ConfigSpace(
        sample=lambda rng: rng.uniform(0, 1, size=2),
        distance=lambda a, b: float(np.linalg.norm(b - a)),
        interpolate=lambda a, b, t: a + t * (b - a),
        is_free=is_free,
        edge_resolution=0.005,
    )


def test_returns_none_when_no_path_exists():
    res = rrt_connect(np.array([0.1, 0.1]), np.array([0.9, 0.1]), closed_wall_cspace(),
                      step=0.05, max_iterations=300, rng=np.random.default_rng(0))
    assert res.path is None
    assert res.iterations == 300


def test_colliding_start_or_goal_raises():
    cs = wall_with_gap_cspace()
    with pytest.raises(ValueError, match="start"):
        rrt_connect(np.array([0.5, 0.1]), np.array([0.9, 0.1]), cs)
    with pytest.raises(ValueError, match="goal"):
        rrt_connect(np.array([0.1, 0.1]), np.array([0.5, 0.5]), cs)


def test_same_seed_same_path():
    cs = wall_with_gap_cspace()
    a = rrt_connect(np.array([0.1, 0.1]), np.array([0.9, 0.1]), cs, step=0.05,
                    rng=np.random.default_rng(3))
    b = rrt_connect(np.array([0.1, 0.1]), np.array([0.9, 0.1]), cs, step=0.05,
                    rng=np.random.default_rng(3))
    assert len(a.path) == len(b.path)
    for p, q in zip(a.path, b.path):
        np.testing.assert_array_equal(p, q)


def test_edges_respect_step_and_tree_structure():
    cs = wall_with_gap_cspace()
    res = rrt_connect(np.array([0.1, 0.1]), np.array([0.9, 0.1]), cs, step=0.05,
                      rng=np.random.default_rng(4))
    for a, b in zip(res.path[:-1], res.path[1:]):
        assert cs.distance(a, b) <= 0.05 + 1e-9
    for tree in (res.start_tree, res.goal_tree):
        assert tree.parents[0] == -1
        assert all(0 <= p < i for i, p in enumerate(tree.parents) if i > 0)


def test_shortcut_keeps_endpoints_and_short_paths():
    cs = wall_with_gap_cspace()
    rng = np.random.default_rng(5)
    path = [np.array([0.1, 0.1]), np.array([0.2, 0.5]), np.array([0.3, 0.1])]
    short = shortcut(path, cs, iterations=50, rng=rng)
    assert len(short) == 2
    np.testing.assert_array_equal(short[0], path[0])
    np.testing.assert_array_equal(short[-1], path[-1])
    two = [np.array([0.1, 0.1]), np.array([0.2, 0.2])]
    assert len(shortcut(two, cs, rng=rng)) == 2


def test_path_length_and_custom_edge_checker():
    assert path_length([np.zeros(2), np.array([3.0, 4.0]), np.array([3.0, 5.0])],
                       lambda a, b: float(np.linalg.norm(b - a))) == pytest.approx(6.0)
    calls = []
    cs = ConfigSpace(sample=lambda rng: rng.uniform(0, 1, 2),
                     distance=lambda a, b: float(np.linalg.norm(b - a)),
                     interpolate=lambda a, b, t: a + t * (b - a),
                     is_free=lambda q: True,
                     edge_is_free=lambda a, b: calls.append((a, b)) or False)
    assert cs.check_edge(np.zeros(2), np.ones(2)) is False
    assert len(calls) == 1


if __name__ == "__main__":
    test_finds_path_through_gap_and_shortcut_helps()
    test_straight_line_when_free()
    print("ok")


def test_time_budget_stops_search_and_flags_timeout():
    """K-3: with a time budget the search gives up cleanly (path None,
    timed_out True) instead of running all max_iterations."""
    res = rrt_connect(np.array([0.1, 0.1]), np.array([0.9, 0.1]), closed_wall_cspace(),
                      step=0.05, max_iterations=10**9, rng=np.random.default_rng(0),
                      time_budget_s=0.05)
    assert res.path is None and res.timed_out
    assert 0 < res.iterations < 10**9
    # Without a budget (default) nothing changes: max_iterations ends it.
    res = rrt_connect(np.array([0.1, 0.1]), np.array([0.9, 0.1]), closed_wall_cspace(),
                      step=0.05, max_iterations=50, rng=np.random.default_rng(0))
    assert res.path is None and not res.timed_out and res.iterations == 50


def test_connect_stops_when_steering_makes_no_progress():
    """K-3: a steering function whose steps do not get closer to the target
    (here: each step circles around it) used to make CONNECT loop forever.
    CONNECT now stops when a step makes no progress, so the search ends
    after max_iterations, well before the time budget."""

    def interpolate(a, b, t):
        if t >= 1:
            return np.asarray(b, float)
        c, s = np.cos(0.1), np.sin(0.1)
        d = np.asarray(a, float) - b
        return b + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])

    cs = ConfigSpace(
        sample=lambda rng: rng.uniform(-2, 2, size=2),
        distance=lambda a, b: float(np.linalg.norm(np.asarray(b) - np.asarray(a))),
        interpolate=interpolate,
        is_free=lambda q: True,
        edge_is_free=lambda a, b: True,
    )
    t0 = time.monotonic()
    res = rrt_connect(np.array([0.0, 0.0]), np.array([1.0, 0.0]), cs, step=0.05,
                      max_iterations=30, rng=np.random.default_rng(0), time_budget_s=5.0)
    assert time.monotonic() - t0 < 2.0
    assert not res.timed_out
