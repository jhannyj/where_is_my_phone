"""Shared pytest configuration and fixtures for the regression suite.

Fast suite (default):   python -m pytest -q tests
Slow end-to-end suite:  python -m pytest -q tests --runslow -m slow

Tests marked ``@pytest.mark.slow`` run full fetch simulations as subprocesses
(minutes each) and are skipped unless ``--runslow`` is given.

Drake-backed fixtures are session-scoped so the scene, collision checker and
NBV surface cells are built once per test run.
"""

import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run slow end-to-end simulation tests",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: end-to-end simulation test (minutes); needs --runslow",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow end-to-end test; use --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


# --------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def planning_scene():
    """Shared PlanningScene with the phone hidden below the floor (as the
    fetch demos build it), so only furniture and walls are obstacles."""
    from pydrake.all import RigidTransform

    from wimp.planning.planning_scene import PlanningScene

    return PlanningScene(phone_pose=RigidTransform([0.0, 0.0, -10.0]))


@pytest.fixture(scope="session")
def default_planning_scene():
    """PlanningScene with the phone at its default pose on the coffee table."""
    from wimp.planning.planning_scene import PlanningScene

    return PlanningScene()


@pytest.fixture(scope="session")
def surface_cells():
    """All NBV belief cells (top faces of floor and furniture)."""
    from wimp.NBV_Selection import make_cells

    return make_cells()


@pytest.fixture
def rng():
    return np.random.default_rng(0)
