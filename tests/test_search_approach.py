"""D-033 approach on partial sighting: the trigger, its re-trigger
suppression, the close-up strong-miss update, the arm timeline of a close-up
that did not find the phone; and the D-034 reference-room phone sampler."""

import numpy as np
import pytest
from pydrake.all import CameraInfo, PiecewisePolynomial, RigidTransform, RotationMatrix

from wimp.NBV_Selection import MAX_DETECT
from wimp.search_approach import (
    CLOSEUP_MISS_FACTOR,
    P_APPROACH,
    R_APPROACH,
    ApproachTrigger,
    BeliefDisc,
    closeup_observed_cells,
    update_after_closeup_miss,
)
from wimp.search_voxel_map import SearchView


def _floor_cells(spacing=0.1, half=2.0):
    xs = np.arange(-half, half + 1e-9, spacing)
    return np.array([[x, y, 0.0] for x in xs for y in xs])


def _blob(cells, center, sigma):
    w = np.exp(-np.sum((cells[:, :2] - center[:2]) ** 2, axis=1) / (2 * sigma ** 2))
    return w / w.sum()


def _down_view(target, height=0.5):
    """Wrist frame looking straight down from ``height`` above ``target``
    at a flat floor (depth = height everywhere)."""
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])   # optical z down
    return SearchView(found=False, red_pixels=0, depth=np.full((48, 64), height),
                      X_WC=RigidTransform(RotationMatrix(R), np.asarray(target) + [0, 0, height]),
                      info=CameraInfo(width=64, height=48, fov_y=np.pi / 3),
                      robot_geometry_poses=[])


def test_provisional_values():
    """The values DECISIONS D-033 records (provisional, team to confirm)."""
    assert (P_APPROACH, R_APPROACH) == (0.5, 0.3)
    assert CLOSEUP_MISS_FACTOR == pytest.approx(1 - MAX_DETECT) == pytest.approx(0.05)


def test_disc_mass_is_the_belief_within_the_radius():
    cells = _floor_cells()
    b = np.random.default_rng(0).random(len(cells))
    b /= b.sum()
    disc = BeliefDisc(cells, 0.25)       # no cell pair exactly at the radius
    mass = disc.mass(b)
    for i in (0, 123, 800):
        near = np.linalg.norm(cells - cells[i], axis=1) <= 0.25
        assert mass[i] == pytest.approx(b[near].sum())


def test_trigger_fires_on_a_concentrated_belief_and_not_on_a_diffuse_one():
    cells = _floor_cells()
    trigger = ApproachTrigger(cells)
    spot = np.array([0.8, -0.5, 0.0])
    # Concentrated: a 0.1 m blob holds ~99 % of the belief within 0.3 m.
    check = trigger.check(_blob(cells, spot, 0.1), partial_sightings=3)
    assert check.fired and check.mass >= P_APPROACH
    assert check.target_source == "belief_peak"
    assert np.linalg.norm(check.target - spot) < 0.05
    assert np.linalg.norm(check.peak_xyz - spot) < 0.11
    # Diffuse: uniform over 4 m x 4 m -> ~2 % within 0.3 m of any cell.
    uniform = np.full(len(cells), 1.0 / len(cells))
    check = trigger.check(uniform, partial_sightings=3)
    assert not check.fired and check.mass < 0.05 and check.target is None
    # Split: two 0.45 blobs 2 m apart -> neither spot reaches 0.5.
    two = 0.45 * _blob(cells, spot, 0.1) + 0.45 * _blob(cells, -spot, 0.1) + 0.1 * uniform
    check = trigger.check(two, partial_sightings=3)
    assert not check.fired and 0.4 < check.mass < P_APPROACH
    # A wide (0.4 m) blob is not confident either.
    assert not trigger.check(_blob(cells, spot, 0.4), partial_sightings=3).fired


def test_no_retrigger_on_the_same_spot_without_a_new_partial_sighting():
    cells = _floor_cells()
    trigger = ApproachTrigger(cells)
    spot = np.array([0.8, -0.5, 0.0])
    b = _blob(cells, spot, 0.1)
    first = trigger.check(b, partial_sightings=3)
    assert first.fired
    trigger.suppress(first.target, partial_sightings=3)
    again = trigger.check(b, partial_sightings=3)            # no new evidence
    assert not again.fired and again.suppressed
    assert again.peak_mass_all == pytest.approx(first.mass)  # still logged
    # Another confident spot farther than R_APPROACH away can still fire.
    other = np.array([-1.0, 1.0, 0.0])
    assert trigger.check(_blob(cells, other, 0.1), partial_sightings=3).fired
    # A new partial sighting is new evidence: the same spot may fire again.
    assert trigger.check(b, partial_sightings=4).fired


def test_closeup_miss_lowers_the_belief_under_the_wrist_camera_only():
    cells = _floor_cells()
    spot = np.array([0.8, -0.5, 0.0])
    b = 0.8 * _blob(cells, spot, 0.1) + 0.2 / len(cells)
    view = _down_view(spot)
    _, observed = closeup_observed_cells(cells, view)
    # The footprint at 0.5 m is about 0.58 m x 0.77 m around the spot.
    d = np.abs(cells[:, :2] - spot[:2])
    assert observed[(d[:, 0] < 0.25) & (d[:, 1] < 0.25)].all()
    assert not observed[(d[:, 0] > 0.45) | (d[:, 1] > 0.45)].any()
    post, info = update_after_closeup_miss(b, cells, view)
    assert post.sum() == pytest.approx(1.0)
    assert info["mass_observed_before"] > 0.75 and info["mass_observed_after"] < 0.2
    # Observed cells keep 5 % of their weight relative to the rest.
    ratio = post / b
    assert np.allclose(ratio[observed] / ratio[~observed][0], CLOSEUP_MISS_FACTOR)
    assert np.allclose(ratio[~observed], ratio[~observed][0])
    # Afterwards the spot no longer triggers on its own.
    assert not ApproachTrigger(cells).check(post, partial_sightings=3).fired


def test_arm_excursions_of_failed_closeups_lie_on_the_drive_timeline():
    from wimp.fetch_timeline import arm_during_drive
    from wimp import sim

    stow, up = np.zeros(7), np.full(7, 0.5)
    excursion = PiecewisePolynomial.FirstOrderHold(
        [0.0, 1.0, 2.0], np.column_stack([stow, up, stow]))
    arm = sim.concat(arm_during_drive(stow, 10.0, [(3.0, excursion)]))
    assert arm.end_time() == pytest.approx(10.0)
    np.testing.assert_allclose(arm.value(2.9).ravel(), stow, atol=1e-9)
    np.testing.assert_allclose(arm.value(4.0).ravel(), up, atol=1e-9)
    np.testing.assert_allclose(arm.value(5.5).ravel(), stow, atol=1e-9)
    with pytest.raises(ValueError, match="overlap"):
        arm_during_drive(stow, 10.0, [(3.0, excursion), (4.0, excursion)])
    with pytest.raises(ValueError, match="after the drive"):
        arm_during_drive(stow, 4.0, [(3.0, excursion)])


# ------------------------------------------------- D-034 phone placement
def test_support_draw_weights_kind_then_area():
    """D-034: kind first (0.5 / 0.5), then a support of that kind in
    proportion to its usable area."""
    from types import SimpleNamespace

    from wimp import phone_placement as pp

    def box(w, d):
        return SimpleNamespace(width=lambda: w, depth=lambda: d)

    supports = [(0, "room", None, box(9.0, 9.0), "floor"),
                (1, "couch", None, box(1.2, 0.8), "furniture"),
                (2, "coffee_table", None, box(0.6, 0.8), "furniture")]
    rng = np.random.default_rng(0)
    kinds = [pp._draw_kind(rng, supports) for _ in range(4000)]
    assert abs(kinds.count("floor") / 4000 - 0.5) < 0.03
    names = [pp._draw_support(rng, supports, "furniture")[1] for _ in range(4000)]
    areas = {s[1]: pp._usable_area(s[3]) for s in supports[1:]}
    expect = areas["couch"] / (areas["couch"] + areas["coffee_table"])
    assert abs(names.count("couch") / 4000 - expect) < 0.03
    assert {pp._draw_support(rng, supports, "floor")[1] for _ in range(50)} == {"room"}
    assert pp._draw_kind(rng, supports[:1]) == "floor"


@pytest.fixture(scope="module")
def reference_scene():
    from wimp.planning.planning_scene import PlanningScene

    return PlanningScene(phone_pose=RigidTransform([0, 0, -10.0]))


# In the 100-seed check (docs/DECISIONS.md, D-034) seed 3 puts the phone on
# the floor (first draw) and seed 1 on the coffee table (10th draw).
@pytest.mark.parametrize(("seed", "surface"), [(3, "floor"), (1, "furniture")])
def test_reference_room_phone_is_reachable_deterministic_and_paired(
        reference_scene, seed, surface):
    """D-034: in the reference room (layout None) the phone is sampled per
    seed over floor and furniture tops, the fetch is feasible with the known
    pose (inspection, grasp, parking, arm path), and the draw depends only on
    the seed and start pose: both methods and every smoke level get the same
    phone (both fetch scripts use fetch_trial.resolve_trial_phone)."""
    from wimp import audio_visual_fetch, fetch_trial, visual_fetch
    from wimp.fetch_trial import pose_summary, random_start_pose
    from wimp.phone_placement import MIN_START_DISTANCE, PHONE_SIZE, sample_reachable_phone
    from wimp.planning.planning_scene import PlanningScene

    ps = reference_scene
    q_start = random_start_pose(seed, lambda q: ps.is_free(ps.full_q(q_base=q)))
    first = sample_reachable_phone(ps, q_start, seed, "any", None)
    # A second scene, as the other method's process builds its own.
    ps2 = PlanningScene(phone_pose=RigidTransform([0, 0, -10.0]))
    second = sample_reachable_phone(ps2, q_start, seed, "any", None)
    assert pose_summary(first.pose) == pose_summary(second.pose)
    assert first.surface == second.surface == surface
    assert (first.support == "room") == (surface == "floor")
    assert first.inspection_base == second.inspection_base
    xyz = first.pose.translation()
    assert np.linalg.norm(xyz[:2] - q_start[:2]) >= MIN_START_DISTANCE
    if surface == "floor":
        assert xyz[2] == pytest.approx(PHONE_SIZE[2] / 2 + .001)
    else:
        assert xyz[2] > .05
    assert ps.is_free(ps.full_q(q_base=first.inspection_base))
    assert ps.is_free(ps.full_q(q_base=first.grasp_base))
    assert sum(first.rejections.values()) == first.attempts - 1
    assert sum(sum(v.values()) for v in first.draws.values()) == first.attempts
    assert visual_fetch.resolve_trial_phone is fetch_trial.resolve_trial_phone
    assert audio_visual_fetch.resolve_trial_phone is fetch_trial.resolve_trial_phone


def test_red_touching_the_border_means_the_phone_may_be_cut_off():
    from wimp.search_approach import EDGE_MARGIN_PX, red_touches_border

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[20:30, 25:40] = (200, 20, 20)                 # phone fully inside
    assert not red_touches_border(img)
    img[20:30, 64 - EDGE_MARGIN_PX:] = (200, 20, 20)  # cut by the right edge
    assert red_touches_border(img)
