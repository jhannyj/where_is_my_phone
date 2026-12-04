"""D-027 checks that a paired seed describes the same scene end to end."""

import numpy as np
import pytest
from pydrake.all import RigidTransform, RollPitchYaw

from wimp import scene, sim
from wimp.fetch_trial import pose_summary, random_start_pose
from wimp.layout import AISLE_WIDTH, FURNITURE, ROOM_HALF_EXTENT, WALL_GAP, LayoutConfig, random_layout
from wimp.NBV_Selection import make_cells, make_viewpoints, nbv_cache_key
from wimp.perception.wrist_camera import WristRgbdCamera
from wimp.perception.zed_detector import VirtualZedRedPixelDetector
from wimp.phone_placement import MIN_START_DISTANCE, PHONE_SIZE, sample_reachable_phone
from wimp.planning.planning_scene import PlanningScene


def test_layout_catalog_is_reproducible_varied_and_has_clear_aisles():
    layouts = [random_layout(seed) for seed in range(30)]
    assert {item.model for layout in layouts for item in layout.furniture} == set(FURNITURE)
    assert len({layout.id for layout in layouts}) == len(layouts)
    for layout in layouts:
        assert layout == random_layout(layout.seed)
        assert len({item.name for item in layout.furniture}) == len(layout.furniture)
        for i, item in enumerate(layout.furniture):
            x0, x1, y0, y1 = item.bounds()
            assert max(abs(v) for v in (x0, x1, y0, y1)) <= ROOM_HALF_EXTENT - WALL_GAP
            for other in layout.furniture[i + 1:]:
                a0, a1, b0, b1 = other.bounds()
                assert max(a0 - x1, x0 - a1, b0 - y1, y0 - b1) >= AISLE_WIDTH


def test_clutter_settings_allow_repeated_models_with_clear_aisles():
    config = LayoutConfig(furniture_count=len(FURNITURE) + 1, aisle_width=1.0)
    layout = random_layout(1, config)
    assert layout == random_layout(1, config)
    assert layout.id != random_layout(1).id
    assert len({item.name for item in layout.furniture}) == config.furniture_count
    assert {item.model for item in layout.furniture} == set(FURNITURE)
    assert layout.record()["settings"] == {"furniture_count": config.furniture_count,
                                            "aisle_width": 1.0}
    for i, item in enumerate(layout.furniture):
        x0, x1, y0, y1 = item.bounds()
        for other in layout.furniture[i + 1:]:
            a0, a1, b0, b1 = other.bounds()
            assert max(a0 - x1, x0 - a1, b0 - y1, y0 - b1) >= config.aisle_width


def test_layout_geometries_match_in_planning_rendering_and_simulation():
    layout = random_layout(0)
    phone = scene.phone_on_table(0.0, 0.0, 5, table_top=0.0)
    ps = PlanningScene(layout=layout, phone_pose=phone)
    detector = VirtualZedRedPixelDetector(layout=layout, phone_pose=phone)
    wrist = WristRgbdCamera(layout=layout, phone_pose=phone)
    start = np.array(scene.DEFAULT_BASE_START)
    diagram, plant, _, _ = sim.build_sim(
        None, sim.hold(start, 1), sim.hold(np.array(scene.ARM_STOW), 1),
        sim.hold(sim.GRIPPER_OPEN, 1), layout=layout, phone_pose=phone,
    )
    sim_context = diagram.CreateDefaultContext()
    components = [(part.plant, part.plant_context) for part in (ps, detector, wrist)]
    components.append((plant, plant.GetMyContextFromRoot(sim_context)))
    for plant, ctx in components:
        for item in layout.furniture:
            instance = plant.GetModelInstanceByName(item.name)
            body = plant.GetBodyByName("base_link", instance)
            pose = plant.EvalBodyPoseInWorld(ctx, body)
            assert pose.translation() == pytest.approx((item.x, item.y, 0))
            yaw = RollPitchYaw(pose.rotation()).yaw_angle()
            assert np.cos(yaw - np.deg2rad(item.yaw_deg)) == pytest.approx(1)
        phone_body = plant.GetBodyByName("phone_link")
        actual_phone = plant.EvalBodyPoseInWorld(ctx, phone_body)
        assert pose_summary(actual_phone) == pytest.approx(pose_summary(phone))


def test_layout_changes_nbv_supports_viewpoints_and_cache_identity():
    layout = random_layout(0)
    assert len({nbv_cache_key(), nbv_cache_key(layout), nbv_cache_key(random_layout(1))}) == 3
    cells = make_cells(layout)
    # Seed 0 moves the side table to a new position. Its top is an NBV support.
    side = next(item for item in layout.furniture if item.name == "side_table")
    near_table = np.linalg.norm(cells[:, :2] - [side.x, side.y], axis=1) <= .1
    assert np.any(near_table & np.isclose(cells[:, 2], .53))
    ps = PlanningScene(layout=layout, phone_pose=RigidTransform([0, 0, -10]))
    viewpoints = make_viewpoints(layout)
    assert len(viewpoints) > 0
    assert all(ps.is_free(ps.full_q(q_base=q)) for q in viewpoints[::30])


@pytest.mark.parametrize(("seed", "surface"), [(1, "furniture"), (2, "floor")])
def test_phone_witness_is_reproducible_and_covers_floor_and_furniture(seed, surface):
    layout = random_layout(seed)
    ps = PlanningScene(layout=layout, phone_pose=RigidTransform([0, 0, -10]))
    q_start = random_start_pose(seed, lambda q: ps.is_free(ps.full_q(q_base=q)))
    first = sample_reachable_phone(ps, q_start, seed, "any", layout)
    second = sample_reachable_phone(ps, q_start, seed, "any", layout)
    assert pose_summary(first.pose) == pose_summary(second.pose)
    assert first.inspection_base == second.inspection_base and first.grasp_base == second.grasp_base
    assert first.surface == surface
    xyz = first.pose.translation()
    assert np.linalg.norm(xyz[:2] - q_start[:2]) >= MIN_START_DISTANCE
    if surface == "floor":
        assert xyz[2] == pytest.approx(PHONE_SIZE[2] / 2 + .001)
    else:
        assert ps.plant.HasModelInstanceNamed(first.support)
        assert xyz[2] > .05
    assert ps.is_free(ps.full_q(q_base=first.inspection_base))
    assert ps.is_free(ps.full_q(q_base=first.grasp_base))
