"""D-027 phone placement with collision and known-pose reachability checks."""

from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform

from wimp import scene
from wimp.grasping.antipodal import pca_top_down_grasps
from wimp.grasping.base_placement import choose_base
from wimp.grasping.gripper_checker import GripperChecker
from wimp.grid_collisions import build_room_geometry, horizontal_surface_boxes
from wimp.perception.inspection import find_inspection_plan
from wimp.planning.arm_planner import plan_arm_path
from wimp.planning.base_planner import BasePlanner


PHONE_SIZE = (0.075, 0.150, 0.015)
PHONE_STREAM = 72
MAX_PLACEMENT_ATTEMPTS = 80
MAX_SUPPORT_HEIGHT = 1.25  # the catalogue's 1.9 m bookshelf is above the arm workspace
MIN_START_DISTANCE = 1.20
# Fit the entire phone at any sampled yaw and leave a 1 cm edge margin.
EDGE_CLEARANCE = float(np.hypot(*PHONE_SIZE[:2]) / 2 + .01)


@dataclass(frozen=True)
class PhonePlacement:
    pose: RigidTransform
    surface: str
    support: str
    attempts: int
    inspection_base: tuple[float, ...]
    grasp_base: tuple[float, ...]


def _surface_candidates(plant, query, surface):
    candidates = []
    for geometry, name, X_WG, shape in horizontal_surface_boxes(plant, query):
        z = X_WG.translation()[2] + shape.height() / 2
        kind = "floor" if name == "room" and abs(z) < 1e-6 else "furniture"
        if (surface not in ("any", kind) or z > MAX_SUPPORT_HEIGHT
                or min(shape.width(), shape.depth()) <= 2 * EDGE_CLEARANCE):
            continue
        candidates.append((geometry, name, X_WG, shape, kind))
    return candidates


def _support_clear(plant, query, point, support_id):
    """Check a column above the support for nearby geometry or overhangs."""
    inspector = query.inspector()
    for z in np.linspace(.015, .52, 7):
        for result in query.ComputeSignedDistanceToPoint(point + [0, 0, z], EDGE_CLEARANCE):
            if result.id_G == support_id:
                continue
            frame = inspector.GetFrameId(result.id_G)
            body = plant.GetBodyFromFrameId(frame)
            if body is not None:
                name = plant.GetModelInstanceName(body.model_instance())
                if name == "phone":
                    continue
            return False
    return True


def _check_reachable(ps, planner, q_start, pose, seed, layout):
    """Reuse the fetch planners with the exact target pose and no sensor model."""
    center = pose.translation()
    inspection = find_inspection_plan(ps, planner, q_start, center, seed=seed,
                                      max_base_candidates=24)
    if inspection is None:
        return None

    # Ideal points on the modeled top face give the existing Phase 2 grasp
    # generator the same input type it expects from the wrist camera.
    xs = np.linspace(-PHONE_SIZE[0] / 2, PHONE_SIZE[0] / 2, 7)
    ys = np.linspace(-PHONE_SIZE[1] / 2, PHONE_SIZE[1] / 2, 13)
    points = np.array([pose.multiply([x, y, PHONE_SIZE[2] / 2]) for x in xs for y in ys])
    grasps = GripperChecker(pose, layout=layout).filter(pca_top_down_grasps(points))
    if not grasps:
        return None

    q_stow = ps.arm_stow()

    def reachable(q_base):
        return planner.plan(inspection.q_base, q_base, seed=seed, max_iterations=200) is not None

    grasp, _, _ = choose_base(ps, [pose], [grasps], inspection.q_base, planner.is_free,
                              is_base_reachable=reachable)
    if grasp is None or plan_arm_path(ps, grasp.q_base, q_stow, grasp.q_pregrasp, seed=seed) is None:
        return None
    return inspection.q_base, grasp.q_base


def sample_reachable_phone(ps, q_start, seed, surface, layout=None):
    """Draw a flat, supported phone pose with a feasible inspection and grasp."""
    rng = np.random.default_rng([PHONE_STREAM, seed])
    # Use a room-only context. Drake's point-distance query runs against
    # every proximity geometry, including robot meshes if they are loaded.
    diagram, _, plant, scene_graph = build_room_geometry(layout)
    context = diagram.CreateDefaultContext()
    query = scene_graph.get_query_output_port().Eval(scene_graph.GetMyContextFromRoot(context))
    supports = _surface_candidates(plant, query, surface)
    if not supports:
        raise RuntimeError(f"no {surface} surfaces with room for the phone")

    # Select a support before its position so the large floor does not
    # overwhelm furniture. All retries use this one reproducible stream.
    planner = BasePlanner(ps)
    for attempt in range(1, MAX_PLACEMENT_ATTEMPTS + 1):
        geometry, name, X_WG, shape, kind = supports[int(rng.integers(len(supports)))]
        half_xy = np.array([shape.width(), shape.depth()]) / 2 - EDGE_CLEARANCE
        x, y = rng.uniform(-half_xy, half_xy)
        point = X_WG.multiply([x, y, shape.height() / 2])
        yaw = float(rng.uniform(-180, 180))
        if np.linalg.norm(point[:2] - q_start[:2]) < MIN_START_DISTANCE:
            continue
        if layout is not None and kind == "floor" and any(
            lo_x - EDGE_CLEARANCE <= point[0] <= hi_x + EDGE_CLEARANCE
            and lo_y - EDGE_CLEARANCE <= point[1] <= hi_y + EDGE_CLEARANCE
            for lo_x, hi_x, lo_y, hi_y in (item.bounds() for item in layout.furniture)
        ):
            continue
        if not _support_clear(plant, query, point, geometry):
            continue
        pose = scene.phone_on_table(*point[:2], yaw, table_top=point[2], thickness=PHONE_SIZE[2])
        witness = _check_reachable(ps, planner, q_start, pose, seed, layout)
        if witness is not None:
            inspection_base, grasp_base = witness
            return PhonePlacement(pose, kind, name, attempt, tuple(inspection_base), tuple(grasp_base))
    raise RuntimeError(f"no reachable {surface} phone placement in {MAX_PLACEMENT_ATTEMPTS} draws")
