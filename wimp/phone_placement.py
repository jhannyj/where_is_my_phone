"""Phone placement with collision and known-pose reachability checks
(D-027; D-034: the experiments' sampler in the reference room).

``sample_reachable_phone(ps, q_start, seed, surface, layout)`` draws a flat
phone pose on a horizontal support (floor or furniture top, at most
``MAX_SUPPORT_HEIGHT``) and keeps it only if the whole phone fits on the
support, nothing is in the column above it, it is at least
``MIN_START_DISTANCE`` from the robot's start, and the robot can actually
fetch it with the known pose: a reachable top-down wrist-camera inspection
(find_inspection_plan from the start), collision-free top-down grasps
(GripperChecker), a reachable parking pose (choose_base) and an arm path
stow -> pregrasp. Draws come from their own random stream
``[PHONE_STREAM, seed]`` and depend only on the seed and the start pose, so
both methods and every smoke level of a seed get the same phone.

How supports are weighted (D-034, provisional, needs team confirmation):
with ``surface="any"`` the seed first draws the surface kind, floor or
furniture, with probability ``SURFACE_WEIGHTS`` (0.5 / 0.5), once; every
draw of that seed then picks a support box of that kind with probability
proportional to the area where the phone's centre can lie, a uniform
position on it and a uniform yaw, until a draw passes the checks below.
Placed phones are thus floor or furniture with probability 0.5 each (the
results are reported per surface), and uniform over the reachable area of
that kind. Drawing the kind again at every retry would not: furniture draws
are rejected far more often (couch seat, TV shelf), so most phones would
end up on the floor (87 / 13 over seeds 0-99 when we tried it).
Alternatives: uniform over support boxes (D-027's rule: every collision box
of every piece, so the couch's seat, back and two arms counted four times);
uniform over all surface area (the floor would get about 96 % of the
phones); uniform over furniture pieces.

Every rejected draw is counted by reason (``PhonePlacement.rejections``):
``near_start``, ``under_furniture`` (random layouts), ``not_clear``,
``no_inspection``, ``no_grasp``, ``no_parking``, ``no_arm_path``.
"""

from collections import Counter
from dataclasses import dataclass, field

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
# D-034 (provisional, needs team confirmation): probability of each surface
# kind when both are allowed (--surface any); see the module doc.
SURFACE_WEIGHTS = {"floor": 0.5, "furniture": 0.5}
REJECTION_REASONS = ("near_start", "under_furniture", "not_clear", "no_inspection",
                     "no_grasp", "no_parking", "no_arm_path")


@dataclass(frozen=True)
class PhonePlacement:
    pose: RigidTransform
    surface: str
    support: str
    attempts: int
    inspection_base: tuple[float, ...]
    grasp_base: tuple[float, ...]
    rejections: dict = field(default_factory=dict)   # reason -> rejected draws
    draws: dict = field(default_factory=dict)        # support -> {reason or "ok": draws}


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


def _usable_area(shape) -> float:
    """Area (m^2) of the support where the phone's centre can lie."""
    return float(max(shape.width() - 2 * EDGE_CLEARANCE, 0.0)
                 * max(shape.depth() - 2 * EDGE_CLEARANCE, 0.0))


def _draw_kind(rng, supports) -> str:
    """D-034: the seed's surface kind, by SURFACE_WEIGHTS (module doc)."""
    kinds = sorted({s[4] for s in supports})
    if len(kinds) == 1:
        return kinds[0]
    w = np.array([SURFACE_WEIGHTS[k] for k in kinds], dtype=float)
    return kinds[int(rng.choice(len(kinds), p=w / w.sum()))]


def _draw_support(rng, supports, kind):
    """D-034: a support of ``kind`` with probability proportional to its
    usable area (module doc)."""
    group = [s for s in supports if s[4] == kind]
    areas = np.array([_usable_area(s[3]) for s in group])
    return group[int(rng.choice(len(group), p=areas / areas.sum()))]


def _check_reachable(ps, planner, q_start, pose, seed, layout):
    """Reuse the fetch planners with the exact target pose and no sensor
    model. Returns ((inspection base, grasp base), "") or (None, reason)."""
    center = pose.translation()
    inspection = find_inspection_plan(ps, planner, q_start, center, seed=seed,
                                      max_base_candidates=24)
    if inspection is None:
        return None, "no_inspection"

    # Ideal points on the modeled top face give the existing Phase 2 grasp
    # generator the same input type it expects from the wrist camera.
    xs = np.linspace(-PHONE_SIZE[0] / 2, PHONE_SIZE[0] / 2, 7)
    ys = np.linspace(-PHONE_SIZE[1] / 2, PHONE_SIZE[1] / 2, 13)
    points = np.array([pose.multiply([x, y, PHONE_SIZE[2] / 2]) for x in xs for y in ys])
    grasps = GripperChecker(pose, layout=layout).filter(pca_top_down_grasps(points))
    if not grasps:
        return None, "no_grasp"

    q_stow = ps.arm_stow()

    def reachable(q_base):
        return planner.plan(inspection.q_base, q_base, seed=seed, max_iterations=200) is not None

    grasp, _, _ = choose_base(ps, [pose], [grasps], inspection.q_base, planner.is_free,
                              is_base_reachable=reachable)
    if grasp is None:
        return None, "no_parking"
    if plan_arm_path(ps, grasp.q_base, q_stow, grasp.q_pregrasp, seed=seed) is None:
        return None, "no_arm_path"
    return (inspection.q_base, grasp.q_base), ""


def sample_reachable_phone(ps, q_start, seed, surface, layout=None):
    """Draw a flat, supported phone pose with a feasible inspection and
    grasp (module doc); raises RuntimeError after MAX_PLACEMENT_ATTEMPTS."""
    rng = np.random.default_rng([PHONE_STREAM, seed])
    # Use a room-only context. Drake's point-distance query runs against
    # every proximity geometry, including robot meshes if they are loaded.
    diagram, _, plant, scene_graph = build_room_geometry(layout)
    context = diagram.CreateDefaultContext()
    query = scene_graph.get_query_output_port().Eval(scene_graph.GetMyContextFromRoot(context))
    supports = _surface_candidates(plant, query, surface)
    if not supports:
        raise RuntimeError(f"no {surface} surfaces with room for the phone")

    # The seed's surface kind, then a support before its position (D-034
    # weights, module doc). All retries use this one reproducible stream.
    planner = BasePlanner(ps)
    rejections = Counter()
    draws = {}

    def reject(name, reason):
        rejections[reason] += 1
        draws.setdefault(name, Counter())[reason] += 1

    kind = _draw_kind(rng, supports)
    for attempt in range(1, MAX_PLACEMENT_ATTEMPTS + 1):
        geometry, name, X_WG, shape, kind = _draw_support(rng, supports, kind)
        half_xy = np.array([shape.width(), shape.depth()]) / 2 - EDGE_CLEARANCE
        x, y = rng.uniform(-half_xy, half_xy)
        point = X_WG.multiply([x, y, shape.height() / 2])
        yaw = float(rng.uniform(-180, 180))
        if np.linalg.norm(point[:2] - q_start[:2]) < MIN_START_DISTANCE:
            reject(name, "near_start")
            continue
        if layout is not None and kind == "floor" and any(
            lo_x - EDGE_CLEARANCE <= point[0] <= hi_x + EDGE_CLEARANCE
            and lo_y - EDGE_CLEARANCE <= point[1] <= hi_y + EDGE_CLEARANCE
            for lo_x, hi_x, lo_y, hi_y in (item.bounds() for item in layout.furniture)
        ):
            reject(name, "under_furniture")
            continue
        if not _support_clear(plant, query, point, geometry):
            reject(name, "not_clear")
            continue
        pose = scene.phone_on_table(*point[:2], yaw, table_top=point[2], thickness=PHONE_SIZE[2])
        witness, reason = _check_reachable(ps, planner, q_start, pose, seed, layout)
        if witness is None:
            reject(name, reason)
            continue
        inspection_base, grasp_base = witness
        draws.setdefault(name, Counter())["ok"] += 1
        return PhonePlacement(pose, kind, name, attempt, tuple(inspection_base),
                              tuple(grasp_base), dict(rejections),
                              {k: dict(v) for k, v in draws.items()})
    raise RuntimeError(f"no reachable {kind} phone placement in {MAX_PLACEMENT_ATTEMPTS} "
                       f"draws (surface {surface}; rejected: "
                       f"{ {k: dict(v) for k, v in draws.items()} })")
