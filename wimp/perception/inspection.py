"""Plan a coarse approach and top-down wrist-camera inspection."""

from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform, RotationMatrix

from wimp.grasping.base_placement import candidate_bases
from wimp.grasping.kinematics import solve_arm_ik
from wimp.planning.arm_planner import plan_arm_path
from wimp.perception.zed_detector import X_OPTICAL_FROM_CAMERA

INSPECTION_HEIGHT = 0.5
LOCAL_VIEW_CENTER_RADIUS = 0.15
VIEW_COVERAGE_RADIUS = 0.25
SURFACE_HEIGHT_TOLERANCE = 0.15


@dataclass
class InspectionPlan:
    target: np.ndarray
    q_base: np.ndarray
    base_plan: object
    q_arm: np.ndarray
    arm_path: list[np.ndarray]


@dataclass
class ApproachPlan:
    q_base: np.ndarray
    base_plan: object


def rank_local_view_targets(
    cells: np.ndarray,
    belief: np.ndarray,
    depth_target: np.ndarray,
) -> list[tuple[np.ndarray, float]]:
    """Rank nearby overhead-view centers by posterior mass in their footprint."""
    cells = np.asarray(cells, dtype=float)
    belief = np.asarray(belief, dtype=float)
    if cells.ndim != 2 or cells.shape[1] != 3 or len(cells) != len(belief):
        raise ValueError("cells must have shape (N, 3) matching the belief")
    if (
        len(cells) == 0
        or not np.isfinite(cells).all()
        or not np.isfinite(belief).all()
        or np.any(belief < 0)
    ):
        raise ValueError("belief and cells must be non-empty and finite")
    if belief.sum() <= 0:
        raise ValueError("belief must contain positive mass")
    depth_target = np.asarray(depth_target, dtype=float)
    if depth_target.shape != (3,) or not np.isfinite(depth_target).all():
        raise ValueError("depth_target must be a finite world-frame point with shape (3,)")

    same_surface = np.abs(cells[:, 2] - depth_target[2]) <= SURFACE_HEIGHT_TOLERANCE
    center_distances = np.linalg.norm(cells[:, :2] - depth_target[:2], axis=1)
    local_support = same_surface & (
        center_distances <= LOCAL_VIEW_CENTER_RADIUS + VIEW_COVERAGE_RADIUS
    )
    local_mass = float(belief[local_support].sum())
    if local_mass <= 0:
        return []
    local_belief = belief / local_mass
    candidate_indices = np.flatnonzero(
        same_surface & (center_distances <= LOCAL_VIEW_CENTER_RADIUS)
    )
    if len(candidate_indices) == 0:
        return []

    local_indices = np.flatnonzero(local_support)
    ranked = []
    for index in candidate_indices:
        distances = np.linalg.norm(
            cells[local_indices, :2] - cells[index, :2], axis=1
        )
        covered = local_indices[distances <= VIEW_COVERAGE_RADIUS]
        score = float(local_belief[covered].sum())
        ranked.append(
            (
                cells[index].copy(),
                score,
                float(center_distances[index]),
                float(belief[index]),
            )
        )
    ranked.sort(key=lambda item: (-item[1], item[2], -item[3]))
    return [(target.copy(), score) for target, score, _, _ in ranked]


def find_approach_plan(
    ps,
    planner,
    q_base_now: np.ndarray,
    target: np.ndarray,
    seed: int = 0,
) -> ApproachPlan | None:
    """Navigate to a reachable base pose near target with the arm stowed."""
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target must be a finite world-frame point with shape (3,)")

    candidates = candidate_bases(target[:2])
    candidates.sort(key=lambda q: planner.cspace.distance(q_base_now, q))
    rng = np.random.default_rng(seed)
    for q_base in candidates:
        if not planner.is_free(q_base):
            continue
        base_plan = planner.plan(q_base_now, q_base, rng=rng)
        if base_plan is not None:
            return ApproachPlan(q_base, base_plan)
    return None


def _camera_to_gripper(ps, q_base, q_arm) -> RigidTransform:
    q_full = ps.full_q(q_base=q_base, q_arm=q_arm)
    ps.plant.SetPositions(ps.plant_context, q_full)
    X_WG = ps.plant.CalcRelativeTransform(
        ps.plant_context, ps.plant.world_frame(), ps.gripper_frame
    )
    camera_instance = ps.plant.GetModelInstanceByName("zed_camera")
    camera_body = ps.plant.GetBodyByName("camera_body", camera_instance)
    X_WBody = ps.plant.CalcRelativeTransform(
        ps.plant_context, ps.plant.world_frame(), camera_body.body_frame()
    )
    X_WCamera = X_WBody @ X_OPTICAL_FROM_CAMERA
    return X_WG.inverse() @ X_WCamera


def find_inspection_plan(
    ps,
    planner,
    q_base_now: np.ndarray,
    target: np.ndarray,
    seed: int = 0,
    max_base_candidates: int | None = None,
) -> InspectionPlan | None:
    """Find a reachable base and arm pose for an overhead view of target."""
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target must be a finite world-frame point with shape (3,)")

    q_stow = ps.arm_stow()
    camera_body_transform = _camera_to_gripper(ps, q_base_now, q_stow)

    X_WCamera_goal = RigidTransform(
        RotationMatrix.MakeXRotation(np.pi),
        target + np.array([0.0, 0.0, INSPECTION_HEIGHT]),
    )
    X_WG_goal = X_WCamera_goal @ camera_body_transform.inverse()

    candidates = candidate_bases(target[:2])
    candidates.sort(key=lambda q: planner.cspace.distance(q_base_now, q))
    if max_base_candidates is not None:
        if max_base_candidates <= 0:
            raise ValueError("max_base_candidates must be positive")
        candidates = candidates[:max_base_candidates]
    rng = np.random.default_rng(seed)
    for q_base in candidates:
        if not planner.is_free(q_base):
            continue
        q_scan = solve_arm_ik(
            ps, q_base, X_WG_goal, q_stow, restarts=3, rng=rng
        )
        if q_scan is None or not ps.is_free(ps.full_q(q_base, q_scan)):
            continue
        arm_path = plan_arm_path(ps, q_base, q_stow, q_scan, seed=seed)
        if arm_path is None:
            continue
        base_plan = planner.plan(q_base_now, q_base, rng=rng)
        if base_plan is None:
            continue
        return InspectionPlan(target, q_base, base_plan, q_scan, arm_path)
    return None
