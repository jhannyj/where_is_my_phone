"""Plan a coarse approach and top-down wrist-camera inspection."""

from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform, RotationMatrix

from wimp.grasping.base_placement import candidate_bases
from wimp.grasping.kinematics import solve_arm_ik
from wimp.planning.arm_planner import plan_arm_path
from wimp.perception.zed_detector import X_OPTICAL_FROM_CAMERA

INSPECTION_HEIGHT = 0.5


@dataclass
class InspectionPlan:
    target: np.ndarray
    q_base: np.ndarray
    base_plan: object
    q_arm: np.ndarray
    arm_path: list[np.ndarray]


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
