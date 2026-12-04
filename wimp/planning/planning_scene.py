"""The planner's model of the world: a Drake RobotDiagram of the scene plus a
collision checker. Base planning, arm planning, IK and base placement all
query the same object.

Assumes the scene is known (privileged information). Later, the environment
part will come from the voxel map instead.
"""

from typing import Optional

import numpy as np
from pydrake.all import (
    BodyIndex,
    JointIndex,
    Quaternion,
    QuaternionFloatingJoint,
    RigidTransform,
    RobotDiagramBuilder,
    SceneGraphCollisionChecker,
)
from pydrake.planning import LinearDistanceAndInterpolationProvider

from wimp import scene

# D-003: clearance (m) the robot keeps from the environment while moving.
ENV_PADDING = 0.03
# The gripper must be allowed close to the phone and the table to grasp,
# so its links get a much smaller margin.
GRIPPER_ENV_PADDING = 0.002
EDGE_RESOLUTION = 0.05


def stabilize_default_quaternions(plant, max_rounds: int = 5) -> int:
    """Make every floating body's default quaternion one that the collision
    checker's interpolation reproduces bit for bit. Call after the plant is
    finalized and before building a SceneGraphCollisionChecker on it.

    Why (implementation bug found in D-031's batch): the checker's
    constructor demands that interpolating the default configuration with
    itself returns it exactly (``collision_checker.cc``: 'test_interpolated_q
    == default_q', a DRAKE_DEMAND that aborts the process). The quaternion
    of a floating body is re-normalised by that interpolation, and for about
    1 % of rotations (measured: 22 of 2,000 random yaws on the table)
    normalising the quaternion Drake derives from the default pose changes
    its last bit. The phone's estimated pose in Phase 2 (GripperChecker) is
    such an arbitrary rotation. Replacing the default quaternion by its own
    re-normalised value (a change of ~1e-16) makes it a fixed point.
    Returns the number of joints changed."""
    provider = LinearDistanceAndInterpolationProvider(plant)
    floating = [plant.get_joint(JointIndex(i)) for i in range(plant.num_joints())]
    floating = [j for j in floating if j.type_name() == QuaternionFloatingJoint.kTypeName]
    changed = 0
    for _ in range(max_rounds):
        q = plant.GetPositions(plant.CreateDefaultContext())
        q_interp = provider.InterpolateBetweenConfigurations(q, q, 0.0)
        if np.array_equal(q, q_interp):
            return changed
        for joint in floating:
            s = joint.position_start()
            if not np.array_equal(q[s:s + 4], q_interp[s:s + 4]):
                joint.set_default_quaternion(Quaternion(q_interp[s:s + 4]))
                changed += 1
    raise RuntimeError("default floating-body quaternions are not interpolation-stable")


class PlanningScene:
    def __init__(self, scene_file: str = scene.SCENE_FILE, phone_pose=None, layout=None):
        builder = RobotDiagramBuilder(time_step=0.0)
        scene.load_scene(builder.parser(), scene_file, phone_pose=phone_pose, layout=layout)
        self.diagram = builder.Build()
        self.plant = self.diagram.plant()
        self.idx = scene.robot_indices(self.plant)
        stabilize_default_quaternions(self.plant)

        robot_instances = scene.robot_instances(self.plant)
        self.checker = SceneGraphCollisionChecker(
            model=self.diagram,
            robot_model_instances=robot_instances,
            edge_step_size=EDGE_RESOLUTION,
            env_collision_padding=ENV_PADDING,
            self_collision_padding=0.0,
        )
        robot_bodies = {
            b for inst in robot_instances for b in self.plant.GetBodyIndices(inst)
        }
        env_bodies = [
            BodyIndex(i) for i in range(self.plant.num_bodies())
            if BodyIndex(i) not in robot_bodies
        ]
        wsg = self.plant.GetModelInstanceByName(scene.GRIPPER_INSTANCE)
        for g in self.plant.GetBodyIndices(wsg):
            for e in env_bodies:
                self.checker.SetPaddingBetween(g, e, GRIPPER_ENV_PADDING)

        self.context = self.diagram.CreateDefaultContext()
        self.plant_context = self.plant.GetMyMutableContextFromRoot(self.context)
        # Template configuration: robot at its defaults (arm stowed, gripper
        # open), phone and everything else at their default poses.
        self.q_template = self.plant.GetPositions(self.plant_context).copy()
        self.gripper_frame = self.plant.GetBodyByName("body", wsg).body_frame()

    # --- configuration helpers ---------------------------------------------
    def full_q(self, q_base=None, q_arm=None) -> np.ndarray:
        q = self.q_template.copy()
        if q_base is not None:
            q[self.idx.base_q] = q_base
        if q_arm is not None:
            q[self.idx.arm_q] = q_arm
        return q

    def is_free(self, q_full) -> bool:
        return bool(self.checker.CheckConfigCollisionFree(q_full))

    def all_free(self, qs) -> bool:
        return all(self.checker.CheckConfigsCollisionFree(list(qs)))

    def default_base_q(self):
        return self.q_template[self.idx.base_q].copy()

    def arm_stow(self):
        return self.q_template[self.idx.arm_q].copy()

    def arm_limits(self):
        lo = self.plant.GetPositionLowerLimits()[self.idx.arm_q]
        hi = self.plant.GetPositionUpperLimits()[self.idx.arm_q]
        return lo, hi

    def gripper_pose(self, q_full) -> RigidTransform:
        self.plant.SetPositions(self.plant_context, q_full)
        return self.plant.CalcRelativeTransform(
            self.plant_context, self.plant.world_frame(), self.gripper_frame
        )

    def phone_pose(self, q_full: Optional[np.ndarray] = None) -> RigidTransform:
        self.plant.SetPositions(self.plant_context, self.q_template if q_full is None else q_full)
        return self.plant.EvalBodyPoseInWorld(
            self.plant_context, self.plant.GetBodyByName("phone_link")
        )
