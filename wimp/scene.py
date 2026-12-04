"""Scene construction shared by planning and simulation.

Which models are in the room lives in models/nav_scene.dmd.yaml (living room
+ phone) and models/mobile_manipulator.dmd.yaml (the robot). This module loads
them and sets the robot's start pose and stow posture.
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydrake.all import (
    LoadModelDirectives,
    LoadModelDirectivesFromString,
    Meshcat,
    MeshcatParams,
    Parser,
    ProcessModelDirectives,
    RigidTransform,
    RollPitchYaw,
)

from wimp.layout import REFERENCE_START, ROOM_HALF_EXTENT, RoomLayout

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE_FILE = os.path.join(REPO_ROOT, "models", "nav_scene.dmd.yaml")
ROOM_FILE = os.path.join(REPO_ROOT, "living_room_scene", "living_room_scene.dmd.yaml")

BASE_INSTANCE = "mobile_base"
ARM_INSTANCE = "iiwa"
GRIPPER_INSTANCE = "wsg"
CAMERA_INSTANCE = "zed_camera"
# Everything rigidly attached to the robot; the collision checker treats
# these as "robot" and everything else as environment.
ROBOT_INSTANCES = (BASE_INSTANCE, ARM_INSTANCE, GRIPPER_INSTANCE, CAMERA_INSTANCE)
BASE_JOINTS = ("x_joint", "y_joint", "yaw_joint")

# Default start pose of the base (x, y, yaw) and the folded arm posture used
# while driving (D-004).
DEFAULT_BASE_START = REFERENCE_START
ARM_STOW = (0.0, -0.3, 0.0, -2.0, 0.0, 1.0, 0.0)
GRIPPER_OPEN = 0.05  # m, each WSG finger joint (fully open is ~0.055)

def add_packages(parser: Parser) -> None:
    pm = parser.package_map()
    pm.Add("living_room", os.path.join(REPO_ROOT, "living_room_scene"))
    pm.Add("custom_models", os.path.join(REPO_ROOT, "models"))


def _layout_directives(layout: RoomLayout, with_robot: bool):
    lines = ["directives:"]
    for model in ("room", "phone"):
        lines += [f"- add_model: {{name: {model}, file: package://living_room/{model}.sdf}}"]
    lines += ["- add_weld: {parent: world, child: 'room::base_link'}"]
    for item in layout.furniture:
        lines += [
            f"- add_model: {{name: {item.name}, file: package://living_room/{item.model}.sdf}}",
            "- add_weld:",
            "    parent: world",
            f"    child: {item.name}::base_link",
            "    X_PC:",
            f"      translation: [{item.x}, {item.y}, 0]",
            f"      rotation: !Rpy {{deg: [0, 0, {item.yaw_deg}]}}",
        ]
    if with_robot:
        lines += ["- add_directives: {file: package://custom_models/mobile_manipulator.dmd.yaml}"]
    return LoadModelDirectivesFromString("\n".join(lines))


def load_room(parser: Parser, layout: RoomLayout | None = None):
    """Add the environment and the floating phone, for room-only diagrams."""
    add_packages(parser)
    directives = (LoadModelDirectives(ROOM_FILE) if layout is None
                  else _layout_directives(layout, with_robot=False))
    return ProcessModelDirectives(directives, parser.plant(), parser)


def load_scene(parser: Parser, scene_file: str = SCENE_FILE, base_start=DEFAULT_BASE_START,
               phone_pose: Optional[RigidTransform] = None, layout: RoomLayout | None = None):
    """Add all scene models to parser's plant and set the robot's default
    configuration (and optionally override the phone's pose). The plant is
    NOT finalized."""
    add_packages(parser)
    plant = parser.plant()
    if layout is not None and scene_file != SCENE_FILE:
        raise ValueError("give a randomized layout or a scene file")
    directives = (LoadModelDirectives(scene_file) if layout is None
                  else _layout_directives(layout, with_robot=True))
    models = ProcessModelDirectives(directives, plant, parser)

    base = plant.GetModelInstanceByName(BASE_INSTANCE)
    for name, value in zip(BASE_JOINTS, base_start):
        plant.GetJointByName(name, base).set_default_positions([value])
    for joint, value in zip(arm_joints(plant), ARM_STOW):
        joint.set_default_positions([value])
    for joint in gripper_joints(plant):
        sign = -1.0 if "left" in joint.name() else 1.0
        joint.set_default_positions([sign * GRIPPER_OPEN])
    if phone_pose is not None:
        plant.SetDefaultFloatingBaseBodyPose(plant.GetBodyByName("phone_link"), phone_pose)
    return models


def phone_on_table(x, y, yaw_deg, table_top=0.45, thickness=0.015) -> RigidTransform:
    """Phone lying flat on a surface, 1 mm above it so it settles gently."""
    return RigidTransform(RollPitchYaw(0, 0, np.deg2rad(yaw_deg)),
                          [x, y, table_top + thickness / 2 + 0.001])


def _one_dof_joints(plant, instance_name):
    instance = plant.GetModelInstanceByName(instance_name)
    joints = [plant.get_joint(j) for j in plant.GetJointIndices(instance)]
    return [j for j in joints if j.num_positions() == 1]


def arm_joints(plant):
    return _one_dof_joints(plant, ARM_INSTANCE)


def gripper_joints(plant):
    return _one_dof_joints(plant, GRIPPER_INSTANCE)


def robot_instances(plant):
    return [plant.GetModelInstanceByName(n) for n in ROBOT_INSTANCES]


@dataclass
class RobotIndices:
    """Where robot joints live inside the full plant position vector."""

    base_q: np.ndarray  # (x, y, yaw)
    arm_q: np.ndarray  # 7 iiwa joints


def robot_indices(plant) -> RobotIndices:
    base = plant.GetModelInstanceByName(BASE_INSTANCE)
    return RobotIndices(
        base_q=np.array([plant.GetJointByName(j, base).position_start() for j in BASE_JOINTS]),
        arm_q=np.array([j.position_start() for j in arm_joints(plant)]),
    )


def start_meshcat() -> Meshcat:
    """Meshcat that also works from inside Docker (MESHCAT_HOST='*')."""
    params = MeshcatParams()
    params.host = os.environ.get("MESHCAT_HOST", "localhost")
    if "MESHCAT_PORT" in os.environ:
        params.port = int(os.environ["MESHCAT_PORT"])
    meshcat = Meshcat(params)
    print(f"Meshcat: {meshcat.web_url().replace('*', 'localhost')}")
    return meshcat
