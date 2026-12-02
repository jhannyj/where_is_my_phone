"""RGB-D observations from the modeled wrist-mounted ZED camera."""

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    CameraInfo,
    ClippingRange,
    ColorRenderCamera,
    DepthRange,
    DepthRenderCamera,
    DiagramBuilder,
    MakeRenderEngineVtk,
    Parser,
    RenderCameraCore,
    RenderEngineVtkParams,
    RgbdSensor,
    RigidTransform,
    RotationMatrix,
)

from wimp import scene
from wimp.adding_noise.blur import RgbdBlurConfig, blur_color, blur_depth
from wimp.NBV_Selection import FAR, FOV_Y, IMG_H, IMG_W, red_mask
from wimp.perception.zed_detector import (
    RED_DOMINANCE_RATIO,
    RED_MIN_INTENSITY,
    X_OPTICAL_FROM_CAMERA,
)


class WristRgbdCamera:
    """Render color/depth from the camera body modeled on the wrist."""

    def __init__(
        self,
        phone_pose=None,
        blur: RgbdBlurConfig = RgbdBlurConfig(),
    ):
        self.blur = blur
        builder = DiagramBuilder()
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=1e-3)
        parser = Parser(plant)
        scene.load_scene(parser, phone_pose=phone_pose)
        plant.Finalize()

        scene_graph.AddRenderer(
            "wrist_rgbd_renderer", MakeRenderEngineVtk(RenderEngineVtkParams())
        )
        self.info = CameraInfo(width=IMG_W, height=IMG_H, fov_y=FOV_Y)
        core = RenderCameraCore(
            "wrist_rgbd_renderer",
            self.info,
            ClippingRange(0.1, FAR + 1.0),
            RigidTransform(),
        )
        camera = builder.AddSystem(
            RgbdSensor(
                plant.GetBodyFrameIdOrThrow(
                    plant.GetBodyByName(
                        "camera_body",
                        plant.GetModelInstanceByName(scene.CAMERA_INSTANCE),
                    ).index()
                ),
                X_OPTICAL_FROM_CAMERA,
                ColorRenderCamera(core, show_window=False),
                DepthRenderCamera(core, DepthRange(0.1, FAR)),
            )
        )
        builder.Connect(
            scene_graph.get_query_output_port(), camera.query_object_input_port()
        )

        self.diagram = builder.Build()
        self.context = self.diagram.CreateDefaultContext()
        self.plant = plant
        self.plant_context = plant.GetMyMutableContextFromRoot(self.context)
        self.camera = camera
        self.camera_context = camera.GetMyContextFromRoot(self.context)
        self.indices = scene.robot_indices(plant)
        self.q_template = plant.GetPositions(self.plant_context).copy()
        camera_instance = plant.GetModelInstanceByName(scene.CAMERA_INSTANCE)
        self.camera_body = plant.GetBodyByName("camera_body", camera_instance)

    def capture(self, q_base: np.ndarray, q_arm: np.ndarray):
        """Return the RGB frame, depth frame, and world-frame camera pose."""
        q = self.q_template.copy()
        q[self.indices.base_q] = q_base
        q[self.indices.arm_q] = q_arm
        self.plant.SetPositions(self.plant_context, q)

        color_image = self.camera.color_image_output_port().Eval(
            self.camera_context
        )
        depth_image = self.camera.depth_image_32F_output_port().Eval(
            self.camera_context
        )
        X_WBody = self.plant.CalcRelativeTransform(
            self.plant_context,
            self.plant.world_frame(),
            self.camera_body.body_frame(),
        )
        X_WCamera = X_WBody @ X_OPTICAL_FROM_CAMERA
        color = blur_color(np.asarray(color_image.data), self.blur)
        depth = blur_depth(np.asarray(depth_image.data), self.blur)
        return color, depth, X_WCamera

    def red_points_world(
        self, q_base: np.ndarray, q_arm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return masked, valid-depth points in world coordinates and the mask."""
        color, depth, X_WCamera = self.capture(q_base, q_arm)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if color.shape[:2] != depth.shape:
            raise RuntimeError(
                f"RGB/depth shape mismatch: {color.shape[:2]} vs {depth.shape}"
            )

        mask = red_mask(color, RED_MIN_INTENSITY, RED_DOMINANCE_RATIO)
        mask &= np.isfinite(depth) & (depth > 0.1) & (depth < FAR)
        v, u = np.nonzero(mask)
        if len(u) == 0:
            return np.empty((0, 3)), mask

        z = depth[v, u]
        x = (u - self.info.center_x()) * z / self.info.focal_x()
        y = (v - self.info.center_y()) * z / self.info.focal_y()
        points_camera = np.column_stack((x, y, z))
        points_world = (
            X_WCamera.rotation().multiply(points_camera.T).T
            + X_WCamera.translation()
        )
        return points_world, mask


def estimate_phone_pose_from_top_surface(
    points_world: np.ndarray, phone_thickness: float
) -> RigidTransform:
    """Estimate phone center and yaw from a top-down red depth point cloud."""
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20:
        raise ValueError("At least 20 finite world-frame phone points are required")
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 20:
        raise ValueError("Too few finite world-frame phone points")

    center_xy = np.median(points[:, :2], axis=0)
    xy_centered = points[:, :2] - center_xy
    covariance = xy_centered.T @ xy_centered / max(len(points) - 1, 1)
    _, eigenvectors = np.linalg.eigh(covariance)
    long_axis = eigenvectors[:, -1]
    yaw = float(np.arctan2(long_axis[1], long_axis[0]) - np.pi / 2.0)
    top_z = float(np.percentile(points[:, 2], 90))
    center = [center_xy[0], center_xy[1], top_z - phone_thickness / 2.0]
    return RigidTransform(RotationMatrix.MakeZRotation(yaw), center)
