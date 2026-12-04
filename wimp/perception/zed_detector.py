"""Red-phone detection and depth localization from a rendered virtual camera."""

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
from wimp.search_voxel_map import SearchView
from wimp.voxel_map_functions import (
    robot_collision_geometries,
    robot_geometry_poses,
)
from wimp.NBV_Selection import (
    CAM_HEIGHT,
    CAM_OFFSET_XY,
    CAM_PITCH,
    FAR,
    FOV_Y,
    IMG_H,
    IMG_W,
    red_mask,
)

CAMERA_MAX_RANGE = FAR
RED_MIN_INTENSITY = 80
RED_DOMINANCE_RATIO = 1.5
X_OPTICAL_FROM_CAMERA = RigidTransform(
    RotationMatrix(
        np.array([
            [0, 0, 1],
            [-1, 0, 0],
            [0, -1, 0],
        ])
    )
)

# Draw one reproducible detection threshold per run from this inclusive range.
RED_PIXEL_THRESHOLD_RANGE = (20, 100)


def count_red_pixels(rgb_image: np.ndarray) -> int:
    """Count pixels passing the shared red-color mask."""
    return int(
        np.count_nonzero(
            red_mask(rgb_image, RED_MIN_INTENSITY, RED_DOMINANCE_RATIO)
        )
    )


def draw_red_pixel_threshold(
    seed: int,
    threshold_range: tuple[int, int] | None = None,
) -> int:
    """Draw a reproducible inclusive minimum-pixel threshold for one run."""
    if threshold_range is None:
        threshold_range = RED_PIXEL_THRESHOLD_RANGE
    low, high = threshold_range
    if low < 0 or high < low:
        raise ValueError(
            "threshold_range must contain non-negative values with high >= low"
        )
    return int(np.random.default_rng(seed).integers(low, high + 1))


class VirtualZedRedPixelDetector:
    """Render NBV's base-mounted virtual camera as a temporary ZED stand-in."""

    def __init__(
        self,
        phone_pose=None,
        seed: int = 0,
        blur: RgbdBlurConfig = RgbdBlurConfig(),
    ):
        self.minimum_red_pixels = draw_red_pixel_threshold(seed)
        self.blur = blur

        builder = DiagramBuilder()
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=1e-3)
        parser = Parser(plant)
        scene.load_scene(parser, phone_pose=phone_pose)
        plant.Finalize()

        scene_graph.AddRenderer(
            "zed_renderer", MakeRenderEngineVtk(RenderEngineVtkParams())
        )

        self.info = CameraInfo(width=IMG_W, height=IMG_H, fov_y=FOV_Y)
        core = RenderCameraCore(
            "zed_renderer",
            self.info,
            ClippingRange(0.1, CAMERA_MAX_RANGE + 1.0),
            RigidTransform(),
        )
        color_camera = ColorRenderCamera(core, show_window=False)
        depth_camera = DepthRenderCamera(
            core, DepthRange(0.1, CAMERA_MAX_RANGE)
        )
        base_instance = plant.GetModelInstanceByName(scene.BASE_INSTANCE)
        base_body = plant.GetBodyByName("chassis_link", base_instance)
        default_plant_context = plant.CreateDefaultContext()
        q_base0 = plant.GetPositions(default_plant_context)[
            scene.robot_indices(plant).base_q
        ]
        X_WChassis = plant.CalcRelativeTransform(
            default_plant_context,
            plant.world_frame(),
            base_body.body_frame(),
        )
        X_WBase = RigidTransform(
            RotationMatrix.MakeZRotation(q_base0[2]),
            [q_base0[0], q_base0[1], 0.0],
        )
        X_BaseCamera = RigidTransform(
            RotationMatrix.MakeYRotation(CAM_PITCH),
            [CAM_OFFSET_XY[0], CAM_OFFSET_XY[1], CAM_HEIGHT],
        ) @ X_OPTICAL_FROM_CAMERA
        X_ChassisCamera = (
            X_WChassis.inverse() @ X_WBase @ X_BaseCamera
        )
        self.base_body = base_body
        self.X_ChassisCamera = X_ChassisCamera
        self.camera = builder.AddSystem(
            RgbdSensor(
                plant.GetBodyFrameIdOrThrow(base_body.index()),
                X_ChassisCamera,
                color_camera,
                depth_camera,
            )
        )
        builder.Connect(
            scene_graph.get_query_output_port(),
            self.camera.query_object_input_port(),
        )

        # Robot collision shapes, to remove the robot's own body (the stowed
        # gripper is in view) from depth used for the search map (D-023).
        self.robot_geometries = robot_collision_geometries(
            plant,
            [body for instance in scene.robot_instances(plant)
             for body in plant.GetBodyIndices(instance)],
            scene_graph,
        )

        self.diagram = builder.Build()
        self.context = self.diagram.CreateDefaultContext()
        self.plant = plant
        self.plant_context = plant.GetMyMutableContextFromRoot(self.context)
        self.robot_indices = scene.robot_indices(plant)
        self.q_template = plant.GetPositions(self.plant_context).copy()
        self.camera_context = self.camera.GetMyContextFromRoot(self.context)

    def set_phone_pose(self, X_WP: RigidTransform) -> None:
        """Move the phone for later renders (used by the D-024 calibration,
        wimp/calibrate_detection.py, to render many phone poses with one
        diagram)."""
        phone_body = self.plant.GetBodyByName("phone_link")
        self.plant.SetPositions(self.plant_context, self.q_template)
        self.plant.SetFreeBodyPose(self.plant_context, phone_body, X_WP)
        self.q_template = self.plant.GetPositions(self.plant_context).copy()

    def count_red_pixels(self, q_base: np.ndarray, q_arm: np.ndarray) -> int:
        """Set the robot pose, render one RGB frame, and count masked red pixels."""
        image, _, _ = self._capture(q_base, q_arm, include_depth=False)
        return count_red_pixels(np.asarray(image.data))

    def red_points_world(
        self, q_base: np.ndarray, q_arm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return red pixels with valid depth as world-frame points and their mask."""
        color, depth, X_WCamera = self._capture(
            q_base, q_arm, include_depth=True
        )
        color = np.asarray(color.data)
        depth = np.asarray(depth.data)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if color.shape[:2] != depth.shape:
            raise RuntimeError(
                f"RGB/depth shape mismatch: {color.shape[:2]} vs {depth.shape}"
            )

        mask = red_mask(color, RED_MIN_INTENSITY, RED_DOMINANCE_RATIO)
        mask &= np.isfinite(depth) & (depth > 0.1) & (depth < CAMERA_MAX_RANGE)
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

    def _capture(
        self,
        q_base: np.ndarray,
        q_arm: np.ndarray,
        include_depth: bool,
    ):
        q = self.q_template.copy()
        q[self.robot_indices.base_q] = q_base
        q[self.robot_indices.arm_q] = q_arm
        self.plant.SetPositions(self.plant_context, q)

        color = self.camera.color_image_output_port().Eval(self.camera_context)
        depth = (
            self.camera.depth_image_32F_output_port().Eval(self.camera_context)
            if include_depth
            else None
        )
        color = blur_color(np.asarray(color.data), self.blur)
        if depth is not None:
            depth = blur_depth(np.asarray(depth.data), self.blur)
        X_WChassis = self.plant.CalcRelativeTransform(
            self.plant_context,
            self.plant.world_frame(),
            self.base_body.body_frame(),
        )
        X_WCamera = X_WChassis @ self.X_ChassisCamera
        return color, depth, X_WCamera

    def render(self, q_base: np.ndarray, q_arm: np.ndarray):
        """One RGB-D frame after this detector's blur: (color (H, W, C)
        array, depth (H, W) array in m, X_WCamera)."""
        color, depth, X_WCamera = self._capture(q_base, q_arm, include_depth=True)
        depth = np.asarray(depth, dtype=float)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        return np.asarray(color), depth, X_WCamera

    def look(self, q_base: np.ndarray, q_arm: np.ndarray) -> SearchView:
        """Render one RGB-D frame: red-pixel detection plus the depth image
        and robot pose needed to update the search voxel map (D-023)."""
        color, depth, X_WCamera = self._capture(q_base, q_arm, include_depth=True)
        red_pixels = count_red_pixels(np.asarray(color))
        depth = np.asarray(depth, dtype=float)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        body_poses = self.plant.get_body_poses_output_port().Eval(self.plant_context)
        return SearchView(
            found=red_pixels >= self.minimum_red_pixels,
            red_pixels=red_pixels,
            depth=depth,
            X_WC=X_WCamera,
            info=self.info,
            robot_geometry_poses=robot_geometry_poses(body_poses, self.robot_geometries),
        )

    def detects_phone(self, q_base: np.ndarray, q_arm: np.ndarray) -> tuple[bool, int]:
        """Return whether this frame passes the run's threshold and its red count."""
        red_pixels = self.count_red_pixels(q_base, q_arm)
        return red_pixels >= self.minimum_red_pixels, red_pixels
