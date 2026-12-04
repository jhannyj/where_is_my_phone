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
    RgbdSensor,
    RigidTransform,
    RotationMatrix,
)

from wimp import scene
from wimp.adding_noise.blur import RgbdBlurConfig, blur_color, blur_depth
from wimp.adding_noise.smoke import (
    WRIST_CAMERA_STREAM,
    apply_smoke,
    as_smoke,
    ray_length_factor,
    smoke_rng,
)
from wimp.NBV_Selection import FAR, FOV_Y, IMG_H, IMG_W
from wimp.perception.zed_detector import (
    MIN_RED_DEPTH,
    RENDER_PARAMS,
    X_OPTICAL_FROM_CAMERA,
    hide_gripper_from_renderers,
    red_pixels_to_world,
)


class WristRgbdCamera:
    """Render color/depth from the camera body modeled on the wrist.

    ``smoke`` (D-029) hazes the frame by distance and drops depth returns,
    with dropouts drawn from the run's ``seed``; ``blur`` (E-9) is applied
    after the haze. The gripper the camera sits in is not rendered (D-031:
    the near clip cut its fingers open, see
    zed_detector.hide_gripper_from_renderers); the base and arm are.
    ``render_gripper=True`` restores the earlier renders for diagnostics and
    tests only.
    """

    def __init__(
        self,
        phone_pose=None,
        blur: RgbdBlurConfig = RgbdBlurConfig(),
        smoke=None,
        seed: int = 0,
        render_gripper: bool = False,
        layout=None,
    ):
        self.blur = blur
        self.smoke = as_smoke(smoke)
        self.smoke_rng = smoke_rng(seed, WRIST_CAMERA_STREAM)
        builder = DiagramBuilder()
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=1e-3)
        parser = Parser(plant)
        scene.load_scene(parser, phone_pose=phone_pose, layout=layout)
        plant.Finalize()
        if not render_gripper:
            hide_gripper_from_renderers(plant, scene_graph)

        scene_graph.AddRenderer(
            "wrist_rgbd_renderer", MakeRenderEngineVtk(RENDER_PARAMS)
        )
        self.info = CameraInfo(width=IMG_W, height=IMG_H, fov_y=FOV_Y)
        self.ray_factor = ray_length_factor(self.info)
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
        self.last_red_too_close = 0   # red pixels the D-031 safety net dropped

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
        # D-029: smoke (haze + depth dropouts) first, then the E-9 blur proxy.
        color, depth = apply_smoke(np.asarray(color_image.data),
                                   np.asarray(depth_image.data), self.smoke,
                                   self.smoke_rng, self.ray_factor)
        color = blur_color(color, self.blur)
        depth = blur_depth(depth, self.blur)
        return color, depth, X_WCamera

    def red_points_world(
        self, q_base: np.ndarray, q_arm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return masked, valid-depth points in world coordinates and the
        mask (depth in [MIN_RED_DEPTH, FAR); D-031 safety net)."""
        color, depth, X_WCamera = self.capture(q_base, q_arm)
        points_world, mask = self._red_points(color, depth, X_WCamera)
        return points_world, mask

    def _red_points(self, color, depth, X_WCamera):
        points_world, mask, dropped = red_pixels_to_world(
            color, depth, X_WCamera, self.info, FAR)
        self.last_red_too_close = dropped
        if dropped:
            print(f"WARNING: wrist camera: dropped {dropped} red pixels with depth "
                  f"< {MIN_RED_DEPTH} m (not the phone; D-031 safety net)", flush=True)
        return points_world, mask

    def look(self, q_base: np.ndarray, q_arm: np.ndarray):
        """One wrist frame as (SearchView, red points with valid depth): the
        D-033 close-up needs the depth image (which belief cells it reached)
        as well as the red cloud (found or not; Phase 2's input)."""
        from wimp.perception.zed_detector import count_red_pixels
        from wimp.search_voxel_map import SearchView

        color, depth, X_WCamera = self.capture(q_base, q_arm)
        depth = np.asarray(depth, dtype=float)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        points_world, _ = self._red_points(color, depth, X_WCamera)
        # found is the caller's decision (D-033: enough red points for Phase 2).
        view = SearchView(found=False, red_pixels=count_red_pixels(np.asarray(color)),
                          depth=depth, X_WC=X_WCamera, info=self.info,
                          robot_geometry_poses=[], color=np.asarray(color))
        return view, points_world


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
