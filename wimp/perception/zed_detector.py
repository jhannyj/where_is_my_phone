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
    Role,
    RotationMatrix,
)

from wimp import scene
from wimp.adding_noise.blur import RgbdBlurConfig, blur_color, blur_depth
from wimp.adding_noise.smoke import (
    SEARCH_CAMERA_STREAM,
    apply_smoke,
    as_smoke,
    haze_color,
    ray_length_factor,
    smoke_rng,
)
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

# Renderer settings of both camera stand-ins. The robot's iiwa / WSG meshes
# are glTF, and a glTF in the scene switches RenderEngineVtk to physically
# based (PBR) lighting for every object. PBR is forced so the room's colours
# never depend on which robot parts are rendered (D-031,
# hide_gripper_from_renderers): they stay exactly as measured in the D-024 /
# D-029 calibration.
RENDER_PARAMS = RenderEngineVtkParams(force_to_pbr=True)

# Safety net (D-031): a red pixel whose depth return is closer than this is
# not the phone. Both camera stand-ins sit inside the gripper (see
# hide_gripper_from_renderers); its fingers are 0.10-0.14 m in front of the
# lens, while the phone is never closer than about 0.45 m to the search camera
# (table top just in front of the base) or 0.4 m to the wrist camera (0.5 m
# inspection height). Since the gripper is no longer rendered this should
# never drop anything; red_points_world prints how many it dropped.
MIN_RED_DEPTH = 0.2


def hide_gripper_from_renderers(plant, scene_graph) -> int:
    """Remove the perception role from the gripper and wrist-camera
    geometries (model instances ``wsg`` and ``zed_camera``), so the camera
    stand-ins do not render the gripper they sit in. The base and the arm
    stay rendered (real self-occlusion, the same in colour and depth; the
    search voxel map drops those returns, D-023). Returns the number of
    geometries changed. Call before the diagram is built.

    Why (D-031, near-clip bug): the D-016 search camera (0.3 m forward,
    0.9 m up on the base) sits inside the stowed WSG gripper, and the D-017
    wrist camera at the origin of the wrist-camera box; for both, the gripper
    body is 2-10 cm in front of the lens and the two fingers reach to
    0.10-0.14 m. The 0.1 m near clipping plane hid the gripper body and the
    camera box and cut the fingers open. Through the cut the renderer sees
    the fingers' inner (back) faces: the colour pass culls back faces (the
    WSG glTF meshes are single-sided) and draws the room behind them, the
    depth and label passes do not. So depth reported 0.10-0.14 m in the
    bottom rows of every search image (4,720 px, about 6 %) while the colour
    image showed the room there, and red phone pixels in that region got a
    depth of about 0.1 m. Without the gripper in the renderer, colour, depth
    and labels show the same surface at every pixel. The only colour change
    is the two finger tips (about 2,000 px in the bottom corners), which now
    show the room like the rest of that region.
    """
    inspector = scene_graph.model_inspector()
    source = plant.get_source_id()
    changed = 0
    for name in (scene.GRIPPER_INSTANCE, scene.CAMERA_INSTANCE):
        instance = plant.GetModelInstanceByName(name)
        for body_index in plant.GetBodyIndices(instance):
            frame = plant.GetBodyFrameIdIfExists(body_index)
            if frame is None:
                continue
            for geometry in inspector.GetGeometries(frame, Role.kPerception):
                scene_graph.RemoveRole(source, geometry, Role.kPerception)
                changed += 1
    return changed


def red_pixels_to_world(color, depth, X_WCamera, info, max_range):
    """(world points (N, 3), mask, dropped) of the red pixels with a valid
    depth return in [MIN_RED_DEPTH, max_range); ``dropped`` counts red
    pixels whose return was closer than MIN_RED_DEPTH (the D-031 safety net)."""
    color = np.asarray(color)
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if color.shape[:2] != depth.shape:
        raise RuntimeError(
            f"RGB/depth shape mismatch: {color.shape[:2]} vs {depth.shape}"
        )
    red = red_mask(color, RED_MIN_INTENSITY, RED_DOMINANCE_RATIO)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(depth) & (depth > 0) & (depth < max_range)
        too_close = valid & (depth < MIN_RED_DEPTH)
    mask = red & valid & ~too_close
    dropped = int(np.count_nonzero(red & too_close))
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return np.empty((0, 3)), mask, dropped
    z = depth[v, u]
    x = (u - info.center_x()) * z / info.focal_x()
    y = (v - info.center_y()) * z / info.focal_y()
    points_camera = np.column_stack((x, y, z))
    points_world = (
        X_WCamera.rotation().multiply(points_camera.T).T + X_WCamera.translation()
    )
    return points_world, mask, dropped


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
    """Render NBV's base-mounted virtual camera as a temporary ZED stand-in.

    ``smoke`` (SmokeConfig or level, D-029) hazes every frame by distance and
    drops depth returns, with dropouts drawn from the run's ``seed``;
    ``blur`` (the E-9 proxy) is applied after the haze. The gripper the
    camera sits in is not rendered (D-031, see hide_gripper_from_renderers);
    ``render_gripper=True`` reproduces the earlier renders, near-clip
    artefact included, for diagnostics and tests only.
    """

    def __init__(
        self,
        phone_pose=None,
        seed: int = 0,
        blur: RgbdBlurConfig = RgbdBlurConfig(),
        smoke=None,
        render_gripper: bool = False,
        layout=None,
    ):
        self.minimum_red_pixels = draw_red_pixel_threshold(seed)
        self.blur = blur
        self.smoke = as_smoke(smoke)
        self.smoke_rng = smoke_rng(seed, SEARCH_CAMERA_STREAM)

        builder = DiagramBuilder()
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=1e-3)
        parser = Parser(plant)
        scene.load_scene(parser, phone_pose=phone_pose, layout=layout)
        plant.Finalize()
        if not render_gripper:
            hide_gripper_from_renderers(plant, scene_graph)

        scene_graph.AddRenderer(
            "zed_renderer", MakeRenderEngineVtk(RENDER_PARAMS)
        )

        self.info = CameraInfo(width=IMG_W, height=IMG_H, fov_y=FOV_Y)
        self.ray_factor = ray_length_factor(self.info)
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
        self.last_red_too_close = 0   # red pixels the D-031 safety net dropped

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
        """Return red pixels with valid depth as world-frame points and their
        mask (depth in [MIN_RED_DEPTH, CAMERA_MAX_RANGE); D-017 handoff)."""
        color, depth, X_WCamera = self._capture(
            q_base, q_arm, include_depth=True
        )
        points_world, mask, dropped = red_pixels_to_world(
            color, depth, X_WCamera, self.info, CAMERA_MAX_RANGE)
        self.last_red_too_close = dropped
        if dropped:
            print(f"WARNING: search camera: dropped {dropped} red pixels with depth "
                  f"< {MIN_RED_DEPTH} m (not the phone; D-031 safety net)", flush=True)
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

        color = np.asarray(
            self.camera.color_image_output_port().Eval(self.camera_context).data)
        # The haze needs the true depth even when only colour is returned.
        need_depth = include_depth or self.smoke.active
        depth = (
            np.asarray(self.camera.depth_image_32F_output_port().Eval(
                self.camera_context).data)
            if need_depth
            else None
        )
        # D-029: smoke (haze + depth dropouts) first, then the E-9 blur proxy.
        if include_depth:
            color, depth = apply_smoke(color, depth, self.smoke, self.smoke_rng,
                                       self.ray_factor)
        elif self.smoke.active:
            color = haze_color(color, depth, self.smoke, self.ray_factor)
        color = blur_color(color, self.blur)
        if include_depth:
            depth = blur_depth(depth, self.blur)
        else:
            depth = None
        X_WChassis = self.plant.CalcRelativeTransform(
            self.plant_context,
            self.plant.world_frame(),
            self.base_body.body_frame(),
        )
        X_WCamera = X_WChassis @ self.X_ChassisCamera
        return color, depth, X_WCamera

    def render(self, q_base: np.ndarray, q_arm: np.ndarray):
        """One RGB-D frame after this detector's smoke and blur: (color
        (H, W, C) array, depth (H, W) array in m, X_WCamera)."""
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
            color=np.asarray(color),
        )

    def detects_phone(self, q_base: np.ndarray, q_arm: np.ndarray) -> tuple[bool, int]:
        """Return whether this frame passes the run's threshold and its red count."""
        red_pixels = self.count_red_pixels(q_base, q_arm)
        return red_pixels >= self.minimum_red_pixels, red_pixels


# ------------------------------------------------------------------ display
def search_view_cloud(view: SearchView, stride: int = 2):
    """(xyz (N, 3), rgb (N, 3) uint8) of a look's pixels with a valid depth
    return (every ``stride``-th pixel), coloured as the camera saw them
    (after smoke / blur). Smoke dropouts (NaN) and no-return pixels are left
    out. For display only."""
    depth = np.asarray(view.depth, dtype=float)
    sub = depth[::stride, ::stride]
    with np.errstate(invalid="ignore"):
        rows, cols = np.nonzero(np.isfinite(sub) & (sub > 0))
    v, u = rows * stride, cols * stride
    z = depth[v, u]
    info = view.info
    p_C = np.column_stack(((u - info.center_x()) * z / info.focal_x(),
                           (v - info.center_y()) * z / info.focal_y(), z))
    xyz = p_C @ view.X_WC.rotation().matrix().T + view.X_WC.translation()
    if view.color is None:
        rgb = np.full((len(z), 3), 200, dtype=np.uint8)
    else:
        rgb = np.asarray(view.color)[v, u, :3].astype(np.uint8)
    return xyz, rgb


def draw_search_views(meshcat, views, prefix: str = "camera") -> None:
    """Each search look as a coloured point cloud under ``prefix/look_NN``
    (only the last one visible; toggle the others in the Meshcat tree)."""
    from pydrake.all import BaseField, Fields, PointCloud

    for i, view in enumerate(views):
        xyz, rgb = search_view_cloud(view)
        pc = PointCloud(len(xyz), Fields(BaseField.kXYZs | BaseField.kRGBs))
        pc.mutable_xyzs()[:] = xyz.T
        pc.mutable_rgbs()[:] = rgb.T
        path = f"{prefix}/look_{i + 1:02d}"
        meshcat.SetObject(path, pc, point_size=0.02)
        meshcat.SetProperty(path, "visible", i == len(views) - 1)


def save_search_view_png(view: SearchView, path: str) -> None:
    """Save a look's colour image (as the detector saw it) as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image

    if view.color is None:
        return
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    matplotlib.image.imsave(path, np.ascontiguousarray(np.asarray(view.color)[:, :, :3]))
