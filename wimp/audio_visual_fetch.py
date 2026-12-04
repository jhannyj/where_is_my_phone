"""End-to-end Audio-Visual NBV Search & Fetch:
1. Audio (4-mic TDOA) + Visual (NBV camera) jointly update belief over surface cells.
2. The base planner drives between selected next-best viewpoints: skid-steer
   (D-015, default since D-028) or, with --car, the Reeds-Shepp car planner.
3. After the red-pixel threshold, use search-view depth to approach, then
   wrist RGB-D to estimate the grasp and lift 15 cm.

    python -m wimp.audio_visual_fetch --wait
    python -m wimp.audio_visual_fetch --phone 2.7 0.2 135 --wait
    python -m wimp.audio_visual_fetch --car --radius 0.6 --wait   # car-like base
    python -m wimp.audio_visual_fetch --smoke 0.9 --show-camera --wait   # heavy smoke (D-029)

Every look that does not reach the red-pixel threshold updates the belief
with the count-aware likelihood of its red-pixel count (D-030); audio is not
affected by smoke.
"""

import argparse
import json
import os
import time

import numpy as np
from pydrake.all import (
    BaseField,
    Fields,
    PointCloud,
    RigidTransform,
    Rgba,
    RotationMatrix,
    Simulator,
)

from wimp import scene, sim
from wimp.adding_noise.blur import RgbdBlurConfig
from wimp.adding_noise.smoke import SmokeConfig
from wimp.grasping.antipodal import PAD_CENTER_Y, pca_top_down_grasps
from wimp.fetch_timeline import build_fetch_timeline, end_pose
from wimp.grasping.base_placement import choose_base
from wimp.grasping.gripper_checker import GripperChecker
from wimp.grasping.kinematics import diff_ik_line
from wimp.perception.audio_sensor import AudioEnvironment, MIC_OFFSETS, SPEED_OF_SOUND
from wimp.perception.zed_detector import (
    RED_PIXEL_THRESHOLD_RANGE,
    VirtualZedRedPixelDetector,
    draw_search_views,
    save_search_view_png,
)
from wimp.perception.inspection import (
    find_approach_plan,
    find_inspection_plan,
    rank_local_view_targets,
)
from wimp.perception.wrist_camera import (
    WristRgbdCamera,
    estimate_phone_pose_from_top_surface,
)
from wimp.planning.arm_planner import plan_arm_path, time_arm_path
from wimp.planning.base_planner import BasePlanner, base_motion_report
from wimp.planning.car_base_planner import CarBasePlanner
from wimp.planning.planning_scene import PlanningScene

# Update this import path if your NBV file has a different module name
from wimp.NBV_Selection import (
    ViewBans,
    apply_audio_likelihood,
    blur_condition_key,
    count_model,
    detection_model,
    load_or_build_nbv,
    select_next_viewpoint,
    update_after_look,
)
from wimp.search_voxel_map import SearchVoxelMap

PHONE_SIZE = (0.075, 0.15, 0.015)
LIFT_HEIGHT = 0.15
DT = 0.01
STEP_DIST = 1.8  # m, longest search move toward the chosen view (step_toward)
SPAWN_DROP_CLEARANCE = 0.01  # 10 mm above surface to avoid initial penetration


def audio_cell_likelihood(
    cells: np.ndarray,
    X_WM: RigidTransform,
    tdoa_meas: np.ndarray,
    sigma_tdoa: float = 4e-5,
    outlier_weight: float = 0.02,
) -> np.ndarray:
    """Compute robust TDOA likelihood over NBV surface cells (shape (C,))."""
    p_mics = np.array([X_WM.multiply(off) for off in MIC_OFFSETS])
    diff = cells[:, None, :] - p_mics[None, :, :]
    dists = np.linalg.norm(diff, axis=2)

    tdoa_exp = (dists[:, 1:] - dists[:, 0:1]) / SPEED_OF_SOUND
    err = (tdoa_meas[None, :] - tdoa_exp) / sigma_tdoa
    log_lik = -0.5 * np.sum(err * err, axis=1)
    log_lik -= np.max(log_lik)

    return (1.0 - outlier_weight) * np.exp(log_lik) + outlier_weight / len(cells)

def assign_room_grids(
    cells: np.ndarray,
    room: tuple[float, float, float, float] = (-5.0, 5.0, -5.0, 5.0),
    nx: int = 2,
    ny: int = 2,
) -> np.ndarray:
    """Assign each surface cell to a coarse (nx x ny) room grid ID."""
    x_min, x_max, y_min, y_max = room
    ix = np.clip(((cells[:, 0] - x_min) / (x_max - x_min) * nx).astype(int), 0, nx - 1)
    iy = np.clip(((cells[:, 1] - y_min) / (y_max - y_min) * ny).astype(int), 0, ny - 1)
    return iy * nx + ix

def step_toward(
    ps: PlanningScene,
    planner,
    q_base: np.ndarray,
    goal_pose: np.ndarray,
    rng: np.random.Generator,
    step_dist: float = 1.8,
):
    """Move the base continuously toward goal_pose, trying shorter strides and
    lateral steering angles if an obstacle is directly ahead."""
    dxy = goal_pose[:2] - q_base[:2]
    dist = float(np.linalg.norm(dxy))
    base_yaw = float(np.arctan2(dxy[1], dxy[0])) if dist > 1e-6 else float(q_base[2])

    if dist <= step_dist:
        target = goal_pose.copy()
    else:
        direction = dxy / dist
        xy = q_base[:2] + step_dist * direction
        target = np.array([xy[0], xy[1], base_yaw])

    # Build deduplicated list of strides from longest to shortest
    strides = []
    for s in (min(dist, step_dist), min(dist, 1.0), min(dist, 0.6)):
        if s > 1e-3 and all(abs(s - prev) > 0.05 for prev in strides):
            strides.append(s)

    for stride in strides:
        for ang_off in (0.0, 0.4, -0.4, 0.8, -0.8, 1.3, -1.3):
            if ang_off == 0.0 and abs(stride - dist) < 1e-3:
                cand = goal_pose.copy()
            else:
                th = base_yaw + ang_off
                xy = q_base[:2] + stride * np.array([np.cos(th), np.sin(th)])
                cand = np.array([xy[0], xy[1], th])

            if not ps.is_free(ps.full_q(q_base=cand, q_arm=ps.arm_stow())):
                continue
            if planner.edge_is_free(q_base, cand):
                plan = planner.plan(q_base, cand, rng=rng)
                if plan is not None:
                    return plan

    # Short-range RRT fallback if furniture is directly in the way
    if ps.is_free(ps.full_q(q_base=target, q_arm=ps.arm_stow())):
        return planner.plan(
            q_base, target, rng=rng, max_iterations=80, shortcut_iterations=10
        )
    return None

def planner_failure(planner) -> str:
    """' Last base-planner failure: <reason>' if the planner recorded one."""
    reason = getattr(planner, "last_failure", None)
    return f" Last base-planner failure: {reason}" if reason else ""


def print_base_motion(phase: str, trajs) -> dict:
    """Print one BASE_MOTION line: yaw turned, distance driven and peak
    speeds of the executed base reference (K-1/K-2 checks)."""
    if not trajs:
        return {}
    report = base_motion_report(sim.concat_base(trajs))
    print("BASE_MOTION " + json.dumps({"phase": phase, **report}), flush=True)
    if not report["ok"]:
        print(f"WARNING: base reference ({phase}) exceeds V_MAX / W_MAX", flush=True)
    return report


def draw_surface_belief(meshcat, cells: np.ndarray, b: np.ndarray, path: str, visible: bool = True):
    """Visualize the top surface-cell belief probabilities in Meshcat."""
    b_max = float(np.max(b))
    mask = b > (0.05 * b_max)
    pts = cells[mask]
    norm = b[mask] / b_max

    colors = np.zeros((len(pts), 3), dtype=np.uint8)
    colors[:, 0] = (255 * norm).astype(np.uint8)
    colors[:, 2] = (255 * (1.0 - norm)).astype(np.uint8)

    pc = PointCloud(len(pts), Fields(BaseField.kXYZs | BaseField.kRGBs))
    pc.mutable_xyzs()[:] = pts.T
    pc.mutable_rgbs()[:] = colors.T
    meshcat.SetObject(path, pc, point_size=0.05)
    meshcat.SetProperty(path, "visible", visible)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15, help="max NBV search steps")
    ap.add_argument("--car", action="store_true",
                    help="car-like Reeds-Shepp base planner (D-022) instead of the "
                         "default skid-steer planner (D-015, default since D-028)")
    ap.add_argument("--radius", type=float, default=0.6,
                    help="car turning radius (m), used with --car")
    ap.add_argument("--skid-steer", action="store_true",
                    help="no effect: skid-steer is the default (D-028); kept so old "
                         "commands still work")
    ap.add_argument("--phone", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"),
                    help="override phone pose on the coffee table")
    ap.add_argument("--random-phone", action="store_true",
                    help="spawn the phone at a random surface pose")
    ap.add_argument("--surface", choices=("any", "floor", "furniture"), default="any",
                    help="restrict --random-phone to floor, furniture, or any surface")
    ap.add_argument(
        "--blur-mode", choices=("none", "color", "depth", "both"), default="none"
    )
    ap.add_argument("--blur-sigma", type=float, default=0.0)
    ap.add_argument("--blur-kernel-size", type=int, default=5)
    ap.add_argument("--smoke", type=float, default=0.0, metavar="LEVEL",
                    help="smoke level in [0, 1] (D-029 haze on the search and wrist "
                         "cameras; the proposal's levels are 0, 0.3, 0.6, 0.9)")
    ap.add_argument("--show-camera", action="store_true",
                    help="draw every search-camera look in Meshcat as a coloured point "
                         "cloud (camera/look_NN; dropouts are missing points) and save "
                         "the camera images as PNGs next to --html")
    ap.add_argument("--html", default=os.path.join(scene.REPO_ROOT, "outputs", "audio_visual_fetch.html"))
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    blur_config = RgbdBlurConfig(
        mode=args.blur_mode, sigma=args.blur_sigma, kernel_size=args.blur_kernel_size
    )
    try:
        smoke = SmokeConfig(args.smoke)
    except ValueError as error:
        ap.error(str(error))
    rng = np.random.default_rng(args.seed)
    t_all = time.time()

    ps = PlanningScene(phone_pose=RigidTransform([0.0, 0.0, -10.0]))
    planner = (
        CarBasePlanner(ps, turning_radius=args.radius) if args.car else BasePlanner(ps)
    )
    print(f"Base planner: {type(planner).__name__}", flush=True)

    # Load cached NBV surface cells, viewpoints, and the map-independent part
    # of the detection matrix (or build once). Occlusion comes from the voxel
    # map built during the search (D-023).
    # D-024: the detection-range model calibrated for this trial's sensor
    # condition (smoke level, D-029; blur, E-9); the robot is assumed to know
    # its trial's smoke level. D-030: the red-pixel count model of the same
    # condition, for the count-aware belief update.
    detection = detection_model(blur_config, smoke=smoke)
    counts = count_model(blur_config, smoke=smoke)
    print(
        f"Detection model (D-024, blur {blur_condition_key(blur_config)}, "
        f"smoke {smoke.level:g}): "
        f"full {detection.full_range:.2f} m, zero {detection.zero_range:.2f} m, "
        f"max {detection.max_detect:.2f}",
        flush=True,
    )
    print(
        f"Count model (D-030): median {counts.k:.0f} px x d^-{counts.alpha:.2f}, "
        f"log-spread {counts.sigma:.2f}",
        flush=True,
    )
    nbv_cache = os.path.join(scene.REPO_ROOT, "outputs", "nbv_cache.npz")
    cells, viewpoints, P = load_or_build_nbv(nbv_cache, detection=detection)
    print(f"NBV setup: {len(cells)} visible surface cells, {len(viewpoints)} viewpoints")
# Choose phone pose (CLI override, random surface, or default)
    if args.phone:
        phone_pose = scene.phone_on_table(*args.phone)
    elif args.random_phone:
        start_xy = ps.default_base_q()[:2]
        in_bounds = (np.abs(cells[:, 0]) < 4.5) & (np.abs(cells[:, 1]) < 4.5)
        far_enough = (np.linalg.norm(cells[:, :2] - start_xy, axis=1) > 1.2) & in_bounds

        if args.surface == "floor":
            mask = (cells[:, 2] < 0.05) & far_enough
        elif args.surface == "furniture":
            mask = (cells[:, 2] >= 0.05) & far_enough
        else:
            mask = far_enough

        valid_cells = cells[mask]
        if len(valid_cells) == 0:
            raise RuntimeError(f"No valid cells found for surface='{args.surface}'")
        pick = valid_cells[rng.integers(len(valid_cells))]
        yaw = float(rng.uniform(-np.pi, np.pi))
        phone_pose = RigidTransform(
            RotationMatrix.MakeZRotation(yaw),
            pick + np.array([0.0, 0.0, PHONE_SIZE[2] / 2.0 + SPAWN_DROP_CLEARANCE]),
        )
        print(
            f"Random phone ({args.surface}): pos={np.round(phone_pose.translation(), 3)}, "
            f"yaw={np.rad2deg(yaw):.1f} deg"
        )
    else:
        phone_pose = None


    true_phone_pose = phone_pose if phone_pose is not None else PlanningScene().phone_pose()
    audio_env = AudioEnvironment(true_phone_pose.translation(), rng)
    detector = VirtualZedRedPixelDetector(
        phone_pose=phone_pose, seed=args.seed, blur=blur_config, smoke=smoke
    )
    print(
        f"Virtual ZED red-pixel threshold: {detector.minimum_red_pixels} "
        f"(configured range {RED_PIXEL_THRESHOLD_RANGE})",
        flush=True,
    )

    b = np.full(len(cells), 1.0 / len(cells))
    q_base = ps.default_base_q()
    q_arm_stow = ps.arm_stow()
    base_trajs = []
    full_path = [q_base.copy()]
    belief_history = []
    bans = ViewBans(viewpoints)  # D-020: views looked from or unreachable
    found = False
    viewpoints_visited = 0
    # Free / occupied / unknown map from the search camera's depth (D-023).
    search_map = SearchVoxelMap()
    t_map = t_select = 0.0
    shown_views = []   # --show-camera
    camera_dir = os.path.join(scene.REPO_ROOT, "outputs",
                              f"audio_visual_fetch_camera_smoke{smoke.level:g}")
    if args.show_camera and os.path.isdir(camera_dir):
        for old in os.listdir(camera_dir):   # images of an earlier run
            if old.startswith("look_") and old.endswith(".png"):
                os.remove(os.path.join(camera_dir, old))
    partial_sightings = 0

    # --- Phase 1: Audio-Visual NBV Search -----------------------------------
    grid_ids = assign_room_grids(cells, nx=2, ny=2)
    unique_grids = np.unique(grid_ids)
    active_grid = None
    cleared_grids = set()

    # --- Phase 1: Audio-Guided Grid-First NBV Search ------------------------
    print("\n=== Phase 1: Audio-Visual Grid-First NBV Search ===")
    for step in range(args.steps):
        # 1. Audio update on global belief
        X_WM = ps.gripper_pose(ps.full_q(q_base=q_base, q_arm=q_arm_stow))
        tdoa = audio_env.listen(X_WM)
        lik = audio_cell_likelihood(cells, X_WM, tdoa)
        b = apply_audio_likelihood(b, lik)
        belief_history.append((step, b.copy()))

        # 2. Compute belief mass per grid sector
        grid_mass = {int(g): float(b[grid_ids == g].sum()) for g in unique_grids}

        # Pick the highest-probability grid to search first (or switch if current grid is cleared)
        if (
            active_grid is None
            or active_grid in cleared_grids
            or grid_mass[active_grid] < 0.05
        ):
            remaining = [g for g in unique_grids if int(g) not in cleared_grids]
            if remaining:
                active_grid = max(remaining, key=lambda g: grid_mass[int(g)])
                print(
                    f"Step {step:2d} (grid) : targeting Grid {active_grid} "
                    f"(audio prob={100 * grid_mass[active_grid]:.1f}%)"
                )
            else:
                active_grid = None  # fallback to full room if all grids were cleared

        est_xyz = b @ cells
        err = audio_env.true_error(est_xyz)
        print(f"Step {step:2d} (audio): est={np.round(est_xyz, 2)} | err={err:.2f} m")

        # 3. Mask belief to active_grid so NBV prioritizes viewpoints covering it
        if active_grid is not None:
            b_focus = np.where(grid_ids == active_grid, b, 0.0)
            b_focus = b_focus / b_focus.sum() if b_focus.sum() > 0 else b
        else:
            b_focus = b

        # 4. Pick the best NBV target for b_focus, then step continuously toward it
        t0 = time.time()
        v, chance = select_next_viewpoint(
            b_focus, P, q_base, viewpoints, banned=bans.banned,
            voxel_map=search_map, cells=cells,
        )
        t_select += time.time() - t0
        if chance < 1e-4:
            if active_grid is not None:
                print(f"Step {step:2d} (grid) : Grid {active_grid} cleared; switching grids.", flush=True)
                cleared_grids.add(active_grid)
                continue
            print("No reachable NBV viewpoint left.", flush=True)
            break

        goal_pose = viewpoints[v]
        plan = step_toward(ps, planner, q_base, goal_pose, rng, step_dist=STEP_DIST)
        if plan is None:
            bans.unreachable(v)
            continue

        # Within one move of the view: this move tried to reach it (D-020).
        tried_to_reach = np.linalg.norm(goal_pose[:2] - q_base[:2]) <= STEP_DIST
        base_trajs.append(plan.trajectory)
        full_path.extend(plan.path[1:])
        q_base = end_pose(plan.trajectory)

        # 5. Render the search camera at the actual pose q_base: red-pixel
        # detection, and its depth updates the voxel map (D-023).
        view = detector.look(q_base, q_arm_stow)
        if args.show_camera:
            shown_views.append(view)
            save_search_view_png(
                view, os.path.join(camera_dir, f"look_{len(shown_views):02d}.png"))
        t0 = time.time()
        search_map.integrate_view(view)
        t_map += time.time() - t0
        found, red_pixels = view.found, view.red_pixels
        viewpoints_visited += 1
        print(
            f"Step {step:2d} (look) : Grid {active_grid} | pose={np.round(q_base, 2)} | "
            f"red_pixels={red_pixels} / {detector.minimum_red_pixels} | found={found} | "
            f"map occ/free={search_map.counts()['occupied']}/{search_map.counts()['free']}",
            flush=True,
        )
        if found:
            print(
                "Red-pixel threshold reached; stopping NBV and using detection-view depth.",
                flush=True,
            )
            break

        # Count-aware Bayes update (D-030) at the actual pose: the likelihood
        # of this red-pixel count if the phone were at each cell. Only cells
        # the depth image reached count as looked at (D-023); a partial
        # sighting (0 < n < threshold) raises the cells that explain it.
        b, info = update_after_look(b, red_pixels, q_base, cells, view, counts)
        partial_sightings += red_pixels > 0
        print(
            f"Step {step:2d} (update): count-aware (D-030), n={red_pixels}"
            f"{' PARTIAL SIGHTING' if red_pixels > 0 else ''} | belief on observed cells "
            f"{info['mass_observed_before']:.3f} -> {info['mass_observed_after']:.3f}",
            flush=True,
        )
        # D-020: ban the views actually looked from (position and heading),
        # and the target after repeated failed tries to reach it.
        bans.looked(q_base, target=v, tried_to_reach=tried_to_reach)

    print(
        f"Search map: {search_map.n_views} views integrated in {t_map:.1f} s; "
        f"viewpoint selection {t_select:.1f} s; {partial_sightings} partial sightings",
        flush=True,
    )
    print_base_motion("search", base_trajs)
    if not found:
        raise SystemExit("Audio-visual search did not detect the phone within max steps.")

    # --- Phase 2: RGB-D-directed approach and wrist-camera grasp estimate ---
    print("\n=== Phase 2: RGB-D-directed wrist-camera inspection ===", flush=True)
    t_p2 = time.time()

    search_points_W, _ = detector.red_points_world(q_base, q_arm_stow)
    if len(search_points_W) < 20:
        raise SystemExit(
            f"Search-view RGB-D found only {len(search_points_W)} red depth points; "
            "cannot estimate an approach location."
        )
    approach_target = np.median(search_points_W, axis=0)
    print(
        f"[P2] Search-view RGB-D: {len(search_points_W)} red depth points; "
        f"approach location={np.round(approach_target, 3)}",
        flush=True,
    )

    approach = find_approach_plan(
        ps, planner, q_base, approach_target, seed=args.seed
    )
    if approach is None:
        raise SystemExit(
            "No reachable base pose found near the depth estimate."
            + planner_failure(planner)
        )
    base_trajs.append(approach.base_plan.trajectory)
    full_path.extend(approach.base_plan.path[1:])
    # Continue from where the drive actually ends (yaw as executed, so the
    # next plan starts without a 2 pi jump; K-2).
    q_base = end_pose(approach.base_plan.trajectory)

    # Take one fresh TDOA measurement from the closer, post-approach mic pose.
    X_WM = ps.gripper_pose(ps.full_q(q_base=q_base, q_arm=q_arm_stow))
    fresh_tdoa = audio_env.listen(X_WM)
    fresh_likelihood = audio_cell_likelihood(cells, X_WM, fresh_tdoa)
    b = apply_audio_likelihood(b, fresh_likelihood)
    belief_history.append((args.steps, b.copy()))
    posterior_map, posterior_map_mass = cells[int(np.argmax(b))], float(np.max(b))
    print(
        f"[P2] Fresh audio at mic pose={np.round(X_WM.translation(), 3)}; "
        f"unconstrained posterior MAP={np.round(posterior_map, 3)} "
        f"(mass={posterior_map_mass:.3f}); ranking views near depth estimate",
        flush=True,
    )

    ranked_views = rank_local_view_targets(cells, b, approach_target)
    inspection = None
    selected_view_score = 0.0
    for rank, (target, score) in enumerate(ranked_views[:3]):
        print(
            f"[P2] Trying nearby audio-ranked view {rank + 1}/"
            f"{min(3, len(ranked_views))}: {np.round(target, 3)} "
            f"(posterior coverage={score:.3f})",
            flush=True,
        )
        inspection = find_inspection_plan(
            ps,
            planner,
            q_base,
            target,
            seed=args.seed + rank,
            max_base_candidates=1,
        )
        if inspection is not None:
            selected_view_score = score
            break
    if inspection is None:
        print(
            "[P2] No audio-ranked nearby view was reachable; trying the "
            "original depth target.",
            flush=True,
        )
        inspection = find_inspection_plan(
            ps, planner, q_base, approach_target, seed=args.seed
        )
    if inspection is None:
        raise SystemExit(
            "No reachable top-down wrist-camera view found." + planner_failure(planner)
        )
    print(
        f"[P2] Selected local view={np.round(inspection.target, 3)} "
        f"(posterior coverage={selected_view_score:.3f})",
        flush=True,
    )
    base_trajs.append(inspection.base_plan.trajectory)
    full_path.extend(inspection.base_plan.path[1:])
    q_base = end_pose(inspection.base_plan.trajectory)  # = inspection.q_base mod 2 pi
    print(
        f"[P2] RGB-D-directed inspection target={np.round(inspection.target, 3)} "
        f"base={np.round(q_base, 3)}",
        flush=True,
    )

    wrist_camera = WristRgbdCamera(
        phone_pose=phone_pose, blur=blur_config, smoke=smoke, seed=args.seed
    )
    points_W, _ = wrist_camera.red_points_world(
        inspection.q_base, inspection.q_arm
    )
    if len(points_W) < 20:
        raise SystemExit(
            f"Wrist RGB-D found only {len(points_W)} red depth points; "
            "cannot estimate a grasp pose."
        )
    X_WO_est = estimate_phone_pose_from_top_surface(
        points_W, PHONE_SIZE[2]
    )
    print(
        f"[P2] Wrist RGB-D: {len(points_W)} red depth points; "
        f"estimated phone pose={np.round(X_WO_est.translation(), 3)}",
        flush=True,
    )

    t0 = time.time()
    raw_grasps = pca_top_down_grasps(points_W)
    print(
        f"[P2] Generated {len(raw_grasps)} PCA top-down grasps "
        f"in {time.time() - t0:.3f} s",
        flush=True,
    )


    t0 = time.time()
    grasps = GripperChecker(X_WO_est).filter(raw_grasps)
    if not grasps:
        raise SystemExit("No collision-free grasps found.")
    print(f"[P2] {len(grasps)} collision-free grasps ({time.time() - t0:.2f} s)", flush=True)

    scan_to_stow = plan_arm_path(
        ps, q_base, inspection.q_arm, q_arm_stow, seed=args.seed
    )
    if scan_to_stow is None:
        raise SystemExit("Arm path planning failed from inspection posture to stow.")
    arm_to_inspection = time_arm_path(inspection.arm_path)
    arm_to_stow = time_arm_path(scan_to_stow)

    park_plans = {}
    reach_calls = [0]

    def reachable(b_pose):
        reach_calls[0] += 1
        t_r = time.time()
        print(
            f"  [P2] reachable #{reach_calls[0]:2d} trying {np.round(b_pose, 2)} "
            f"(dist={np.linalg.norm(q_base[:2] - b_pose[:2]):.2f} m)...",
            flush=True,
        )
        if planner.edge_is_free(q_base, b_pose):
            plan = planner.plan(q_base, b_pose, rng=rng)
        else:
            plan = planner.plan(
                q_base, b_pose, rng=rng, max_iterations=80, shortcut_iterations=10
            )
        park_plans[tuple(b_pose)] = plan
        status = "OK" if plan is not None else "FAIL"
        print(f"    -> {status} ({time.time() - t_r:.2f} s)", flush=True)
        return plan is not None

    print("[P2] Running choose_base...", flush=True)
    t0 = time.time()
    grasp_plan, reach, stats = choose_base(
        ps, [X_WO_est], [grasps], q_base, planner.is_free, is_base_reachable=reachable
    )
    print(f"[P2] choose_base finished in {time.time() - t0:.2f} s | stats={stats}", flush=True)
    if grasp_plan is None:
        raise SystemExit(
            f"No reachable parking pose found ({stats})" + planner_failure(planner)
        )

    park_plan = park_plans[tuple(grasp_plan.q_base)]
    print(f"[P2] Parking pose {np.round(grasp_plan.q_base, 3)} | {planner.describe(park_plan)}", flush=True)
    full_path.extend(park_plan.path[1:])  # park_plan.trajectory joins in Phase 3

    print("[P2] Planning arm path (stow -> pregrasp)...", flush=True)
    t0 = time.time()
    arm_path = plan_arm_path(ps, grasp_plan.q_base, q_arm_stow, grasp_plan.q_pregrasp, seed=args.seed)
    if arm_path is None:
        raise SystemExit("Arm path planning failed")
    arm_to_pre = time_arm_path(arm_path)
    print(f"[P2] Arm path planned in {time.time() - t0:.2f} s", flush=True)

    print("[P2] Solving lift via diff_ik_line...", flush=True)
    t0 = time.time()
    q_at_grasp = grasp_plan.approach[-1]
    X_lift = RigidTransform(
        grasp_plan.grasp.X_WG.rotation(),
        grasp_plan.grasp.X_WG.translation() + [0, 0, LIFT_HEIGHT],
    )
    lift = diff_ik_line(ps, grasp_plan.q_base, q_at_grasp, X_lift, 2.5)
    print(f"[P2] Lift solved in {time.time() - t0:.2f} s | Phase 2 total: {time.time() - t_p2:.2f} s", flush=True)

    # --- Phase 3: Assemble Full Timeline & Simulate -------------------------
    # Base stops at the inspection pose while the arm takes the wrist-camera
    # view, then drives to the parking pose; see wimp/fetch_timeline.py.
    timeline = build_fetch_timeline(
        drive_to_inspection=base_trajs,
        park_drive=park_plan.trajectory,
        q_arm_stow=q_arm_stow,
        q_arm_inspection=inspection.q_arm,
        arm_to_inspection=arm_to_inspection,
        arm_to_stow=arm_to_stow,
        arm_to_pregrasp=arm_to_pre,
        approach=grasp_plan.approach,
        lift=lift,
        dt=DT,
    )
    base_traj, arm_traj, gripper_traj = timeline.base, timeline.arm, timeline.gripper
    T_drive, T_end, t_close = timeline.t_parked, timeline.t_end, timeline.t_close
    print_base_motion("all", [base_traj])
    print(f"Planning total {time.time() - t_all:.1f} s; motion lasts {T_end:.1f} s")

    meshcat = scene.start_meshcat()
    diagram, plant, visualizer, logs = sim.build_sim(
        meshcat, base_traj, arm_traj, gripper_traj, phone_pose=phone_pose
    )
    sim.draw_polyline(meshcat, full_path, "plan/av_fetch_path", 0.03, 5.0, Rgba(0.1, 0.8, 0.2, 1))

    for idx, (step_idx, b_snap) in enumerate(belief_history):
        draw_surface_belief(
            meshcat, cells, b_snap, f"belief/steps/step_{step_idx:02d}",
            visible=(idx == len(belief_history) - 1),
        )
    if args.show_camera:
        draw_search_views(meshcat, shown_views)
        print(f"Search-camera looks: Meshcat camera/look_01..{len(shown_views):02d}; "
              f"images in {camera_dir}", flush=True)

    simulator = Simulator(diagram)
    simulator.Initialize()
    visualizer.StartRecording(False)
    t0 = time.time()
    simulator.AdvanceTo(T_end)
    visualizer.StopRecording()
    visualizer.PublishRecording()
    print(f"Simulated {T_end:.1f} s in {time.time() - t0:.1f} s wall time")

    ctx = simulator.get_context()
    phone_log = logs["phone"].FindLog(ctx).data()
    t_log = logs["phone"].FindLog(ctx).sample_times()
    i_settle = int(np.searchsorted(t_log, 0.5))
    i_drive = int(np.searchsorted(t_log, T_drive))
    print("phone pos @ t=0.0s :", np.round(phone_log[4:7, 0], 3), "quat:", np.round(phone_log[0:4, 0], 3))
    print("phone pos @ t=0.5s :", np.round(phone_log[4:7, i_settle], 3), "quat:", np.round(phone_log[0:4, i_settle], 3))
    print("phone pos @ T_drive:", np.round(phone_log[4:7, i_drive], 3), "quat:", np.round(phone_log[0:4, i_drive], 3))

    z0, z1 = phone_log[6, 0], phone_log[6, -1]
    pc = plant.GetMyContextFromRoot(ctx)
    X_WG = plant.EvalBodyPoseInWorld(pc, plant.GetBodyByName("body"))
    p_pads = X_WG.multiply([0, PAD_CENTER_Y, 0])
    p_phone = phone_log[4:7, -1]
    in_hand = np.linalg.norm(p_phone - p_pads) < 0.03
    lifted = (z1 - z0) >= 0.10
    print(
        f"phone z {z0:.3f} -> {z1:.3f} (lift {100 * (z1 - z0):.1f} cm) | "
        f"phone-to-pads {100 * np.linalg.norm(p_phone - p_pads):.1f} cm"
    )
    print("SUCCESS" if (lifted and in_hand) else "FAILURE",
          f"(lifted >= 10 cm: {lifted}, in hand: {in_hand})")
    print(
        "TRIAL_METRICS "
        + json.dumps(
            {
                "success": bool(lifted and in_hand),
                "time_to_grasp_s": float(t_close),
                "viewpoints_visited": viewpoints_visited,
                "phone_detected": found,
            }
        ),
        flush=True,
    )

    if args.html:
        os.makedirs(os.path.dirname(args.html), exist_ok=True)
        with open(args.html, "w") as f:
            f.write(meshcat.StaticHtml())
        print(f"replay saved to {args.html}")
    if args.wait:
        input("Meshcat is live; press Enter to exit.")


if __name__ == "__main__":
    main()
