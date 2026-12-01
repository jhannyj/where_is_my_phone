"""End-to-end Audio-Visual NBV Search & Fetch:
1. Audio (4-mic TDOA) + Visual (NBV camera) jointly update belief over surface cells.
2. CarBasePlanner drives between selected next-best viewpoints.
3. Once visually detected, park, grasp, and lift the phone 15 cm.

    python -m wimp.audio_visual_fetch --wait
    python -m wimp.audio_visual_fetch --phone 2.7 0.2 135 --wait
    python -m wimp.audio_visual_fetch --cam-noise-mm 5 --wait
"""

import argparse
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
from wimp.grasping.antipodal import PAD_CENTER_Y, antipodal_grasps, sample_box_surface, pca_top_down_grasps
from wimp.grasping.base_placement import APPROACH_TIME, choose_base
from wimp.grasping.gripper_checker import GripperChecker
from wimp.grasping.kinematics import diff_ik_line
from wimp.perception.audio_sensor import AudioEnvironment, MIC_OFFSETS, SPEED_OF_SOUND
from wimp.perception.zed_detector import (
    RED_PIXEL_THRESHOLD_RANGE,
    VirtualZedRedPixelDetector,
)
from wimp.planning.arm_planner import plan_arm_path, time_arm_path
from wimp.planning.base_planner import BasePlanner
from wimp.planning.car_base_planner import CarBasePlanner
from wimp.planning.planning_scene import PlanningScene

# Update this import path if your NBV file has a different module name
from wimp.NBV_Selection import (
    apply_audio_likelihood,
    make_cells,
    make_viewpoints,
    select_next_viewpoint,
    update_after_miss,
    visibility_matrix,
)

PHONE_SIZE = (0.075, 0.15, 0.015)
LIFT_HEIGHT = 0.15
DT = 0.01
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
    ap.add_argument("--skid-steer", action="store_true")
    ap.add_argument("--radius", type=float, default=0.6, help="car turning radius (m)")
    ap.add_argument("--phone", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"),
                    help="override phone pose on the coffee table")
    ap.add_argument("--random-phone", action="store_true",
                    help="spawn the phone at a random surface pose")
    ap.add_argument("--surface", choices=("any", "floor", "furniture"), default="any",
                    help="restrict --random-phone to floor, furniture, or any surface")
    ap.add_argument("--cam-noise-mm", type=float, default=0.0,
                    help="simulated RGB-D pose translation std in mm")
    ap.add_argument("--cam-yaw-deg", type=float, default=0.0,
                    help="simulated RGB-D yaw std in degrees")
    ap.add_argument("--html", default=os.path.join(scene.REPO_ROOT, "outputs", "audio_visual_fetch.html"))
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    t_all = time.time()

    ps = PlanningScene(phone_pose=RigidTransform([0.0, 0.0, -10.0]))
    planner = (
        BasePlanner(ps)
        if args.skid_steer
        else CarBasePlanner(ps, turning_radius=args.radius)
    )

    # Build NBV surface cells, viewpoints, and visibility matrix first
    cells = make_cells()
    viewpoints = make_viewpoints()
    P = visibility_matrix(viewpoints, cells)
    seen = P.max(axis=0) > 0
    cells, P = cells[seen], P[:, seen]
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
    detector = VirtualZedRedPixelDetector(phone_pose=phone_pose, seed=args.seed)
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
    banned_views = set()
    found = False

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
        v, chance = select_next_viewpoint(b_focus, P, q_base, viewpoints, banned=banned_views)
        if chance < 1e-4:
            if active_grid is not None:
                print(f"Step {step:2d} (grid) : Grid {active_grid} cleared; switching grids.", flush=True)
                cleared_grids.add(active_grid)
                continue
            print("No reachable NBV viewpoint left.", flush=True)
            break

        goal_pose = viewpoints[v]
        plan = step_toward(ps, planner, q_base, goal_pose, rng, step_dist=1.8)
        if plan is None:
            banned_views.add(v)
            continue

        base_trajs.append(plan.trajectory)
        full_path.extend(plan.path[1:])
        q_base = plan.trajectory.value(plan.trajectory.end_time()).ravel()

        # 5. Evaluate visibility at the actual continuous pose q_base
        p_vis = visibility_matrix(q_base[None, :], cells)[0]
        found, red_pixels = detector.detects_phone(q_base, q_arm_stow)
        print(
            f"Step {step:2d} (look) : Grid {active_grid} | pose={np.round(q_base, 2)} | "
            f"red_pixels={red_pixels} / {detector.minimum_red_pixels} | found={found}",
            flush=True,
        )
        if found:
            print("Phone detected visually! Handing off to grasp planner.", flush=True)
            break

        # Bayesian miss update using the continuous pose's actual visibility
        b = b * (1.0 - p_vis)
        b = b / b.sum()
        if np.linalg.norm(q_base[:2] - goal_pose[:2]) < 0.3:
            banned_views.add(v)

    if not found:
        raise SystemExit("Audio-visual search did not detect the phone within max steps.")

    # --- Phase 2: Visual Pose Estimate (with optional camera noise) + Grasp -
    # --- Phase 2: Visual Pose Estimate (with optional camera noise) + Grasp -
    print("\n=== Phase 2: Grasp Planning ===", flush=True)
    t_p2 = time.time()

    pos_noise = rng.normal(0.0, args.cam_noise_mm * 1e-3, size=3)
    yaw_noise = np.deg2rad(rng.normal(0.0, args.cam_yaw_deg))

    X_WO_est = RigidTransform(
        RotationMatrix.MakeZRotation(yaw_noise) @ true_phone_pose.rotation(),
        true_phone_pose.translation() + pos_noise,
    )
    # Snap z to the nearest 3D surface cell (avoids snapping furniture down to the floor)
    est_p = X_WO_est.translation().copy()
    nearest_idx = int(np.argmin(np.linalg.norm(cells - est_p, axis=1)))
    est_p[2] = cells[nearest_idx, 2] + PHONE_SIZE[2] / 2.0
    X_WO_est = RigidTransform(X_WO_est.rotation(), est_p)

    print(f"[P2] Estimated phone pos: {np.round(X_WO_est.translation(), 3)}", flush=True)

    # Approach within ~1.3 m before running choose_base so parking RRT is short & fast
    phone_xy = X_WO_est.translation()[:2]
    for approach_step in range(4):
        dist_to_phone = float(np.linalg.norm(q_base[:2] - phone_xy))
        if dist_to_phone <= 1.3:
            break
        dir_to_phone = (phone_xy - q_base[:2]) / dist_to_phone
        standoff_xy = phone_xy - 1.1 * dir_to_phone
        yaw = float(np.arctan2(dir_to_phone[1], dir_to_phone[0]))
        approach_plan = step_toward(
            ps, planner, q_base, np.array([standoff_xy[0], standoff_xy[1], yaw]), rng, step_dist=1.5
        )
        if approach_plan is None:
            break
        base_trajs.append(approach_plan.trajectory)
        full_path.extend(approach_plan.path[1:])
        q_base = approach_plan.trajectory.value(approach_plan.trajectory.end_time()).ravel()
        print(
            f"[P2] Approach step {approach_step}: pose={np.round(q_base, 2)} | "
            f"dist={np.linalg.norm(q_base[:2] - phone_xy):.2f} m",
            flush=True,
        )

    t0 = time.time()
    P_pts, _ = sample_box_surface(X_WO_est, PHONE_SIZE, 500, rng)  # replace with ZED cloud later
    raw_grasps = pca_top_down_grasps(P_pts)
    print(f"[P2] Generated {len(raw_grasps)} PCA top-down grasps in {time.time() - t0:.3f} s", flush=True)


    t0 = time.time()
    grasps = GripperChecker(X_WO_est).filter(raw_grasps)
    if not grasps:
        raise SystemExit("No collision-free grasps found.")
    print(f"[P2] {len(grasps)} collision-free grasps ({time.time() - t0:.2f} s)", flush=True)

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
        raise SystemExit(f"No reachable parking pose found ({stats})")

    park_plan = park_plans[tuple(grasp_plan.q_base)]
    print(f"[P2] Parking pose {np.round(grasp_plan.q_base, 3)} | {planner.describe(park_plan)}", flush=True)
    base_trajs.append(park_plan.trajectory)
    full_path.extend(park_plan.path[1:])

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
    drive_traj = sim.concat(base_trajs)
    T_drive = drive_traj.end_time()
    T_close, T_settle = 1.5, 1.5

    arm_traj = sim.concat([
        sim.hold(q_arm_stow, T_drive),
        arm_to_pre,
        sim.smooth_samples(grasp_plan.approach, DT),
        sim.hold(q_at_grasp, T_close),
        sim.smooth_samples(lift, DT),
        sim.hold(lift[-1], T_settle),
    ])
    T_end = arm_traj.end_time()

    q_base_end = drive_traj.value(T_drive).ravel()
    base_traj = sim.concat([drive_traj, sim.hold(q_base_end, T_end - T_drive)])

    t_close = T_drive + arm_to_pre.end_time() + APPROACH_TIME
    gripper_traj = sim.concat([
        sim.hold(sim.GRIPPER_OPEN, t_close),
        sim.ramp(sim.GRIPPER_OPEN, sim.GRIPPER_CLOSED, 1.0),
        sim.hold(sim.GRIPPER_CLOSED, T_end - t_close - 1.0),
    ])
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

    os.makedirs(os.path.dirname(args.html), exist_ok=True)
    with open(args.html, "w") as f:
        f.write(meshcat.StaticHtml())
    print(f"replay saved to {args.html}")
    if args.wait:
        input("Meshcat is live; press Enter to exit.")


if __name__ == "__main__":
    main()
