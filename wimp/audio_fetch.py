"""End-to-end audio-guided fetch (100% audio-based planning):
1. Localize the ringing phone with zero prior pose knowledge (audio only).
2. Stop exploring once close enough and run a close-range arm sweep to refine the 3D estimate.
3. Park, grasp, and lift the phone 15 cm using only the audio-estimated pose.

    python -m wimp.audio_fetch --wait
    python -m wimp.audio_fetch --phone 2.7 0.2 135 --wait
    python -m wimp.audio_fetch --car --wait   # car-like base (default: skid-steer, D-028)
"""

import argparse
import os
import time

import numpy as np
from pydrake.all import RigidTransform, Rgba, Simulator, Sphere
from scipy.optimize import least_squares

from wimp import scene, sim
from wimp.audio_search import rank_exploratory_waypoints
from wimp.grasping.antipodal import PAD_CENTER_Y, antipodal_grasps, sample_box_surface
from wimp.grasping.base_placement import APPROACH_TIME, choose_base
from wimp.grasping.gripper_checker import GripperChecker
from wimp.grasping.kinematics import diff_ik_line
from wimp.perception.audio_belief import AudioBelief3D
from wimp.perception.audio_sensor import AudioEnvironment, MIC_OFFSETS, SPEED_OF_SOUND
from wimp.planning.arm_planner import plan_arm_path, time_arm_path
from wimp.planning.base_planner import BasePlanner
from wimp.planning.car_base_planner import CarBasePlanner
from wimp.planning.planning_scene import PlanningScene

PHONE_SIZE = (0.075, 0.15, 0.015)
LIFT_HEIGHT = 0.15
DT = 0.01

def refine_tdoa_least_squares(
    init_xyz: np.ndarray,
    measurements: list[tuple[RigidTransform, np.ndarray]],
) -> np.ndarray:
    """Continuous robust least-squares refinement of 3D position from TDOAs."""
    mic_sets = [
        np.array([X_WM.multiply(off) for off in MIC_OFFSETS])
        for X_WM, _ in measurements
    ]
    tdoas = [t for _, t in measurements]

    def residuals(p):
        res = []
        for p_mics, t_meas in zip(mic_sets, tdoas):
            d = np.linalg.norm(p_mics - p, axis=1)
            t_pred = (d[1:] - d[0]) / SPEED_OF_SOUND
            res.append((t_pred - t_meas) * SPEED_OF_SOUND)  # meters
        return np.concatenate(res)

    sol = least_squares(residuals, init_xyz, loss="soft_l1", f_scale=0.02)
    return sol.x

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12, help="max audio search steps")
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
    ap.add_argument("--html", default=os.path.join(scene.REPO_ROOT, "outputs", "audio_fetch.html"))
    ap.add_argument("--wait", action="store_true", help="keep Meshcat open until Enter")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    t_all = time.time()

    phone_pose = scene.phone_on_table(*args.phone) if args.phone else None
    true_phone_pose = phone_pose if phone_pose is not None else PlanningScene().phone_pose()

    ps = PlanningScene(phone_pose=RigidTransform([0.0, 0.0, -10.0]))
    planner = (
        CarBasePlanner(ps, turning_radius=args.radius) if args.car else BasePlanner(ps)
    )
    belief = AudioBelief3D(half_extent=scene.ROOM_HALF_EXTENT)

    audio_env = AudioEnvironment(true_phone_pose.translation(), rng)

    q_base = ps.default_base_q()
    q_arm_stow = ps.arm_stow()
    base_trajs = []
    full_path = [q_base.copy()]
    visited_xy = []
    belief_history = []  # list of (step_idx, prob, est_xyz, std)
    audio_history = []  # list of (X_WM, tdoa)

    # --- Phase 1: Audio-guided search (zero prior pose knowledge) -----------
    print("=== Phase 1: Audio Search ===")
    est_xyz, std = belief.estimate()
    for step_idx in range(args.steps):
        X_WM = ps.gripper_pose(ps.full_q(q_base=q_base, q_arm=q_arm_stow))
        tdoa = audio_env.listen(X_WM)
        audio_history.append((X_WM, tdoa))
        belief.update(X_WM, tdoa)
        prob_snap, est_xyz, std = belief.snapshot()
        belief_history.append((step_idx, prob_snap, est_xyz, std))
        visited_xy.append(q_base[:2].copy())

        err = audio_env.true_error(est_xyz)
        dist_to_est = float(np.linalg.norm(q_base[:2] - est_xyz[:2]))
        print(
            f"Step {step_idx:2d}: est={np.round(est_xyz, 2)} | "
            f"err={err:.2f} m | std={std:.2f} m | dist={dist_to_est:.2f} m"
        )

        # Close enough to hand off to close-range audio refinement + grasping
        if dist_to_est < 1.4 and std < 0.45:
            print("Close enough to grab! Stopping exploration and handing off to close-range audio.")
            break

        candidates = rank_exploratory_waypoints(
            ps, q_base, est_xyz, std, visited_xy, rng
        )
        plan = None

        # Pass 1 (instant): pick the highest-ranked candidate with a direct collision-free curve
        for cand in candidates:
            if planner.edge_is_free(q_base, cand):
                plan = planner.plan(q_base, cand, rng=rng)
                break

        # Pass 2 (fallback): only run RRT on the top 3 candidates with a tight iteration cap
        if plan is None:
            for cand in candidates[:3]:
                plan = planner.plan(
                    q_base, cand, rng=rng, max_iterations=400, shortcut_iterations=25
                )
                if plan is not None:
                    break

        if plan is None:
            print("No reachable exploratory waypoint this step; retrying.")
            continue

        base_trajs.append(plan.trajectory)
        full_path.extend(plan.path[1:])
        q_base = plan.trajectory.value(plan.trajectory.end_time()).ravel()

    # --- Phase 2: Close-range audio refinement + blind audio grasp ----------
    print("\n=== Phase 2: Close-Range Audio Refinement & Grasp ===")
    fine_belief = AudioBelief3D.from_local_box(
        est_xyz, half_xy=0.5, half_z=0.45, resolution=0.025, sigma_tdoa=3e-5
    )
    for X_WM_prev, tdoa_prev in audio_history[-2:]:
        fine_belief.update(X_WM_prev, tdoa_prev)
    # Collect close-range arm-sweep readings
    close_meas = list(audio_history[-2:])
    sweep_offsets = [
        ( 0.0,  0.0,  0.0),
        ( 0.0,  0.7, -0.9),
        (-0.6,  0.7, -0.9),
        ( 0.6,  0.7, -0.9),
        (-0.5, -0.4,  0.5),
        ( 0.5, -0.4,  0.5),
    ]
    for d_j0, d_j1, d_j3 in sweep_offsets:
        q_arm_sweep = q_arm_stow.copy()
        q_arm_sweep[0] += d_j0
        q_arm_sweep[1] += d_j1
        q_arm_sweep[3] += d_j3
        if not ps.is_free(ps.full_q(q_base=q_base, q_arm=q_arm_sweep)):
            continue
        X_WM = ps.gripper_pose(ps.full_q(q_base=q_base, q_arm=q_arm_sweep))
        for _ in range(4):
            t_meas = audio_env.listen(X_WM)
            fine_belief.update(X_WM, t_meas)
            close_meas.append((X_WM, t_meas))

    est_xyz_grid, fine_std = fine_belief.estimate()
    est_xyz_fine = refine_tdoa_least_squares(est_xyz_grid, close_meas)
    fine_err = audio_env.true_error(est_xyz_fine)
    print(
        f"Refined audio estimate: {np.round(est_xyz_fine, 3)} | "
        f"true err={100 * fine_err:.1f} cm | grid std={100 * fine_std:.1f} cm"
    )

    grasp_plan = None
    park_plans = {}
    X_WO_est = None
    stats = None

    def reachable(b):
        park_plans[tuple(b)] = planner.plan(
            q_base, b, rng=rng, max_iterations=400, shortcut_iterations=30
        )
        return park_plans[tuple(b)] is not None

    # Fine 1.5 cm vertical search around the refined estimate so we don't overshoot the tabletop
    for dz in (0.0, 0.015, -0.015, 0.03, 0.045, 0.06, 0.09, 0.12):
        cand_xyz = est_xyz_fine + np.array([0.0, 0.0, dz])
        X_WO_try = RigidTransform(cand_xyz)
        P, N = sample_box_surface(X_WO_try, PHONE_SIZE, 3000, rng)
        grasps = GripperChecker(X_WO_try).filter(antipodal_grasps(P, N, rng))
        if not grasps:
            continue
        print(f"Trying z+{100*dz:+.1f} cm: {len(grasps)} collision-free grasps")
        grasp_plan, reach, stats = choose_base(
            ps, [X_WO_try], [grasps], q_base, planner.is_free, is_base_reachable=reachable
        )
        if grasp_plan is not None:
            X_WO_est = X_WO_try
            break

    if grasp_plan is None:
        raise SystemExit(f"No reachable parking pose found ({stats})")

    park_plan = park_plans[tuple(grasp_plan.q_base)]
    print(f"Parking pose {np.round(grasp_plan.q_base, 3)} | {planner.describe(park_plan)}")
    base_trajs.append(park_plan.trajectory)
    full_path.extend(park_plan.path[1:])

    # Arm path: stow -> pregrasp -> approach -> lift
    arm_path = plan_arm_path(ps, grasp_plan.q_base, q_arm_stow, grasp_plan.q_pregrasp, seed=args.seed)
    if arm_path is None:
        raise SystemExit("Arm path planning failed")
    arm_to_pre = time_arm_path(arm_path)

    q_at_grasp = grasp_plan.approach[-1]
    X_lift = RigidTransform(
        grasp_plan.grasp.X_WG.rotation(),
        grasp_plan.grasp.X_WG.translation() + [0, 0, LIFT_HEIGHT],
    )
    lift = diff_ik_line(ps, grasp_plan.q_base, q_at_grasp, X_lift, 2.5)

    # --- Phase 3: Assemble full timeline & simulate -------------------------
    drive_traj = sim.concat_base(base_trajs)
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
    sim.draw_polyline(meshcat, full_path, "plan/audio_fetch_path", 0.03, 5.0, Rgba(0.1, 0.8, 0.2, 1))

    # Draw each iteration's 3D cloud (only the final step visible by default)
    n_steps = len(belief_history)
    for idx, (step_idx, prob_snap, est_xyz_step, std_step) in enumerate(belief_history):
        is_last = (idx == n_steps - 1)
        belief.draw_prob_in_meshcat(
            meshcat, prob_snap, f"belief/steps/step_{step_idx:02d}", visible=is_last
        )
        frac = idx / max(1, n_steps - 1)
        color = Rgba(1.0 - frac, 0.9, 0.1, 0.9)
        sphere_path = f"belief/estimates/est_{step_idx:02d}"
        meshcat.SetObject(sphere_path, Sphere(0.06), color)
        meshcat.SetTransform(sphere_path, RigidTransform(est_xyz_step))

    if n_steps >= 2:
        ests = [h[2] for h in belief_history]
        starts = np.array(ests[:-1]).T
        ends = np.array(ests[1:]).T
        meshcat.SetLineSegments("belief/estimate_trail", starts, ends, 4.0, Rgba(1.0, 0.8, 0.0, 1.0))

    # Mark the refined close-range audio estimate in cyan
    meshcat.SetObject("belief/refined_estimate", Sphere(0.04), Rgba(0.0, 0.9, 1.0, 0.95))
    meshcat.SetTransform("belief/refined_estimate", RigidTransform(est_xyz_fine))

    simulator = Simulator(diagram)
    simulator.Initialize()
    visualizer.StartRecording(False)
    t0 = time.time()
    simulator.AdvanceTo(T_end)
    visualizer.StopRecording()
    visualizer.PublishRecording()
    print(f"Simulated {T_end:.1f} s in {time.time() - t0:.1f} s wall time")

    # Evaluate grasp success against the true phone in Drake
    ctx = simulator.get_context()
    phone_log = logs["phone"].FindLog(ctx).data()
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
