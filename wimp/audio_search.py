"""Audio-guided search: localize a ringing phone with zero prior pose knowledge,
drive toward it using exploratory parallax, and save a Meshcat replay with the
3D belief heatmap.

    python -m wimp.audio_search --wait
    python -m wimp.audio_search --phone -2.5 3.0 0.8 --wait
    python -m wimp.audio_search --car --wait   # car-like base (default: skid-steer, D-028)
"""

import argparse
import os
import time

import numpy as np
from pydrake.all import RigidTransform, Rgba, Simulator, Sphere

from wimp import scene, sim
from wimp.perception.audio_belief import AudioBelief3D
from wimp.perception.audio_sensor import AudioEnvironment
from wimp.planning.base_planner import BasePlanner
from wimp.planning.car_base_planner import CarBasePlanner
from wimp.planning.planning_scene import PlanningScene

def rank_exploratory_waypoints(
    ps: PlanningScene,
    q_base: np.ndarray,
    est_xyz: np.ndarray,
    std: float,
    visited_xy: list[np.ndarray],
    rng: np.random.Generator,
    n_samples: int = 180,
    top_k: int = 10,
) -> list[np.ndarray]:
    """Sample collision-free waypoints that arc smoothly toward the estimated
    phone while building gentle parallax (avoiding sharp turns and reversing)."""
    lo, hi = -scene.ROOM_HALF_EXTENT + 0.5, scene.ROOM_HALF_EXTENT - 0.5
    target = est_xyz[:2]
    cur_xy = q_base[:2]
    cur_yaw = float(q_base[2])
    cur_dist = float(np.linalg.norm(cur_xy - target))

    prev_angles = [
        np.arctan2(p[1] - target[1], p[0] - target[0]) for p in visited_xy
    ]

    scored = []
    for i in range(n_samples):
        if i < 120:
            # Moderate step forward/arcing around the robot (1.0 - 2.2 m)
            r = rng.uniform(1.0, 2.2)
            # Bias angles toward the general direction of the estimated phone
            to_target = np.arctan2(target[1] - cur_xy[1], target[0] - cur_xy[0])
            th = to_target + rng.uniform(-1.3, 1.3)
            xy = np.clip(cur_xy + r * np.array([np.cos(th), np.sin(th)]), lo, hi)
        else:
            # Ring around the estimated phone for final close-in
            r = rng.uniform(0.9, 1.8)
            th = rng.uniform(-np.pi, np.pi)
            xy = np.clip(target + r * np.array([np.cos(th), np.sin(th)]), lo, hi)

        dist_to_target = float(np.linalg.norm(xy - target))
        dist_to_robot = float(np.linalg.norm(xy - cur_xy))
        if dist_to_target < 0.8 or dist_to_robot < 0.7:
            continue

        # Always end facing the direction of travel so Reeds-Shepp drives forward smoothly
        travel_yaw = float(np.arctan2(xy[1] - cur_xy[1], xy[0] - cur_xy[0]))
        cand = np.array([xy[0], xy[1], travel_yaw])
        if not ps.is_free(ps.full_q(q_base=cand)):
            continue

        # Penalize sharp turns / reversing relative to current car heading
        heading_diff = abs((travel_yaw - cur_yaw + np.pi) % (2 * np.pi) - np.pi)

        # Gentle parallax: reward moderate angular change (up to ~40 deg, not 90 deg)
        ang = np.arctan2(xy[1] - target[1], xy[0] - target[0])
        ang_diffs = [abs((ang - pa + np.pi) % (2 * np.pi) - np.pi) for pa in prev_angles]
        min_ang_sep = min(min(ang_diffs), 0.7) if ang_diffs else 0.7

        # Progress toward the target (want to steadily close in to ~1.1 m)
        progress = cur_dist - dist_to_target

        min_visit_dist = min(float(np.linalg.norm(xy - p)) for p in visited_xy)
        revisit_pen = -3.0 if min_visit_dist < 0.8 else 0.0

        score = (
            1.4 * progress
            + 1.2 * min_ang_sep
            - 1.2 * heading_diff
            - 0.3 * abs(dist_to_robot - 1.5)
            + revisit_pen
        )
        scored.append((score, cand))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [cand for _, cand in scored[:top_k]]

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12, help="max listen-and-drive steps")
    ap.add_argument("--car", action="store_true",
                    help="car-like Reeds-Shepp base planner (D-022) instead of the "
                         "default skid-steer planner (D-015, default since D-028)")
    ap.add_argument("--radius", type=float, default=0.6,
                    help="car turning radius (m), used with --car")
    ap.add_argument("--skid-steer", action="store_true",
                    help="no effect: skid-steer is the default (D-028); kept so old "
                         "commands still work")
    ap.add_argument("--phone", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="override phone 3D position anywhere in the room")
    ap.add_argument("--html", default=os.path.join(scene.REPO_ROOT, "outputs", "audio_search.html"))
    ap.add_argument("--wait", action="store_true", help="keep Meshcat open until Enter")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    phone_pose = RigidTransform(args.phone) if args.phone else None

    ps = PlanningScene(phone_pose=phone_pose)
    planner = (
        CarBasePlanner(ps, turning_radius=args.radius) if args.car else BasePlanner(ps)
    )
    belief = AudioBelief3D(half_extent=scene.ROOM_HALF_EXTENT)

    audio_env = AudioEnvironment(ps.phone_pose().translation(), rng)
    print(f"True phone xyz (hidden from planner): {np.round(ps.phone_pose().translation(), 3)}")
    q_base = ps.default_base_q()
    q_arm = ps.arm_stow()
    base_trajs = []
    full_path = [q_base.copy()]
    visited_xy = []
    belief_history = []  # list of (step_idx, prob, est_xyz, std)

    for step_idx in range(args.steps):
        # 1. Listen with the 4-mic array on the wrist
        X_WM = ps.gripper_pose(ps.full_q(q_base=q_base, q_arm=q_arm))
        tdoa = audio_env.listen(X_WM)
        belief.update(X_WM, tdoa)
        prob_snap, est_xyz, std = belief.snapshot()
        belief_history.append((step_idx, prob_snap, est_xyz, std))
        visited_xy.append(q_base[:2].copy())

        est_xyz, std = belief.estimate()
        err = audio_env.true_error(est_xyz)
        dist_to_est = float(np.linalg.norm(q_base[:2] - est_xyz[:2]))
        print(
            f"Step {step_idx:2d}: est={np.round(est_xyz, 2)} | "
            f"err={err:.2f} m | std={std:.2f} m | dist={dist_to_est:.2f} m"
        )

        # 2. Stop once localized and close enough for the RGB-D camera
        if dist_to_est < 1.3 and std < 0.35:
            print("Localized! Ready to hand off to RGB-D camera.")
            break

        # 3. Rank exploratory waypoints and plan to the first reachable one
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
        base_trajs.append(plan.trajectory)
        full_path.extend(plan.path[1:])
        q_base = plan.trajectory.value(plan.trajectory.end_time()).ravel()

    if not base_trajs:
        raise SystemExit("No motion planned.")

    # Concatenate all drive segments and simulate in Drake
    base_traj = sim.concat_base(base_trajs + [sim.hold(q_base, 1.5)])
    T = base_traj.end_time()

    meshcat = scene.start_meshcat()
    diagram, plant, visualizer, logs = sim.build_sim(
        meshcat,
        base_traj,
        sim.hold(q_arm, T),
        sim.hold(sim.GRIPPER_OPEN, T),
        phone_pose=phone_pose,
    )
    sim.draw_polyline(meshcat, full_path, "plan/audio_path", 0.03, 5.0, Rgba(0.1, 0.8, 0.2, 1))
    # Draw each iteration's 3D cloud (only the final step visible by default)
    n_steps = len(belief_history)
    for idx, (step_idx, prob_snap, est_xyz, std) in enumerate(belief_history):
        is_last = (idx == n_steps - 1)
        belief.draw_prob_in_meshcat(
            meshcat, prob_snap, f"belief/steps/step_{step_idx:02d}", visible=is_last
        )
        # Sphere at each step's mean estimate: yellow (early) -> bright green (final)
        frac = idx / max(1, n_steps - 1)
        color = Rgba(1.0 - frac, 0.9, 0.1, 0.9)
        sphere_path = f"belief/estimates/est_{step_idx:02d}"
        meshcat.SetObject(sphere_path, Sphere(0.06), color)
        meshcat.SetTransform(sphere_path, RigidTransform(est_xyz))

    # Connect consecutive estimates with a 3D line trail
    if n_steps >= 2:
        ests = [h[2] for h in belief_history]
        starts = np.array(ests[:-1]).T  # (3, K)
        ends = np.array(ests[1:]).T     # (3, K)
        meshcat.SetLineSegments("belief/estimate_trail", starts, ends, 4.0, Rgba(1.0, 0.8, 0.0, 1.0))

    simulator = Simulator(diagram)
    simulator.Initialize()
    visualizer.StartRecording(False)
    t0 = time.time()
    simulator.AdvanceTo(T)
    visualizer.StopRecording()
    visualizer.PublishRecording()
    print(f"simulated {T:.1f} s in {time.time() - t0:.1f} s wall time")

    os.makedirs(os.path.dirname(args.html), exist_ok=True)
    with open(args.html, "w") as f:
        f.write(meshcat.StaticHtml())
    print(f"replay saved to {args.html}")
    if args.wait:
        input("Meshcat is live; press Enter to exit.")


if __name__ == "__main__":
    main()
