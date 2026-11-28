"""Audio-guided search: localize a ringing phone with zero prior pose knowledge,
drive toward it using exploratory parallax, and save a Meshcat replay with the
3D belief heatmap.

    python -m wimp.audio_search --wait
    python -m wimp.audio_search --phone -2.5 3.0 0.8 --wait
    python -m wimp.audio_search --skid-steer --wait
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
    """Sample collision-free vantage points across the room and return the top_k
    ranked by parallax (angular diversity) + approach to the estimated phone."""
    lo, hi = -scene.ROOM_HALF_EXTENT + 0.5, scene.ROOM_HALF_EXTENT - 0.5
    target = est_xyz[:2]

    prev_angles = [
        np.arctan2(p[1] - target[1], p[0] - target[0]) for p in visited_xy
    ]

    scored = []
    for i in range(n_samples):
        if i < 60:
            # Ring around the estimated phone (good for closing in / orbiting)
            r = rng.uniform(0.9, 2.5)
            th = rng.uniform(-np.pi, np.pi)
            xy = np.clip(target + r * np.array([np.cos(th), np.sin(th)]), lo, hi)
        elif i < 130:
            # Ring around the robot (good for smooth local exploration)
            r = rng.uniform(1.2, 3.5)
            th = rng.uniform(-np.pi, np.pi)
            xy = np.clip(q_base[:2] + r * np.array([np.cos(th), np.sin(th)]), lo, hi)
        else:
            # Whole room fallback (prevents ever getting boxed in)
            xy = rng.uniform(lo, hi, size=2)

        dist_to_target = float(np.linalg.norm(xy - target))
        dist_to_robot = float(np.linalg.norm(xy - q_base[:2]))
        if dist_to_target < 0.7 or dist_to_robot < 0.6:
            continue

        # Face the direction of travel when exploring, or face the phone when close
        if std > 0.6 and dist_to_target > 1.8:
            yaw = float(np.arctan2(xy[1] - q_base[1], xy[0] - q_base[0]))
        else:
            yaw = float(np.arctan2(target[1] - xy[1], target[0] - xy[0]))

        cand = np.array([xy[0], xy[1], yaw])
        if not ps.is_free(ps.full_q(q_base=cand)):
            continue

        # Parallax: minimum angular separation from all previous listening spots
        ang = np.arctan2(xy[1] - target[1], xy[0] - target[0])
        ang_diffs = [abs((ang - pa + np.pi) % (2 * np.pi) - np.pi) for pa in prev_angles]
        min_ang_sep = min(min(ang_diffs), np.pi / 2) if ang_diffs else np.pi / 2

        # Penalize revisiting spots we've already listened from
        min_visit_dist = min(float(np.linalg.norm(xy - p)) for p in visited_xy)
        revisit_pen = -2.0 if min_visit_dist < 0.8 else 0.0

        if std > 0.6:
            # High uncertainty: prioritize new viewing angles (parallax)
            score = (
                3.0 * min_ang_sep
                - 0.4 * abs(dist_to_target - 1.5)
                - 0.2 * dist_to_robot
                + revisit_pen
            )
        else:
            # Low uncertainty: close in to ~1.0 m for RGB-D camera handoff
            score = (
                0.8 * min_ang_sep
                - 1.2 * abs(dist_to_target - 1.0)
                - 0.25 * dist_to_robot
                + revisit_pen
            )
        scored.append((score, cand))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [cand for _, cand in scored[:top_k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12, help="max listen-and-drive steps")
    ap.add_argument("--skid-steer", action="store_true", help="use skid-steer instead of Reeds-Shepp car")
    ap.add_argument("--radius", type=float, default=0.6, help="car turning radius (m)")
    ap.add_argument("--phone", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="override phone 3D position anywhere in the room")
    ap.add_argument("--html", default=os.path.join(scene.REPO_ROOT, "outputs", "audio_search.html"))
    ap.add_argument("--wait", action="store_true", help="keep Meshcat open until Enter")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    phone_pose = RigidTransform(args.phone) if args.phone else None

    ps = PlanningScene(phone_pose=phone_pose)
    planner = (
        BasePlanner(ps)
        if args.skid_steer
        else CarBasePlanner(ps, turning_radius=args.radius)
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
    base_traj = sim.concat(base_trajs + [sim.hold(q_base, 1.5)])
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
