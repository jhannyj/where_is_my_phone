"""End-to-end Audio-Visual NBV Search & Fetch (method B):
1. Audio (4-mic TDOA) + Visual (NBV camera) jointly update belief over surface
   cells. The search loop is the vision-only one (wimp/search_loop.py, D-031:
   greedy next-best view over the whole room; failed base plans do not use
   search steps) plus one audio update at the start of every step.
2. The base planner drives between selected next-best viewpoints: skid-steer
   (D-015, default since D-028) or, with --car, the Reeds-Shepp car planner.
3. After the red-pixel threshold, use search-view depth to approach, then
   wrist RGB-D to estimate the grasp and lift 15 cm.
4. Approach on partial sighting (D-033, both methods, same rule): when the
   belief (here including the audio updates) puts at least 50 % within
   0.3 m of one spot, take a wrist-camera close-up of it (one look of the
   budget); found -> continue with step 3's wrist-camera grasp estimate
   (no D-018 fresh-audio step: the phone is already in the wrist image);
   not found -> lower the belief there and search on. --no-approach turns
   this off (the search before D-033).

    python -m wimp.audio_visual_fetch --wait
    python -m wimp.audio_visual_fetch --phone 2.7 0.2 135 --wait
    python -m wimp.audio_visual_fetch --car --radius 0.6 --wait   # car-like base
    python -m wimp.audio_visual_fetch --smoke 0.9 --show-camera --wait   # heavy smoke (D-029)
    python -m wimp.audio_visual_fetch --random-start --seed 3 --wait      # paired random start (D-032.4)
    python -m wimp.audio_visual_fetch --phone 2.5 -3.0 10 --phone-top 0 --seed 2 --random-start --smoke 0.6 --wait   # floor phone, D-033 close-up

Every look that does not reach the red-pixel threshold updates the belief
with the count-aware likelihood of its red-pixel count (D-030); audio is not
affected by smoke. The search looks at most --steps times (default 60,
D-032.1) and turns to the chosen view's heading before a look when a move
stops short of it (D-032.2).

Every run prints one TRIAL_METRICS {json} line, also when it fails
(failure_stage / failure_reason), and with --trial-log writes the raw trial
log (wimp/trial_log.py; per look also the audio measurement). Success
(D-026) = lifted >= 10 cm, phone in hand and no robot-environment contact
from start to lift (success_lift_only keeps the old criterion).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from pydrake.all import (
    BaseField,
    Fields,
    PointCloud,
    RigidTransform,
    Rgba,
)

from wimp import scene, sim
from wimp.adding_noise.blur import RgbdBlurConfig
from wimp.adding_noise.smoke import SmokeConfig
from wimp.grasping.antipodal import pca_top_down_grasps
from wimp.layout import parse_layout_config
from wimp.fetch_timeline import build_fetch_timeline, end_pose
from wimp.fetch_trial import (
    add_trial_args,
    nbv_cache_path,
    record_phone_estimate,
    record_trial_setup,
    resolve_start,
    resolve_trial_layout,
    resolve_trial_phone,
    save_replay,
    simulate_and_score,
    true_phone_pose,
)
from wimp.filmstrip import make_filmstrip
from wimp.grasping.base_placement import choose_base
from wimp.grasping.gripper_checker import GripperChecker
from wimp.grasping.kinematics import diff_ik_line
from wimp.perception.audio_sensor import AudioEnvironment, MIC_OFFSETS, SPEED_OF_SOUND
from wimp.perception.zed_detector import (
    RED_PIXEL_THRESHOLD_RANGE,
    VirtualZedRedPixelDetector,
    draw_search_views,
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

from wimp.NBV_Selection import (
    ViewBans,
    apply_audio_likelihood,
    blur_condition_key,
    count_model,
    detection_model,
    load_or_build_nbv,
)
from wimp.phone_placement import PHONE_SIZE
from wimp.search_approach import make_search_approach
from wimp.search_loop import DEFAULT_SEARCH_STEPS, run_search
from wimp.search_voxel_map import SearchVoxelMap
from wimp.trial_log import TrialRecorder, fail

LIFT_HEIGHT = 0.15
DT = 0.01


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
    ap.add_argument("--steps", type=int, default=DEFAULT_SEARCH_STEPS,
                    help="max search steps (looks; default 60, D-032.1); failed base plans "
                         "do not count (D-031). Same default for both methods.")
    ap.add_argument("--car", action="store_true",
                    help="car-like Reeds-Shepp base planner (D-022) instead of the "
                         "default skid-steer planner (D-015, default since D-028)")
    ap.add_argument("--radius", type=float, default=0.6,
                    help="car turning radius (m), used with --car")
    ap.add_argument("--skid-steer", action="store_true",
                    help="no effect: skid-steer is the default (D-028); kept so old "
                         "commands still work")
    ap.add_argument("--phone", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"),
                    help="phone pose on the coffee table (or on the surface at "
                         "--phone-top, e.g. --phone-top 0 for the floor)")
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
                         "the camera images as PNGs (and a filmstrip.png) next to --html")
    ap.add_argument("--html", default=os.path.join(scene.REPO_ROOT, "outputs", "audio_visual_fetch.html"))
    ap.add_argument("--wait", action="store_true")
    add_trial_args(ap)
    args = ap.parse_args()
    layout_config = parse_layout_config(ap, args)
    args._argv = sys.argv[1:]
    if args.layout == "random" and args.phone is not None:
        ap.error("--phone overrides the reference coffee table; use --surface for a random layout")
    if args.no_meshcat and args.wait:
        ap.error("--wait needs Meshcat; drop --no-meshcat")
    try:
        smoke = SmokeConfig(args.smoke)
    except ValueError as error:
        ap.error(str(error))

    # TRIAL_METRICS is printed however the run ends (wimp/trial_log.py).
    rec = TrialRecorder("audio_visual", trial_log=args.trial_log,
                        save_arrays=not args.no_arrays)
    with rec.guard(time_limit_s=args.time_limit_s):
        _run(args, smoke, rec, layout_config)


def _run(args, smoke, rec, layout_config):
    blur_config = RgbdBlurConfig(
        mode=args.blur_mode, sigma=args.blur_sigma, kernel_size=args.blur_kernel_size
    )
    rng = np.random.default_rng(args.seed)
    t_all = time.time()

    layout = resolve_trial_layout(args, rec, layout_config)
    ps = PlanningScene(phone_pose=RigidTransform([0.0, 0.0, -10.0]), layout=layout)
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
    cells, viewpoints, P = load_or_build_nbv(
        nbv_cache_path(layout), detection=detection, layout=layout
    )
    print(f"NBV setup: {len(cells)} visible surface cells, {len(viewpoints)} viewpoints")

    # Start pose (D-032.4): fixed default, --start, or --random-start (drawn
    # from the seed, the same for both methods).
    q_start, start_source = resolve_start(args, ps)
    print(f"Start pose ({start_source}): {np.round(q_start, 3)}", flush=True)

    phone_pose = resolve_trial_phone(args, ps, q_start, layout, rec)
    X_phone = true_phone_pose(phone_pose)     # evaluation only (and the sound source)
    audio_env = AudioEnvironment(X_phone.translation(), rng)
    detector = VirtualZedRedPixelDetector(
        phone_pose=phone_pose, seed=args.seed, blur=blur_config, smoke=smoke, layout=layout
    )
    print(
        f"Virtual ZED red-pixel threshold: {detector.minimum_red_pixels} "
        f"(configured range {RED_PIXEL_THRESHOLD_RANGE})",
        flush=True,
    )
    record_trial_setup(rec, args, "audio_visual", smoke, blur_config, planner, detection,
                       counts, detector, q_start, start_source, X_phone)

    # D-033: wrist-camera close-ups during the search (the wrist camera, with
    # the trial's smoke, is built on first use and reused by Phase 2).
    def make_wrist_camera():
        return WristRgbdCamera(phone_pose=phone_pose, blur=blur_config, smoke=smoke,
                               seed=args.seed, layout=layout)

    approach = (None if args.no_approach else
                make_search_approach(ps, planner, cells, make_wrist_camera, seed=args.seed))
    rec.set(approach_enabled=approach is not None)

    q_arm_stow = ps.arm_stow()
    camera_dir = args.camera_dir or (
        os.path.join(scene.REPO_ROOT, "outputs",
                     f"audio_visual_fetch_camera_smoke{smoke.level:g}")
        if args.show_camera else None)
    if camera_dir and os.path.isdir(camera_dir):
        for old in os.listdir(camera_dir):   # images of an earlier run
            if old.startswith("look_") and old.endswith(".png"):
                os.remove(os.path.join(camera_dir, old))

    def audio_update(step, q_now, b):
        """Method B's only change to the search (D-031): one TDOA
        measurement from the gripper microphones at the current pose,
        multiplied into the belief at the start of every step."""
        X_WM = ps.gripper_pose(ps.full_q(q_base=q_now, q_arm=q_arm_stow))
        tdoa = audio_env.listen(X_WM)
        b = apply_audio_likelihood(b, audio_cell_likelihood(cells, X_WM, tdoa))
        est_xyz = b @ cells
        err = audio_env.true_error(est_xyz)
        rec.record_audio(step, tdoa_s=tdoa, mic_xyz=X_WM.translation(), est_xyz=est_xyz,
                         est_error_m=err)                     # evaluation only
        print(f"Step {step:2d} (audio): est={np.round(est_xyz, 2)} | "
              f"err={err:.2f} m", flush=True)
        return b

    # --- Phase 1: audio-visual NBV search (shared loop + audio, D-031) -------
    print("\n=== Phase 1: Audio-visual NBV search (greedy over the whole room) ===")
    rec.begin_search(cells, X_phone.translation(), detection.p_range,
                     voxel_known=lambda m: m.room_counts())
    search = run_search(
        ps=ps, planner=planner, cells=cells, viewpoints=viewpoints, P=P,
        detector=detector, counts=counts,
        bans=ViewBans(viewpoints),            # D-020: looked from or unreachable
        search_map=SearchVoxelMap(),          # free / occupied / unknown (D-023)
        q_base=q_start,
        belief=np.full(len(cells), 1.0 / len(cells)),
        steps=args.steps, rng=rng,
        before_step=audio_update,             # method B: audio every step
        camera_dir=camera_dir,
        observer=rec,                         # evaluation only (D-025)
        approach=approach,                    # D-033 close-ups (None: --no-approach)
    )
    rec.end_search(search, search.belief)
    q_base, found, b = search.q_base, search.found, search.belief
    base_trajs, full_path = search.base_trajs, search.full_path
    belief_history, shown_views = search.belief_history, search.views
    # The drive of a close-up that found the phone is the approach phase.
    rec.set_base_motion("search", print_base_motion(
        "search", base_trajs[:-1] if search.detected_via == "approach" else base_trajs))
    if camera_dir and shown_views:
        make_filmstrip(camera_dir, looks=rec.looks)
    if not found:
        fail("not_detected",
             f"Audio-visual search did not detect the phone ({search.stop_reason}).")

    # --- Phase 2: RGB-D-directed approach and wrist-camera grasp estimate ---
    print("\n=== Phase 2: RGB-D-directed wrist-camera inspection ===", flush=True)
    t_p2 = time.time()
    if search.detected_via == "approach":
        # D-033: the close-up already is the wrist-camera inspection (its
        # drive is the last search trajectory); continue from its red cloud.
        # No D-018 fresh-audio view ranking: the phone is in the wrist image.
        inspection, points_W = search.closeup.inspection, search.closeup.red_points
        rec.phase2(handoff="approach", approach_target=search.closeup.target.tolist(),
                   inspection_target=inspection.target.tolist(),
                   inspection_base=q_base.tolist(), wrist_red_points=len(points_W))
        rec.set(approach_target_error_m=float(np.linalg.norm(
            search.closeup.target - X_phone.translation())))
        print(f"[P2] D-033 close-up found the phone: {len(points_W)} wrist red depth points "
              f"(inspection base={np.round(q_base, 3)})", flush=True)
    else:
        inspection, points_W, q_base, b = _handoff_inspection(
            args, rec, ps, planner, detector, q_base, q_arm_stow, X_phone, audio_env, cells,
            b, belief_history,
            lambda: (approach.closeup.wrist_camera if approach is not None
                     else make_wrist_camera()),
            base_trajs, full_path)
    X_WO_est = estimate_phone_pose_from_top_surface(
        points_W, PHONE_SIZE[2]
    )
    record_phone_estimate(rec, X_WO_est, X_phone)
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
    grasps = GripperChecker(X_WO_est, layout=layout).filter(raw_grasps)
    rec.phase2(raw_grasps=len(raw_grasps), grasps=len(grasps))
    if not grasps:
        fail("grasp_candidates", "No collision-free grasps found.")
    print(f"[P2] {len(grasps)} collision-free grasps ({time.time() - t0:.2f} s)", flush=True)

    scan_to_stow = plan_arm_path(
        ps, q_base, inspection.q_arm, q_arm_stow, seed=args.seed
    )
    if scan_to_stow is None:
        fail("arm_plan", "Arm path planning failed from inspection posture to stow.")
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
    rec.phase2(choose_base=stats, reachable_calls=reach_calls[0])
    if grasp_plan is None:
        fail("parking", f"No reachable parking pose found ({stats})" + planner_failure(planner))

    park_plan = park_plans[tuple(grasp_plan.q_base)]
    rec.phase2(parking_pose=np.asarray(grasp_plan.q_base, float).tolist())
    print(f"[P2] Parking pose {np.round(grasp_plan.q_base, 3)} | {planner.describe(park_plan)}", flush=True)
    full_path.extend(park_plan.path[1:])  # park_plan.trajectory joins in Phase 3

    print("[P2] Planning arm path (stow -> pregrasp)...", flush=True)
    t0 = time.time()
    arm_path = plan_arm_path(ps, grasp_plan.q_base, q_arm_stow, grasp_plan.q_pregrasp, seed=args.seed)
    if arm_path is None:
        fail("arm_plan", "Arm path planning failed")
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
    rec.set(wall_phase2_s=time.time() - t_p2)
    print(f"[P2] Lift solved in {time.time() - t0:.2f} s | Phase 2 total: {time.time() - t_p2:.2f} s", flush=True)

    # --- Phase 3: Assemble Full Timeline & Simulate -------------------------
    # Base stops at the inspection pose while the arm takes the wrist-camera
    # view, then drives to the parking pose; see wimp/fetch_timeline.py.
    timeline = build_fetch_timeline(
        search_arm=search.arm_events,          # D-033 close-ups that found nothing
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
    rec.set_base_motion("all", print_base_motion("all", [timeline.base]))
    print(f"Planning total {time.time() - t_all:.1f} s; motion lasts {timeline.t_end:.1f} s")

    def draw(meshcat):
        sim.draw_polyline(meshcat, full_path, "plan/av_fetch_path", 0.03, 5.0,
                          Rgba(0.1, 0.8, 0.2, 1))
        for idx, (step_idx, b_snap) in enumerate(belief_history):
            draw_surface_belief(
                meshcat, cells, b_snap, f"belief/steps/step_{step_idx:02d}",
                visible=(idx == len(belief_history) - 1),
            )
        if args.show_camera:
            draw_search_views(meshcat, shown_views)
            print(f"Search-camera looks: Meshcat camera/look_01..{len(shown_views):02d}; "
                  f"images in {camera_dir}", flush=True)

    # Phase 3 simulates the whole run once, the robot's contacts checked at
    # every step (D-026).
    meshcat = None if args.no_meshcat else scene.start_meshcat()
    success, _ = simulate_and_score(rec, timeline, search.search_time_s, phone_pose,
                                    meshcat=meshcat, draw=draw, layout=layout)
    # TRIAL_METRICS contract (tests/test_trial_metrics_contract.py): these
    # four keys are in every line; the rest are in wimp/trial_log.METRIC_KEYS.
    rec.set(**{
        "success": success,
        "time_to_grasp_s": float(timeline.t_close),
        "viewpoints_visited": search.looks,
        "phone_detected": bool(found),
    })
    rec.finish()

    save_replay(meshcat, args.html)
    if args.wait:
        input("Meshcat is live; press Enter to exit.")


def _handoff_inspection(args, rec, ps, planner, detector, q_base, q_arm_stow, X_phone,
                        audio_env, cells, b, belief_history, get_wrist_camera,
                        base_trajs, full_path):
    """D-017 / D-018 handoff after a search-threshold detection: red pixels
    with depth at the detection view -> approach with the arm stowed -> one
    fresh audio measurement ranks nearby wrist-camera views -> wrist red
    cloud. Appends the drives to base_trajs. Returns (inspection plan, wrist
    red points, base pose at the inspection, belief)."""
    search_points_W, _ = detector.red_points_world(q_base, q_arm_stow)
    rec.phase2(search_red_points=len(search_points_W))
    if len(search_points_W) < 20:
        fail("handoff",
             f"Search-view RGB-D found only {len(search_points_W)} red depth points; "
             "cannot estimate an approach location.")
    approach_target = np.median(search_points_W, axis=0)
    rec.phase2(handoff="search_threshold", approach_target=approach_target.tolist())
    rec.set(approach_target_error_m=float(np.linalg.norm(approach_target - X_phone.translation())))
    print(
        f"[P2] Search-view RGB-D: {len(search_points_W)} red depth points; "
        f"approach location={np.round(approach_target, 3)}",
        flush=True,
    )

    approach_plan = find_approach_plan(
        ps, planner, q_base, approach_target, seed=args.seed
    )
    if approach_plan is None:
        fail("approach", "No reachable base pose found near the depth estimate."
             + planner_failure(planner))
    base_trajs.append(approach_plan.base_plan.trajectory)
    full_path.extend(approach_plan.base_plan.path[1:])
    # Continue from where the drive actually ends (yaw as executed, so the
    # next plan starts without a 2 pi jump; K-2).
    q_base = end_pose(approach_plan.base_plan.trajectory)
    rec.phase2(approach_base=q_base.tolist())

    # Take one fresh TDOA measurement from the closer, post-approach mic pose.
    X_WM = ps.gripper_pose(ps.full_q(q_base=q_base, q_arm=q_arm_stow))
    fresh_tdoa = audio_env.listen(X_WM)
    fresh_likelihood = audio_cell_likelihood(cells, X_WM, fresh_tdoa)
    b = apply_audio_likelihood(b, fresh_likelihood)
    belief_history.append((args.steps, b.copy()))
    posterior_map, posterior_map_mass = cells[int(np.argmax(b))], float(np.max(b))
    rec.phase2(fresh_audio=dict(tdoa_s=np.asarray(fresh_tdoa).tolist(),
                                mic_xyz=X_WM.translation().tolist(),
                                map_xyz=posterior_map.tolist(), map_mass=posterior_map_mass,
                                map_error_m=float(np.linalg.norm(
                                    posterior_map - X_phone.translation()))))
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
        fail("inspection", "No reachable top-down wrist-camera view found."
             + planner_failure(planner))
    print(
        f"[P2] Selected local view={np.round(inspection.target, 3)} "
        f"(posterior coverage={selected_view_score:.3f})",
        flush=True,
    )
    base_trajs.append(inspection.base_plan.trajectory)
    full_path.extend(inspection.base_plan.path[1:])
    q_base = end_pose(inspection.base_plan.trajectory)  # = inspection.q_base mod 2 pi
    rec.phase2(inspection_target=inspection.target.tolist(), inspection_base=q_base.tolist(),
               inspection_view_score=selected_view_score)
    print(
        f"[P2] RGB-D-directed inspection target={np.round(inspection.target, 3)} "
        f"base={np.round(q_base, 3)}",
        flush=True,
    )

    points_W, _ = get_wrist_camera().red_points_world(
        inspection.q_base, inspection.q_arm
    )
    rec.phase2(wrist_red_points=len(points_W))
    if len(points_W) < 20:
        fail("wrist_camera", f"Wrist RGB-D found only {len(points_W)} red depth points; "
             "cannot estimate a grasp pose.")
    return inspection, points_W, q_base, b


if __name__ == "__main__":
    main()
