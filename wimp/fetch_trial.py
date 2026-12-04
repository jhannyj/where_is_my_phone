"""Trial plumbing shared by the two fetch scripts (method A
``wimp.visual_fetch``, method B ``wimp.audio_visual_fetch``): trial command-line
flags, the start pose (D-032.4), and the Phase-3 simulation with the D-026
collision check and the success fields. The robot-side code (search, grasp
planning) stays in the scripts; everything here either sets up a trial or
evaluates it.

Start pose (D-032.4, decided by Jhanny 2026-12-04; how to sample it is
**provisional, needs team confirmation**): ``--random-start`` draws (x, y)
uniformly in the room interior and the heading uniformly in [-pi, pi) from
the trial seed (its own random stream, ``START_POSE_STREAM``, so no other
draw of the run changes), and redraws until the robot (arm stowed) is
collision-free with the planners' clearance. It does not depend on the
method, the smoke level or the phone, so both methods (and all smoke levels)
start from the same pose for the same seed. Alternatives on record: a minimum
distance from the phone (so no trial starts with the phone next to the
robot); a fixed set of starts (e.g. room corners) cycled by seed;
stratifying by distance to the phone. The distance from the start to the
phone is logged (``start_phone_distance_m``) so trials can be cut by it later.
"""

import os
import time

import numpy as np
from pydrake.all import RigidTransform, RollPitchYaw, Simulator

from wimp import scene, sim
from wimp.grasping.antipodal import PAD_CENTER_Y
from wimp.layout import add_layout_args, random_layout, reference_record
from wimp.phone_placement import sample_reachable_phone
from wimp.trial_log import fail, wrap_deg

# The phone's default pose (x, y, yaw in degrees) on the coffee table, as in
# living_room_scene/living_room_scene.dmd.yaml (translation [2.85, -0.3,
# 0.4585], yaw 20 deg = scene.phone_on_table(2.85, -0.3, 20)); used to log
# the true pose when no --phone is given (tested against the scene file).
DEFAULT_PHONE = (2.85, -0.3, 20.0)
# Top of the reference coffee table (m), the surface --phone puts the phone
# on unless --phone-top says otherwise (scene.phone_on_table's default).
COFFEE_TABLE_TOP = 0.45
# Seed tag of the start-pose random stream (D-032.4).
START_POSE_STREAM = 41
START_MAX_TRIES = 10_000
# Success criteria (unchanged): lifted at least 10 cm and the phone within
# 3 cm of the pad centre at the end.
LIFT_SUCCESS_M = 0.10
IN_HAND_TOL_M = 0.03


def add_trial_args(ap) -> None:
    """Flags both fetch scripts share for trials (run_trials passes them)."""
    ap.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"),
                    help="robot start pose (default: the fixed start -3.5 0 0)")
    ap.add_argument("--random-start", action="store_true",
                    help="collision-free start pose drawn from --seed (D-032.4): the same "
                         "for both methods and every smoke level at a given seed")
    add_layout_args(ap, default="reference")
    ap.add_argument("--trial-log", default=None, metavar="PATH.json",
                    help="write this run's raw trial log (per-look records, contacts, "
                         "timeline) here, plus PATH.npz with per-look arrays")
    ap.add_argument("--no-arrays", action="store_true",
                    help="with --trial-log: skip the .npz arrays (beliefs, observed cells)")
    ap.add_argument("--no-meshcat", action="store_true",
                    help="no Meshcat viewer and no replay (trial runs; K-4)")
    ap.add_argument("--camera-dir", default=None, metavar="DIR",
                    help="save every search-camera image as DIR/look_NN.png "
                         "(--show-camera also draws them in Meshcat)")
    ap.add_argument("--no-approach", action="store_true",
                    help="no D-033 close-ups (approach on partial sighting): the search "
                         "before D-033, for ablations and before/after checks")
    ap.add_argument("--phone-top", type=float, default=COFFEE_TABLE_TOP, metavar="Z",
                    help="with --phone: height (m) of the surface the phone lies on "
                         f"(default {COFFEE_TABLE_TOP:g} = coffee table; 0 = floor)")
    ap.add_argument("--time-limit-s", type=float, default=None, metavar="S",
                    help="wall-clock limit: stop the run with failure_stage 'timeout' "
                         "after S seconds, still printing TRIAL_METRICS and writing "
                         "the raw log (run_trials sets it below its hard timeout)")


def random_start_pose(seed: int, is_free, stream: int = START_POSE_STREAM,
                      half_extent: float = scene.ROOM_HALF_EXTENT,
                      max_tries: int = START_MAX_TRIES) -> np.ndarray:
    """D-032.4: (x, y, yaw) uniform over the room interior and headings,
    redrawn until ``is_free(q)``; deterministic in ``seed`` (own stream)."""
    rng = np.random.default_rng([stream, int(seed)])
    for _ in range(max_tries):
        x, y = rng.uniform(-half_extent, half_extent, size=2)
        q = np.array([x, y, rng.uniform(-np.pi, np.pi)])
        if is_free(q):
            return q
    raise RuntimeError(f"no collision-free start pose in {max_tries} draws")


def resolve_start(args, ps):
    """(start pose (x, y, yaw rad), source) from --start / --random-start."""
    def free(q):
        return ps.is_free(ps.full_q(q_base=q, q_arm=ps.arm_stow()))

    if args.start is not None and args.random_start:
        raise SystemExit("give --start or --random-start, not both")
    if args.start is not None:
        x, y, yaw_deg = args.start
        q = np.array([x, y, np.deg2rad(yaw_deg)])
        if not free(q):
            fail("exception", f"--start {x} {y} {yaw_deg}: the robot is in collision there")
        return q, "given"
    if args.random_start:
        return random_start_pose(args.seed, free), "random"
    return np.asarray(ps.default_base_q(), dtype=float), "default"


def resolve_trial_layout(args, rec, layout_config):
    try:
        layout = random_layout(args.seed, layout_config) if layout_config is not None else None
    except RuntimeError as error:
        fail("layout_generation", str(error))
    details = reference_record() if layout is None else layout.record()
    rec.set(layout=args.layout, layout_id=details["id"], layout_seed=details.get("seed"))
    rec.config(layout=details)
    print(f"Room layout: {details['id']} (trial seed {args.seed})", flush=True)
    return layout


def nbv_cache_path(layout):
    output = os.path.join(scene.REPO_ROOT, "outputs")
    if layout is None:
        return os.path.join(output, "nbv_cache.npz")
    return os.path.join(output, "nbv_cache", f"{layout.id}.npz")


def resolve_trial_phone(args, ps, q_start, layout, rec):
    if args.phone:
        top = float(getattr(args, "phone_top", COFFEE_TABLE_TOP))
        if abs(top) < 1e-6:
            rec.set(phone_surface="floor", phone_support="room")
        elif abs(top - COFFEE_TABLE_TOP) < 1e-6:
            rec.set(phone_surface="furniture", phone_support="coffee_table")
        else:
            rec.set(phone_surface="furniture", phone_support="given")
        return scene.phone_on_table(*args.phone, table_top=top)
    if layout is not None or args.random_phone:
        try:
            placement = sample_reachable_phone(ps, q_start, args.seed, args.surface, layout)
        except RuntimeError as error:
            fail("phone_placement", str(error))
        rec.set(phone_surface=placement.surface, phone_support=placement.support)
        rec.config(phone_placement={"surface": placement.surface, "support": placement.support,
                                    "attempts": placement.attempts,
                                    "rejections": placement.rejections,
                                    "draws": placement.draws,
                                    "inspection_base": placement.inspection_base,
                                    "grasp_base": placement.grasp_base})
        print(f"Random phone ({placement.surface}, {placement.support}): "
              f"position={np.round(placement.pose.translation(), 3)}, "
              f"draws={placement.attempts}, rejected {placement.rejections}", flush=True)
        return placement.pose
    rec.set(phone_surface="furniture", phone_support="coffee_table")
    return None


def pose_summary(X: RigidTransform):
    """(x, y, z, yaw in degrees) of a pose."""
    p = X.translation()
    yaw = RollPitchYaw(X.rotation()).yaw_angle()
    return float(p[0]), float(p[1]), float(p[2]), float(np.rad2deg(yaw))


def true_phone_pose(phone_pose) -> RigidTransform:
    """The phone pose the simulation starts from (evaluation only)."""
    return phone_pose if phone_pose is not None else scene.phone_on_table(*DEFAULT_PHONE)


def record_trial_setup(rec, args, method, smoke, blur, planner, detection, counts,
                       detector, q_start, start_source, X_phone):
    """Identity, start and phone fields of the trial metrics and raw log."""
    px, py, pz, pyaw = pose_summary(X_phone)
    rec.set(smoke=smoke.level, blur_mode=blur.mode, blur_sigma=blur.sigma,
            blur_kernel_size=blur.kernel_size, seed=args.seed, steps_limit=args.steps,
            planner=type(planner).__name__, threshold_px=int(detector.minimum_red_pixels),
            start_x=q_start[0], start_y=q_start[1],
            start_yaw_deg=float(np.rad2deg(q_start[2])), start_source=start_source,
            start_phone_distance_m=float(np.hypot(px - q_start[0], py - q_start[1])),
            phone_x=px, phone_y=py, phone_z=pz, phone_yaw_deg=pyaw)
    rec.config(method=method, seed=args.seed, steps=args.steps, smoke=smoke.level,
               blur=dict(mode=blur.mode, sigma=blur.sigma, kernel_size=blur.kernel_size),
               planner=type(planner).__name__, start=[float(v) for v in q_start],
               start_source=start_source, phone=[px, py, pz, pyaw],
               threshold_px=int(detector.minimum_red_pixels),
               detection_model=dict(full_range=detection.full_range,
                                    zero_range=detection.zero_range,
                                    max_detect=detection.max_detect),
               count_model=dict(k=counts.k, alpha=counts.alpha, sigma=counts.sigma,
                                zero_a=counts.zero_a, zero_b=counts.zero_b),
               argv=list(getattr(args, "_argv", [])))


def record_phone_estimate(rec, X_WO_est, X_phone):
    """Wrist-camera phone estimate vs the true pose (evaluation only)."""
    ex, ey, ez, eyaw = pose_summary(X_WO_est)
    tx, ty, tz, tyaw = pose_summary(X_phone)
    yaw_err = abs(wrap_deg(eyaw - tyaw))
    yaw_err = min(yaw_err, 180.0 - yaw_err)      # a box looks the same turned by 180 deg
    rec.set(phone_est_x=ex, phone_est_y=ey, phone_est_z=ez, phone_est_yaw_deg=eyaw,
            phone_est_error_m=float(np.linalg.norm([ex - tx, ey - ty, ez - tz])),
            phone_est_error_xy_m=float(np.hypot(ex - tx, ey - ty)),
            phone_est_yaw_error_deg=yaw_err)


def record_timeline(rec, timeline, t_search):
    """Simulated time per phase (executed timeline) and the phase table."""
    phases = timeline.phases(t_search)
    durations = {name: max(0.0, b - a) for name, a, b in phases}
    rec.set(time_to_grasp_s=float(timeline.t_close),
            t_search_s=durations["search"], t_approach_s=durations["approach"],
            t_inspect_s=durations["inspect"], t_park_s=durations["park"],
            t_grasp_s=durations["grasp"], t_lift_s=durations["lift"],
            t_total_s=float(timeline.t_end))
    rec.raw["timeline"] = dict(
        phases=[dict(name=n, t_start=round(a, 4), t_end=round(b, 4)) for n, a, b in phases],
        t_close=round(float(timeline.t_close), 4), t_end=round(float(timeline.t_end), 4))
    return phases


def simulate_and_score(rec, timeline, t_search, phone_pose, meshcat=None, draw=None, layout=None):
    """Phase 3: simulate the whole run with the D-026 contact monitor and
    fill in the outcome fields. ``draw(meshcat)`` adds the run's drawings
    before simulating (only with a viewer).

    success_lift_only = lifted >= 10 cm and phone within 3 cm of the pads at
    the end (the success criterion before D-026); success = that and no
    robot-environment contact from t = 0 to the end (classify_contact). The
    phone is simulated untouched from start to end: nothing resets it, so a
    bump shows up both as a contact and in phone_moved_before_grasp_cm."""
    phases = record_timeline(rec, timeline, t_search)
    diagram, plant, visualizer, logs = sim.build_sim(
        meshcat, timeline.base, timeline.arm, timeline.gripper, phone_pose=phone_pose,
        monitor_contacts=True, phases=phases, layout=layout)
    if meshcat is not None and draw is not None:
        draw(meshcat)
    simulator = Simulator(diagram)
    simulator.Initialize()
    if visualizer is not None:
        visualizer.StartRecording(False)
    t0 = time.time()
    simulator.AdvanceTo(timeline.t_end)
    if visualizer is not None:
        visualizer.StopRecording()
        visualizer.PublishRecording()
    wall = time.time() - t0
    print(f"Simulated {timeline.t_end:.1f} s in {wall:.1f} s wall time")

    ctx = simulator.get_context()
    log = logs["phone"].FindLog(ctx)
    data, t_log = log.data(), log.sample_times()
    z0, z1 = data[6, 0], data[6, -1]
    pc = plant.GetMyContextFromRoot(ctx)
    X_WG = plant.EvalBodyPoseInWorld(pc, plant.GetBodyByName("body"))
    p_pads = X_WG.multiply([0, PAD_CENTER_Y, 0])
    p_phone = data[4:7, -1]
    to_pads = float(np.linalg.norm(p_phone - p_pads))
    in_hand = to_pads < IN_HAND_TOL_M
    lifted = (z1 - z0) >= LIFT_SUCCESS_M
    i_settle = int(np.searchsorted(t_log, min(0.5, timeline.t_parked)))
    i_park = int(min(np.searchsorted(t_log, timeline.t_parked), len(t_log) - 1))
    moved = float(np.linalg.norm(data[4:7, i_park] - data[4:7, i_settle]))
    contacts = logs["contacts"].summary()
    pairs = contacts.pop("pairs")
    contacts.pop("phases")
    ignored = contacts.pop("ignored_contacts")
    success_lift_only = bool(lifted and in_hand)
    success = bool(success_lift_only and contacts["collision_free"])
    print(
        f"phone z {z0:.3f} -> {z1:.3f} (lift {100 * (z1 - z0):.1f} cm) | "
        f"phone-to-pads {100 * to_pads:.1f} cm | phone moved before grasp "
        f"{100 * moved:.1f} cm")
    print(f"CONTACTS (D-026): collision-free {contacts['collision_free']}"
          + ("" if contacts["collision_free"] else
             f"; first {contacts['first_collision_pair']} in {contacts['first_collision_phase']} "
             f"at t={contacts['first_collision_time_s']:.2f} s; "
             f"{contacts['collision_pairs']} pair(s), {contacts['collision_steps']} steps"),
          flush=True)
    for p in pairs:
        print(f"  contact {p['cls']:9s} {p['pair']} | {p['phase']} t={p['first_t']:.3f}.."
              f"{p['last_t']:.3f} s, {p['steps']} steps, depth {1000 * p['max_depth_m']:.1f} mm, "
              f"force {p['max_force_n']:.1f} N", flush=True)
    print("SUCCESS" if success else "FAILURE",
          f"(lifted >= 10 cm: {lifted}, in hand: {in_hand}, "
          f"collision-free: {contacts['collision_free']})")
    rec.set(success=success, success_lift_only=success_lift_only, lifted=bool(lifted),
            in_hand=bool(in_hand), lift_cm=100 * float(z1 - z0), phone_to_pads_cm=100 * to_pads,
            phone_moved_before_grasp_cm=100 * moved, wall_sim_s=wall, **contacts)
    rec.raw["contacts"] = pairs
    rec.raw["ignored_contact_samples"] = ignored   # contact entries without a robot body
    return success, visualizer


def save_replay(meshcat, html: str):
    if meshcat is None or not html:
        return
    os.makedirs(os.path.dirname(html), exist_ok=True)
    with open(html, "w") as f:
        f.write(meshcat.StaticHtml())
    print(f"replay saved to {html}")
