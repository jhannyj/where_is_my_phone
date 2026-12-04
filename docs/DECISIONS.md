# Robotics design decisions

Every robot-level algorithm choice goes here: the options we considered, what
we picked, why, and what would make us change our minds. We use this file for
the report and for answering staff questions. (See CLAUDE.md, "How we work".)

**Status key:** ✅ decided by the team · 🟡 default proposed during coding, still
needs team sign-off · ⏳ open, to decide later

---

## D-001 Robot model ✅

*2026-11-17: stand-in chosen by Jhanny. 2026-11-18: replaced by the team's robot.*

**Context:** We needed a robot to start base and arm work before the real
model existed.

| Option | Pros | Cons |
|---|---|---|
| **Holonomic base: three actuated virtual joints (x, y, yaw) carrying a box chassis, with the arm on top** | Simple; lets us plan in (x, y, yaw) directly; the wheels don't need simulating | Ignores wheel kinematics |
| Differential-drive base | More realistic | The planner must respect nonholonomic constraints: much more work, and not the focus of the project |

**Decision:** holonomic base. This is now the team's real robot,
`models/mobile_manipulator.dmd.yaml`: a 0.8 × 0.6 × 0.2 m chassis
(`mobile_base.sdf`, wheels are visual only), plus the iiwa (D-009), a WSG 50
gripper, and a wrist-mounted ZED camera. On 2026-11-18 I (Claude) moved the
x/y/yaw joints inside `<model>` (they had been written after `</sdf>` in URDF
syntax, so Drake ignored them). I also made yaw a continuous joint so the base
can turn either way, and raised the chassis to axle height so the wheels sit
on the floor.

**Revisit if:** we want a nonholonomic base. The planner and controller would
then need to change (see D-002).

---

## D-002 Base path planner (known map) ✅

*Date: 2026-11-17 · Decided by: Jhanny*

**Context:** Milestone 1. The robot knows the whole scene (privileged
information) and must drive from its start pose to a goal pose.

| Option | Pros | Cons |
|---|---|---|
| **RRT-Connect in (x, y, yaw)** | Probabilistically complete; collision-checks the robot's real 3D shape (so arm overhang and rotation matter); fast in open rooms because the two trees greedily connect; it is the planner in our proposal | Paths are jagged (needs smoothing); not optimal; random, so results vary run to run |
| A* on a 2D occupancy grid | Resolution-complete; optimal at grid resolution; deterministic; fits the voxel map we will build later (project it to 2D) | Treats the robot as a disk (inflated obstacles), so it ignores orientation unless we add a yaw dimension; results depend on grid resolution |
| PRM | Reusable roadmap for many queries | Wasted effort for one query per run |
| GCS / trajectory optimization | Smooth, near-optimal | Needs a convex decomposition of free space; heavy for this milestone |

**Decision:** RRT-Connect (Kuffner & LaValle 2000), implemented by us in
`wimp/planning/rrt_connect.py` (no Drake dependency, unit-tested in
`tests/test_rrt_connect.py`), followed by shortcutting (D-005).

**Revisit if:** we move to the unknown-map setting (see OPEN-1).

---

## D-003 Collision model for base planning 🟡

| Option | Pros | Cons |
|---|---|---|
| **Full 3D geometry (base box + iiwa collision primitives) vs. scene, through Drake's `SceneGraphCollisionChecker`, with 3 cm padding** | Exact for our models; accounts for arm overhang and base rotation; same checker can later check arm motions | Slower per check than a 2D grid lookup |
| 2D disk footprint vs. inflated 2D obstacles | Very fast; standard for mobile robots | Conservative (the circle must cover the square base and the arm); ignores the couch overhang (the robot can't reach under it anyway) |

**Default chosen:** full 3D with `ENV_PADDING = 0.03` m (a safety margin, so
small controller tracking errors don't cause contact). Edges are checked every
5 cm in the weighted metric (D-004).

---

## D-004 Configuration space and distance metric 🟡

| Option | Pros | Cons |
|---|---|---|
| **Plan only (x, y, yaw); arm held in a fixed "stow" posture** | 3-D search: fast; driving with a folded arm is what real mobile manipulators do | Can't use arm motion to squeeze through tight spots |
| Plan all 10 DoF (base + arm) at once | Most general | 10-D search: much slower; produces strange arm motions while driving |

Distance: `sqrt(dx² + dy² + (w · dyaw)²)` with `w = 0.5` m/rad. Yaw differences
wrap to the short way round. The weight w ≈ base half-diagonal (0.42 m),
i.e. roughly how far the robot's edge sweeps per radian of turning, which puts
translation and rotation on a comparable scale.

**Default chosen:** (x, y, yaw) with the stowed arm, w = 0.5.

*Updated by D-015:* the distance is now the cost of the turn-drive-turn
motion between two poses: drive length + w × (|turn 1| + |turn 2|).

---

## D-005 Path post-processing 🟡

| Option | Pros | Cons |
|---|---|---|
| **Random shortcutting (200 tries)** | Simple; never makes the path longer; each new segment is collision-checked | Still piecewise linear with corners |
| None | Simplest | Jagged RRT paths, long and wiggly |
| Spline / trajectory-optimization smoothing | Smooth | Smoothed curves leave the checked segments, so they must be re-checked; more complex |

**Default chosen:** random shortcutting.

*2026-12-03 (K-1, implementation):* the skid-steer planner now first checks
the direct turn-drive-turn edge and uses it if it is collision-free, as the
car planner already did; RRT-Connect + shortcutting runs only otherwise.
Shortcutting would reach the same path, but `step_toward`'s fallback
shortcuts only 10 times, and random detours survived (a 45° turn in place
executed as 5.5 rad of turning and 0.75 m of driving).

---

## D-006 Time parameterization 🟡

| Option | Pros | Cons |
|---|---|---|
| **Stop at each waypoint; cubic timing `s = 3τ² − 2τ³` per straight segment** | The robot stays exactly on the collision-checked straight segments; velocity is continuous; respects v_max = 0.5 m/s and ω_max = 0.8 rad/s | Slow: stops at every corner |
| Constant speed per segment (linear interpolation) | Simple, faster | Velocity jumps at corners, causing tracking overshoot that could cut corners |
| TOPP-RA (time-optimal with acceleration limits) | Fastest feasible timing | More machinery; a spline through the waypoints leaves the checked segments |

**Default chosen:** stop-at-waypoint cubic timing (`time_parameterize` in
`wimp/planning/base_planner.py`). We value safety over speed for now.
Time-to-grasp is a metric, but it is compared between methods that share this
same timing, so the comparison stays fair.

---

## D-007 Low-level control (placeholder) 🟡

| Option | Pros | Cons |
|---|---|---|
| **Joint-level PD on all 10 joints (Drake's built-in actuator PD) + ideal gravity compensation (gravity off for the robot)** | Few lines of code; physics and contact are still simulated, so collisions would show up | Gravity compensation is idealized |
| `InverseDynamicsController` (as in the course's HardwareStation) | Realistic computed-torque control | Needs a separate control plant; more wiring for a stand-in |
| Purely kinematic playback (set positions, no physics) | Trivial | No contact physics, so collisions can't be detected; we will need physics for grasping anyway |

**Default chosen:** PD + ideal gravity compensation. Expected to be replaced
by the real robot's controller.

*2026-11-18 addendum (grasping):*
- **Gripper force:** the finger PD setpoint is commanded fully closed, past
  the phone. The PD error then acts as a squeeze force (≈ 800 N/m × 3.4 cm
  ≈ 27 N per finger, under the 80 N effort limit), so position control
  doubles as simple force control.
- **Contact solver:** `similar`, a SAP-family solver, so the PD actuators
  still work. Plain `sap` let the light phone settle about 8 mm into the
  table even with an explicit point-contact stiffness. `similar` and `lagged`
  rest it correctly.
- **Phone contact:** the phone's contact parameters (μ = 1.2, stiffness
  1e5 N/m) were written as Gazebo `<ode>` tags, which Drake ignores. They are
  now `drake:proximity_properties`.

---

## D-008 Goal base pose (superseded by D-014)

For the first drive-to-goal demo the goal pose was hand-picked.
`fetch_phone` now chooses it with D-014.

---

## D-009 Arm model ✅

*2026-11-18 · Decided by: Jhanny*

The team's first robot file used `iiwa7_no_collision`, which has no collision
geometry, so nothing could check the arm against furniture.

| Option | Pros | Cons |
|---|---|---|
| iiwa 7 with box collision | Smallest change from the teammates' file; lighter | Differs from the proposal |
| **iiwa 14 with primitive collision** | Matches the proposal; primitive (cylinder/sphere) collision shapes are cheap to check | Heavier arm |

**Decision:** iiwa 14,
`drake_models/iiwa_description/urdf/iiwa14_primitive_collision.urdf`.

---

## D-010 Robot localization ✅

*2026-11-18 · Decided by: Jhanny*

| Option | Pros | Cons |
|---|---|---|
| **Ground-truth robot pose** | No extra work; keeps the experiment about *search efficiency*: both methods get the same assumption, so the vision-vs-audio comparison is not confounded by localization error | Less realistic |
| Ground truth + simulated odometry drift | More realistic | Smears the voxel map; adds a confound to the comparison |
| vSLAM (as in the proposal) | Most faithful to the proposal | Weeks of work on its own; smoke would degrade it too, mixing two effects |

**Decision:** ground-truth base and camera pose. The map and the phone
location stay unknown. The report must state this as a simplification and
explain the change from the proposal.

---

## D-011 Phone placement and size for grasping ✅

*2026-11-18 · Decided by: Jhanny*

**Context:** the WSG 50 opens to 10.7 cm between its pads, so on a phone
lying flat it can only pinch across the 7.5 cm width, top-down. With an
0.8 cm phone the fingertips must stop within about 3 mm of the support
surface.

| Option | Pros | Cons |
|---|---|---|
| Floor, 1.5 cm thick | ~1 cm fingertip margin; "dropped phone" story | Lower for the arm to reach |
| Floor, 0.8 cm (original) | Most realistic | Fingertips must stop within ~3 mm of the floor; fragile grasps would muddy the vision-vs-audio comparison |
| **Coffee table, 1.5 cm thick** | Comfortable reach for the arm; ~1 cm fingertip margin | Less of a "lost phone" story |

**Decision:** 7.5 × 15 × 1.5 cm ("phone in a rugged case") on the coffee
table, z = 0.4585 m. `wimp.fetch_phone --phone X Y YAW` places it anywhere on
the table. Moving it to the floor later is a one-line change.

---

## D-012 Grasp selection ✅

*2026-11-18 · Method decided by Jhanny; scoring details proposed by Claude 🟡*

| Option | Pros | Cons |
|---|---|---|
| **Antipodal sampling** (course ch. 5) | Works on a point cloud, so it carries over to perception; matches the proposal; every candidate has a friction-cone justification | Must sample many candidates; needs a collision filter |
| Hand-designed top-down grasp from the known box pose | Simplest; very reliable | Needs the exact object pose and shape; doesn't generalize to a noisy cloud |

**Decision:** antipodal sampling (`wimp/grasping/antipodal.py`):
1. Surface points and normals: from the phone model now (3000 points), from
   the segmented RGB-D cloud later.
2. For a point with normal n, the closing axis is a = −n. The opposite
   contact is the farthest cloud point within 4 mm of that line.
3. Keep the pair if n_opposite · a ≥ cos 15°. That is a stricter cone than
   μ = 1.2 allows (50°), which leaves margin for noisy normals later.
4. Width must be at most 9 cm (pads open to 10.7 cm).
5. Approach directions: 8 angles about the closing axis. Contact line placed
   3, 6 or 9 mm toward the fingertips from the pad centre, so the tips stick
   out less below the phone.
6. Score = antipodal quality + 1.0 × (approach · down) − 5 × (distance of the
   grasp centre from the centre of mass, in m). The top-down term reflects
   that the phone lies on a support surface. The centre-of-mass term reduces
   the torque that makes the phone slip during the lift.
7. **Floating-gripper collision filter** (`gripper_checker.py`): the gripper
   alone, fingers open, at the grasp and pre-grasp poses, must clear the
   environment by 2 mm. Without this, IK wasted its budget on grasps whose
   fingertips were inside the table (about 98% of candidates are rejected).

---

## D-013 Arm motion: IK + joint-space RRT-Connect + differential IK ✅

*2026-11-18 · Decided by: Jhanny*

| Option | Pros | Cons |
|---|---|---|
| **Optimization IK for pre-grasp/grasp + RRT-Connect in 7-D joint space (stow → pre-grasp) + diff IK for approach and lift** | Each piece is a course method; reuses our RRT-Connect; approach and lift are straight Cartesian lines | Joint-space paths are not smooth (shortcut + stop-and-go timing) |
| KinematicTrajectoryOptimization stow → pre-grasp | Smooth, optimized | Slower; can fail to converge; harder to debug |
| IK keyframes without collision checks in between | Fastest to build | Not collision-safe in general |

**Details** (proposed by Claude 🟡):
- **IK** (`kinematics.py`): Drake `InverseKinematics` with the base fixed.
  Position tolerance 0.5 mm, orientation 0.005 rad, joint limits; cost
  ‖q − q_seed‖². Collision is *not* an IK constraint. Each solution is checked
  with the collision checker and rejected if it collides. Reason: Drake's
  minimum-distance constraint also counts the phone resting on the table as
  a violation. *Lesson learned:* a 2 mm / 0.02 rad tolerance let the
  seed-cost pull the fingertips about 4 mm lower, into the table.
- **Pre-grasp:** 10 cm back along the approach axis.
- **Diff IK:** damped least squares qdot = Jᵀ(JJᵀ + λ²I)⁻¹V, with λ = 0.01,
  V = feed-forward + 5 × pose error, and |qdot| ≤ 1.5 rad/s. Integrated
  offline at 10 ms, then tracked by the joint PD. Approach takes 2 s; lift is
  15 cm in 2.5 s.

---

## D-014 Base placement: expected reachability over the target belief ✅

*2026-11-18 · Recommended by Claude after Jhanny asked for a placement method
that blurry vision would hurt and audio would help. Accepted by Jhanny "for
now", to revisit with experiments.*

| Option | Pros | Cons |
|---|---|---|
| Fixed offset in front of the target | Trivial | Fails near furniture or at awkward phone orientations; ignores uncertainty |
| Sample bases + IK check on the point estimate | Principled for a known pose | Ignores uncertainty: a spot that reaches the estimate may miss the true phone |
| **Sample bases, score by expected reachability over belief particles** | Equals the previous option when the pose is known; with a spread-out belief it picks the spot covering the most probable phone locations | IK cost grows with the number of particles |
| Offline reachability map | Fast at runtime | Must be precomputed for the real robot; still needs the belief |

**Method** (`base_placement.py`): candidate bases on rings 0.6–0.9 m from
the belief mean, 24 angles, and 3 headings (facing the phone or ±90°). Keep
the collision-free ones and sort by travel distance. Score = fraction of
belief particles with a feasible grasp (IK pre-grasp and grasp,
collision-free, plus a collision-free diff-IK approach). Stop at the first
base with score 1 (within the tie tolerance), or after 40 bases. A base is only accepted if the base
planner can actually drive there. In 1 of 15 test poses the best spot was a
collision-free pocket under the table edge, between the couch and a table
leg, that the base could not get into.

**Why it fits the project:** with smoke the belief is spread out, so
reachability drops and the robot must re-observe and re-park. Audio
sharpens the belief, so one parking spot suffices more often. "Re-parks"
and "reachability at first park" become metrics that link perception
quality to manipulation success.

**Refinements, decided 2026-11-18 (Jhanny, "go with the recommendations
for now"):**
- **Ranking:** reach first; reach scores within 0.1 of each other count as
  ties, and the base with the shorter drive wins.
- **Low reach:** if the best reach is below 0.6, still park there,
  re-observe from there, update the belief and re-plan. Each re-plan counts
  as a *re-park* in the logs.
- **Speed:** a reach-band prefilter skips grasps whose gripper frame is
  outside 0.15–1.10 m of the shoulder (iiwa joint 2), with no IK solve.
  This is a necessary condition, padded so it never rejects a reachable
  grasp. Only the top 3 grasps per base go to IK.
- **Ablation:** run audio-for-search-only vs. audio-for-search-and-parking
  (E-1).

---

## D-015 Base motion model: skid-steer (turn in place + straight, reversing allowed) ✅

*2026-11-18 · Decided by: Jhanny (after noticing the base slid diagonally)*

| Option | Pros | Cons |
|---|---|---|
| **Skid-steer / differential drive: turn in place, drive straight, forwards or backwards** | Matches a four-wheeled indoor base (e.g. a Clearpath Husky); RRT-Connect stays, only the edges change; any sequence of these motions is executable | Stops to turn, so slower than smooth curves |
| Car-like (Ackermann, minimum turning radius) | Realistic for cars | Can't turn in place; needs Dubins/Reeds-Shepp edges and multi-point turns near furniture; much more work |
| Holonomic (mecanum/omni wheels) | No change | Doesn't match the four-wheeled model |

**Reversing allowed** ✅: the base can back out of a parking spot beside the
table instead of turning around in a tight space.

**How:** `wimp/planning/diff_drive.py`. The steering function between poses
a and b is rotate-translate-rotate: turn to the driving heading h, drive
straight, turn to b's yaw. h is the segment direction or that + π,
whichever needs less total turning. RRT-Connect's EXTEND/CONNECT, the edge
collision checks, and shortcutting all use this steering, so every checked
edge is a feasible skid-steer motion. Before timing, the path is expanded
into pure-turn and pure-drive primitives, each timed with the D-006 cubic
profile.

**Check:** in simulation the measured sideways speed stays at most 2 mm/s
(PD tracking error) against 0.5 m/s forward speed. Batch of 16 random
phone poses on the table: 16/16 grasped and lifted 14.2–14.9 cm.

**Note:** in the simulator the base still moves through virtual x/y/yaw
joints, so the wheels are not simulated. We plan and command only
skid-steer-feasible motions; that is the kinematic model of the base.

---

## D-016 Visual phone detection by red pixels ✅

**Context:** Search previously sampled a detection success using the true
phone cell and a visibility probability. The search should instead detect the
phone from rendered camera images.

| Option | Pros | Cons |
|---|---|---|
| **Count red-dominant pixels in a rendered RGB frame** | Uses the phone's visible color and naturally includes camera view and scene occlusion | Sensitive to rendering, lighting, range, and the pixel threshold |
| Keep sampling the visibility probability | Cheap and already integrated with NBV | Does not test visual detection or occlusion |
| Use the wrist-mounted ZED now | Matches the current robot description | Its stowed-arm view does not match NBV's forward-facing camera model |

**Decision:** render one RGB image at each search pose from a virtual camera
at the base pose NBV already assumes (0.3 m forward, 0.9 m above the floor,
pitched 20 degrees down). Count pixels with R >= 80 and R > 1.5 × G and
R > 1.5 × B. This red-dominance mask is used because Drake's rendered phone
reaches only about R = 143, so an absolute R > 200 cutoff never matches. A
detection requires a seeded, uniformly sampled minimum count in the inclusive
range 20–100 pixels, drawn once per run and held fixed across that run's
viewpoints. The color and count thresholds are configurable as
`RED_MIN_INTENSITY`, `RED_DOMINANCE_RATIO`, and `RED_PIXEL_THRESHOLD_RANGE`
in `wimp/perception/zed_detector.py`.

This virtual camera is a stand-in; the wrist-mounted ZED can replace it when
its final mount and relation to NBV are defined.

**Revisit if:** red pixels from other scene objects cause false positives, or
the phone is missed at useful distances. Then evaluate color segmentation
alternatives and calibrate the threshold using rendered examples.

---

## D-017 RGB-D handoff and wrist-camera grasp estimation ✅

**Context:** NBV and audio-visual search estimate phone location, but not its
full pose. Grasp planning must not recover yaw or position from the simulated
phone pose. Visual-only and audio-visual search need the same camera-based
handoff and grasp-perception path without sharing their search evidence.

| Option | Pros | Cons |
|---|---|---|
| Continue generating grasp points from the known phone pose | Simple and robust | Privileged information; does not test camera-based grasping |
| Use the NBV/audio-visual posterior directly to generate full grasp poses | Avoids another camera step | The posterior is over locations and does not contain phone yaw or grasp geometry |
| Use the red region's valid depth at the detection view for a coarse location, then use wrist RGB-D for grasp geometry | Directly uses the detected pixels and depth; independent of search-belief error at handoff | Requires enough red pixels with valid depth and a reachable wrist-camera view |

**Decision:** keep visual and audio-visual beliefs separate during search.
When the rendered red-pixel count reaches its threshold, stop NBV and do not
update the belief from that positive count. Use the detected red pixels with
valid depth from that same search-camera view to estimate a coarse world-frame
location (coordinate-wise median), then find a reachable base and arm
configuration for one top-down wrist-camera observation 0.5 m above that
location. Estimate phone center and yaw from the wrist-camera red depth cloud,
then pass that estimate and cloud to existing grasp generation and
base-placement code. Audio is not used for the visual-only post-detection
handoff. The modeled cameras and rendered RGB-D are simulation stand-ins.

**Revisit if:** one view does not reliably expose enough of the red phone
surface, point-cloud pose error prevents collision-free grasps, or inspection
planning fails on useful phone poses. Then compare multi-view cloud fusion,
audio-assisted close-up view selection, a different inspection height, or a
more robust segmentation/pose estimator using camera-derived inputs.

## D-018 Fresh audio for wrist-camera view selection ✅

**Context:** after red-pixel RGB-D gives a coarse location, the audio-visual
robot can move closer before taking its wrist-camera observation. A new
microphone measurement at that closer pose could refine where the camera
should look. The visual-only baseline must remain audio-free.

| Option | Pros | Cons |
|---|---|---|
| Reuse only the depth-derived location for the wrist view | Minimal and directly tied to detected pixels | Does not use a closer audio measurement to correct depth localization error |
| Fuse one fresh TDOA likelihood into the audio-visual search posterior, then point the camera at its global MAP cell | Reuses the existing location posterior and overhead-view planner | A noisy or echo-corrupted sample can move the camera far from the red-depth estimate |
| Keep the depth estimate as the center of the close-up search and rank nearby reachable wrist-camera views by local posterior coverage | Audio can refine the camera aim without overriding the directly observed depth location | Limits audio's ability to correct a large depth-localization error; uses an approximate camera-footprint score |

**Decision:** only in audio-visual mode, navigate with the arm stowed to a
reachable base pose near the depth-derived location. Take one fresh TDOA
measurement from the gripper-mounted microphone pose there, update the current
audio-visual location posterior using the existing robust likelihood. Keep
the camera aim within 0.15 m (in the horizontal plane) of the red-depth
location, and rank candidate surface cells by posterior mass within a 0.25 m
horizontal radius (an approximation of the top-down camera footprint),
conditioning the score on surface cells within 0.40 m of the depth estimate.
Try the three highest-ranked nearby targets with one nearest-base candidate
each; if none is reachable, fall back to the original depth target. Keep
visual-only unchanged. Audio ranks nearby camera views only; RGB-D alone
supplies the point cloud and grasp geometry. No second update is made from
that close-up camera view in this iteration.

**Revisit if:** one fresh measurement does not improve the chance that the
wrist camera sees the phone, or the local posterior-coverage score does not
select useful reachable views. Compare depth-only and fresh-audio local-view
ranking, then consider a richer view-utility model.

---

> **D-019 to D-022 were recorded after the fact** (2026-12-03), by reading the
> code merged into `main` up to commit `0bb3b4b`. They describe what the code
> does. The "why" and "options" rows were reconstructed, so **the author of
> each one should confirm or correct them** before we use them in the report
> (git authors noted per entry).

## D-019 Phone-location belief: discrete grid over surface cells ✅ (resolves OPEN-6)

**Author (git):** akuay, crystalmelon. **Code:** `wimp/NBV_Selection.py`,
`wimp/grid_collisions.py`.

| Option | Pros | Cons |
|---|---|---|
| **Discrete grid of cells on upward-facing surfaces** (0.10 m spacing) | Exact Bayes update for "looked and missed"; easy to multiply in an audio likelihood; only places a phone can rest | Grid size grows with room area; resolution caps location accuracy |
| Particles | Continuous; D-014 already accepts them | Needs resampling; negative ("miss") evidence can deplete particles |
| Gaussian | Cheap, closed form | Cannot represent "not here" or several candidate surfaces |

**Decision:** belief `b` is a probability over cells from
`generate_top_surface_grid` (floor and furniture tops, 0.10 m spacing,
0.05 m edge inset), initially uniform. After a view that misses:
`b ← b · (1 − P[v])`, normalized. Audio-visual runs also multiply in a TDOA
likelihood over the cells (D-021). The audio-only demo (`audio_fetch.py`)
uses its own 3D grid instead (`AudioBelief3D`, 0.2 m, then a 2.5 cm local
refinement).

**Revisit if:** the 0.10 m resolution limits the handoff to grasping, or the
grid gets too slow for larger rooms.

## D-020 Viewpoint selection: greedy detection probability per unit time ✅ (resolves OPEN-3)

**Author (git):** akuay, crystalmelon. **Code:** `wimp/NBV_Selection.py`,
`wimp/search_loop.py` (since D-031; before, the loop lived in
`wimp/visual_fetch.py` and `wimp/audio_visual_fetch.py`).

| Option | Pros | Cons |
|---|---|---|
| **Greedy: maximize `P(detect at v) / (travel time + look time)`** | One line, fast; trades information against cost directly | Myopic, no lookahead; travel time is a rough turn-drive-turn estimate, not the planned path |
| Information gain (entropy reduction) per cost | More principled | Costlier to compute for every candidate view |
| Coverage / frontier exploration | Standard for unknown maps | Ignores the belief, so audio could not steer it |

**Decision:** candidate viewpoints are collision-free (x, y, yaw) on a 0.5 m
grid with 8 headings. `P[v, c]` = in camera frustum (90° × 60°,
0.3–5 m) × range falloff (1 up to 2 m, 0 at 5 m) × 0.95. *(D-024: the range
falloff is now measured per blur condition; clear air 0.95 up to 1.57 m, 0
at 3.06 m.)* Pick
`argmax (P @ b) / (travel_time + 1 s)`; already-visited views are banned.
~~Audio-visual additionally splits the room into 2 × 2 sectors and searches the
sector with the most belief mass first ("grid-first"), switching once a
sector is cleared.~~ *Superseded by D-031 (2026-12-04):* both methods run the
same loop (`wimp/search_loop.run_search`), plain greedy over every
non-banned view of the whole room; no sectors, no per-sector step cap (the
vision-only pipeline had 2 × 2 sectors, nearest first, at most 7 looks
each). Method B differs only by its audio update before each step.

**Which views are banned (rule revised 2026-12-03, shared by both methods,
`ViewBans` in `wimp/NBV_Selection.py`).** A candidate view is removed from
selection when
1. the robot **looked from it**: the pose it actually reached is within
   0.3 m of the view's position **and** within 22.5° of its heading (half
   the 45° spacing between candidate headings; yaw compared modulo 2π).
   Every view that matches the reached pose is banned, not only the one
   the robot was aiming for;
2. it is **unreachable**: `step_toward` found no motion toward it, or the
   robot tried twice to reach it (the view was within one move, 1.8 m) and
   ended somewhere else both times (e.g. `step_toward` side-stepped an
   obstacle). Moving toward a view farther than one move does not count as
   a failed try. *Since D-031* a failed plan does not use a search step: the
   view is banned and the next-best view is tried in the same step (at
   most `MAX_PLAN_RETRIES_PER_STEP` = 10 failed plans per step; counted as
   `failed_plans` / `capped_steps` in the `SEARCH_STATS` line).

Before, a view was banned whenever the robot stopped within 0.3 m of it at
*any* heading (both methods), and vision-only also banned a view after it
had been chosen twice, even while the robot was still driving toward it.
So a close-up view the robot passed facing elsewhere was lost, and far
views were dropped after two 1.8 m moves. The 0.3 m / 22.5° tolerances and
the two-tries limit were **accepted by Jhanny (2026-12-04) as defaults**
(alternatives kept on record: a tolerance from the overlap of the two camera
footprints; counting any non-arrival as a failed try). In search-only runs on
2026-12-03 (5 audio-visual seeds, vision-only seeds 0 and 1; K-1 table)
the new rule chose as many views as the old one in every run.

**Known simplifications (stand-ins):** until D-023, `occluded()` returned
"nothing occluded", so the planning model assumed furniture never blocks the
view. **Updated by D-023:** `P` is now multiplied by the expected ray
transmission through a voxel map built during search, and a miss only lowers
the belief of cells the depth image actually reached. The `SMOKE` factor in
`P` is fixed at 1.0 and is not linked to the blur level used for smoke (E-9).
*Update (D-024):* `SMOKE` is removed; the range falloff is calibrated per
blur condition and chosen from the trial's blur setting.

**Revisit if:** the planner keeps choosing views that turn out to be blocked
(done: D-023), or search time is dominated by back-and-forth travel (add
lookahead).

## D-021 Audio sensor model: 4-microphone TDOA ✅

**Author (git):** crystalmelon. **Code:** `wimp/perception/audio_sensor.py`,
`wimp/perception/audio_belief.py`.

**Context:** the proposal described the audio signal as a noisy bearing and
loudness with Gaussian noise and outliers. The code models time differences
of arrival (TDOA) instead.

| Option | Pros | Cons |
|---|---|---|
| Bearing + loudness (proposal) | Simple, matches the proposal text | Loudness depends on unknown source power; bearing alone gives no range |
| **TDOA from a 4-mic tetrahedral array** | Closer to real sound localization; gives 3D direction and some range information | More parameters to justify; array is small (0.15 m) |

**Decision:** four microphones on the gripper (one reference, +0.15 m in x,
y, z). `listen()` returns 3 TDOAs with Gaussian noise
σ = 4×10⁻⁵ s + 1.5×10⁻⁵ s per metre of distance, plus with probability 0.15
an echo bias (σ = 2×10⁻⁴ s). The belief uses a robust likelihood (Gaussian +
small outlier floor). The true phone position is only accessible through
`listen()`.

**Revisit if:** staff expect the proposal's bearing/loudness model, or the
noise levels turn out to make audio nearly perfect or useless (sweep them in
E-11).

## D-022 Base motion: car-like Reeds–Shepp planner is the default (default superseded by D-028)

**Author (git):** crystalmelon. **Code:** `wimp/planning/car_base_planner.py`,
`wimp/planning/reeds_shepp.py`.

| Option | Pros | Cons |
|---|---|---|
| Skid-steer, turn in place + straight (D-015) | Shortest planning; matches D-015 | Stop-and-turn motion looks poor (E-7) |
| **Car-like: RRT-Connect with Reeds–Shepp edges** (forward/reverse arcs + straights, turning radius 0.6 m) | Smooth motion, no spinning in place; same RRT-Connect + shortcutting code | Wider turns need more room; a skid-steer base does not actually require them |

**Decision:** `visual_fetch` and `audio_visual_fetch` use `CarBasePlanner`
(radius 0.6 m, RRT step 0.6, edge resolution 0.06) by default; `--skid-steer`
switches back to D-015's planner. D-015 is still valid as the alternative.

*2026-12-03:* the default is now skid-steer (D-028). The car planner is
selected with `--car` (`--radius` as before); `--skid-steer` still parses
and does nothing.

**Revisit if:** the car planner fails in tight spots that the skid-steer
planner handles, or time-to-grasp differs a lot between the two (E-7).

---

## D-023 Occlusion in viewpoint selection: voxel map built during search ✅ (decided and implemented 2026-12-03)

**Context (before D-023):** `occluded()` in `wimp/NBV_Selection.py` was a
stub ("nothing is ever blocked"). The voxel map code existed but no search
pipeline built or used it. The proposal's method A promises viewpoint selection from a voxel map
(free / occupied / unknown).

| Option | Pros | Cons |
|---|---|---|
| **Voxel map built from depth at each viewpoint; ray-cast camera → cell through it** | Delivers the proposal's method A; no privileged map in search; enables a voxel-based "explored" metric | Most work; occlusion must be recomputed as the map grows |
| Ray-cast against the known scene geometry | Simple, exact, cached once | Privileged map; proposal's voxel-map viewpoint selection not delivered |
| Rendered depth image per candidate viewpoint | Matches the detector exactly | Thousands of renders; still uses the true scene |

**Decision (Jhanny):** build and update the voxel map from the search
camera's depth at every visited viewpoint, in both methods, and use it for
occlusion when scoring viewpoints. Base and arm planning stay on the known
map for now, as a stated simplification (OPEN-1). Implemented by its own
step after the test suite exists, so the voxel code is covered by tests
first.

**Unknown voxels (Jhanny, 2026-12-03):** expected visibility for planning,
observed visibility for the update. When scoring views, each unknown voxel
on the ray lets it through with some probability (exploration is rewarded);
occupied voxels block. After a miss, only cells the actual depth image
reached count as looked at, so a cell hidden behind furniture is never
crossed off. Rejected: unknown always blocks (every view looks useless at
the start) and unknown always free (a miss can cross off hidden cells).

**Revisit if:** recomputing occlusion makes search too slow, or the map's
resolution makes thin furniture look see-through.

**Implementation (2026-12-03).** Code: `wimp/search_voxel_map.py` (new),
`wimp/NBV_Selection.py`, `wimp/perception/zed_detector.py` (`look()`),
`wimp/visual_fetch.py`, `wimp/audio_visual_fetch.py`. Tests:
`tests/test_search_voxel_map.py`, `tests/test_search_pipelines.py`,
`tests/test_nbv_selection.py`.

- **Map update (both methods).** At every visited viewpoint the pipeline
  renders the D-016 search camera once (`detector.look()`: red-pixel count,
  depth image, camera pose, robot body poses) and calls
  `SearchVoxelMap.integrate_view()`. Depth pixels become world points; points
  inside the robot's own collision geometry are dropped (the camera sees the
  arm and base); the team's `VoxelMap.integrate_rays` carves free voxels
  along each camera → point ray and marks the endpoint voxel occupied
  (occupied wins over free, as before). A dense unknown / free / occupied
  grid over the room is kept in sync for fast ray marching.
- **Planning, expected visibility.** `P[v, c] = (frustum × range falloff ×
  MAX_DETECT × SMOKE, the unchanged D-020 model; since D-024 the calibrated
  range model of the trial's blur condition, no SMOKE) × T(v, c)`, where `T = 0` if
  an occupied voxel lies on the ray from the camera to the point just above
  cell `c`, otherwise `UNKNOWN_PASS_PROB ^ (unknown ray length / voxel
  size)`; free voxels pass. The map-independent part is still cached on
  disk; `T` is computed online. Because `T ≤ 1`, the cached score
  `P0 @ b / time` is an upper bound, so `select_next_viewpoint` evaluates
  views in decreasing-bound order and stops once the best exact score beats
  the next bound. This gives the exact argmax while ray-casting only a few
  views per step (measured over 10 steps: 1–97 of the 2,334 views, 0.06–1.5 s;
  0.13–0.25 s per step on average in the fetch runs), instead of all 2,334
  (about 20 s per step).
- **Belief update after a miss, observed visibility.** `p_seen(c) =
  (frustum × range falloff × MAX_DETECT × SMOKE at the pose actually
  reached) × [the rendered depth reached c]` (same D-024 model as planning). "Reached" means `c` projects
  into the rendered image and the depth at its pixel is at least the cell's
  depth minus `OBSERVED_DEPTH_TOL`. *Since D-031:* at **any** pixel of the
  3 × 3 window around its projection (`OBSERVED_WINDOW_PX`), so a single
  smoke dropout no longer makes a cell "not looked at"; the D-030 count
  update uses the same test. Then `b ← b (1 − p_seen)`, normalised.
  A cell hidden behind furniture gets `p_seen = 0`, so a miss never lowers
  its belief (unit-tested).
- **Method B** keeps its audio update unchanged (TDOA likelihood at the
  start of each step). **Method A** imports no audio code (tested).
- **NBV cache is versioned.** `outputs/nbv_cache.npz` stores a hash of the
  NBV model code, the planning-scene code and the scene/model files. A
  cache without that key, or with another one, is rebuilt (about 10 s), not
  used.
- **Bugs fixed on the way:** `VoxelMap.integrate_rays` dropped every free
  voxel that shared *any* index with the camera or endpoint voxel (`np.all`
  where `np.any` was meant), so axis-aligned rays carved almost nothing;
  `voxel_map_generation.build()` was missing the renderer name and could not
  self-mask the iiwa's mesh links (now bounded by their convex hull's box).

**Provisional choices made while implementing (need team confirmation).**
The first five are named constants at the top of
`wimp/search_voxel_map.py`; the last two are in `integrate_view()` /
`cells_reached_by_depth()`.

| Choice | Value now | Why | Alternatives |
|---|---|---|---|
| `UNKNOWN_PASS_PROB` | 0.98 per 0.1 m of unknown ray (mean free path ≈ 5 m) | In a furnished room a ray through unseen space usually travels metres before it hits something; 5 m is also the camera range. Unknown space costs a cell at 2 m about ⅓ of its value, at 4 m about ½, so seen-free space is preferred but unexplored areas stay attractive | 0.9 (strongly prefer known-free space); 1.0 (unknown = free, optimistic); estimate it online from how often rays through unknown space got through |
| `SEARCH_VOXEL_SIZE` | 0.10 m | Same spacing as the belief cells (D-019); 0.2–0.4 s per map update | 0.05 m (thin furniture more exact, ~2× slower rays, 8× memory); 0.20 m (faster, furniture edges inflated) |
| `RAY_TARGET_LIFT` | rays aim one voxel (0.1 m) above the cell | The cell's own support (floor, table top) is occupied in the map, so a ray ending at the cell would always be blocked | stop the ray one voxel early; ignore the target's own voxel |
| `OBSERVED_DEPTH_TOL` | 0.10 m | Depth change across one pixel on a floor seen at a grazing angle (~8 cm at 4 m) plus the 1.5 cm phone | range-dependent tolerance; require a fraction of the phone footprint's pixels to be reached |
| `OBSERVED_WINDOW_PX` (D-031) | 3: a cell is reached if any pixel of the 3 × 3 window around its projection reached it | Smoke drops each depth return independently (D-029); all 9 must drop out to lose the cell (smoke 0.9, 1.5 m: 26 % → 93 % of cells reached) | 5 × 5 (more robust, 2 px of edge leakage); 1 (D-023's single pixel) |
| `SEARCH_MIN_HITS` | 1 return makes a voxel occupied | Rendered depth is noise-free and most voxels are seen once or twice per search; with 2, furniture seen once would look see-through | 2 (VoxelMap's default, robust to blur outliers) |
| Self-masking | drop depth points inside the robot's collision geometry (mesh links → convex-hull box, conservative) | Without it the robot's own arm occludes part of every view | crop a fixed image region; render a robot-free depth image. *D-031:* the cameras no longer render the WSG gripper and the wrist-camera box at all (near-clip fix, K-5); arm and base are still rendered and self-masked |
| Beyond-range pixels (`inf`) | not carved as free; count as "reached" | No return means no evidence of free space; the planning model's range is the same 5 m | carve free space up to the 5 m range |

**Measured (2026-12-03, phone at (2.85, −0.3), yaw 20°, default steps,
car planner, 1500 s timeout per trial, 3 trials in parallel in Docker on
Jhanny's Intel Mac; wall times are rough because other runs shared the
machine).**

| | Before D-023 | After D-023 |
|---|---|---|
| Vision-only, 10 seeds: detected | 0 / 10 (all 30 views used) | **10 / 10** (22–24 views) |
| Vision-only: success (lift) | 0 / 10 | 3 / 10 (time-to-grasp 84.5, 90.7, 114.5 s) |
| Vision-only: wall time per trial | 15–18 s (search only, then gave up) | 59–121 s for the 7 that finished; 3 hit the 1500 s timeout |
| Audio-visual, 5 seeds: detected | 3 / 5 | **5 / 5** (5–11 views, mean 7.4) |
| Audio-visual: success (lift) | 2 / 5 (43.4, 53.8 s; mean 48.6 s) | 4 / 5 (46.3, 65.6, 71.7, 84.3 s; mean 67.0 s) |
| Audio-visual: wall time per trial | 34–52 s for 3; 2 hit the timeout | 60–89 s for 4; 1 hit the timeout |
| D-023 cost per trial (map updates + view selection) | none | vision-only 4.9–10.0 s + 2.8–5.9 s; audio-visual 2.0–2.9 s + 0.8–3.9 s |

Every remaining failure happens **after** the phone is detected, in parts
D-023 does not touch. Three vision-only runs and one audio-visual run hang in
Phase 2 car-planner inspection or parking planning (K-3). Four vision-only
runs detect at a pose with yaw −14.37 rad (unwrapped) and then miss the
grasp by about 1 m (likely K-2: the yaw jump into the parking pose).
Before D-023, the two audio-visual timeouts were in the search phase
(`step_toward`). The vision-only search is deterministic apart from each
seed's red-pixel threshold, so the 10 vision-only seeds follow the same
path; this is 10 trials of one search, not 10 independent searches.
Logs: the agent's scratchpad (`logs_before/`, `logs_after/`), not
committed.

Slow canaries (`tests/test_end_to_end.py`) after D-023: `audio_visual` and
`visual_skid_steer` pass. `visual` (seed 27) hangs in Phase 2 (K-3).
`audio_visual_other_pose` (seed 1, phone at (2.7, 0.2)) runs out of its 15
steps: it sees the phone with 49–56 red pixels against a 58 px threshold
from about 2.4 m and never gets closer. The detection model says
P = 0.87–0.95 at that range (D-020 range falloff), but the red-pixel
detector needs to be closer. On the last step, expected transmission
turned a near tie (chance 0.862 for turning in place vs. 0.861 for
driving 0.5 m closer, after unknown voxels on that ray) into a turn in
place. Without occlusion the closer view would have won. Before D-023
this run saw the phone with 85 px from (2.0, −1.5).
*Update 2026-12-03 (D-028, K-2/K-3 fixes):* all four canaries and the car
inspection probe pass (`--runslow -m slow`: 5 passed); with skid-steer,
`audio_visual_other_pose` detects in 5 views. The 2.4 m range gap itself
is unchanged (D-024).
*Update 2026-12-04 (D-024):* the measured clear-air hit rate at 2 m is
0.69, not the 0.95 the model assumed; the calibrated model gives 0.66 at
the first partial sighting's 2.02 m. Details, and what partial sightings
still do to the belief, under D-024.

**Known gaps found while implementing:**
- The planning frustum is 90° wide (D-020), the rendered image only about
  75°. Cells near the frustum's sides are never reached by the image, so
  they keep their belief and keep attracting views (visited views are
  banned, so this costs extra views, not loops). Not changed here, to keep
  D-020's model; candidate fix: use the camera's real field of view.
  *Measured (D-024):* 75.2° from the intrinsics; a phone is still counted
  up to 40.5° off-axis (77.5° in total with its half-width).
- Cells the search camera can never see (e.g. floor under furniture) now
  keep their belief, while before they were crossed off by misses. Search
  can spend views on them until the step limit.
- With depth blur (the smoke proxy, E-9), blurred depth at object edges can
  add occupied voxels in free space. That makes the planner more cautious,
  never over-confident. *Measured (D-024):* the effect is large (at σ 1.5,
  36 % of in-range planning rays blocked that the clear map leaves open)
  and comes mostly from the robot's own arm in the image, not from scene
  edges; details and options under D-024.

## D-024 Smoke in the planner: detection range calibrated per blur level ✅ (decided 2026-12-03, implemented 2026-12-04)

**Context:** `SMOKE` in `NBV_Selection.py` was fixed at 1.0 and not linked to
the blur used as the smoke proxy (E-9).

| Option | Pros | Cons |
|---|---|---|
| **Shorten the full/zero-detection ranges per blur level, fitted to measured detector hit rate vs. distance** | Smoke hurts distant (few-pixel) detections most, so this changes which views are chosen; backed by our own measurements and a plot | Needs a calibration run per blur level |
| Uniform multiplier per blur level (current `SMOKE` form) | Trivial | Scaling every score by the same factor never changes the best view; it only changes how much a miss lowers the belief |
| Planner stays smoke-blind | Robot doesn't need to know smoke level | Planner over-trusts misses; gap stays open |

**Decision (Jhanny):** calibrate. For each blur condition, measure the
red-pixel detector's hit rate against distance, and fit the planner's
detection-range parameters to it. Save the calibration data and plot.
Assumes the robot knows the smoke level of the trial.

**Revisit if:** detection also depends strongly on angle or on furniture
colour; then fit a richer model. (Measured below: it does, moderately, at
2–2.5 m; the pooled fit is kept for now.)

**Implementation (2026-12-04).** Code: `wimp/calibrate_detection.py` (new),
`wimp/NBV_Selection.py` (`DetectionModel`, `detection_model()`,
`blur_condition_key()`; `SMOKE`, `FULL_RANGE`, `ZERO_RANGE` removed),
`wimp/visual_fetch.py`, `wimp/audio_visual_fetch.py`,
`wimp/perception/zed_detector.py` (`set_phone_pose()`, `render()` for the
calibration), `wimp/adding_noise/run_trials.py` (default sigmas and kernel
as named constants, so the calibration covers exactly run_trials'
conditions). Data: `data/calibration/detection_counts.csv` (raw red-pixel
counts), `data/calibration/detection_range.json` (fitted parameters; what
the planner loads), `data/calibration/detection_range.png` (plot). Tests:
`tests/test_detection_calibration.py` (new), plus updates in
`tests/test_nbv_selection.py`, `tests/test_search_pipelines.py`,
`tests/test_search_voxel_map.py`.

- **Measurement** (`python -m wimp.calibrate_detection`, about 5 min in
  Docker). Phone locations are drawn from the planner's own surface cells:
  4 on the floor and 4 on furniture tops (in this room: TV shelf, two
  couch-seat spots, coffee table). Nothing about the room is hard-coded, so
  it re-runs unchanged on D-027 layouts. Per location: 15 camera-to-phone
  distances (0.6–5 m) × 5 image bearings (−30° to +30°) × 4 phone yaws
  relative to the line of sight (0/45/90/135°). The robot is placed so the
  search camera (D-016) sees the phone at exactly that distance and bearing;
  up to 24 approach directions are tried until the base is collision-free
  (arm stowed, same checker as the planners), the whole phone is inside the
  image, and every phone pixel has a clear line of sight (exact ray/box test
  against the rendered depth, so furniture or the robot's own gripper in
  front of the phone rejects the pose). 1,657 poses were accepted (812
  floor, 845 furniture). The rest are impossible (a floor phone closer than
  about 1.25 m is below the image) or occluded; the JSON counts them.
  *Re-run 2026-12-04 (D-031, near-clip fix K-5):* 1,699 poses (844 floor,
  855 furniture). The 42 new ones (all 32 floor poses at 1.5 m, 10
  furniture poses at 0.75 m) had been rejected as "occluded" by the WSG
  finger back faces that the depth image showed at 0.10–0.14 m in front of
  the camera. Hit-rate bins beyond 1.5 m are identical, at 1.5 m +0.002 to
  +0.02; the range fits changed by at most 0.01 m (smoke 0.6: 0.93 / 1.83 m,
  smoke 0.9: 0.88 / 1.61 m); the numbers below are the original ones. Each
  pose is rendered once, every run_trials blur condition (clear;
  colour / depth / both × σ 0.5 / 1 / 1.5, kernel 5) is applied to that
  image exactly as the detector does, and the red pixels are counted. 200
  phone-hidden views have 0 red pixels under every condition: no false
  positives in this room.
- **Fit.** The per-run threshold T is uniform on 20–100 px (D-016), so the
  hit rate of a pose with n red pixels is P(T ≤ n) (marginalised over T;
  provisional, below). D-020's piecewise-linear form is kept and fitted by
  least squares over all samples. The free fit's plateau is 1.0; the
  planner caps it at `MAX_DETECT` = 0.95 (a miss never zeroes a cell) and
  the two ranges are refitted at that cap.

  | Blur condition (run_trials) | full range | zero range | max | RMSE vs. 0.25 m bins | worst bin | linear form OK |
  |---|---|---|---|---|---|---|
  | clear; depth σ 0.5 / 1 / 1.5 | 1.57 m | 3.06 m | 0.95 | 0.042 | 0.07 at 3 m | yes |
  | colour or both, σ 0.5 | 1.59 m | 3.08 m | 0.95 | 0.040 | 0.07 at 3 m | yes |
  | colour or both, σ 1 | 1.75 m | 3.30 m | 0.95 | 0.041 | 0.10 at 3.5 m | yes |
  | colour or both, σ 1.5 | 1.79 m | 3.36 m | 0.95 | 0.042 | 0.11 at 3.5 m | **no** (tail) |
  | *old D-020 model, every condition* | *2.0 m* | *5.0 m* | *0.95* | | *0.53 at 2.75 m* | |

  Plot: `data/calibration/detection_range.png`. Measured clear-air hit rate
  (all samples): 1.0 up to 1.5 m, 0.88 at 1.75 m, 0.69 at 2 m, 0.46 at
  2.25 m, 0.30 at 2.5 m, 0.11 at 3 m, 0.02 at 3.5 m, 0 from 4 m. The old
  model said 0.95 up to 2 m and 0.63 at 3 m, so it over-trusted every look
  beyond about 1.6 m.
- **Fit quality.** Clear air is within 0.075 of every bin. At σ 1.5 colour
  blur the measured tail is convex (0.11 at 3.5 m, 0.04 at 4 m, where the
  line is already 0), so the worst bin is 0.11 and the JSON flags
  `linear_form_ok: false` (limit 0.10). The per-sample RMSE (0.131) is barely
  above that of the best possible function of distance alone (0.124): the
  remaining scatter comes from surface and viewing angle, not from the
  linear shape. If the tail matters, a richer form (**proposed, not
  implemented**): model the count itself, n(d) ≈ n₀ (d₀/d)^2.4 with
  log-normal scatter per condition (the measured log-log slope is −2.4),
  and P = P(T ≤ n); or a logistic in d. Both can be fitted from the CSV
  that is already saved.
- **Findings.**
  1. **With this smoke proxy, blur makes the detector see farther.**
     Gaussian colour blur spreads the saturated red phone into neighbouring
     pixels that still pass the red-dominance mask, so the count rises
     (median ×1.22 at σ 1, ×1.27 at σ 1.5; higher in about 90 % of
     samples) and the fitted range grows by 0.2–0.3 m. Only far, faint
     phones lose pixels (all of them in 2 % of samples at σ 1.5). Depth
     blur does not touch the colour image (its fit equals clear air). So
     "more blur" never shortens the planner's range here. The requested
     test "more blur never extends the range" is kept as a strict xfail
     that documents this (`test_more_blur_never_extends_detection_range`).
     This is a property of the E-9 proxy, not of real smoke (see E-9).
  2. **Surface and angle matter at 2–2.5 m.** On furniture tops (seen more
     obliquely from the 0.9 m camera, against brown upholstery) the hit
     rate at 2 m is 0.50 vs. 0.89 on the floor; end-on phones (90°) 0.58
     vs. 0.74 broadside. The pooled fit sits between them.
  3. **Below ~1.25 m every sample passes every threshold** (≥ 100 px);
     below 1.5 m every sample has ≥ 60 px. The count falls as about
     d^−2.4.
- **Planner.** `detection_model(blur_config)` returns the trial's entry
  (key `none` or `<mode>_s<σ>_k<kernel>`); each fetch script prints it
  (`Detection model (D-024, blur ...)`) and passes it to
  `load_or_build_nbv` and `observed_visibility`, so expected visibility for
  planning and the miss update use the same model. The robot is assumed to
  know its trial's smoke level (the decision). The NBV cache now stores
  camera-to-cell distances (format 3) and the probabilities are computed
  from them at every load with the given model, so a cache can never hold
  another condition's or an old calibration's parameters. A calibration
  made for another camera, red mask or threshold range, or a blur condition
  with no entry, stops the run with "re-run `python -m
  wimp.calibrate_detection`".

**Provisional choices made while implementing (need team confirmation).**

| Choice | Now | Why | Alternatives |
|---|---|---|---|
| Threshold in the model | hit rate marginalised over the per-run threshold | One model per blur condition; the threshold is a per-run detector setting (D-016) that the planner does not otherwise see | The run's own threshold: the JSON already stores fits per threshold (clear air, full / zero: T = 20: 2.94 / 4.11 m; 40: 2.13 / 3.03; 60: 1.81 / 2.60; 80: 1.67 / 2.30; 100: 1.45 / 2.14). More accurate per run, but it lets the planner use detector internals |
| `max_detect` | fitted plateau (1.0) capped at 0.95 | Keeps D-020's "a miss never zeroes a cell" | 1.0 as measured; lower, as a hedge against model error |
| Surfaces | floor and furniture pooled in one fit | The form D-024 asked for; one parameter set per condition | Fit per surface (the planner knows each cell's height), or a model in distance and elevation angle |
| Blur condition not calibrated | error | Never plan silently with the wrong range | Interpolate in σ; fall back to clear air |
| Monotonicity | none; the fit follows the data | The measurement says blur extends the range with this proxy | Cap every blurred condition at the clear-air values, so the planner never assumes smoke helps |

**Partial sightings (red pixels, but fewer than the run's threshold):
measured; behaviour unchanged (team to decide).**

Evidence:
- *Calibration.* In clear air every unoccluded sample still had red pixels
  out to 5 m (at least 2), and the 200 phone-hidden views had none under any
  condition: in this room any red pixel is almost certainly the phone. The
  count falls as about d^−2.4 (median 142 px at 1.5 m, 75 at 2 m, 39 at
  2.5 m, 30 at 3 m, 15 at 4 m).
- *The miss update ignores the count.* A look with 0 < n < T counts as a
  miss and multiplies the belief of every cell it reached by (1 − P). At the
  D-023 stall's first partial sighting (56 px against 58, 2.02 m from the
  phone; 56 px is a typical count at 2 m, 10th percentile), P for the
  phone's cell was 0.94 with the old model (belief × 0.06) and is 0.66
  with the calibrated one (× 0.34). Over that run's seven partial looks
  (18–56 px at 2.0–3.1 m) the product is about 4 × 10⁻⁶ with the old model
  and 0.03 with the calibrated one (before normalisation). So the
  calibrated range removes most of the over-trust, but a partial sighting
  still counts as evidence *against* the phone being there.
- *Batches below.* Partial sightings are common (before: 10 of 22 runs,
  after: 13 of 22) and are usually followed by a detection 1–4 looks
  later. The one failure (before, vision-only both σ 1.5, seed 0) had its
  only partial sighting (87 px against 88, about 1.9 m) on its 27th look
  and then ran out of steps.

Options (not implemented; team to decide):
- (a) **Approach on any red:** when 0 < n < T, locate the red pixels with
  depth (`red_points_world` already does this) and go to a view at most
  1.25 m from them, where every calibration sample passed every threshold.
  Small and easy to explain; relies on there being no other red objects
  (true here; the calibration's background check re-tests it per layout).
- (b) **Count-aware belief update:** replace the binary miss by the
  likelihood of the observed count: p(n | phone at c) from the calibration CSV
  (log-normal around the d^−2.4 curve at c's distance) against p(n | phone not
  in view) (≈ 0 for n > 0, from the background check, plus an explicit
  false-positive rate). A partial sighting then raises the belief of the cells
  that explain it. Principled Bayes and uses data we already have; more work,
  and over-confident if the false-positive rate is set too low.
- (c) **Keep as is** and first count, in the E-9 batch, how often a failure
  follows a partial sighting.

Suggested: (a) if partial sightings cause failures in E-9; (b) as the
principled sensor model for the report (E-17).

**Field of view (E-13): measured, not changed.** The rendered image is
75.2° wide (intrinsics: 320 px, 60° vertical), the planning frustum 90°.
Sweeping a broadside phone at 1.5 m across the image, the count halves at
38.75° bearing and the last red pixel is at 40.5°: 77.5° in total, i.e.
75.2° plus the phone's own half-width. (D-031 re-calibration, gripper not
rendered: 39.0° and 40.75°, 78.0° in total.) Cells between about 38° and 45°
off-axis are therefore scored as visible but never reached by the image.

**Depth blur and the voxel map (the D-023 worry): measured, not changed.**
Method: the 34 look poses of two before-batch runs (vision-only and
audio-visual, seed 0, clear air) are rendered again, and voxel maps are
built from the clear and from the depth-blurred images (clear map: 17,998
occupied voxels). Planning effect: rays from 150 random candidate
viewpoints to every cell in their frustum with p_range > 0 (71,864 rays
open in the clear map).

| Depth blur | Occupied where the clear map is free | ... and not next to any clear occupied voxel | Planning rays newly blocked | Mean change in expected transmission | Cells reached by a look (miss update): lost / gained |
|---|---|---|---|---|---|
| σ 0.5 | 1,038 | 349 | 11,334 (16 %) | −0.11 | 287 / 17 of 51,982 |
| σ 1 | 3,048 | 1,743 | 22,231 (31 %) | −0.22 | 1,076 / 137 |
| σ 1.5 | 3,959 | 2,289 | 25,890 (36 %) | −0.26 | 1,698 / 229 |

Where they come from: the stowed arm and gripper fill about 6 % of every
search image (4,700 of 76,800 pixels) at 0.3–0.6 m. *(D-031 correction:
these 4,720 px are the WSG finger back faces seen through the near clip,
at 0.10–0.14 m, which the colour image never showed; K-5. The cameras no
longer render the gripper, so this source is gone. Not re-measured; E-9 is
a side experiment.)* Blur mixes their depth
with the background metres behind, which puts points in mid-air in front of
the robot. Those points are outside the robot's collision geometry, so
D-023's self-mask keeps them, and with `SEARCH_MIN_HITS` = 1 each one makes a
voxel occupied. 69–82 % of the pixels whose depth changes by more than
10 cm are within 2 px of the robot. Dropping those pixels (σ 1.5) cuts the
phantom voxels from 3,959 to 1,487 and the newly blocked rays from 25,890
to 5,265 (7 %). So most of the planning effect is the robot's own arm, not
smoke on the scene. For the miss update, blurred depth reaches slightly
fewer cells (more cautious), and a few more (where blur pushes depth
behind an edge: a little over-confident, 0.4 % of reached cells at σ 1.5).
**Not an implementation bug** in the narrow sense: blur and the self-mask
each do what was decided; their combination is the problem. Not changed.

Options (team; they are D-023's own listed self-masking alternatives):
- (a) drop pixels within the blur kernel's radius of robot pixels before
  building the map (what the measurement did; small change);
- (b) remove the robot in image space before blurring (render a robot-free
  depth image or a label image);
- (c) `SEARCH_MIN_HITS` = 2, which also filters scene-edge mixed pixels but
  makes furniture seen once look see-through (D-023's reason for 1).

Suggested: (a). Until then, E-9's depth and both conditions measure mostly
this artefact on the planner side.

**Before / after** (phone at (2.85, −0.3), yaw 20°; 5 seeds per row;
default steps; skid-steer default; 4 runs in parallel in Docker; before =
`d0b4e1e`, after = this change; time-to-grasp is the mean over successes):

| | Before (`d0b4e1e`) | After (D-024) |
|---|---|---|
| Vision-only, clear: detected / success | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 |
| mean time-to-grasp | 86.1 s | 83.7 s |
| views (seeds 0–4) | 24.4 (26, 22, 26, 26, 22) | 23.8 (25, 22, 25, 25, 22) |
| wall time per trial | 67–68 s | 56–85 s |
| Vision-only, both σ 1.5: detected / success | 4 / 5, 4 / 5 | **5 / 5, 5 / 5** |
| mean time-to-grasp | 89.2 s | 88.6 s |
| views | 27.4 (29 = the failure, then 27 × 4) | 23.0 (23 × 5) |
| wall time per trial | 117–125 s (the failure: 25 s, search only) | 69–88 s |
| Audio-visual, clear: detected / success | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 |
| mean time-to-grasp | 60.0 s | 59.2 s |
| views | 7.4 (8, 5, 5, 10, 9) | 7.4 (5, 5, 11, 10, 6) |
| wall time per trial | 46–60 s | 56–81 s |
| Audio-visual, both σ 1.5: detected / success | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 |
| mean time-to-grasp | 58.2 s | 59.8 s |
| views | 6.8 (6, 7, 4, 8, 9) | 6.6 (6, 7, 6, 9, 5) |
| wall time per trial | 81–118 s | 40–60 s |

Wall times mostly reflect which runs shared the machine; D-024 adds no
per-step cost (the probabilities are computed once per run from the cached
distances, about 0.3 s). The vision-only search is deterministic apart from
each seed's threshold, so each vision-only row is one search path with five
thresholds (as in D-023). Five seeds at one phone pose: this shows no
regression and the σ 1.5 vision-only failure gone; it is not a comparison of
the methods. All runs printed `BASE_MOTION ... "ok": true`.

**Stall case** (audio-visual seed 1, phone (2.7, 0.2), yaw 135°, threshold
58 px; the D-023 canary that saw the phone with 49–56 px from about 2 m and
never got closer):
- At the D-023 commit (car planner default) it stalled: 15 looks, 7 partial
  sightings (18–56 px), not detected.
- Same commit with only D-024 added (calibrated model, new cache): detected
  on look 8 (108 px from (2.0, −1.5)), lifted, time-to-grasp 89.4 s. The
  new range changes the view choice from the second look on, so this run
  never reaches the stall poses: the stall is gone for this seed, but this
  does not show that partial sightings are now handled.
- Current code, before → after: `--car` 9 looks, 89.6 s → 6 looks, 50.3 s;
  skid-steer 5 looks, 61.1 s → 5 looks, 59.1 s. Before, the car run saw
  56 px from the stall pose (2.5, −2.0) and detected from (2.5, −1.5) next;
  after, it saw 29 px from (1.5, −2.0) and detected (85 px) from (2.0, −1.5)
  next.

No run stalls after D-024. The mechanism (a partial sighting counts as a
miss) is still there, about five times weaker; see the options above.
Logs: the agent's scratchpad (`before/`, `after/`, `d023_stall.log`,
`d023_d024_stall.log`), not committed.

## D-025 "Fraction of room explored before detection" metric ✅ (decided 2026-12-03, implemented 2026-12-04)

| Option | Pros | Cons |
|---|---|---|
| **Share of belief surface cells covered by some visited view (in view, not occluded, within range) before detection** | Matches what the search reasons about (D-019); cheap | Counts surfaces, not room volume |
| Share of room voxels no longer unknown | Literal proposal wording | Depends on voxel resolution; includes space the phone cannot be in |
| Share of prior belief mass covered | Shows "searched where likely" | Favours audio-guided search by construction |

**Decision (Jhanny):** headline = surface cells covered. Also log, for every
trial: belief-weighted coverage, a per-viewpoint coverage curve, and the
voxel known-fraction (once D-023 is in). More data now, trimmed for the
presentation later.

**Implementation (agent 5, 2026-12-04; `wimp/trial_log.py`, evaluation
only: nothing here feeds back into the search).** N = the D-019 surface
cells in the NBV cache (10,415 cells in the reference room: every cell
inside some candidate view's frustum within camera range; each D-027
random layout has its own N, e.g. 10,572 for seed 1). Looks j = 1..L; k = the detecting look
(k = L + 1 if never detected).

- Look j **observes** cell c if c is in the planning frustum at the pose
  actually reached (90° × 60°, 0.3–5 m, `frustum_range_matrix`) and the
  rendered depth image reached it (the D-023 test with the D-031 3 × 3
  pixel window, `cells_reached_by_depth`; smoke dropouts never count).
  Same test as the belief update uses.
- Look j **covers** c if it observes c and the trial's calibrated detection
  probability at that distance is ≥ 0.5 (`COVERAGE_MIN_P`; D-024 model of
  the trial's smoke level, i.e. c is within the model's 50 % distance:
  2.27 / 1.88 / 1.36 / 1.23 m at smoke 0 / 0.3 / 0.6 / 0.9).
  *Provisional, needs team confirmation.* Alternatives: any p > 0 (only
  "in view and not occluded"; then the range does not depend on smoke), a
  different threshold, or only the soft version below.
- **`coverage_before_detection`** (headline) = |cells covered by looks
  1..k−1| / N (0 if the first look detects). `coverage_at_detection` also
  counts look k.
- **`coverage_belief_weighted`** = Σ b0(c) over the same covered cells, with
  b0 the belief the method used to choose its first view (uniform for
  vision-only; after the first audio update for audio-visual).
  *Provisional.* Alternative: weight by each look's own belief before the
  look (rewards looking where the method believed, at every step).
- **`coverage_soft`** = (1/N) Σ_c [1 − Π_{j<k} (1 − p_j(c)·o_j(c))]: the
  expected share of cells where a phone would have been detected by the
  looks so far (p_j calibrated detection probability, o_j observed flag).
  No threshold.
- **`voxel_known_fraction`** = share of the room-interior voxels (x, y in
  [−5, 5], z in [0, 2.5] m, 0.1 m voxels; `SearchVoxelMap.room_counts`)
  that are free or occupied after looks 1..k−1. Voxels inside furniture
  and above the camera's reach stay unknown, so 1.0 is not reachable.
  *Provisional* (bounds). Alternative: only voxels below 1.2 m, or a
  reachable-space denominator.
- Per look (raw log): the same four quantities after that look, so the
  coverage curve can be plotted; the `.npz` keeps the belief before every
  look and the observed cells and distances, so any other definition can
  be recomputed without re-running.

Pilot numbers: see D-032 ("Pilot", reference room, and "Verification (V5)", random rooms).

**Verification (V5, 2026-12-04).** The definitions above are what the
code computes. Checked by an independent script on every raw log of a
24-run batch (current defaults, random rooms) and two extra runs: from the
`.npz`, every observed cell is inside the planning frustum at the logged
look pose at the logged distance; `n_observed`, the per-look coverage,
belief-weighted and soft coverage, the belief mass at the phone cell and
the four headline metrics (looks 1..k−1) all match a recomputation with
the trial's calibrated model; for the six smoke-0 runs, re-rendering each
look at its logged pose with a fresh detector gives the same observed
cells and red-pixel counts. One defect fixed: the `.npz` stored the
distances as float16 (2 mm steps at 2 m), so recomputing from the file
flipped cells at the 50 % distance (1 of 10,415 cells in a real run);
now float32, tested at ±0.1 mm around the threshold
(`test_arrays_reproduce_coverage_at_the_threshold_exactly`). Text fix: the
smoke-0 50 % distance is 2.27 m (2.273), not 2.28.

## D-026 Trial success requires no collision over the whole run ✅ (decided 2026-12-03, implemented 2026-12-04)

**Context:** success is currently "lifted ≥ 10 cm and phone within 3 cm of
the pads"; collisions are not checked. The proposal says "without
collision".

| Option | Pros | Cons |
|---|---|---|
| **Any simulated robot–environment contact from start to lift fails the trial** (gripper–phone excluded) | Strictest reading of the proposal; nothing hidden | Contact physics may report brief grazes |
| Only approach, grasp and lift phases count | Literal "lift without collision" | Hides navigation collisions |
| Kinematic check with the planner's collision checker | Independent of contact physics | Misses anything the planner doesn't model |

**Decision (Jhanny):** whole run. Log `collision_free`, the first colliding
body pair and the phase as their own fields. Keep the old lift-only result
as a separate field, so both success rates can be reported.

**Implementation (agent 5, 2026-12-04; `wimp/sim.py` `ContactMonitor`,
`wimp/fetch_trial.py` `simulate_and_score`).**

- **Method:** the whole executed timeline (search motion, approach,
  inspection, parking, grasp, lift) is simulated once from t = 0 in the
  same Drake MultibodyPlant (1 ms steps). A small LeafSystem reads the
  plant's contact results at every plant step (point-pair and hydroelastic
  contacts) and maps each contact to its two bodies' model instances:
  *robot* (mobile_base, iiwa, zed camera), *gripper* (wsg), *phone*, or
  *env* (room, walls, furniture: everything else).
- **Rules (`classify_contact`):** robot or gripper vs env → collision;
  robot (non-gripper) vs phone → collision; gripper vs phone → allowed
  ("grasp") only in the grasp and lift phases, a collision before that (a
  bump while driving or inspecting); phone vs env (phone on its table) →
  ignored (no robot body); robot vs robot → logged as self-contact, not a
  collision. Any contact counts, however brief or light.
  *Provisional, needs team confirmation:* (a) the "grasp" phase starts when
  the base is parked (pre-grasp descent included); alternative: only from
  gripper closing. (b) No force or duration threshold; alternative: ignore
  contacts below ~1 N or shorter than ~10 ms if the pilot shows physics
  grazes. (c) Self-contacts are not failures.
- **Phases:** search (0 → end of search motion), approach (→ inspection
  pose), inspect (wrist-camera look), park (→ parked), grasp (→ lift
  start), lift (→ end), from the executed timeline (`FetchTimeline.phases`).
- **Fields:** `success` = lifted ≥ 10 cm AND within 3 cm of the pads AND
  `collision_free`; `success_lift_only` = the old criterion;
  `first_collision_pair` / `_phase` / `_time_s`, `collision_pairs`,
  `collision_steps`, `self_contact_steps`, `gripper_phone_contact`,
  `phone_moved_before_grasp_cm`; every pair (class, phase, first/last time,
  steps, max depth, max force) in the raw log, and printed as
  `CONTACTS (D-026)` / `contact ...` lines.
- **Agent 3's concern fixed:** `visual_fetch` used to simulate to the
  parking time and then put the phone back at its settled pose, which
  would hide a bump (the audio-visual script never did). Both now simulate
  the phone untouched from start to end.
- Tests: forced base-into-coffee-table contact is flagged; the phone
  resting on the table is ignored; the classification table
  (`tests/test_trial_logging.py`).

**Verification (V5, 2026-12-04).** Behaviour checked with real
simulations:
- *Dense enough:* the monitor sees every simulated state (3,001 samples
  for 3 s, 45,693 for a 45.69 s run = one per 1 ms plant step plus t = 0).
  A chassis corner swept 2 mm into the west wall by a spin in place is
  caught (3 ms of contact, 3 steps, 0.1 mm deep); the same spin 1 cm
  farther away gives no contact (`test_contact_monitor_catches_a_few_millisecond_graze`).
- *Whole pipeline:* a real `visual_fetch` run (seed 1, random start) whose
  simulation (not its planner) has one extra loose 0.5 kg box that the base
  clips while driving: `CONTACTS` names `mobile_base::chassis_link vs
  probe_box::box` in the search phase at 6.92 s; the phone is still lifted,
  so `success_lift_only` = true but `success` = false and `failure_stage` =
  `collision`. The same run without the box: collision-free, only the two
  finger–phone pairs (class `grasp`, from 40.5 s, after the gripper starts
  closing at 40.2 s).
- *Normal grasps are not flagged:* 2 extra runs, the slow end-to-end cases
  (now assert `collision_free`, `success_lift_only`, the finger–phone
  contact and one contact sample per plant step) and all 19 simulated runs
  of the 24-run verification pilot (D-032) were collision-free, including
  phones on the floor (the fingertips do not touch the floor).
- *Nothing hides contacts:* the only collision filters are Drake's defaults
  (bodies welded together, parent–child bodies); the base's collision box
  starts 0.12 m above the floor; nothing sets a pose during the
  simulation.
- *Defect fixed:* a pair's `steps` counted contact *points*, not plant
  steps (a box-on-box contact has 2 points per step: 1,520 "steps" for
  760; the real grasp pairs showed 5,202 for a 5,152-step window). Now a
  pair counts once per step, and `max_force_n` is the pair's total force
  at one step. `collision_steps` and every D-026 field were already right.

## D-027 Test environments: procedurally randomized room layouts (decided 2026-12-03)

**Context:** every demo, test and experiment uses one sparse living room
(couch, coffee table, TV shelf + TV, two bookshelves, floor lamp; about half
the room empty), and `run_trials.py` always hides the phone in a small area
on the coffee table. Occlusion, the voxel map and audio guidance have little
to work with, so the comparison mostly measures one hiding spot.

| Option | Pros | Cons |
|---|---|---|
| **Procedurally randomized layouts from a furniture library, plus the current room as a fixed reference; phone on any reachable surface** | Shows the methods generalize; much more varied data; occlusion and audio matter | Most work; needs collision-free furniture placement and reachability checks |
| 2–3 hand-designed layouts | Easy to explain and film | Less variety |
| Enrich the one room | Least work | Results apply to one layout |
| Only spread the phone over all surfaces | Minimal | Occlusion and audio still have little to work with |

**Decision (Jhanny):** randomized layouts per seed, from a library of the
current pieces plus new ones (e.g. armchairs, side tables, dining table and
chairs, kitchen counter, a partition wall with a doorway). Keep the current
room as a fixed reference layout. Sample the phone over all reachable
surfaces. Scene building is Akua's area per the proposal.

**Implementation (agent 6, 2026-12-04).** The batch runner defaults to a
random layout per trial seed. `--layout reference` keeps the original room
and paired coffee-table poses. `--surface any`, `floor` or `furniture`
selects reachable-pose sampling in either mode. Standalone fetch demos
default to the reference room and keep the original `--phone X Y YAW`
override there. Use `--layout random --seed SEED --random-start` to replay
the room, phone and start of a random-layout batch trial from its seed.

- **Furniture and free space.** Three anchors (couch, coffee table,
  bookshelf) and, by default, three items drawn from the remaining
  catalogue (TV shelf, floor lamp, side table, dining table, armchair).
  Cardinal headings and conservative model footprints keep each object
  inside the room. `--furniture-count` sets the total, with model repeats
  after all catalogue types are in use. `--aisle-width` sets the gap
  between furniture footprints (default 1.2 m). The generator reserves
  1.2 m at the walls and space for the legacy fixed start. Narrower aisles
  can limit what the robot can reach, so the placement check still requires
  a navigable route to the inspection and grasp poses. Narrow doorways and
  partitioned rooms are future variants.
- **Physical support and reach.** Choose a horizontal support box first,
  then a continuous position and yaw. The full phone footprint fits on the
  support. Reject placements under furniture, inside geometry, near the
  start, or without clearance above the phone for inspection. The existing
  base planner, wrist-inspection IK, grasp filtering and pre-grasp planning
  must find a route, a feasible inspection and a reachable top-down grasp
  for the known pose. The bounded search may reject some reachable poses.
  This check uses modeled geometry and the true pose before the trial. It
  does not use camera or audio data, and a feasible pose can still fail in a
  real trial because the robot has to find, estimate and lift the phone.
  Support-first sampling avoids treating the floor's area as the sampling
  weight. The floor is consequently one support among several.
- **Paired geometry and calibration.** The same room description is used
  in planning, both RGB-D cameras, grasp filtering, simulation and NBV.
  NBV cells and viewpoints are regenerated per layout and paired jobs
  reuse the same geometry cache. Layout ID, placements and actual start
  and phone pose are recorded. The runner checks the logged trial identity
  across methods and smoke levels. The D-024/D-030 sensor models continue
  to use the reference calibration. Changing room geometry does not trigger
  per-layout recalibration. Recalibrate in the reference room after sensor,
  phone, or smoke-model changes.

**Review runs (2026-12-04).** The eight runs in
`outputs/trials/phase6_verified/` used two seeds (TV shelf and floor), both
methods, and smoke levels 0 and 0.9. All eight logged matching layout,
start, phone pose, and threshold within each seed. All four clear-air
runs and one heavy-smoke run completed collision-free lifts. The other
three reached a search stopping condition without detecting the phone.
The separate `outputs/trials/phase6_reference_check/` reproduced the
Phase 5 pilot setup for seed 0. Both clear-air replays are under
`outputs/trials/phase6_review/`.

**Revisit if:** randomized layouts make too many trials unsolvable (e.g.
phone unreachable); then constrain the generator rather than drop it.

---

## D-028 Default base planner: skid-steer ✅ (decided and implemented 2026-12-03)

**Context:** with the voxel map in (D-023), the car-like default (D-022)
caused most failures: RRT with Reeds–Shepp edges can stall 8+ minutes when
moving to the wrist-camera inspection pose (K-3). It also cannot turn in
place, while NBV's `travel_time` assumes turning in place is cheap; the
likely cause of the circling Jhanny saw (K-1).

| Option | Pros | Cons |
|---|---|---|
| **Skid-steer (D-015) as the default everywhere** | Any heading from any spot; fast (0.5 s vs 8+ min on the stuck case); matches NBV's travel-time model | Stop–turn–go motion looks choppy and stops at every corner |
| Car-like + time limit + skid-steer fallback | Keeps smooth motion | Circling probably remains; two behaviours mixed in one run |
| Car-like everywhere, made complete (all Reeds–Shepp families) with NBV using car path cost | Most consistent car-like story | Most work and risk before data collection |

**Decision (Jhanny):** skid-steer is the default for search and grasping.
The car-like planner stays available (`--car` or similar) and is compared in
E-12. D-022's author should be told the default changed.

**Revisit if:** time-to-grasp is dominated by stop-and-turn timing (then
smoother timing per E-7), or E-12 shows the car planner is competitive once
fixed.

**Implemented (2026-12-03).**
- `visual_fetch`, `audio_visual_fetch`, `audio_fetch`, `audio_search` now
  build `BasePlanner` (D-015) unless `--car` is given; `--radius` still sets
  the car's turning radius; `--skid-steer` still parses and does nothing, so
  old commands run. (`fetch_phone` and `drive_to_goal` already defaulted to
  skid-steer with `--car`.) Every search move, the approach, the inspection
  drive and the parking drive (choose_base's reachability check) use the
  one planner object. `run_trials` passes no planner flag, so its trials
  now use skid-steer. Each run prints `Base planner: <class>`.
- The car planner got time budgets (K-3) and keeps the speed limits (K-2);
  otherwise it is unchanged.
- Fixes found on the way: the skid-steer planner raised when asked to plan
  to the pose it was already at (the audio-visual search can pick the view
  the robot stands on as its first view; the car planner returned a 0.1 s
  hold there). It now returns a 0.1 s hold too. It also always ran
  RRT-Connect, even when the direct turn–drive–turn motion was free, and
  random detours survived `step_toward`'s 10 shortcut tries (K-1); it now
  uses the direct motion when it is collision-free (D-005 note).

Results: see the before/after batch table under K-3 and the turning
table under K-1 (Known issues, below).

**D-023 provisional parameters (Jhanny, 2026-12-03):** accepted as defaults
for now; the main ones are swept in E-13.

---

## D-029 Smoke model: distance-based haze ✅ (decided and implemented 2026-12-04)

**Context:** agent 4's calibration (D-024) showed that Gaussian blur is not
a usable smoke proxy: colour blur spreads the red and makes the phone
*easier* to detect (range 1.57 → 1.79 m), and depth blur mostly creates
phantom obstacles from the robot's own arm. Real smoke degrades far objects
more than near ones; uniform blur cannot.

| Option | Pros | Cons |
|---|---|---|
| **Distance-based haze: pixel → grey smoke colour by t = exp(−density × depth); depth returns drop out with probability 1 − t** | Standard haze/fog model; one parameter per smoke level; far objects lose colour first, so detection range shrinks with smoke; no phantom obstacles | Needs a mapping from the proposal's 0 / 0.3 / 0.6 / 0.9 levels to densities |
| Haze + the existing blur | Slightly more realistic look | More parameters; blur still slightly helps red detection |
| Keep blur, add uniform contrast loss | Small change | Not distance-dependent |

**Decision (Jhanny):** distance-based haze for the 0 / 0.3 / 0.6 / 0.9 smoke
levels, on the search and wrist cameras. Blur stays available but is no
longer the smoke model (E-9 becomes a side experiment). Re-run the D-024
calibration under haze.

**Implementation (2026-12-04).** `wimp/adding_noise/smoke.py` (new):
`SmokeConfig(level)`, `transmission`, `haze_color`, `drop_depth`,
`apply_smoke`. Applied in the search camera
(`VirtualZedRedPixelDetector(smoke=...)`, D-016) and the wrist RGB-D camera
(`WristRgbdCamera(smoke=...)`, D-017); the audio sensor is untouched. Per
pixel, with d the distance along the pixel's ray (z-depth × the pixel's
ray-length factor from the intrinsics):

    colour' = t · colour + (1 − t) · A,   t = exp(−β · d)

and the pixel's depth return becomes NaN ("no data", which every depth
consumer already treats as invalid: no voxel point, no carving, not "reached"
by the D-023 test, not a red depth point) with probability 1 − t, drawn per
pixel and frame from `default_rng([stream, seed])` (search camera stream 29,
wrist camera 290, so one camera's looks never shift the other's draws). No
blur. Smoke 0 is the identity and draws no random numbers. Usage:
`--smoke LEVEL` on `wimp.visual_fetch` and `wimp.audio_visual_fetch`
(default 0); `--show-camera` saves every search image and draws the looks in
Meshcat. `wimp.adding_noise.run_trials` now runs the 4 smoke levels × both
methods by default (`--smoke-levels` to change them); the E-9 blur
conditions need `--experiment blur`.

Provisional choices (simplest defensible; **need team confirmation**):

| Choice | Picked | Alternatives |
|---|---|---|
| Level → density β | linear, **β = level × 1.0 /m** (`DENSITY_PER_LEVEL`) | exponential spacing; pick β per level to hit target detection ranges; visibility-distance form β = 3 / V |
| Smoke colour A | **grey 64** (`SMOKE_GREY`): about the room's median brightness (67), i.e. smoke lit like the room, and below the red mask's intensity floor (80), so haze can only remove red pixels | lighter grey (128): brightens the phone's dark-red sides into the mask, so light smoke *extended* the range (+25 % red pixels at 1.25–1.5 m with β 0.2), like blur did; per-pixel scene-lit smoke |
| Dropouts | independent per pixel, probability 1 − t (same t as the colour) | correlated blobs; dropout only beyond a range; noisy depth instead of dropouts |
| No-return pixels (beyond 5 m, depth inf) | drawn as pure smoke (t = 0) | leave unhazed; haze at the 6 m colour clip distance |
| Both cameras | same model and β | wrist camera clearer (shorter path) |

**Measured detection range** (re-run of `python -m wimp.calibrate_detection`,
1,657 samples at the same 40 locations as D-024; blur entries unchanged;
plot `data/calibration/detection_range.png`, top row; fitted values in
`data/calibration/detection_range.json`; full = hit rate 0.95 up to here,
zero = 0 from here, piecewise-linear D-024 form):

| Smoke level | β (1/m) | Full range (m) | Zero range (m) | Measured hit rate at 1.0 / 1.25 / 1.5 / 1.75 / 2.0 / 2.5 m |
|---|---|---|---|---|
| 0 (clear) | 0 | 1.57 | 3.06 | 1.00 / 1.00 / 0.99 / 0.88 / 0.69 / 0.30 |
| 0.3 | 0.3 | 1.69 | 2.10 | 1.00 / 1.00 / 0.97 / 0.81 / 0.23 / 0.03 |
| 0.6 | 0.6 | 0.94 | 1.82 | 1.00 / 0.54 / 0.28 / 0.13 / 0.05 / 0 |
| 0.9 | 0.9 | 0.89 | 1.60 | 0.85 / 0.40 / 0.16 / 0 / 0 / 0 |

More smoke never adds red pixels (checked per sample) and the measured hit
rate never rises with smoke (tested). Smoke 0.3's fitted *full* range is
slightly longer than clear air's (1.69 vs 1.57 m): an artefact of the
two-segment linear form (its hit rate falls later but much more steeply),
not of the data; the zero range and the 50 % distance (2.28 → 1.88 → 1.36 →
1.23 m) both shrink monotonically. At smoke 0.6 the linear form is a poor
fit (`linear_form_ok` false, up to 0.12 off at 1 m). Background check: 0 red
pixels in 200 phone-hidden views at every level. The phone's pixels leave
the red mask in two steps: its darker sides at about β·d ≈ 0.56, its brightest
pixels at about β·d ≈ 1.6.

**Phantom obstacles (D-023 worry): none.** Method as in D-024: the 30 look
poses of two smoke-0 runs rendered again; voxel maps from clear and hazed
depth (clear map: 18,697 occupied voxels); planning rays from 150 random
candidate views (71,487 open in the clear map):

| Smoke | Occupied where clear is free / unknown | Clear occupied lost | Clear free lost | Planning rays newly blocked / opened | Mean change in expected transmission | Valid depth dropped | Cells "reached" lost (all / within 1.5 m) |
|---|---|---|---|---|---|---|---|
| 0.3 | 0 / 0 | 1,193 | 2,150 | 0 / 111 | +0.001 | 48 % | 47 % / 33 % |
| 0.6 | 0 / 0 | 4,416 | 14,064 | 0 / 447 | −0.004 | 69 % | 65 % / 52 % |
| 0.9 | 0 / 0 | 7,876 | 38,186 | 0 / 730 | −0.045 | 80 % | 72 % / 70 % |

Dropouts only remove information (fewer known voxels, no voxel ever
appears), as intended. The cost is on the belief side: with D-023's
single-pixel "reached" test, a dropped pixel makes its cell count as not
looked at, so smoke slows down crossing off cells even close to the robot
(see D-030, "Worries").

## D-030 Partial sightings: count-aware belief update ✅ (decided and implemented 2026-12-04)

**Context:** a look that sees some red pixels but fewer than the detection
threshold is treated as a plain miss, which lowers the belief exactly where
the phone is. Haze will make this more common.

| Option | Pros | Cons |
|---|---|---|
| **Count-aware Bayes update: likelihood of the observed red-pixel count if the phone were at each cell, from a fitted count-vs-distance model per smoke level, plus a small chance of red with no phone** | Principled; a few red pixels raise belief near the phone instead of lowering it | Depends on the sensor calibration (same data as D-024) |
| Drive closer on any red | Simple, works | Hand-written rule |
| Keep the gentler miss update (D-024) | No work | Partial sightings still push belief away from the phone |

**Decision (Jhanny):** count-aware update, using a simple formula
(count ≈ k · distance^−α with a spread, about 3 numbers per smoke level)
rather than a lookup table. Reaching the threshold still triggers the
grasp handoff.

**Why this is not "training":** the calibration measures a physical sensor
property (how many red pixels a phone of this size gives at a distance in a
given smoke level); it does not depend on the room layout or where the
phone is hidden. The planner already depends on the same data (D-024).

**Safeguards, only if there is extra time** (Jhanny: check whether the
concern is real and worth it): E-18 and E-19.

**Implementation (2026-12-04).** `wimp/NBV_Selection.py`: `CountModel`,
`count_model()`, `false_red_pmf()`, `observed_cells()`, `count_likelihood()`,
`update_after_look()`; fitting in `wimp/calibrate_detection.py`
(`fit_count_model`, stored per condition under `count_model` in
`data/calibration/detection_range.json`, regenerated with the calibration;
plot `data/calibration/count_model.png`). Both pipelines replace the miss
update by `update_after_look` after **every** look that does not reach the
threshold (n = 0 included); reaching the threshold still stops the search
and hands off to D-017 without a belief update. Method A stays audio-free
(tested). Each update is logged:
`Step NN (update): count-aware (D-030), n=X[ PARTIAL SIGHTING] | belief on
observed cells a -> b`, and the search summary counts the partial sightings.

For a look with n red pixels, cell c gets the likelihood

- c **observed** (in the frustum and reached by the depth image, D-023):
  `(1 − 0.05) · p_count(n | d_c) + 0.05 · p_false(n)`;
- c **not observed** (out of view, hidden, dropped out, beyond range):
  `p_false(n)`;

then b ← b · L, normalised. `p_count`: n = round(X), ln X ~ Normal(ln(k ·
d^−α), σ²) (3 parameters per sensor condition, maximum likelihood over all
calibration samples; *since D-031 a hurdle: P(n = 0 | d) logistic, this
log-normal for n ≥ 1*). `p_false`: no phone in view gives n = 0 with
probability 1 − ε, else n uniform on 1..100. The per-run threshold does not
enter: the observation n already implies n < T. With n = 0 a well-observed
near cell is multiplied by 0.05 relative to unseen cells, the same factor as
the D-023/D-024 miss update (tested).

Provisional choices (**need team confirmation**):

| Choice | Picked | Alternatives |
|---|---|---|
| Count spread | **log-normal** on the count, rounded (`count_model_form` in the JSON) | negative binomial; Poisson (far too narrow: the scatter comes from viewing angle and surface, not shot noise) |
| Count-vs-distance form | **k · d^−α**, as decided; *since D-031 with a hurdle:* P(n = 0 \| d) logistic (2 more numbers per level), k · d^−α log-normal for n ≥ 1 | physics form μ_clear(d) · F(e^−βd) with one shared F; lookup table (rejected by the decision) |
| False-red rate ε | **0.01** (`FALSE_RED_RATE`): 0 red pixels in 200 phone-hidden calibration views (rule of three: ≤ 1.5 %), rounded down | 0.001 (more trust in partial sightings); per-layout background check (D-027) |
| False-red counts | **uniform on 1..100** (`FALSE_RED_MAX_COUNT`) | geometric (small counts likelier) |
| Floor (model mismatch) | **0.05 = 1 − MAX_DETECT**, so n = 0 reproduces the old miss factor | none (a cell could be ruled out by one look); larger floor |
| "Observed" | D-023's reached test; *since D-031* any pixel of a 3 × 3 window (`OBSERVED_WINDOW_PX`); NaN dropouts never count | single pixel (before D-031); 5 × 5 |

**Fit per sensor condition, D-030's single log-normal** (k in px, d in m;
`neg_log_lik_per_sample` in the JSON; *superseded by the D-031 hurdle fit,
whose numbers are under D-031*):

| Condition | k | α | σ | Median count, measured → model (1 / 1.5 / 2 / 3 m) | P(n = 0), measured → model, worst bin |
|---|---|---|---|---|---|
| clear | 386.8 | 2.42 | 0.29 | 351 / 142 / 75 / 30 → 387 / 145 / 72 / 27 | 0 → 0 everywhere |
| smoke 0.3 | 572.7 | 3.85 | 0.53 | 343 / 132 / 39 / 10 → 573 / 120 / 40 / 8 | 0.84 → 0.05 at 5 m |
| smoke 0.6 | 749.8 | 7.05 | 1.29 | 208 / 43 / 18.5 / 0 → 750 / 43 / 5.7 / 0.3 | 1.0 → 0.45 at 2.75 m |
| smoke 0.9 | 293.2 | 10.9 | 1.67 | 100 / 25 / 0 / 0 → 293 / 3.6 / 0.15 / 0 | 0.6 → 0.43 at 1.75 m; 1.0 → 0.76 at 2 m |

Clear air (and every blur condition) follows the power law closely. **Under
haze it does not**: the phone's pixels leave the red mask in two steps and
then the count drops to 0, so one power law with a wide spread is off by up
to a factor 6 in the median count (5–300 px range) and in P(n = 0) by up to
0.55 (smoke 0.6) and 0.78 (smoke 0.3, at 5 m). Effect on the update: for
n = 0, the model is **too cautious** where measured counts are always 0 (it
lowers cells at 2.75–3 m in smoke 0.6 by ×0.48–0.66 instead of not at all,
and at 4.5–5 m in smoke 0.3 by ×0.06–0.10 instead of ×0.26–0.85), and
slightly over-cautious near the edge of the range (smoke 0.9 at 1.5 m: ×0.17
instead of ×0.05). The strict xfail
`test_count_models_fit_every_smoke_level_closely` documents this. If it
matters, the hurdle form above is the smallest fix. *Fixed by D-031: the
hurdle form is now the default; the test passes (xfail removed).*

**Before / after** (phone at (2.85, −0.3), yaw 20°; seeds 0–4; default steps
(30 vision-only, 15 audio-visual); 5 runs in parallel in Docker; before =
`00c9ddd`, after = this change; time-to-grasp is the mean over successes;
partial sighting = a look with 0 < n < T; "next" = what the following look
saw):

| | Before (`00c9ddd`), smoke 0 | After, smoke 0 | After, smoke 0.6 | After, smoke 0.9 |
|---|---|---|---|---|
| **Vision-only**: detected / success | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 | 2 / 5, 2 / 5 | 2 / 5, 1 / 5 |
| mean time-to-grasp | 83.7 s | **72.8 s** | 103.0 s | 73.2 s |
| views (seeds 0–4) | 23.8 (25, 22, 25, 25, 22) | **12.0** (12 × 5) | 29.2 (30, 30, 30, 30, 26) | 24.6 (30, 16, 30, 17, 30) |
| wall time per run | 59–60 s | 55–58 s | 12–86 s | 10–58 s |
| partial sightings (runs) | 8 (5) | 0 | 18 (4) | 4 (2) |
| next look after a partial | 2 detect, 3 partial, 3 zero | — | 1 detect, 10 partial, 5 zero, 2 last look | 3 zero, 1 partial |
| **Audio-visual**: detected / success | 5 / 5, 5 / 5 | 4 / 5, 4 / 5 | 4 / 5, 3 / 5 | 5 / 5, 4 / 5 |
| mean time-to-grasp | 59.2 s | 59.1 s | 53.4 s | 57.4 s |
| views | 7.4 (5, 5, 11, 10, 6) | 6.6 (11, 5, 4, 7, 6) | 8.4 (9, 6, 7, 14, 6) | 7.2 (6, 6, 7, 11, 6) |
| wall time per run | 44–57 s | 12–65 s | 6–49 s | 5–43 s |
| partial sightings (runs) | 6 (4) | 6 (1) | 7 (3) | 0 |
| next look after a partial | 3 detect, 2 partial, 1 zero | 1 detect, 5 partial | 4 partial, 2 zero, 1 last look | — |

What happened:
- *Clear air, vision-only, twice as fast.* A look with n = 0 now rules out
  every reached cell out to 5 m by ×0.05, because in clear air a phone at
  5 m still gives about 8 red pixels (measured: never 0). The old binary
  model only counted views up to 3.06 m. Same detection pose for all seeds
  (the search is deterministic apart from the threshold).
- *Partial sightings now pull the robot in.* E.g. vision-only smoke 0.6
  seed 2: looks 26–28 saw 18, 23, 32 px; belief on the observed cells went
  0.015 → 0.36, 0.12 → 0.93, 0.18 → 0.95 and the robot moved toward the
  phone each time; look 30 saw 71 / 87 px and the run ran out of steps.
  Smoke 0.6 seeds 1 and 4 detected after 8 and 4 partial sightings.
- *Vision-only failures under smoke are step-limited.* All 6 vision-only
  "not detected" runs used their 30 steps. The vision-only pipeline sweeps
  2 × 2 room sectors, nearest first, at most 7 looks per sector
  (`MAX_STEPS_PER_GRID` in `visual_fetch.py`; this sweep is not described in
  D-020), and a sector left after 7 looks is never revisited. With a 1.2–1.5
  m detection range, 7 looks in the phone's sector are often not enough
  (smoke 0.9 seeds 0, 2, 4: no red pixel in 30 looks).
- *Three failures after detection* (audio-visual smoke 0.6 seed 4 and 0.9
  seed 4, vision-only 0.9 seed 3) are **not caused by smoke**: all three
  detected from (3.5, 0, π). In every search image the bottom-left corner
  of the depth image holds something 0.10–0.12 m from the camera (at the
  0.1 m near clipping plane; probably part of the robot) that the colour
  image does not show. From that pose the phone appears in the colour image
  right there, so 197 of its 270 red pixels (clear air) get a depth of
  about 0.1 m, and the D-017 handoff puts the approach target at
  (3.12, −0.07, 0.80) instead of on the table → "no reachable wrist-camera
  view". With the phone elsewhere those pixels are not red. Pre-existing
  (D-016/D-017), only exposed because the new belief chooses that pose.
  *Fixed at the cause in D-031 (K-5): the depth came from the WSG finger
  back faces; the cameras no longer render the gripper.*
- *Audio-visual clear air seed 3* failed in search: 8 of its 15 steps went to
  candidate views the planner could not reach (each failed plan uses a step
  and bans the view). Pre-existing behaviour, new path. *D-031: failed
  plans no longer use steps.*
- *Audio-visual smoke 0.6 seed 3* ran out of its 15 steps with partial
  sightings of 32, 76, 43, 79 px against a threshold of 85 on its last four
  looks.
Five seeds at one phone pose: this checks the mechanism, not the method
comparison. Logs: the agent's scratchpad (`agent4b/before/`, `agent4b/after/`),
not committed.

**Worries (not changed):**
- *Dropouts and the reached test.* At smoke 0.9 about 70 % of the cells a
  clear look reaches within 1.5 m are not "reached" under haze (table under
  D-029), so they get the unseen likelihood. For n = 0 this only slows the
  search. For a partial sighting it also hurts: if the phone's own pixel
  dropped out, the phone's cell is treated as unseen and loses belief
  against reached cells at the same distance. Option: count a cell as
  reached if any valid pixel in a small window (e.g. 5 × 5) reaches it
  (dropouts are independent, so P(all 25 dropped) is tiny). *Done in
  D-031 with a 3 × 3 window.*
- *D-017 handoff under smoke:* it needs ≥ 20 red pixels **with depth**. At
  smoke 0.9, t(1.25 m) = 0.32, so a detection at the edge of the range keeps
  about a third of its red pixels' depth. Not hit in the batch (the fewest
  was 23 points).
- The clear-air "rule out to 5 m" relies on the D-023 occlusion test being
  right; a phone hidden behind something the map does not know about is
  ruled out just as fast.

## D-031 Fair search loop and cleanup before data collection ✅ (decided and implemented 2026-12-04)

Decided by Jhanny after agent 4b's batch:

1. **Same search loop for both methods: plain greedy D-020 over the whole
   room.** Before, vision-only split the room into 4 quarters with at most
   7 looks each and no revisits (`MAX_STEPS_PER_GRID`), while audio-visual
   ordered quarters by belief mass. Neither rule was in D-020, and the
   vision-only cap caused all 6 of its smoke failures. With one loop, the
   methods differ only in whether audio updates the belief. Rejected:
   both use quarters ordered by belief (keeps the teammates' design, but
   adds a rule unrelated to audio); keep different and document (mixes
   audio with search rules).
2. **Failed plans don't use search steps.** If the base cannot plan to the
   chosen view, ban it and pick the next one without counting a step
   (retries per step capped, and logged). "Viewpoints visited" then counts
   actual looks. Rejected: pre-checking reachability for all views (costly;
   depends on where the robot is); keep as is.
3. **Count model gets a zero-count term (D-030).** Add a fitted
   P(0 red pixels | distance) per smoke level (logistic, 2 numbers), since
   the log-normal alone makes blank looks in smoke almost uninformative.
   Rejected: leave it cautious.
4. **"Looked at" uses a small pixel window (D-023).** A cell counts as
   observed if any pixel in a small window around its projection reached
   it, so a dropped-out pixel doesn't move belief off the phone's cell.
   Rejected: single pixel.
5. **Bug fix (no choice):** near-clip artefact. From some poses the depth
   image holds geometry ~0.1 m from the camera that the colour image does
   not draw; red pixels get that depth and the handoff aims at the wrong
   spot.

**Implementation (2026-12-04).**

1. **One loop.** `wimp/search_loop.py` (new): `run_search()` is Phase 1 of
   both pipelines: per step, `select_next_viewpoint` over the whole room
   (D-020 score, `ViewBans`, D-023 voxel map), `step_toward` (moved here),
   one look, map update, then stop on detection or the D-030 count update,
   then the D-020 bans. `visual_fetch.py` and `audio_visual_fetch.py` each
   call it once; the only difference is `before_step`: method B passes its
   audio update (one TDOA measurement multiplied into the belief at the
   start of every step), method A passes nothing, and `search_loop.py`
   imports no audio code. Removed: `assign_room_grids`,
   `MAX_STEPS_PER_GRID`, the nearest-quarter / belief-ordered quarter logic
   and its "Grid" log lines. Both scripts now default to `--steps 30`
   (`DEFAULT_SEARCH_STEPS`; audio-visual was 15; `run_trials` already
   passed 30 to both). Each run prints `SEARCH_STATS {json}` after the
   search: `looks` (= `viewpoints_visited`), `failed_plans`,
   `capped_steps`, `partial_sightings`, `steps_limit`, `detected`,
   `stop_reason` (`detected` / `step limit` / `no view left`).
2. **Failed plans.** If `step_toward` finds no motion toward the chosen
   view, the view is banned (D-020, unreachable), a log line `Step NN
   (plan) : no base motion toward view ...` is printed, and the next-best
   view is tried in the same step. After `MAX_PLAN_RETRIES_PER_STEP` = 10
   failed plans in one step, the step ends without a look (a "capped
   step", logged and counted; it does use a step, so a run of unreachable
   views cannot stall the search forever).
3. **Hurdle count model.** `CountModel` (`wimp/NBV_Selection.py`) takes
   two more numbers per condition, `zero_logit` {a, b}:
   P(n = 0 | d) = 1 / (1 + e^−(a + b d)); for n ≥ 1 the D-030 log-normal,
   renormalised to X ≥ 0.5: P(n | d) = (1 − P(0 | d)) · LN(n | d) /
   P(X ≥ 0.5 | d). The likelihood factorises, so `calibrate_detection`
   fits the logistic by maximum likelihood on all samples (L-BFGS-B,
   0 ≤ b ≤ 40 / m, |a| ≤ 300) and the log-normal on the samples with
   n ≥ 1 (truncated). D-030's single log-normal fit is kept in the JSON
   (`lognormal_only`) and drawn dashed in `count_model.png`.
   `--refit-only` refits from the saved CSV. A JSON without `zero_logit`
   still loads as the plain D-030 model.
4. **Window.** `cells_reached_by_depth(..., window=OBSERVED_WINDOW_PX)`:
   a cell is observed if its projection is in the image and any pixel of
   the 3 × 3 window around it reached it; NaN (dropout), 0 and
   out-of-image pixels never count. Used by both the D-023 miss model and
   the D-030 count update (`observed_cells`).
5. **Near-clip bug:** root cause and fix under K-5 (the WSG fingers' back
   faces, seen through the near clipping plane, in depth but not colour).
   Fixed at the cause (the cameras no longer render the gripper); a 0.2 m
   minimum red-pixel depth (`MIN_RED_DEPTH`) is an extra safety net that
   never fired afterwards.
6. **Dependents re-run.** Full calibration (`python -m
   wimp.calibrate_detection`, 1,699 samples, D-024 note), then the hurdle
   refit; `outputs/nbv_cache.npz` rebuilt (its key covers
   `NBV_Selection.py` and `planning_scene.py`).

**Bugs found and fixed on the way:** K-7 (collision checker abort for ~1 %
of phone poses, crashed one batch run) and K-8 (search stuck next to a wall
because `step_toward`'s RRT fallback had 80 iterations; three batch runs).

**Provisional values (need team confirmation):**

| Value | Now | Why | Alternatives |
|---|---|---|---|
| `DEFAULT_SEARCH_STEPS` | 30 looks, both methods | `run_trials` already used 30 for both; nothing broke | 40–60 (vision-only under smoke still runs out, see the batch) |
| `MAX_PLAN_RETRIES_PER_STEP` | 10 | Bounds planning time when many views in a row are unreachable (a failing `step_toward` costs about 1 s) | 5; no cap (try until a view is reachable or none is left) |
| `OBSERVED_WINDOW_PX` | 3 × 3 | All 9 depth returns must drop out to lose a cell (smoke 0.9 at 1.5 m: 26 % → 93 % of cells reached); edge leakage ≤ 1 px (1–2.5 cm at 1–2.5 m) | 5 × 5; 1 (D-023) |
| Hurdle slope bound `ZERO_SLOPE_MAX` | 40 / m (10–90 % transition in 0.11 m) | At smoke 0.6 / 0.9 the measured zero fraction jumps from 0 to 1 within one 0.25 m grid step, so the unbounded MLE slope is infinite; both sit on the bound | Firth / weak-prior logistic; finer calibration distances near the edge |
| Hurdle slope sign | b ≥ 0 | A phone never shows up more often from farther away | free sign |
| `ZERO_INTERCEPT_MAX` | 300 | Clear air and blur had no zero count: the fit runs to the bound, P(0) ≈ 0 everywhere | — |
| `MIN_RED_DEPTH` (safety net) | 0.2 m | The phone is never closer than ~0.45 m to the search camera or ~0.4 m to the wrist camera | none (the cause is fixed) |
| `FALLBACK_RRT_ITERATIONS` (K-8) | 500 | Implementation budget, like K-3's | 80 (stuck), 5000 (up to 40 s per failing view) |

**Hurdle fit** (final calibration, 1,699 samples; k in px, d in m; d50 =
distance where P(0) = 0.5; NLL per sample, hurdle (D-030 log-normal only);
worst |P(0) − measured zero fraction| over the 14 calibration distances;
worst |ln(median ratio)| where the median is 5–300 px; JSON
`count_model.fit`):

| Condition | k | α | σ | a | b | d50 | NLL / sample | worst P(0) error | worst median ratio |
|---|---|---|---|---|---|---|---|---|---|
| clear (and depth blur) | 409.6 | 2.46 | 0.30 | −300 | 0 | — (no zeros) | 4.058 (4.058) | 0 (0) | × 1.17 (× 1.17) |
| smoke 0.3 | 469.7 | 3.49 | 0.40 | −20.75 | 4.40 | 4.71 | 3.566 (3.844) | 0.07 at 4.5 m (0.78 at 5 m) | × 1.43 (× 1.35) |
| smoke 0.6 | 181.4 | 3.40 | 0.45 | −99.70 | 40 (bound) | 2.49 | 2.059 (2.713) | 0.00 (0.57 at 2.75 m) | × 1.36 (× 4.5) |
| smoke 0.9 | 98.6 | 3.79 | 0.52 | −69.59 | 40 (bound) | 1.74 | 0.993 (1.304) | 0.00 (0.28 at 2 m) | × 1.46 (× 26 at 0.75 m) |

(Values in brackets: D-030's single log-normal refitted to the same
samples.)

Colour blur σ 1 / 1.5 (E-9): d50 5.90 / 5.69 m, worst P(0) error 0.03 /
0.04. Every smoke level is now within 0.2 of the measured zero fraction
and within a factor 2 of the median (`test_count_models_fit_every_smoke_level_closely`
passes; strict xfail removed). What a blank look (n = 0) now does to an
observed cell, relative to unseen cells (×0.05 = ruled out as far as the
floor allows; ×1 = no information):

| Distance | 1–1.5 m | 1.75 m | 2 m | 2.5 m | 2.75–3 m | 4 m | 4.5 m | 5 m |
|---|---|---|---|---|---|---|---|---|
| clear | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| smoke 0.3 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.09 | 0.32 | 0.80 |
| smoke 0.6 | 0.05 | 0.05 | 0.05 | 0.60 | 1.0 | 1.0 | 1.0 | 1.0 |
| smoke 0.9 | 0.05 | 0.63 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Before (D-030 single log-normal), smoke 0.6 lowered cells at 2.75–3 m by
×0.48–0.66 although the phone there always gives 0 px, and smoke 0.9 at
1.5 m by only ×0.17.

**Batch** (phone at (2.85, −0.3), yaw 20°; seeds 0–4; `--steps 30` for
both methods (the new default); 5 runs in parallel in one Docker
container; before = agent 4b's "after" batch at `2c4cf46` (vision-only 30,
audio-visual 15 steps); time-to-grasp = mean over successes; views =
looks; partial = looks with 0 < n < T):

| | Before, smoke 0 | D-031, smoke 0 | Before, 0.6 | D-031, 0.6 | Before, 0.9 | D-031, 0.9 |
|---|---|---|---|---|---|---|
| **Vision-only**: detected / success | 5 / 5, 5 / 5 | 5 / 5, 5 / 5 | 2 / 5, 2 / 5 | **3 / 5, 3 / 5** | 2 / 5, 1 / 5 | **4 / 5, 4 / 5** |
| mean time-to-grasp | 72.8 s | 85.6 s | 103.0 s | 120.3 s | 73.2 s | 80.3 s |
| views (seeds 0–4) | 12 × 5 | 18.0 (21, 13, 21, 21, 14) | 29.2 | 28.6 (30, 30, 30, 26, 27) | 24.6 | 21.4 (30, 13, 23, 14, 27) |
| failed plans / capped steps | — | 0 / 0 | — | 0 / 0 | — | 0 / 0 |
| partial sightings (runs) | 0 | 22 (4) | 18 (4) | 11 (5) | 4 (2) | 18 (5) |
| **Audio-visual**: detected / success | 4 / 5, 4 / 5 | **5 / 5, 5 / 5** | 4 / 5, 3 / 5 | **5 / 5, 5 / 5** | 5 / 5, 4 / 5 | **5 / 5, 5 / 5** |
| mean time-to-grasp | 59.1 s | 61.8 s | 53.4 s | 64.5 s | 57.4 s | 61.6 s |
| views | 6.6 | 6.0 (6, 5, 4, 9, 6) | 8.4 | 7.2 (5, 5, 5, 11, 10) | 7.2 | 7.6 (7, 7, 5, 9, 10) |
| failed plans / capped steps | (8 steps lost in seed 3) | 1 / 0 (seed 3) | — | 0 / 0 | — | 0 / 0 |
| partial sightings (runs) | 6 (1) | 1 (1) | 7 (3) | 5 (2) | 0 | 7 (3) |

Wall time per run 9–103 s (no timeouts). Every detection (27 runs) handed
off within 7 cm of the true phone (27–670 red depth points); the
`MIN_RED_DEPTH` safety net never fired. Four detections were made from
(3.5, 0), next to agent 4b's near-clip pose (3.5, 0, π), with 518–670 red
depth points; all four grasped.

What happened:
- *All 3 remaining failures are vision-only runs that ran out of their 30
  steps* (smoke 0.6 seeds 0 and 2, smoke 0.9 seed 0). These seeds have the
  highest thresholds (88, 87, 88 px), which at smoke 0.6 / 0.9 need the
  camera within about 1.1 / 1.0 m of the phone. Each was closing in: seed 0
  (0.6) saw 71 px on its last look; seed 2 (0.6) saw 26 and 23 px on looks
  28–29 (belief on the observed cells 0.09 → 0.99) and then drove to an
  intermediate pose that did not face the phone; seed 0 (0.9) saw 34 and
  52 px on its last two looks. No bug: a step-limit question (team
  decision, below).
- *Vision-only clear air is slower than before* (18 instead of 12 looks,
  85.6 vs 72.8 s). Both paths scan around the start (8–9 looks) and then
  drive east. The old one (quarter by quarter) arrived south of the table
  at (2.5, −2) and saw 112 px at once; the whole-room greedy one arrives
  north of it at (2, 1.5), where the phone gives 21–80 px, so the
  high-threshold seeds 0, 2, 3 (88, 87, 85 px) need 7 partial sightings
  before 91 px from (3, 1.5). The vision-only search is deterministic apart
  from the threshold and the smoke dropouts, so the clear-air seeds share
  one path: this is one path, not five.
- *Audio-visual: 15/15.* With the same 30 steps, seed 3 of clear air (lost
  8 of its 15 steps to unreachable views before) now has 1 failed plan and
  detects on look 9.
- *Before this batch* the same code without the K-7 / K-8 fixes gave
  vision-only clear-air seed 1 a crash after detection (K-7) and
  vision-only smoke 0.6 seeds 0, 3, 4 stuck by the north wall (101, 78, 133
  failed plans; 9, 7, 13 capped steps; K-8). All other runs were identical
  to the final batch.
Five seeds at one phone pose: this checks the mechanisms, not the method
comparison. Logs: the agent's scratchpad (`agent4c/batch/`, pre-fix run in
`agent4c/batch_prefix/`), not committed.

**Needs a team decision (not changed):**
- *Step limit for vision-only under smoke.* Options: (a) keep 30 for both
  (fair, and the failures are part of the result: vision-only needs more
  looks in smoke); (b) raise the limit for both (e.g. 40–60), so the
  comparison is about time-to-grasp rather than step-limited failures;
  (c) the D-024 option (a) "approach on any red": after a partial
  sighting, go to a view within ~1 m of the red pixels (a rule outside
  D-020). Suggested: (b) for data collection, reported with (a)'s numbers
  as the step-limited success rate (E-20). *Decided in D-032.1 (60 looks,
  cut later).*
- *Look at the pose actually reached.* A step that cannot reach its view
  in one move (≤ 1.8 m) looks from the intermediate pose, facing the
  driving direction (D-020 as implemented). Seed 2 (0.6) spent its last
  look that way. Options: keep; or turn to the chosen view's heading before
  looking when the move stops short. *Decided in D-032.2 (turn).*

## D-032 Trial protocol details before data collection ✅ (decided and implemented 2026-12-04)

Decided by Jhanny after agent 4c:

1. **Search budget: high cap, cut later.** Run every trial with a generous
   cap (60 looks) and log the look number and time of detection, so
   success vs. search budget can be plotted and cut at any limit (30, 45,
   60) without re-running. Rejected: keep 30 (fixed, fastest); a
   simulated-time budget (one more parameter to justify).
2. **Turn to the view's heading before looking** when a move stops short of
   its chosen view (skid-steer can always turn in place). Rejected: look in
   the driving direction.
3. **Camera stand-ins stay inside the gripper for now** (K-6); stated as a
   limitation. Moving the search camera would mean re-running the
   calibration, and the real mount belongs to the robot description.
4. **Random start pose per seed, paired across methods**: each seed draws a
   collision-free (x, y, heading); both methods use the same start for the
   same seed. Chosen as the recommended default (Jhanny asked only who would
   do it); revisit at agent 5's review if a fixed set of starts is preferred.

**Implementation (agent 5, 2026-12-04).**

1. `DEFAULT_SEARCH_STEPS = 60` (`wimp/search_loop.py`) and `run_trials
   --steps` default 60. Every run logs `detection_look` (1-based look
   index) and `detection_time_s` (simulated time of the detecting look on
   the executed timeline). Cutting at a smaller budget B later: a run
   counts as detected within B iff `detection_look ≤ B`. Note: looks take
   0 s on the executed timeline (the planner's `LOOK_TIME` = 1 s is only in
   view scoring), so time-to-grasp has no dwell time per look (open item
   below).
2. `turn_in_place` (`wimp/search_loop.py`): after every move, if the
   reached heading differs from the chosen view's heading by more than
   1e-3 rad, turn in place to it before the look; shorter direction first,
   then the other; the sweep is collision-checked every 0.06 rad with the
   arm stowed (the planning scene's padding, as every base motion) and timed
   like every skid-steer primitive (peak W_MAX = 0.8 rad/s; yaw continuous,
   checked by `BASE_MOTION`). *Provisional:* if both directions are
   blocked (or with the car planner, which cannot turn in place), the robot
   looks from where it stopped (`turns_blocked`); alternatives: ban the
   view, or move to a nearby free pose first. Logged: `turns_before_look`,
   `turns_blocked`, `turn_yaw_rad`, per-look `turn_status`, `Step NN
   (turn)` lines.
3. Unchanged (K-6).
4. `random_start_pose` (`wimp/fetch_trial.py`): x, y uniform in [−5, 5] m,
   heading uniform in [−π, π), redrawn until the robot (arm stowed) is
   collision-free in the planning scene; random stream
   `np.random.default_rng([41, seed])`, so it depends only on the seed, not
   on the method, smoke level, or any other random draw. `--random-start`
   in both fetch scripts (`--start X Y YAW_DEG` for a given pose; neither =
   the old fixed (−3.5, 0, 0)); `run_trials` passes `--random-start` by
   default (`--fixed-start` to turn it off) and checks after the batch that
   start, phone and threshold are identical across methods per seed and
   condition, and the start across conditions (`pairing_ok` in the
   manifest). The simulation now starts the robot where the base
   trajectory starts. *Provisional:* no minimum clearance or minimum
   distance to the phone (a start can be right next to the coffee table;
   `start_phone_distance_m` is logged so such trials can be cut later);
   alternatives: a minimum distance (e.g. 2 m), or a fixed list of starts.

**Logging for data collection (Jhanny's brief to agent 5).** Every run
prints one `TRIAL_METRICS` line, also when it fails (`failure_stage`,
`failure_reason`), with identity (method, smoke, seed, start, phone true
and estimated pose and error, threshold), search (looks, failed plans,
partial sightings, stop reason, detection look / time, D-025 metrics,
final belief), D-026 fields, per-phase simulated time, base-motion
summary and wall time. `--trial-log` writes the raw per-trial log (schema
`wimp-trial-log/1`, `wimp/trial_log.py`). `run_trials` writes one batch
folder (manifest, `trials.csv` with every metric + `search_*` +
`motion_*`, `summary.csv`, `failures.csv`, `logs/`, `raw/`), see README.

**Pilot (agent 5, 2026-12-04):** `run_trials --trials 3 --workers 4`
(seeds 0–2 × smoke 0 / 0.3 / 0.6 / 0.9 × both methods = 24 runs, coffee-
table phone poses drawn per seed, paired random starts, 60-look cap),
commit 60a7a33 + uncommitted changes. 247 s wall for the batch (31–49 s per
run). Every run has a CSV row and a raw log (24 / 24, `.npz` 0.04–0.25 MB);
pairing check passed (same start, phone and threshold per seed).

| method | smoke | success | lift-only | collision-free | detected | mean t-grasp (s) | mean looks | coverage before det. | belief-weighted | soft | voxel known |
|---|---|---|---|---|---|---|---|---|---|---|---|
| audio-visual | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 43.3 | 3.0 | 0.044 | 0.264 | 0.043 | 0.061 |
| audio-visual | 0.3 | 3/3 | 3/3 | 3/3 | 3/3 | 46.2 | 3.7 | 0.038 | 0.118 | 0.036 | 0.056 |
| audio-visual | 0.6 | 3/3 | 3/3 | 3/3 | 3/3 | 53.7 | 4.0 | 0.009 | 0.011 | 0.013 | 0.053 |
| audio-visual | 0.9 | 3/3 | 3/3 | 3/3 | 3/3 | 58.4 | 4.3 | 0.005 | 0.008 | 0.009 | 0.035 |
| vision-only | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 44.9 | 6.0 | 0.093 | 0.093 | 0.096 | 0.132 |
| vision-only | 0.3 | 3/3 | 3/3 | 3/3 | 3/3 | 71.5 | 11.0 | 0.106 | 0.106 | 0.104 | 0.124 |
| vision-only | 0.6 | 3/3 | 3/3 | 3/3 | 3/3 | 72.9 | 12.7 | 0.030 | 0.030 | 0.045 | 0.126 |
| vision-only | 0.9 | 3/3 | 3/3 | 3/3 | 3/3 | 60.2 | 9.0 | 0.010 | 0.010 | 0.019 | 0.073 |

No failures, so no failure stages to report; no collision, no
self-contact, the phone never moved before the grasp (< 0.001 cm), no
failed plans or capped steps. Turns before a look: 0–6 per run (never
blocked). Wrist-camera phone estimate error 1–4 mm, yaw ≤ 1.3°. Three
phone poses on one table: this checks the logging, not the comparison.
What the pilot shows about the metrics:
- *Coverage depends on the smoke level by construction* (the 0.5 detection
  distance shrinks from 2.27 to 1.23 m), so it compares methods within a
  level, not across levels. If the team wants a smoke-independent
  "explored" number, the raw logs have `n_observed` per look and the
  `.npz` the observed cells and distances, so "observed (any p > 0)"
  coverage can be computed without re-running.
- Belief-weighted coverage favours audio-visual as expected (0.26 vs 0.04
  unweighted at smoke 0).
- `t_lift_s` is always 4 s (fixed lift duration).
Batch folder `outputs/trials/pilot_agent5/` (gitignored).

**Failure-path verification (2026-12-04).** A separate parallel run at
smoke 0.9 gave each method one look on seed 0. Both reached the search
limit and produced a `not_detected` CSV row, a raw log and arrays with one
look, and a filmstrip (`outputs/trials/phase5_failure_check/`). A run with
uncalibrated smoke 0.1 failed before search and still produced a CSV row
and a raw JSON log (`outputs/trials/phase5_setup_failure_check/`). The
manifest counts structured results even when a run fails before it looks.

**Verification (V5, 2026-12-04).** Checked independently, on the tree
after 6ce9fa5 (random rooms) plus the V5 fixes (D-025, D-026, below):
- *Budget and detection index/time (D-032.1):* `DEFAULT_SEARCH_STEPS` and
  `run_trials --steps` are 60. `detection_look` is the 1-based index of the
  only detecting look, and `detection_time_s` is that look's time on the
  executed base timeline. A new test drives the real search loop with moves
  that stop short and failed plans: every logged look time is the time at
  which the concatenated executed base trajectory is at that look's pose
  (`test_look_times_lie_on_the_executed_base_timeline`).
- *Turn before looking (D-032.2):* as described. In random rooms turns are
  sometimes blocked (8 of 98 turns in the pilot below, in 6 runs, mostly
  the seed-2 room), so the provisional "look from where it stopped" rule is
  exercised. It needs a team decision. Every run's `BASE_MOTION` was `ok`,
  with a peak yaw rate of 0.800 rad/s.
- *Start and pairing (D-032.4):* `random_start_pose` depends only on the
  seed (stream `[41, seed]`). The batch check compares start, phone,
  threshold, layout id, support and surface: `pairing_ok`, 24/24 rows
  with identity.
- *Camera stand-ins (D-032.3):* unchanged since 60a7a33, except that the
  room layout is now passed through.
- *One metrics line on every exit:* `TrialRecorder.guard` prints it on
  success, `fail(...)`, an exception, `SystemExit`, and now also on a
  wall-clock limit. Previously a run killed by `run_trials`'s hard timeout
  printed nothing and left no raw log. Now each run gets `--time-limit-s`
  60 s below `--timeout-s`, stops itself with `failure_stage` `timeout`,
  and still writes the line and the raw log. This was checked on a real
  run stopped mid-simulation. The runner counts the lines per run
  (`trial_metrics_lines`; manifest `runs_with_one_metrics_line`). A test
  checks that every `fail(...)` stage code in `wimp/` is documented.
  Manifest timestamps now carry their time zone.
- *Pilot (V5):* `python -m wimp.adding_noise.run_trials --trials 3
  --workers 4`, current defaults: random rooms (seed 0 phone on a side
  table, seed 1 on the TV shelf, seed 2 on the floor 8.2 m from the start),
  paired random starts, and a 60-look cap. The batch took 248 s of wall
  time (15–109 s per run).
  - 24/24 CSV rows, 24/24 raw logs, and 24/24 runs with exactly one
    `TRIAL_METRICS` line.
  - The independent check passed on every raw log, and for the six smoke-0
    runs re-rendering every look reproduced it.
  - Outcomes are identical, run by run, to the same batch on 6ce9fa5
    without the V5 changes.
  - No log mentions Meshcat (K-4).
  - The phone moved at most 0.0002 cm before the grasp.
  - No self-contact.

| method | smoke | success | lift-only | collision-free (simulated) | detected | mean t-grasp (s, successes) | mean looks | mean det. look | coverage before det. | belief-weighted | soft | voxel known |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| audio-visual | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 40.5 | 3.3 | 3.3 | 0.052 | 0.086 | 0.052 | 0.083 |
| audio-visual | 0.3 | 3/3 | 3/3 | 3/3 | 3/3 | 47.4 | 3.7 | 3.7 | 0.037 | 0.085 | 0.035 | 0.083 |
| audio-visual | 0.6 | 2/3 | 2/3 | 2/2 | 2/3 | 48.1 | 12.3 | 3.0 | 0.023 | 0.120 | 0.030 | 0.091 |
| audio-visual | 0.9 | 2/3 | 2/3 | 2/2 | 2/3 | 38.0 | 9.0 | 2.0 | 0.007 | 0.082 | 0.014 | 0.059 |
| vision-only | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 58.6 | 7.3 | 7.3 | 0.131 | 0.131 | 0.132 | 0.200 |
| vision-only | 0.3 | 3/3 | 3/3 | 3/3 | 3/3 | 77.0 | 13.7 | 13.7 | 0.150 | 0.150 | 0.146 | 0.277 |
| vision-only | 0.6 | 2/3 | 2/3 | 2/2 | 2/3 | 102.5 | 30.3 | 15.5 | 0.067 | 0.067 | 0.092 | 0.283 |
| vision-only | 0.9 | 1/3 | 1/3 | 1/1 | 1/3 | 38.6 | 38.0 | 3.0 | 0.037 | 0.037 | 0.077 | 0.221 |

  How to read the table:
  - "Mean looks" and the coverage columns include runs that never
    detected; their coverage counts all looks.
  - All 5 failures are `not_detected`; no run failed after detection.
    - Seed 2, floor phone: vision-only at smoke 0.6 hit the 60-look limit;
      audio-visual at smoke 0.6 (31 looks), vision-only at smoke 0.9
      (51 looks) and audio-visual at smoke 0.9 (23 looks) ran out of views
      ("no view left").
    - Seed 1, TV shelf: vision-only at smoke 0.9 hit the 60-look limit. The
      closest view of the phone cell was 1.88 m, beyond the 1.23 m
      50 % distance, and no look saw a red pixel.
  - Observation for the team, not fixed: in the four seed-2 failures the
    phone's cell was observed 8 or more times, several of them at
    1.24–1.35 m (within the calibrated 50 % distance at smoke 0.6, just
    beyond it at 0.9). The looks gave 11–19
    partial sightings, but never more than 72 red pixels against a
    threshold of 87. A floor phone closer than about 1.25 m is below the
    image (D-024), so the planner cannot get closer. The pooled detection
    model treats each look as an independent try, while the true count for
    one phone pose is nearly the same every time. The model therefore keeps
    predicting success, and the belief at the phone falls to 1e-5 in the
    vision-only runs. Options: model per-surface detection (D-024 found
    surface and angle matter), a lower near limit for floor phones, or
    accept it and report it as a limit of the camera height.
  - Collision-free counts only runs that reached the simulation, as in
    `summary.csv`.

**Open items after the implementation (need a team decision, not bugs):**
- *Looks take 0 s on the executed timeline.* View scoring charges
  `LOOK_TIME` = 1 s per look (D-020), but the simulated run has no dwell,
  so time-to-grasp omits looking time. Options: add a 1 s hold per look to
  the base timeline (time-to-grasp + 1 s × looks; vision-only pays more),
  or keep and state it. Can be added after the fact from `looks`.
- *Coverage threshold `COVERAGE_MIN_P` = 0.5* and the other provisional
  choices above (D-025, D-026, D-032.2, D-032.4).
- *Floor phones in heavy smoke* (V5 pilot, above): reachable views may never
  reach the threshold while the planner's pooled model predicts they will.
  *Addressed by D-033 (2026-12-04):* a confident belief now triggers a
  wrist-camera close-up. Floor phones that partial sightings had localised
  went from 0/16 to 14/16 detected (D-033 evidence).

## D-033 Approach on partial sighting ✅ (decided 2026-12-04, implemented 2026-12-04; provisional values 🟡)

**Context (floor-phone issue, D-032 open item from V5):** in smoke the phone
is only detected from about 1.2 m, but a phone on the floor slides below the
search camera's image (0.9 m high, pitched 20° down) before the robot gets
that close. The robot keeps partially seeing it (up to 72 red pixels vs a
threshold of 87, from 1.24–1.35 m) and never reaches the threshold, while
the planner keeps predicting success. This caused 4 of 5 failures in V5's
pilot, for both methods.

| Option | Pros | Cons |
|---|---|---|
| Tilt the camera / point the wrist camera down when looking | Physical fix | Re-calibration; changes the sensor setup |
| **Approach on partial sighting: go to the D-017 wrist-camera close-up once the belief is confident about a spot** | Small; uses the partial sightings and the existing close-up; also helps partly visible tabletop phones | One more threshold to justify |
| Make the planner aware of the blind spot | Principled | More modeling work |
| Never place the phone on the floor | Trivial | Hides a realistic case |
| Leave it, report as failure mode | No work | Blurs the method comparison |

**Decision (Jhanny):** approach on partial sighting.
- **Trigger: belief is confident.** Approach when the search belief (already
  updated by the D-030 count-aware rule) puts at least a threshold of
  probability near one spot (e.g. ≥ 50 % within 0.3 m; provisional).
  Repeated partial sightings build up to it; one strong one can trigger it.
  Rejected: a single count close to the threshold (ignores earlier looks);
  N partial sightings (slower, arbitrary N).
- **If the close-up does not find the phone: update the belief and resume
  search.** The close-up counts as a strong look (lowers belief around that
  spot) and uses search budget. Rejected: banning the spot (a wrong ban
  can make the phone unfindable).
- Both methods use it (method A stays audio-free).

Implemented after V6, before data collection.

**Implementation (agent 7, 2026-12-04).** `wimp/search_approach.py`, wired
into the shared loop `wimp/search_loop.py` (`run_search(approach=...)`);
both fetch scripts build it with `make_search_approach` (`--no-approach`
turns it off, for an ablation).
1. *Trigger.* After every search look that does not detect the phone, after
   the D-030 update: for every belief cell c, the belief mass within
   `R_APPROACH` = 0.3 m of c (3-D distance between cell centres). If the
   largest mass is ≥ `P_APPROACH` = 0.5, the next step is a close-up of that
   spot instead of a search look. If the budget has no step left, the
   trigger is logged as `no_budget`.
2. *Target.* 🟡 If the triggering look has ≥ 20 red pixels with valid depth,
   the target is their median, the D-017 handoff estimator on the same image.
   Otherwise it is the belief-weighted mean of the cells within 0.3 m of the
   peak cell.
3. *Close-up* = the D-017 path. `find_inspection_plan` (wrist camera 0.5 m
   above the target, looking down), drive with the arm stowed, arm up, one
   wrist RGB-D frame with the trial's smoke. **Found** means ≥ 20 red pixels
   with valid depth, the minimum the existing Phase 2 needs. The fetch then
   continues with the grasp pipeline from that wrist cloud (pose estimate,
   grasps, parking, ...), exactly as after a normal detection: no second
   inspection, and method B skips D-018 (`phase2.handoff` = "approach").
   🟡 *Re-centre.* If any red pixel lies within `EDGE_MARGIN_PX` = 3 px of
   the wrist image border, the phone may be cut off. The close-up is then
   "recenter": no belief update (the phone was seen), the arm returns to
   stow, and the next step is one more close-up centred on the median of
   the red cloud. That second close-up may not re-centre again. Added after
   the first pilot: its only two grasp failures were close-ups 0.37–0.49 m
   off the phone that saw it at the image edge. Their pose estimates were
   5–6 cm and 62–83° off, and the gripper closed beside the phone.
4. *Not found.* 🟡 Strong miss: every belief cell the wrist depth image
   reached (D-023 test with the D-031 3×3 window, < `FAR`) is multiplied by
   `CLOSEUP_MISS_FACTOR` = 1 − `MAX_DETECT` = 0.05 relative to the rest,
   then the belief is normalised. This is the D-020/D-030 miss factor; the
   D-030 count model at ~0.5 m gives the same factor, because a phone there
   shows hundreds of red pixels. The close-up is one look and one step of the
   60-look budget. On the executed timeline the base holds while the arm
   goes up, holds 0.5 s and returns to stow along its own path (an arm
   excursion during the search phase, `fetch_timeline.arm_during_drive`).
   The search resumes from the close-up's base pose.
   A close-up that cannot be planned uses no step (like a failed base plan,
   D-031); the step goes on with a normal search look.
5. *No immediate re-trigger.* 🟡 After a close-up, or a close-up that could
   not be planned, peaks within 0.3 m of its target cannot trigger again
   until a new partial sighting (a search look with 0 < n < threshold).
6. *Both methods.* Nothing in it uses audio. In method B the belief includes
   the audio updates (D-031), so audio alone can make the belief confident
   and trigger a close-up. **Decided by Jhanny (2026-12-04): keep audio-only
   triggers allowed.** In the agent-7 pilot they were 21 of method B's 30
   triggers and the main way audio helps when the camera cannot see the
   phone (B 5/5 at smoke 0.9); the 10 wasted close-ups show up in
   time-to-grasp. Rejected: require ≥ 1 red pixel in the triggering look.
7. *Logging.*
   - Per look (`LOOK_KEYS`): `kind` (search / closeup), `trigger_fired`,
     `trigger_mass`, `trigger_peak_mass`, `trigger_peak_xyz`,
     `trigger_suppressed`, `approach_target(_source)`, `closeup_outcome`,
     `closeup_red_pixels`, `closeup_red_points`.
   - `raw.approach_events`: one per trigger, with its outcome.
   - TRIAL_METRICS / CSV: `detected_via` (search_threshold / approach),
     `n_triggers`, `n_approaches`, `approach_successes`,
     `approach_plan_failures`, `t_approaches_s`, `t_failed_approaches_s`,
     `wall_approaches_s`, `approach_enabled`.
   - `summary.csv` and `summary_by_surface.csv`: `detections_via_approach`,
     `approaches`, ...

**Provisional choices (🟡, need team confirmation) and alternatives:**
- P = 0.5 within R = 0.3 m. 0.5 means "more likely here than everywhere
  else together". 0.3 m is about half the wrist footprint at 0.5 m
  (0.58 × 0.77 m), so a phone anywhere in the disc is in the close-up image.
  Alternatives: a higher P (fewer wasted close-ups, later detections); R
  tied to the footprint.
- Target from red depth, else the belief peak. Alternative: always the
  belief peak (one rule, but it ignores a direct measurement).
- Strong miss with factor 0.05 on the reached cells. Alternative: the D-030
  count likelihood at the wrist camera's range. It gives about the same
  factor, needs a wrist-camera count model we do not have, and would need
  calibration.
- Suppression until a new partial sighting. Alternatives: a fixed cool-down
  in looks; no suppression (relies on the strong miss alone; with a belief
  propped up by audio it could loop).
- Audio can trigger in method B. Alternative: require at least one red pixel
  in the triggering look, or any partial sighting so far. This keeps
  close-ups vision-triggered in both methods, so B's advantage would be only
  in where it looks.
- Found = 20 wrist red points. Alternative: the search detector's
  threshold. The wrist image is at 0.5 m, so any visible phone gives
  hundreds.
- Re-centre when red touches the border (3 px), at most once. Alternatives:
  - always re-centre when the cloud's median is more than ~0.1 m from the
    image centre (costs a close-up in several runs that grasped fine with
    0.26–0.32 m target errors);
  - accept the cut-off cloud (the first pilot: 2/40 grasp failures);
  - fit the phone's known size to a partial cloud.

**Evidence: a floor phone that fails before and succeeds after** (seed 2,
paired random start, reference room, `--phone X Y YAW --phone-top 0`,
logs in the agent-7 scratchpad `before_scan/`, `after_scan/`). Four floor
poses, both methods, smoke 0.6 and 0.9:
- *Before* (HEAD 11c11c8): 0/16 detected. All 16 were `not_detected` (60
  looks or "no view left"), each with 7–43 partial sightings, except
  pose (−1.7, −3.4) vision at 0.9 with 0.
- *After* (with the re-centre rule): 14/16 detected, all through a close-up
  after 1–2 partial sightings; 13/16 succeeded.
  - Two misses (vision only, smoke 0.9, poses (−1.7, −3.4) and
    (−2.5, 2.5)) never saw a red pixel in 60 looks, so nothing could
    trigger.
  - One grasp slipped: pose (0, 2.5), vision, smoke 0.6. The pose estimate
    was 3 mm off, the gripper touched the phone, and the phone stayed on
    the floor (`not_lifted`). This is a grasp-execution issue, not D-033
    (see E-6).
- *Pose (2.5, −3.0, 10°)*:

  | method, smoke | before | after |
  |---|---|---|
  | A, 0.6 | not detected (60 looks, 23 partial) | success, detected at look 27 by a close-up, time-to-grasp 116 s |
  | A, 0.9 | not detected (60, 27) | success, look 16, 86 s |
  | B, 0.6 | not detected (60, 43) | success, look 7, 54 s |
  | B, 0.9 | not detected (38, 22) | success, look 8 (a re-centred second close-up), 58 s |

  With `--no-approach` on the new code, all four runs repeat HEAD exactly
  (same looks and partial sightings), so the loop refactor changed nothing
  else. Before the re-centre rule, B at 0.9 had lifted the phone 13.8 cm,
  but it ended 3.2 cm from the pads: the cut-off cloud gave a 2.5 cm pose
  error.

**Pilot** (`run_trials --trials 5 --workers 4`, seeds 0–4: two
coffee-table phones (0, 1) and three floor phones (2, 3, 4), smoke
0/0.3/0.6/0.9, both methods; `outputs/trials/pilot_agent7/`). 40/40 rows
and raw logs, `pairing_ok`, 11 min wall with 4 workers (about 64 s per
run).

| method | smoke 0 | 0.3 | 0.6 | 0.9 | floor | furniture |
|---|---|---|---|---|---|---|
| A vision | 5/5 | 5/5 | 5/5 | 3/5 | 10/12 | 8/8 |
| B audio-visual | 5/5 | 5/5 | 5/5 | 5/5 | 12/12 | 8/8 |

- Mean time-to-grasp over successes:
  - A: 39 / 82 / 85 / 70 s;
  - B: 43 / 47 / 53 / 54 s.
- Mean looks: A 5.8 / 13.8 / 19.2 / 33.8; B 3.8 / 4.6 / 5.4 / 5.6.
- Failures: only A at smoke 0.9 on floor seeds 2 and 4. Both were
  `not_detected` after 60 looks with 0 partial sightings, so D-033 never
  had anything to act on.
- Close-ups:
  - A: 6 taken, 6 found the phone. 6 of 20 detections came through a
    close-up (5 of 10 on the floor).
  - B: 25 taken: 12 found the phone, 3 re-centred, 10 did not find it.
    12 of 20 detections came through a close-up (9 of 12 on the floor).
  - B also had 5 triggers with no reachable close-up.
  - 21 of B's 30 triggers came from the belief peak with no red in the
    triggering look, i.e. mostly from audio. A's 6 were 4 red-depth and 2
    belief-peak triggers, with no misses. So B spends close-ups on
    audio-only guesses; see the "red pixels required" alternative.
- A first pilot without the re-centre rule had 36/40. Its two extra
  failures were B floor phones with cut-off close-ups (`not_lifted`); the
  rule fixed both.
- The pilot is only 5 seeds: these are smoke tests of the pipeline, not
  results.

## D-034 Experiments use the single reference room; phone on any reachable surface ✅ (decided 2026-12-04, implemented 2026-12-04; weighting provisional 🟡)

**Supersedes D-027 for data collection.** Jhanny decided to drop randomized
room layouts and run all experiments in the reference living room. The
random-layout code from 6ce9fa5 stays in the repo (`--layout random`) but is
not used; V6's partial verification of it was discarded unreviewed.

**Phone placement:** sampled per seed over every reachable surface of the
reference room (floor and furniture tops, grasp feasibility checked), the
same for both methods. `phone_support` is logged so results are reported
overall and split by surface (floor vs. furniture). Reasoning (for the
report): a single hiding spot measures one configuration rather than
search; excluding the floor would be a selection bias, and D-033 handles
the floor case.

Rejected: furniture tops only (selection bias); coffee table only (one
configuration).

**Consequence:** results hold for one room; generalization across rooms is
future work (E-15, E-18 were tied to D-027).

**Implementation (agent 7, 2026-12-04).**
- *Runner.* `run_trials` defaults to `--layout reference --surface any`.
  The fetch scripts get `--random-phone --surface any` and sample the phone
  themselves (`wimp/phone_placement.py`, `sample_reachable_phone(...,
  layout=None)`).
  - `--surface floor|furniture` restricts the surface.
  - `--surface coffee_table` keeps the old paired coffee-table poses.
  - `--layout random` is the D-027 rooms.
  - `--no-approach` is the D-033 ablation.
  - New output: `summary_by_surface.csv`.
- *Draw.* The draw comes from the stream `[72, seed]` and depends only on
  the seed and the paired start pose, so both methods and all smoke levels
  get the same phone. `pairing_ok` checks this, with `phone_surface` and
  `phone_support` in every row. Each draw must:
  - fit on the support, with nothing in the 0.5 m column above it
    (`not_clear`);
  - be ≥ 1.2 m from the start (`near_start`);
  - allow a feasible known-pose fetch with the real planners: reachable
    wrist inspection (`no_inspection`), collision-free top-down grasps
    (`no_grasp`), a reachable parking pose (`no_parking`), an arm path
    stow → pregrasp (`no_arm_path`).

  Rejections are counted by reason and by support, and logged in
  `config.phone_placement`. The detection calibration is unchanged.
- *Weighting.* 🟡 With `--surface any` the seed first draws floor or
  furniture (0.5 / 0.5, `SURFACE_WEIGHTS`). Retries keep that kind and pick
  a support of the kind in proportion to its usable area, then a uniform
  position and yaw. So placed phones are floor or furniture with p = 0.5,
  uniform over the reachable area of that kind.
  - A first version drew the kind again at every retry. Over seeds 0–99 that
    gave 87 floor / 13 furniture, because furniture draws are mostly
    rejected. It was replaced.
  - Alternatives: area-weighted over all surfaces (floor ≈ 96 %); uniform
    over support boxes (D-027's rule, which counts the couch 4×); uniform
    over furniture pieces; fixed per-surface quotas per batch.
- *Distribution, seeds 0–99* (random start per seed, as in run_trials):
  - **45 floor, 55 furniture** (52 coffee table, 3 couch seat, 0 TV shelf).
  - 823 draws for 100 phones: **723 rejected (88 %)**, by reason:
    `no_inspection` 365, `not_clear` 339, `near_start` 12, `no_parking` 7
    (`no_grasp` and `no_arm_path` 0).
  - By support:

    | support | ok | no_inspection | not_clear | other rejections |
    |---|---|---|---|---|
    | couch seat | 3 | 271 | 217 | 11 (no_parking 7, near_start 4) |
    | coffee table | 52 | 89 | – | 5 (near_start) |
    | TV shelf | 0 | 5 | 118 | – |
    | TV top | 0 | – | 2 | – |
    | floor | 45 | – | 2 | 3 (near_start) |

  - In practice "furniture" means the coffee table. The couch seat is rarely
    reachable for the top-down wrist view (the coffee table blocks the base
    in front of it), and the TV shelf has the TV above it.
  - Sampling takes 23 s per seed on average, at most 170 s, inside each run.

## Planned experiments (to revisit once real challenges show up)

These choices were made to make progress. Jhanny noted that, since this is
an experiment, we should test alternatives when we hit real problems:

**Status 2026-12-03:** only E-9 has a runner (`wimp/adding_noise/run_trials.py`;
since D-029, 2026-12-04, its default is the main smoke-level comparison and E-9 is `--experiment blur`);
no results are committed yet. All others are not started; E-5 waits on
OPEN-1. *Update 2026-12-04 (agent 5, D-025, D-026, D-032):* every run
prints one `TRIAL_METRICS` line, also on failure, with all of the
proposal's metrics (success with the no-collision check, time-to-grasp,
viewpoints, coverage before detection) plus `failure_stage`, detection look
and time, and per-phase times; `run_trials` collects it together with
`SEARCH_STATS` and `BASE_MOTION` into one CSV row per run and writes a raw
per-look log per run, so most experiments below are a `run_trials` batch
with different flags plus a pandas cut of `trials.csv`.

- **E-1 Audio ablation (D-014):** audio used for search only vs. for search
  *and* base placement. Separates the two ways audio could help.
- **E-2 Base placement variants:** expected reachability vs. point-estimate
  sample+IK vs. fixed offset, under smoke.
- **E-3 Tie tolerance / commit threshold** (0.1 / 0.6, D-014): sensitivity
  check if re-parks turn out to be frequent.
- **E-4 Grasp scoring** (D-012): does the centre-of-mass term or the
  top-down term matter once grasps come from a noisy cloud?
- **E-6 In-hand twist:** the WSG pads touch through 1 mm contact spheres,
  so the phone can pivot about 10° about the vertical as the fingers close
  (the joint gap reaches about 9 cm instead of about 7.4 cm). Every lift
  still succeeds (16/16), but with noisy grasp poses this could cause drops.
  Options if it does: hydroelastic contact or wider pad geometry.
- **E-7 Motion quality:** after watching the replay, Jhanny noted that the
  motion "doesn't look too optimal". Likely causes: RRT-Connect paths are
  feasible but not shortest (random shortcutting only partly fixes this);
  stop-and-go timing (D-006) stops at every corner; turn-drive-turn edges
  (D-015) add turns. Options: RRT* or an A*-based base planner; smoother
  timing (e.g. TOPP-RA) that turns while driving where it is safe; a smarter
  parking spot that shortens the drive. Total drive time feeds the
  time-to-grasp metric, so this matters for the comparison.
- **E-8 RGB-D grasp robustness (D-017):** measure detection, pose-estimation,
  grasp, and lift rates across phone positions and yaw angles. Compare the
  current single top-down view with multi-view fusion if sparse or biased
  point clouds are a limiting factor.
- **E-10 Audio-assisted close-up RGB-D (D-018):** compare depth-only and
  fresh-audio local-view ranking for camera visibility, grasp success, and
  lift success. If the bounded local search does not help, test a richer
  reachable-view utility model.
- **E-9 Blur-based smoke proxies** — *side experiment since D-029*
  (2026-12-04): smoke is now the D-029 haze, and `run_trials` runs the smoke
  levels by default; the blur conditions below need `--experiment blur`.
  Implemented in `wimp/adding_noise/run_trials.py`. Compare the clear baseline with depth,
  color, and both-channel blur at three sigma levels with one kernel size.
  The runner defaults to 50 paired trials per visual/audio-visual condition;
  report detection and grasp success, time-to-grasp, and viewpoints.
  *Measured while calibrating (D-024), to keep in mind when reading E-9:*
  with this proxy, colour blur **helps** the red-pixel detector (more red
  pixels, range +0.2–0.3 m at σ 1–1.5), and depth blur only affects the
  voxel map, mostly by turning the edges of the robot's own arm into
  phantom obstacles. So the blur levels are not a "more smoke = harder"
  axis for detection. Since D-024 the planner uses the calibrated range of
  the trial's blur condition.
- **E-5 Base planner on the unknown map** (OPEN-1): A* on the 2D projected
  voxel map vs. RRT-Connect against the voxel map.
- **E-11 Audio noise sweep (D-021):** vary TDOA noise and echo probability to
  find where audio stops helping. Shows how much of method B's advantage
  depends on the chosen noise levels.
- **E-12 Car vs. skid-steer base (D-022, D-028):** `--car` vs. default
  (skid-steer), for planning failures and time-to-grasp. Each run prints
  `BASE_MOTION` lines (yaw turned, distance, peak speeds) to compare motion
  too. Fix the Reeds–Shepp families first (K-1), or the car loops.
- **E-13 Search voxel map parameters (D-023):** `UNKNOWN_PASS_PROB`
  0.9 / 0.98 / 1.0, voxel size 0.05 / 0.1 / 0.2 m, and planning field of
  view 90° vs. the camera's real ~75° (measured in D-024: 75.2° from the
  intrinsics, a phone is still counted up to 40.5° off-axis). Also an "occlusion off" ablation
  (`voxel_map=None` and the old miss update) to measure what D-023 adds.
  Report detection rate, viewpoints and time to detection. A first
  search-only check of the 75° field of view is in the K-1 table.
- **E-14 Turn cost in view selection (D-020, K-1):** `travel_time` × 1.5
  (to match D-006's executed timing), `LOOK_TIME`, and a heading-change
  penalty or lookahead. Report time to detection, looks, yaw turned and
  distance (`BASE_MOTION`). First search-only numbers are in the K-1 table.
- **E-15 Audio model tuned in one room, used in others (D-021, D-027)**
  (added 2026-12-04, Jhanny). Calibrate the audio noise the robot assumes
  in the reference room, then run method B in the randomized layouts
  without re-tuning. Tests whether audio still helps when the robot's noise
  model comes from a different room; the mismatch comes from the room
  changing, not from a number we picked. Needs D-027, and the true noise
  must actually depend on the room (see E-16) for this to show anything.
- **E-16 Geometry-dependent audio error (D-021)** (added 2026-12-04,
  Jhanny). Make the simulated error depend on the room: when the straight
  line from phone to microphones passes through furniture, bias the
  measurement toward a reflected path instead of adding only Gaussian
  noise; the robot keeps assuming plain Gaussian noise. Compare method B
  against method A with and without this, and report where audio-visual
  falls below vision-only. Realistic failure mode of sound localization
  (blocked direct path). Changes the sound model, Chenise's area: decide
  the reflection model with her before implementing.
- **E-17 Detection model variants (D-024).** The calibrated range model
  is pooled over floor and furniture and marginalised over the per-run
  threshold. Compare: (a) the run's own threshold (fits already in
  `data/calibration/detection_range.json`, `by_threshold`); (b) per-surface
  fits; (c) the count model n(d) ∝ d^−2.4 with log-normal scatter instead
  of the piecewise-linear form (fixes the σ 1.5 tail); (d) a count-aware
  belief update for partial sightings (D-024 options). *(c) and (d) are
  now the default (D-030, 2026-12-04); per-threshold and per-surface fits
  remain.* Report detection rate, looks and time to detection per smoke
  level using the shared reference calibration.
- **E-18 Calibrate in one room, test in others (D-024, D-030, D-027)** —
  *only with extra time*. Calibrate the detection model in the reference
  room only and run the randomized layouts without re-calibrating, to check
  that a sensor model measured in the test room does not flatter the
  results. Check first whether the concern is real.
- **E-20 D-031 provisional values.** `MAX_PLAN_RETRIES_PER_STEP` 5 / 10 /
  no cap; `OBSERVED_WINDOW_PX` 1 / 3 / 5; the hurdle's slope cap
  (`ZERO_SLOPE_MAX` 40 / m: smoke 0.6 and 0.9 sit on it); the search-step
  limit (30 for both methods; vision-only under smoke often runs out of
  steps, see D-031). Report detection rate, looks, failed plans and time
  to detection per smoke level. *Step limit since D-032.1:* trials run with
  60 looks and log `detection_look`, so the 30 / 45 / 60 cut is a filter on
  `trials.csv`, no re-run needed.
- **E-19 Smoke-aware vs smoke-unaware planner (D-024)** — *only with extra
  time*. The planner currently knows the trial's smoke level. Compare with a
  planner that always uses the clear-air model, to see how much that
  assumption matters.
- **E-21 D-033 ablation and values** (added 2026-12-04, agent 7). Run the
  same seeds with `--no-approach`, to separate what the close-up adds per
  method and surface. Sensitivity checks:
  - `P_APPROACH` 0.3 / 0.5 / 0.7 and `R_APPROACH` 0.2 / 0.3 / 0.4 m: wasted
    close-ups vs time to detection;
  - method B with the trigger restricted to looks with red pixels (audio
    alone cannot trigger);
  - the strong-miss factor 0.05 vs a wrist-camera count model.

  Read from `n_approaches`, `approach_successes` and `t_failed_approaches_s`
  in `trials.csv`.
- **E-22 Phone-surface mix (D-034).** The 0.5 / 0.5 floor / furniture
  weighting is a choice. Results are reported per surface, so any other mix
  is a reweighting of `summary_by_surface.csv`, with no re-run.

---

## Open decisions ⏳

- **OPEN-1: Base planner when the map is unknown** (voxel map built from
  depth). Options: A* / D* Lite on a 2D projection of the voxel map (treating
  unknown space as free or as occupied); RRT-Connect against the voxel map,
  with replanning as the map grows. Jhanny expects A*.
  **Status 2026-12-03:** the voxel map exists (`wimp/voxel_map_generation.py`,
  `wimp/voxel_map_functions.py`, plus `planning/conservative_base_map.py`).
  Since D-023 both fetch pipelines build a voxel map from the search camera's
  depth (`wimp/search_voxel_map.py`), but use it **only for occlusion in
  viewpoint scoring**: base planning, viewpoint collision filtering and arm
  planning all still check collisions against the full known scene
  (`PlanningScene`). So the robot still has a privileged map, like D-010's
  privileged pose. Either wire the voxel map in, or record "known map" as a
  stated simplification. Also, the proposal's "fraction of room explored"
  metric needs a map of what has been seen; the voxel map could supply it.

Resolved: OPEN-3 → D-020, OPEN-6 → D-019.

---

## Known issues (to fix later)

- **K-1 Robot turns in circles a lot during search** (Jhanny, watching
  `visual_fetch --seed 27` and `audio_visual_fetch --seed 1`, 2026-12-03).
  ✅ loops fixed 2026-12-03 (D-028 + a skid-steer planner fix); the
  remaining turning comes from how view selection scores turns, a team
  choice (options below). **Decision (Jhanny, 2026-12-04):** keep the
  current scoring; compare the alternatives as experiment E-14 during data
  collection. Measured with the commanded base during the
  search (`BASE_MOTION` search line; phone at (2.85, −0.3), yaw 20°):

  | Search phase, mean per run | Vision-only (10 seeds) | Audio-visual (5 seeds) |
  |---|---|---|
  | Before: car default (D-022) | 25.5 rad / 20.5 m, 22.8 looks | 11.3 rad / 12.3 m, 7.4 looks |
  | After: skid-steer default + direct edge | 18.5 rad / 9.7 m, 23.6 looks | 4.4 rad / 8.1 m, 7.4 looks |

  Causes, in order of size:
  1. **The car planner executed NBV's moves with loops** (fixed by D-028).
     NBV picks the same look poses whichever planner drives (its
     `travel_time` is a skid-steer turn–drive–turn estimate; vision seed 0
     looks from the same first 22 poses with both planners), but the car
     drives each move along a Reeds–Shepp path: per run, 1.3–2.9× the
     turning and 1.2–2.2× the distance a skid-steer base needs between the
     same poses (vision seed 0: 29.4 rad / 22.8 m vs. 20.7 rad / 10.6 m). With only 3
     of the Reeds–Shepp families (`tests/test_reeds_shepp.py` xfail), small
     heading changes become loops: one step turned −5.5 rad for a +0.79 rad
     change of heading.
  2. **Random detours in skid-steer plans** (implementation bug, fixed; D-005
     note). The skid-steer planner always ran RRT-Connect, and
     `step_toward`'s fallback shortcuts only 10 times, so a 45° turn in
     place could execute as 5.5 rad of turning plus 0.75 m of driving. It
     now uses the direct turn–drive–turn motion when that is collision-free.
     In search-only runs (5 audio-visual seeds) this cut search turning from
     6.8 to 4.4 rad and looks from 9.8 to 7.4, and seed 0 now detects the
     phone (before: not detected after 15 looks).
  3. **What remains is view selection, not the planner.** Vision-only turns
     about 0.8 rad per look, and about half of its moves (12 of 26 in seed
     0) are 45° turns in place to the neighbouring heading: it scans each
     spot. D-020's score makes that the cheapest option (a 45° turn is
     estimated at 1 s + 1 s look, vs. 2 s per metre of driving). About
     19 rad in about 24 looks is three full turns per search: it looks like
     circling, but it is a scan, not a loop.

  Search-only sensitivity runs (final planner code; 5 audio-visual seeds and
  vision-only seeds 0 and 1; one change at a time; yaw / distance / looks;
  "turn-only" = moves without driving):

  | Change | Audio-visual | Vision-only | Vision turn-only moves |
  |---|---|---|---|
  | none | 4.4 rad / 8.1 m / 7.4 | 18.9 rad / 9.9 m / 24 | 11.5 |
  | planning HFOV 75° (the camera's real) instead of 90° | 5.1 / 8.0 / 7.2 | 17.8 / 13.1 / 24 | 8.5 |
  | `LOOK_TIME` 3 s instead of 1 s | 5.6 / 7.6 / 6.2 | 18.9 / 15.9 / 26 (seed 0 not detected) | 10 |
  | `travel_time` × 1.5 (= D-006's executed time) | 4.6 / 7.5 / 6.8 | 17.3 / 9.9 / 24 | 11.5 |
  | old ban rule (D-020) | 4.4 / 8.2 / 7.4 | 18.9 / 9.9 / 24 | 11.5 |

  None of these changes the turning much. **Options (scoring changes, not
  implemented; team to decide):** (a) keep as is: scanning in place is
  reasonable, and the ~11 turn-only moves cost about 17 s of the ~65 s
  vision-only search drive; (b) make `travel_time` match the executed timing
  (× 1.5, which is the same as weighting the 1 s look time less):
  consistent with D-006; here audio-visual needed 6.8 instead of 7.4 looks
  and vision-only turned 1.6 rad less, the rest about equal; (c) planning
  field of view 75° (already in E-13): fewer
  turns in place but more driving; (d) a heading-change penalty or
  lookahead in D-020 if the scan is judged wasteful; (e) for the car
  (E-12): complete the Reeds–Shepp families and let NBV use the car's path
  cost. Suggested: (b), with (c) measured in E-13 and (b)–(d) in E-14.

- **K-2 Very fast, unrealistic spinning near the end of the animation;
  grasp misses by ~1 m** ✅ fixed 2026-12-03. Found by sampling the
  commanded base trajectory every 10 ms and logging the simulated base.
  Causes:
  1. **Yaw jumps of 2πk where two phases meet** (the spin and the misses).
     The search starts each move from the pose where the last one ended, so
     its yaw is continuous but unwound: with the car's loops (K-1) it reached
     −14.9 rad by detection in vision-only seeds 0/2/3/7. Phase 2 then set
     the robot pose to the chosen base pose (`inspection.q_base`,
     `approach.q_base`), whose yaw is written within about ±3π/2, and planned
     the next drive from there. Joined end to end, the yaw reference jumped
     by 4π (6 of the 7 vision-only runs that got that far) or 2π
     (audio-visual seeds 1 and 4) at the start of the parking drive, near
     the end of the animation. The yaw PD (p = 3000) chased the step: the
     simulated base spun at up to 48–55 rad/s (limit 0.8). In seeds 0/2/3/7
     (same search path) the spinning robot hit furniture and stopped 0.75 m
     from its parking pose: the 101.6 cm "phone-to-pads" misses. Seeds 4
     and 6 spun just as fast but got away with it.
  2. **Arm inspection on the wrong clock.** The arm went to the
     wrist-camera posture `inspection_drive_time` seconds after the *start*
     of the run, i.e. in the middle of the search drive, and the base never
     paused at the inspection pose.
  3. **Car timing overshoot.** `reeds_shepp.time_parameterize` interpolates
     its samples with cubic Hermite segments, which overshoot where an arc
     meets a straight: up to 0.855 rad/s commanded (7 % over W_MAX) in
     audio-visual seed 3.

  Fix: `sim.concat_base` joins base trajectories, shifting each one by the
  multiple of 2π that makes it start where the previous one ended (yaw is
  a continuous joint, so this is the same pose), and raises on any other
  gap; the pipelines also continue each phase from the pose where the drive
  actually ended (`fetch_timeline.end_pose`). `wimp/fetch_timeline.py`
  builds the executed timeline for both methods: the base stops at the
  inspection pose while the arm looks, and the arm is stowed whenever the
  base moves (time-to-grasp is computed the same way as before). The car
  planner slows a trajectory down uniformly if it would exceed V_MAX or
  W_MAX. `base_planner.base_motion_report` checks a base reference
  (continuity via 10 ms finite differences, peak speeds via derivatives);
  every fetch run prints `BASE_MOTION` lines for the search and the whole
  run, and a warning if a limit is exceeded. Tests:
  `tests/test_base_motion.py` (whole concatenated fetch plan with a wound-up
  start yaw, both planners: continuous, |yaw rate| ≤ W_MAX, speed ≤ V_MAX;
  the old joining jumps; timeline order), and the slow end-to-end tests
  assert the `BASE_MOTION` lines. **After:** commanded peak 0.800 rad/s and
  0.500 m/s in every run of the batch under K-3, simulated base peak
  0.81–0.83 rad/s (PD tracking), no grasp misses.

- **K-3 Car planner can run 8+ minutes** ✅ fixed 2026-12-03. Cause (stack
  dump of a stuck run): not the 5000 iterations as such, but RRT-Connect's
  CONNECT step looping forever. CONNECT keeps extending toward a target
  until it reaches it; with the Reeds–Shepp steering, a point part-way
  along the returned path can be *farther* from the target than the rest
  of the path (incomplete path families, K-1), so it never arrived. Fix:
  CONNECT now stops when a step does not get closer (never happens with a
  consistent steering function, so skid-steer and arm planning are
  unchanged), RRT-Connect takes an optional wall-clock budget checked every
  iteration and every CONNECT step, and `CarBasePlanner` uses 10 s per query
  and 120 s per run; then `plan()` returns None, `last_failure` says why,
  `[car planner] ...` is printed, and the fetch scripts add it to their exit
  message. The probe query (`test_car_inspection_planning_returns_within_time_budget`)
  now finds a plan in about 4 s (strict xfail removed). With skid-steer as
  the default (D-028), no run in the after batch below timed out (before: 4
  of 15 hung until the 900 s limit). The budgets are implementation limits:
  every successful car query in the D-023 batch took under 1.3 s.

  **Before/after batch** (phone at (2.85, −0.3), yaw 20°, default steps,
  900 s timeout, 3 runs in parallel in Docker; "yaw" and "dist" = total
  yaw turned and distance driven by the commanded base in the search phase,
  mean per run):

  | | Before (car default) | After (skid-steer default + K-2/K-3 fixes + D-020 ban rule) |
  |---|---|---|
  | Vision-only, 10 seeds: detected / success | 10 / 3 | 10 / **10** |
  | Vision-only: timeouts / grasp misses | 3 / 4 (misses at 101.6 cm) | 0 / 0 |
  | Vision-only: mean time-to-grasp (successes) | 96.6 s | 85.8 s |
  | Vision-only: wall time per trial | 54–78 s, 3 at 900 s | 56–69 s |
  | Vision-only: search yaw / dist | 25.5 rad / 20.5 m | 18.5 rad / 9.7 m |
  | Audio-visual, 5 seeds: detected / success | 5 / 4 | 5 / **5** |
  | Audio-visual: timeouts | 1 | 0 |
  | Audio-visual: mean time-to-grasp (successes) | 67.0 s | 60.0 s |
  | Audio-visual: wall time per trial | 38–57 s, 1 at 900 s | 37–50 s |
  | Audio-visual: search yaw / dist | 11.3 rad / 12.3 m | 4.4 rad / 8.1 m |

  Whole run (search to lift, runs that got there): vision-only 40.5 rad /
  25.3 m before, 21.1 rad / 11.4 m after; audio-visual 20.3 rad / 17.7 m
  before, 8.3 rad / 10.5 m after. Every after run printed `BASE_MOTION ...
  "ok": true` with commanded peaks of 0.800 rad/s and 0.500 m/s. Before,
  vision-only time-to-grasp is the mean of only 3 successes. The table is
  one phone pose with 15 runs, so it shows the bugs are gone, not how the
  methods compare.

- **K-4 `run_trials` workers share Meshcat port 7000** ✅ fixed 2026-12-04
  (agent 5). Parallel runs crashed and were logged as failed trials (test
  suite finding). *Observation (D-031 batch, not a fix):* 30 fetch runs,
  5 at a time in one container with `MESHCAT_PORT` unset, did not crash;
  Drake moved each to the next free port (7000–7004). **Fix:** trial runs
  do not need a viewer: `run_trials` passes `--no-meshcat` to every run
  (the fetch scripts then never call `start_meshcat`), and it also removes
  `MESHCAT_PORT` from every run's environment, so even a run that did open
  Meshcat would get a free port. The strict-xfail test
  `test_concurrent_trials_do_not_share_a_fixed_meshcat_port` now passes
  (marker removed), plus `test_run_one_passes_trial_flags_and_never_a_meshcat_port`.
  *Verified (V5, 2026-12-04):* a 24-run batch with 4 workers in one
  container. No run log mentions Meshcat, and every run printed its metrics
  line.

- **K-5 Near-clip artefact: red phone pixels with a depth of 0.1 m** ✅ fixed
  2026-12-04 (D-031). Seen in agent 4b's batch: three runs detected the
  phone from (3.5, 0, π) and then aimed the D-017 handoff at (3.12, −0.07,
  0.80) instead of the table. **Cause:** both camera stand-ins sit inside
  the WSG gripper. The D-016 search camera (0.3 m forward, 0.9 m up on the
  base) is inside the stowed gripper, the D-017 wrist camera at the origin
  of the wrist-camera box; the gripper body is 2–10 cm in front of the lens
  and the fingers reach 0.10–0.14 m. The 0.1 m near clipping plane hid the
  body and cut the fingers open. Through the cut the renderer sees the
  fingers' inner (back) faces: VTK's colour pass culls back faces (the WSG
  glTF meshes are single-sided) and draws the room behind them, but the
  depth and label passes do not. So every search image had 4,720 px (rows
  192–239, about 6 %) whose depth said 0.10–0.14 m while the colour showed
  the room (the wrist camera: 4,759 px). From (3.5, 0, π) the phone shows up
  in exactly that region: 197 of its 270 red pixels got a depth of about
  0.1 m. **Fix (at the cause):** `hide_gripper_from_renderers()` in
  `wimp/perception/zed_detector.py` removes the perception role from the
  `wsg` and `zed_camera` model instances' geometry, for both cameras
  (`render_gripper=True` restores the old renders for diagnostics). The
  renderer is created with `force_to_pbr=True`: any glTF in the scene
  switches VTK to PBR lighting, so without it hiding the gripper's glTF
  would change the lighting of the whole image. The arm and base stay
  rendered (real self-occlusion, the same in colour and depth). **After:**
  from (3.5, 0, π), 523 red pixels, all with depth 0.49–0.53 m, handoff
  target (2.825, −0.278, 0.467) vs. the true (2.85, −0.3, 0.458), and an
  inspection plan is found. Colour is unchanged except for the two finger
  tips (2,090 px in the bottom rows) and wrist-camera red points are
  unchanged (1,960 at the tested inspection pose). **Safety net (extra):**
  red pixels with depth < `MIN_RED_DEPTH` = 0.2 m are dropped from the
  handoff points with a printed warning (never triggered after the fix).
  **Side effects:** the calibration was re-run (42 more accepted poses,
  D-024); the D-024 phantom-voxel source ("stowed arm, 6 % of the image")
  was this artefact. Tests: `tests/test_near_clip.py`.

- **K-6 Camera stand-ins sit inside the gripper** (found with K-5; team
  decision, not changed). With the gripper hidden from the renderers the
  images are consistent, but a real ZED in that spot would see the gripper,
  and the stowed gripper still occupies the space in front of the search
  camera. Options: (a) keep as is (the stand-ins are placeholders, D-016 /
  D-017, until Chenise's robot description fixes the real mounts); (b) move
  the search camera above or beside the gripper (changes every view, so
  the NBV cache and the calibration must be re-run); (c) render the gripper
  but cull back faces in depth as well (not available in Drake's VTK
  parameters). Suggested: (a) until the real mounts exist.

- **K-7 Collision checker aborted for about 1 % of phone poses** ✅ fixed
  2026-12-04 (D-031 batch: vision-only, smoke 0, seed 1 crashed after
  detection with `collision_checker.cc:599 ... 'test_interpolated_q(index)
  == default_q(index)' failed`). Drake's `SceneGraphCollisionChecker`
  demands that interpolating the default configuration with itself returns
  it bit for bit; the interpolation re-normalises each floating body's
  quaternion, and for about 1 % of rotations (22 of 2,000 random yaws on
  the table) that changes the last bit. `GripperChecker(X_WO_est)` sets the
  phone to its estimated (arbitrary) pose, so ~1 % of Phase-2 runs of both
  methods aborted the whole process. Fix:
  `planning_scene.stabilize_default_quaternions()` replaces each default
  quaternion by its re-normalised value (a ~1e-16 change) before the checker
  is built, in `GripperChecker` and `PlanningScene`. Tests in
  `tests/test_grasping.py` (one finds an unstable yaw and builds both
  checkers in a subprocess; it aborts without the fix).

- **K-8 Search stuck next to a wall: reachable views banned as
  unreachable** ✅ fixed 2026-12-04 (D-031 batch: vision-only smoke 0.6
  seeds 0, 3, 4 reached (−0.77, 4.64, 0.06) along the north wall, then
  failed 78–133 plans and 7–13 capped steps; seed 4 never moved again).
  There the base cannot turn in place, so every direct candidate move of
  `step_toward` fails, and its RRT fallback had only 80 iterations, which
  never found "drive out, then turn". Every view was banned as unreachable
  (D-020), although the full planner reaches it. Fix: the fallback uses
  `FALLBACK_RRT_ITERATIONS` = 500 (`wimp/search_loop.py`; found a motion
  toward 6 of the 10 views it had failed on, ≤ 0.7 s each; a failing
  fallback now costs ~0.9 s instead of 0.1 s). Test:
  `test_step_toward_escapes_a_pose_where_the_base_cannot_turn`.
  Pre-existing in `step_toward`; exposed by D-031's whole-room loop, which
  took the smoke-0.6 vision-only search along the north wall (and, since
  failed plans no longer use steps, the robot kept trying from there
  instead of running out of steps).
