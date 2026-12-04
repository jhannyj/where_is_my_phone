# Where Is My Phone? — 6.4210 Final Project (Team 2.1)

Audio-guided search and grasping with a mobile manipulator (KUKA iiwa on a
mobile base) under visual occlusion ("smoke"), simulated in Drake. Full
proposal: `6.4210_Group 2.1_Proposal.pdf`.

## The goal

Compare two methods for finding and grasping a phone-shaped cuboid hidden in a
living room:

- **(A) vision-only search**: viewpoint selection from a voxel map
  (free / occupied / unknown), color-segmentation detection.
- **(B) audio-visual search**: same as A plus a noisy bearing + loudness
  estimate toward the phone (Gaussian noise + outliers).

Each method runs at smoke levels 0.0 / 0.3 / 0.6 / 0.9, ~50 trials each.
Metrics: success rate (find, navigate, lift 10 cm without collision),
time-to-grasp, viewpoints visited, fraction of room explored before detection.

Pipeline per the proposal: perception (depth → voxel map, color segmentation,
smoke noise, mic at the end-effector) → search & motion planning (viewpoint
selection, base navigation, arm motion) → grasping (antipodal candidates,
optimization IK, diff-IK approach) → state machine coordinating everything.

## How we work (IMPORTANT — read before making changes)

1. **Every robotics-algorithm choice must be explainable by the team.** Course
   policy: AI coding help is allowed, but we must own and justify every
   robot-level design choice (e.g. RRT vs trajectory optimization, antipodal vs
   force-closure grasp scoring). Implementation details (data structures,
   Drake API calls) do not need this treatment.
2. **When such a choice comes up, stop and present the options** to the user
   with trade-offs and a recommendation, and let them decide. Do not silently
   pick an algorithm.
3. **Record every decision in [`docs/DECISIONS.md`](docs/DECISIONS.md)**:
   the options considered, what was chosen, why, and what would make us
   revisit it. This file is what we will draw on for the report and for
   answering staff questions, so keep it current.
4. Many choices are made "for now" to make progress. This is an
   experiment, so when we hit real challenges, revisit them and test
   alternatives. Keep the list under "Planned experiments" in
   `docs/DECISIONS.md` current.
5. Code written as a stand-in (e.g. the placeholder robot) must be clearly
   marked as such so it can be swapped for the teammates' real components.

## Current target

**Experiments and data.** Both methods run end to end: method A
(`wimp.visual_fetch`) and method B (`wimp.audio_visual_fetch`) search, detect
the phone from rendered images, estimate its pose from wrist RGB-D, and grasp
and lift it. Jhanny owns data collection and presentation: collect as much
useful data as possible, show it several ways, then trim to what is
presented.

Simplifications so far: the robot knows its own pose exactly (no vSLAM;
D-010), and it plans base and arm motion against the full known scene, not
the voxel map (OPEN-1; the voxel map built during search is used only for
viewpoint occlusion, D-023). Smoke is distance-based haze on both cameras
(D-029, `--smoke LEVEL`); the old image-blur proxy is a side experiment (E-9).

**Status 2026-12-04: fixes done, ready for data collection** (see
`docs/FIX_PLAN.md` for the plan and the command). `wimp.adding_noise.run_trials` runs paired 50-trial
comparisons over the smoke levels 0 / 0.3 / 0.6 / 0.9 (`--experiment blur`
for the E-9 blur proxies) in the single reference room with the phone
sampled per seed over every reachable surface, floor or furniture (D-034;
random rooms, D-027, only with `--layout random`), both methods with the
D-033 approach on partial sighting (wrist close-up once the belief is
confident; `--no-approach` = ablation), the D-032 protocol (60-look budget, turn to the view's heading
before a look, paired random starts) and full logging:
D-025 explored metrics, D-026 collision-checked success, one row per run
plus a raw per-look log (see "Running a batch" below). Two 24-run pilots
exist (reference room; random rooms, verified independently: D-032
"Verification (V5)"); no full results yet. Several metric and protocol
choices are still provisional (D-025, D-026, D-032). D-019 to D-022 were recorded after the fact
and need their authors to confirm.

## Team and ownership (from the proposal)

- **Akua Yeboah**: Drake environment, obstacles, image processing, point
  clouds, state machine integration, target detection.
- **Chenise Harper**: robot description (the real mobile manipulator), sound
  model, smoke simulation, grasp generation, acoustic guidance.
- **Jhanny Jimenez Feliz**: voxel mapping, base and arm motion, IK, viewpoint
  selection, experiment logging.

## Repo layout

- `living_room_scene/` — room + furniture SDFs and `living_room_scene.dmd.yaml`
  (package name `living_room`; x, y in [-5, 5] m, floor at z = 0).
  `wimp/layout.py` places the furniture for each seed, `wimp/scene.py`
  loads the matching environment in every Drake diagram, and
  `wimp/phone_placement.py` checks support and known-pose reachability.
- `models/` — package `custom_models`: the robot (`mobile_base.sdf`,
  `mobile_manipulator.dmd.yaml` = base + iiwa 14 + WSG gripper + ZED camera,
  `zed_camera.sdf`) and `nav_scene.dmd.yaml` (living room + robot).
  `view_robot.py` (repo root) shows the robot alone.
- `wimp/` — Python code. `planning/rrt_connect.py` (generic RRT-Connect +
  shortcutting), `planning/base_planner.py` ((x, y, yaw) planning with Drake
  collision checking, time parameterization), `planning/planning_scene.py`
  (shared collision checker), `planning/arm_planner.py`, `grasping/`
  (antipodal sampling, floating-gripper filter, IK / diff IK, base
  placement), `sim.py` (simulation + PD control), `drive_to_goal.py` and
  `fetch_phone.py` (demos; fetch_phone = known-pose grasp-and-lift),
  `calibrate_detection.py` (D-024 / D-030: detector hit rate and red-pixel
  counts vs distance per smoke level and blur condition -> the planner's
  detection range and the belief update's count model).
  `planning/car_base_planner.py` + `reeds_shepp.py` (car-like base planner,
  D-022, selected with `--car`; skid-steer is the default, D-028),
  `planning/conservative_base_map.py`.
  `perception/` (red-pixel detector `zed_detector.py`, wrist RGB-D
  `wrist_camera.py` / `inspection.py`, TDOA `audio_sensor.py` /
  `audio_belief.py`). `NBV_Selection.py` + `grid_collisions.py` (belief grid
  and viewpoint selection), `search_voxel_map.py` (free/occupied/unknown map
  built from the search camera's depth at every viewpoint in both pipelines;
  gives viewpoint selection its occlusion and the belief update its observed
  visibility, D-023) on top of `voxel_map_*.py` (voxel map core; base and arm
  planning do not use it). `search_loop.py` (the Phase 1 search loop both
  methods share, D-031; prints a `SEARCH_STATS {json}` line),
  `visual_fetch.py` (method A), `audio_visual_fetch.py`
  (method B; same loop plus an audio update per step), `audio_fetch.py`
  (audio-only demo). `adding_noise/`
  (`smoke.py` D-029 haze, `blur.py` E-9 blur proxy, `run_trials.py`
  experiment runner). Every fetch run prints one `TRIAL_METRICS {json}`
  line, also on failure (`trial_log.py`: keys, D-025 explored metrics,
  raw per-look log schema); `fetch_trial.py` (random / given start pose
  D-032.4, contact-checked simulation and scoring D-026; `sim.py` holds the
  `ContactMonitor`), `filmstrip.py` (search-camera images -> one PNG).
  Replays and outputs go to `outputs/` (gitignored).
- **Running a batch:** `./docker_run.sh python -m wimp.adding_noise.run_trials
  --trials 5 --workers 4` (default 50 trials x 4 smoke levels x 2 methods,
  60 looks, reference room, phone sampled per seed over all reachable
  surfaces (`--surface any|floor|furniture|coffee_table`), paired random
  starts, D-033 on (`--no-approach` off); trial runs never open Meshcat).
  `--layout random` uses the D-027 random rooms instead. Output:
  one folder `outputs/trials/<date-time>/` with `manifest.json`,
  `trials.csv` (one row per run: every TRIAL_METRICS key + `search_*` +
  `motion_*`), `summary.csv`, `summary_by_surface.csv` (floor vs
  furniture), `failures.csv`, `logs/`, `raw/<run>.json|.npz`. Details in
  README ("Smoke experiment"). D-033 code: `wimp/search_approach.py`.
- `data/calibration/` — versioned calibration data the code loads
  (`detection_range.json`), with its raw counts (CSV) and plot (PNG).
  Regenerate with `python -m wimp.calibrate_detection`.
- `tests/` — pytest tests.
- `docs/DECISIONS.md` — algorithm decision log (see above).
- `README.md` — environment setup (uv + Python 3.13 venv, `drake`,
  `manipulation`).
- Jhanny's machine is an **Intel Mac: Drake does not run natively there**.
  Run everything through `./docker_run.sh <cmd>` (Meshcat on localhost:7000).
  The docker CLI lives in `/Applications/Docker.app/Contents/Resources/bin`
  (add it to PATH if `docker` is not found).
