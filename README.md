# Where Is My Phone?

Audio-guided search and grasping with a mobile manipulator (KUKA iiwa 14 on a
skid-steer mobile base, WSG 50 gripper, wrist RGB-D camera) under visual
occlusion, simulated in Drake. 6.4210 final project, Team 2.1.

**Current status:** the known-pose fetch demo drives to the phone, grasps it
and lifts it (16/16 random poses on the coffee table). The visual and
audio-visual fetch demos use rendered red-pixel detection for search and a
modeled wrist RGB-D observation to estimate grasp geometry. Visual search
remains visual-only; audio-visual search uses its fused location belief.
These search-to-grasp paths are experimental and are still being
validated. Smoke is simulated as distance-based haze on the cameras
(D-029), and a paired-trial runner compares the two methods over the smoke
levels 0 / 0.3 / 0.6 / 0.9. Every robotics design choice and its
reasoning is in [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 1. Pick your setup path

| Your machine | Use |
|---|---|
| Mac with **Apple Silicon** (M1–M4) on **macOS 26** or newer | [Native setup](#2a-native-setup-apple-silicon-mac-linux-wsl) |
| Linux, x86_64 or ARM, **Ubuntu 22.04+** (glibc 2.34+) | [Native setup](#2a-native-setup-apple-silicon-mac-linux-wsl) |
| Windows | [Native setup](#2a-native-setup-apple-silicon-mac-linux-wsl) inside [WSL 2](https://learn.microsoft.com/en-us/windows/wsl/install) with Ubuntu 22.04+ |
| **Intel Mac**, or Apple Silicon on macOS older than 26, or anything else | [Docker setup](#2b-docker-setup-any-machine) |

Why: we pin `drake==1.58.0`, so everyone runs the same API, and that version
only ships wheels for Apple Silicon macOS 26+ and Linux (glibc 2.34+), with
Python 3.12+. Not sure which Mac you have? Apple menu → About This Mac
("Chip: Apple M…" means Apple Silicon).

---

## 2a. Native setup (Apple Silicon Mac, Linux, WSL)

Requires `git` and [uv](https://docs.astral.sh/uv/getting-started/installation/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new terminal).

```sh
git clone https://github.com/jhannyj/where_is_my_phone.git
cd where_is_my_phone
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

Check the install (should print `drake 1.58.0` and then `5 passed`):

```sh
python -c "import pydrake.all, manipulation; from importlib.metadata import version; print('drake', version('drake'))"
python -m pytest -q tests
```

Every later session: `cd where_is_my_phone && source .venv/bin/activate`.
Run all commands **from the repo root** (the code finds models relative to it).

> **Path note:** Drake downloads robot models (iiwa, gripper) with a script
> inside the venv, and fails if the venv path contains spaces or special
> characters. If your clone lives under such a path, put the venv elsewhere:
> `uv venv --python 3.13 ~/venv_wimp && source ~/venv_wimp/bin/activate`.

## 2b. Docker setup (any machine)

1. Install [Docker Desktop](https://docs.docker.com/desktop/) (on Mac, pick
   the build for your chip) and **start it**: the whale icon in the menu bar
   must say it's running.
2. Clone the repo:
   ```sh
   git clone https://github.com/jhannyj/where_is_my_phone.git
   cd where_is_my_phone
   ```
3. Prefix every command in this README with `./docker_run.sh`:
   ```sh
   ./docker_run.sh python -m pytest -q tests
   ```
   The first run builds the image, which downloads about 1 GB and takes a few
   minutes. The first simulation also downloads the robot models into a
   cached Docker volume. Later runs start in seconds.

Notes:
- The repo is mounted into the container, so code edits on your machine take
  effect immediately. Only rebuild after changing `requirements.txt` or the
  `Dockerfile`: `REBUILD=1 ./docker_run.sh python -m pytest -q tests`.
- Meshcat (the 3D viewer) is published on **http://localhost:7000**.
- Inside the container the repo is at `/work`, so "replay saved to
  /work/outputs/…" means the `outputs/` folder of your clone.
- `./docker_run.sh bash` gives you a shell inside the container.
- **`docker: command not found` on Mac** even though Docker Desktop is
  running: add its CLI to your PATH:
  `export PATH="$PATH:/Applications/Docker.app/Contents/Resources/bin"`
  (put it in `~/.zshrc` to keep it).
- On Windows, run `docker_run.sh` from a WSL terminal, or use the native
  setup inside WSL instead.

---

## 3. Running things

Native: run the commands as shown. Docker: put `./docker_run.sh` in front.

### Fetch the phone: drive, grasp, lift (the main demo)

```sh
python -m wimp.fetch_phone                        # phone at its default pose (skid-steer base)
python -m wimp.fetch_phone --car                  # Reeds-Shepp car steering (no spinning in place)
python -m wimp.fetch_phone --car --radius 0.5     # custom car turning radius in meters (default 0.6)
python -m wimp.fetch_phone --phone 2.7 0.2 135    # phone at x, y (m), yaw (deg) on the coffee table
python -m wimp.fetch_phone --verbose              # also print a grasp timeline
python -m wimp.fetch_phone --wait                 # keep the live viewer open at the end
```

It plans everything first (usually 2–10 s; occasionally about 40 s when
the parking search has to try many spots), then simulates the roughly 45 s
motion (about 10–30 s of wall time), then prints a verdict:

```
phone z 0.459 -> 0.605 (lift 14.6 cm) | phone-to-pads 0.7 cm | ...
SUCCESS (lifted >= 10 cm: True, in hand: True)
replay saved to .../outputs/fetch_phone.html
```

Valid `--phone` positions lie on the coffee table: x in [2.55, 3.05],
y in [-0.55, 0.55] (the table top spans x 2.5–3.1, y −0.6–0.6, z = 0.45).
`--seed N` changes the random sampling in the planners.

### Search and fetch using camera-derived grasp geometry

```sh
python -m wimp.visual_fetch                      # method A (vision only)
python -m wimp.audio_visual_fetch                # method B (audio + vision)
python -m wimp.visual_fetch --steps 40           # search-step (look) limit (default 60, both; D-032.1)
python -m wimp.visual_fetch --smoke 0.6          # smoke level 0 (default) .. 1 (D-029)
python -m wimp.visual_fetch --car --radius 0.6   # car-like base instead of skid-steer
python -m wimp.visual_fetch --random-start --seed 3     # start pose drawn from the seed (D-032.4)
python -m wimp.visual_fetch --start 0 -3 90      # start at x, y (m), heading (deg)
python -m wimp.visual_fetch --trial-log outputs/run.json  # raw per-look log (+ run.npz)
python -m wimp.visual_fetch --camera-dir outputs/cam      # save look_NN.png + filmstrip.png
python -m wimp.visual_fetch --no-meshcat         # no viewer (what run_trials uses)
```

Without `--start` / `--random-start` the robot starts at (−3.5, 0, 0) as
before. `--random-start` draws a collision-free (x, y, heading) from the
seed alone, so both methods (and every smoke level) start at the same pose
for the same seed. When a move stops short of the chosen view, the robot
turns in place to the view's heading before looking (D-032.2; logged as
`Step NN (turn)` lines; the car planner cannot turn in place and looks from
where it stopped).

Every run ends with one `TRIAL_METRICS {json}` line, **also when it
fails** (search without detection, a planning failure, an exception, or
the wall-clock limit `--time-limit-s`): `failure_stage` (a short code:
`layout_generation`, `phone_placement`, `not_detected`, `handoff`,
`approach`, `inspection`, `wrist_camera`, `grasp_candidates`, `arm_plan`,
`parking`, `not_lifted`, `collision`, `timeout`, `exception`) and
`failure_reason` say why. Only a hard kill can end a run without the line.
`success` (D-026) = phone lifted ≥ 10 cm, within 3 cm of the pads at the end,
**and** no robot–environment contact anywhere in the simulated run
(`collision_free`; the first colliding body pair, phase and time are logged
and printed as `CONTACTS (D-026)`); `success_lift_only` is the old
criterion without the contact check. The full key list and the explored
metrics (D-025: `coverage_before_detection` etc.) are documented in
`wimp/trial_log.py`.

Both run the same search loop (`wimp/search_loop.py`, D-031): greedy
next-best view over the whole room, one look per step; method B only adds
an audio update of the belief before each step. A view the base cannot
plan to is banned and the next one is tried without using a step. Each run
prints a `SEARCH_STATS {json}` line (looks, failed plans, capped steps,
partial sightings, stop reason) after the search.

`--smoke LEVEL` hazes both cameras (search and wrist): each pixel fades
toward smoke grey with its distance, and its depth return drops out with
the same probability (D-029). Audio is unaffected. `--show-camera` saves
every search-camera image to `outputs/<demo>_camera_smoke<LEVEL>/look_NN.png`
and adds the looks to Meshcat as coloured point clouds (`camera/look_NN`,
only the last one visible; toggle the others in the Meshcat tree). To see
the smoke, compare

```sh
./docker_run.sh python -m wimp.visual_fetch --smoke 0 --show-camera --wait
./docker_run.sh python -m wimp.visual_fetch --smoke 0.9 --show-camera --wait
```

Both use the skid-steer base planner by default (D-028); `--car` selects the
Reeds-Shepp car planner (`--skid-steer` is still accepted and does nothing).
Each run prints `BASE_MOTION` lines (search phase and whole run): total yaw
turned, distance driven, peak speeds, and `ok` = continuous and within the
base speed limits.

Each demo keeps its own belief during search. After every look that does
not reach the red-pixel threshold, the belief is updated with the likelihood
of the red-pixel count actually seen (D-030): no red lowers the cells the
camera saw, and a few red pixels (a partial sighting, logged as
`PARTIAL SIGHTING`) raise the cells at the distance that explains them.
Once the red-pixel threshold is reached, NBV stops and the detected red pixels with valid depth estimate a
coarse world location for a reachable top-down wrist-camera view. The wrist
camera's RGB-D cloud then estimates the phone's center and yaw before
generating grasps. The audio-visual demo also takes one fresh microphone
measurement after approaching the depth estimate and uses the updated
location posterior to rank reachable wrist-camera views near that depth
estimate. The visual-only baseline remains audio-free.
The audio-visual demo additionally uses its existing synthetic audio
measurements during search; the visual demo does not use audio. The modeled
camera and renderer are simulation stand-ins, not live ZED hardware.

### Smoke experiment (paired trials)

Smoke is distance-based haze on the rendered search and wrist cameras
(D-029, `wimp/adding_noise/smoke.py`): a pixel whose surface is `d` metres
away keeps the fraction `t = exp(-density * d)` of its colour and turns grey
for the rest, and its depth return drops out (no data) with probability
`1 - t`. The density is the smoke level per metre (level 0.9 = 0.9 / m), so
far objects lose their colour first and the phone's detection range shrinks
with smoke (clear air: up to about 3 m; smoke 0.9: about 1.5 m).

Run the full paired experiment inside Docker, in the reference living room
with a reachable phone pose sampled per seed (D-034):

```sh
./docker_run.sh python -m wimp.adding_noise.run_trials
# a small pipeline check (40 runs with 4 workers, about 10 min):
./docker_run.sh python -m wimp.adding_noise.run_trials --trials 5 --workers 4 \
  --output-dir outputs/trials/pilot
```

By default this runs **50 paired trials** for visual-only and audio-visual
search at the smoke levels `0`, `0.3`, `0.6` and `0.9` (400 fetch runs;
`--smoke-levels` picks other levels), each with a **60-look search budget**
(D-032.1; `--steps`) and a **random start pose** (D-032.4; `--fixed-start`
for the old fixed start). Trial *i* uses seed `--seed + i - 1` for every
method and level. The seed fixes the reachable phone pose, start pose and
red-pixel threshold (checked across runs by `pairing_ok` in the manifest).
The phone is sampled over every reachable surface of the reference room
(`--surface any`, the default: floor or furniture top with probability 0.5
each, then uniform over the reachable area of that kind; every draw is
checked for a feasible known-pose fetch: inspection, grasp, parking, arm
path). `--surface floor` / `furniture` restrict it; `--surface
coffee_table` gives the old paired coffee-table poses. `phone_surface` and
`phone_support` are in every row, and `summary_by_surface.csv` splits the
summary by surface. Both methods use the D-033 approach on partial sighting
(a wrist-camera close-up once the belief is confident about one spot);
`--no-approach` turns it off for an ablation. Randomized rooms (D-027) stay
available with `--layout random` (plus `--furniture-count`,
`--aisle-width`) but are not the default. Trial runs never open
Meshcat (`--no-meshcat`, and `MESHCAT_PORT` is removed from their
environment), so parallel workers cannot collide on a port (K-4).

For a single visual replay of a batch run (seed 2: a floor phone, at smoke
0.9), run this inside the repo and open `localhost:7000`:

```sh
./docker_run.sh python -m wimp.visual_fetch --random-phone --surface any --seed 2 \
  --random-start --smoke 0.9 --show-camera --wait
```

A fixed floor phone that only the D-033 close-up finds in smoke (the
"after" case of the D-033 check; add `--no-approach` for "before"):

```sh
./docker_run.sh python -m wimp.visual_fetch --phone 2.5 -3.0 10 --phone-top 0 \
  --seed 2 --random-start --smoke 0.9 --show-camera --wait
```

Use `wimp.audio_visual_fetch` for the paired method. Match the batch's
layout settings, `--surface`, start mode, seed and smoke or blur flags to
reproduce its setup.

For a denser random room, add `--furniture-count 9` to either fetch demo
or the batch runner. The default is six pieces. Use `--aisle-width METRES`
to change the minimum gap between furniture footprints from 1.2 m. Both
options apply to randomized rooms, and the manifest and trial log record
the settings. If the requested arrangement cannot fit, try fewer pieces or
a smaller gap. To add furniture types, put each model's SDF in
`living_room_scene/` with a `base_link` and add its conservative XY footprint
to `FURNITURE` in `wimp/layout.py`.

Randomized layouts use `outputs/nbv_cache/<layout_id>.npz` for the shared
NBV grid (about 100 MB per layout). The reference room uses its existing
`outputs/nbv_cache.npz` path.

Everything goes into one batch folder, by default
`outputs/trials/<date-time>/` (written as the runs finish, so a stopped
batch keeps what it has):

- `manifest.json`: git commit and dirty files, the arguments, the
  calibration file's SHA-256, start / finish time, conditions, layout ID and
  furniture placements by seed, CSV columns, and the run counts and pairing
  check at the end. `pairing_rows_with_identity` counts rows with the full
  layout, start, phone and threshold fields available for the check.
- `trials.csv`: one row per run. Runner columns (`run_id`, `method`,
  `smoke`, `seed`, `phone_*`, `random_start`, `steps`, `detected`,
  `success`, `return_code`, `timed_out`, `failure_reason`, `log_file`,
  `raw_log`, ...), then **every `TRIAL_METRICS` key** (e.g.
  `success_lift_only`, `collision_free`, `first_collision_pair`,
  `failure_stage`, `detection_look`, `detection_time_s`,
  `coverage_before_detection`, `voxel_known_fraction`, `phone_est_error_m`,
  `t_search_s` … `t_lift_s`, `layout_id`, `phone_z`, `phone_surface`,
  `phone_support`, `start_x/y/yaw_deg`, `threshold_px`), then
  `search_*` (the `SEARCH_STATS` line) and `motion_search_*` /
  `motion_all_*` (the `BASE_MOTION` lines). `failure_stage` also takes the
  runner's own values `timeout` (hard kill, no metrics), `crash`,
  `no_metrics`; `trial_metrics_lines` is the number of `TRIAL_METRICS`
  lines the run printed (always 1 unless it was killed or crashed; the
  manifest's `runs_with_one_metrics_line` counts them).
- `summary.csv`: per method and condition: detection, success,
  lift-only success and collision-free rates (collision-free over the runs
  that were simulated, i.e. reached the grasp; a run that never detects is
  not simulated), mean / median time-to-grasp over successes, mean looks
  (all runs), detection look and time (detecting runs), coverage metrics
  (looks before detection, or all looks if none detected), voxel
  known-fraction, failed plans, timeouts and crashes, and the D-033
  counts (`detections_via_approach`, `approaches`, `approach_successes`,
  `approach_plan_failures`, mean approaches and time in approaches).
- `summary_by_surface.csv`: the same, per `phone_surface` (floor /
  furniture).
- `failures.csv`: per method and condition, the count of each outcome
  (`success` or a `failure_stage`).
- `logs/<run_id>.log`: the full output of each run.
- `raw/<run_id>.json` (+ `.npz`): the raw per-trial log (schema
  `wimp-trial-log/1`, documented in `wimp/trial_log.py`): the room, phone and
  reachability witness, along with one record per
  look (`kind` search or D-033 `closeup`, pose, sim time, red pixels vs
  threshold, partial / detect, the D-033 trigger check and close-up
  outcome, belief
  entropy and max, belief mass at the true phone cell, coverage so far,
  voxel known-fraction, the audio measurement for method B), capped steps,
  search stats, base-motion reports, the executed timeline and phases,
  every simulated contact pair, Phase-2 estimates, and the metrics. The
  `.npz` holds the belief before every look and the cells each look
  observed (with float32 distances), so the logged coverage, or a different
  coverage definition, can be computed later without re-running
  (`--no-arrays` skips it; 0.04–0.96 MB per run in the 24-run random-room
  pilot, up to 60 looks).
- With `--filmstrips` (off by default): `camera/<run_id>/look_NN.png` and
  `filmstrips/<run_id>.png`, one labelled tile per look.

To look at a batch: open `summary.csv` / `failures.csv`, or load
`trials.csv` with pandas (`pd.read_csv(".../trials.csv")`); for one run,
`raw/<run_id>.json` has the per-look curve. A filmstrip of any run saved
with `--camera-dir` / `--show-camera` / `--filmstrips`:
`python -m wimp.filmstrip DIR --trial-log RAW.json [--gif DIR/looks.gif]`.

Use `--dry-run` to list the planned conditions without running them. The
trial count, methods, search-step limit, and per-run timeout are
configurable. Each run gets `--time-limit-s` 60 s below `--timeout-s`
(default 1200 s), so a slow run stops itself and still writes its
`TRIAL_METRICS` line and raw log; the hard timeout is only the backstop.
A timeout is recorded as a non-successful trial (`failure_stage`
`timeout`), so inspect its log before interpreting condition success
rates.

**Side experiment: Gaussian-blur proxies (E-9).** Before D-029, smoke was
approximated by blurring the colour image, the depth image, or both. That
proxy is kept as a side experiment (`--experiment blur`): a clear baseline
plus colour-only, depth-only and combined blur at sigma `0.5`, `1.0` and
`1.5` pixels with a `5 x 5` kernel (1,000 runs at 50 trials). Blur turned
out not to be a "more smoke = harder" axis (it helps the red detector; see
D-024 in `docs/DECISIONS.md`).

```sh
./docker_run.sh python -m wimp.adding_noise.run_trials --experiment blur \
  --trials 50 --modes color depth both --sigmas 0.5 1.0 1.5 \
  --kernel-size 5
```

**The planner knows the trial's smoke level (D-024, D-030).** Each fetch run
picks the viewpoint planner's detection-range model (full / zero detection
range, maximum detection probability) and the red-pixel count model used by
the belief update (median count `k * d^-alpha`, log-normal spread `sigma`)
for its `--smoke` / `--blur-*` setting from
`data/calibration/detection_range.json` and prints both (`Detection model
(D-024, blur ..., smoke ...)`, `Count model (D-030): ...`). Those values are
measured in the reference room and shared by all layouts. Regenerate them
(about 5 minutes; needed after changing the camera, the phone, the detector
or the smoke model, or to add a smoke/blur level) with

```sh
./docker_run.sh python -m wimp.calibrate_detection
```

It renders the search camera at many poses around the phone (floor and
furniture tops, 0.6–5 m, several bearings and phone yaws, clear line of
sight), counts red pixels under every smoke level and blur condition, and
writes `detection_counts.csv` (raw counts), `detection_range.json` (fitted
parameters), `detection_range.png` (hit rate vs distance with the fits) and
`count_model.png` (red-pixel counts vs distance with the count-model fits).
A run with a smoke level or blur condition that was not calibrated stops
with an error.

The default experiment is intentionally substantial: use `--trials 1` or
select one method to try a configuration before starting all runs. The same
seed and phone pose are reused across methods and conditions for each trial
index, enabling paired comparisons.

### Drive to a goal (base navigation only)

```sh
python -m wimp.drive_to_goal                          # default goal
python -m wimp.drive_to_goal --goal 1.1 3.9 1.57      # x, y (m), yaw (rad)
python -m wimp.drive_to_goal --car                    # Reeds-Shepp car steering (forward/reverse arcs)
python -m wimp.drive_to_goal --car --radius 0.6       # custom car turning radius (m)
```

It prints the planning stats, the final goal error, the maximum sideways
speed (should be about 0: the base is skid-steer), and whether the executed
motion kept a 3 cm clearance. The planned path is drawn on the floor:
orange is the raw RRT path, green the shortcut one.

### View the robot model alone

```sh
python view_robot.py
```

Opens the robot in an empty world with joint sliders (Meshcat, **Open
Controls**). Stop it with Ctrl+C.

### Tests

```sh
python -m pytest -q tests
```

Unit tests for RRT-Connect and the skid-steer steering. These don't need a
simulation and run in about a second.

---

## 4. Watching the results

Every demo saves a **replay** you can open in any browser, with no server
needed:

- `outputs/fetch_phone.html`
- `outputs/drive_to_goal.html`

Double-click the file, or `open outputs/fetch_phone.html` on Mac.
`outputs/` is not committed; each person generates their own.

In the viewer:
- **Rotate** by dragging, **zoom** by scrolling, **pan** by right-dragging.
- **Open Controls** (top right) → **Animations**: play, pause, and a time
  slider. For the fetch demo, the grasp happens near the end (roughly the
  last 10 s).
- Under **Scene** in the same panel you can hide objects, such as the walls.

**Live viewer:** while a script runs, Meshcat is also live at the URL it
prints (usually http://localhost:7000; natively Drake may pick 7001, 7002…
if 7000 is busy). Add `--wait` so it stays open after the run, then press
Enter in the terminal to quit.

---

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `uv pip install` says no `drake` wheel matches your platform | Your machine isn't supported natively (see section 1). Use Docker. |
| `PackageMap: Downloading ...` then an error | The first run needs internet to download `drake_models`. Natively, also check the venv path note in 2a. |
| `ModuleNotFoundError: No module named 'wimp'` | Run from the repo root, with `python -m wimp.…` (not `python wimp/…`). |
| Docker: `Cannot connect to the Docker daemon` | Start Docker Desktop and wait until it says it's running. |
| Docker: port 7000 already in use | Stop the other Meshcat or container (`docker ps`, then `docker stop <id>`). |
| `FAILURE` or `no reachable base pose found` | Try another `--seed`, and check that `--phone` is on the table (section 3). Then report it, with the command, to whoever owns that part. |
| `No module named pytest` | Run `uv pip install pytest` inside your active venv. |
| `--car` planning is slow or fails to park | A large `--radius` (e.g., `0.8` m) makes tight turns near furniture harder; try `--radius 0.45`–`0.6`. Each car query gives up after 10 s (120 s per run in total) and prints `[car planner] ... time budget ...` (K-3). |
---

## 6. Repo map

| Path | What |
|---|---|
| `living_room_scene/` | Room, furniture and phone models + `living_room_scene.dmd.yaml` (package `living_room`). The room spans x, y in [−5, 5] m. |
| `models/` | Robot: `mobile_base.sdf`, `mobile_manipulator.dmd.yaml` (base + iiwa 14 + WSG + ZED camera), `zed_camera.sdf`; `nav_scene.dmd.yaml` = room + robot (package `custom_models`). |
| `wimp/scene.py` | Loads the scene; robot start pose, arm stow posture. |
| `wimp/planning/` | `rrt_connect.py` (generic RRT-Connect + shortcutting), `diff_drive.py` (skid-steer turn-drive-turn steering), `reeds_shepp.py` (car-like forward/reverse arc steering), `base_planner.py` (skid-steer base planner), `car_base_planner.py` (Reeds-Shepp base planner), `arm_planner.py`, `planning_scene.py` (shared collision checker). |
| `wimp/grasping/` | `antipodal.py` (grasp sampling), `gripper_checker.py`, `kinematics.py` (IK, differential IK), `base_placement.py` (where to park). |
| `wimp/sim.py` | Physics simulation with joint PD control; `concat_base` joins base trajectories without yaw jumps. |
| `wimp/visual_fetch.py`, `wimp/audio_visual_fetch.py`, `wimp/fetch_timeline.py` | The two search-and-fetch methods (A: vision only, B: audio + vision) and their shared execution timeline. |
| `wimp/perception/zed_detector.py` | Rendered RGB red-pixel detector using a virtual stand-in at the NBV camera pose. |
| `wimp/calibrate_detection.py`, `data/calibration/` | D-024 / D-030: measures the detector's red-pixel counts and hit rate vs distance per smoke level and blur condition, and fits the planner's detection range and the belief update's count model; the fitted JSON is what the planner loads. |
| `wimp/adding_noise/` | `smoke.py` (D-029 haze on both cameras), `blur.py` (E-9 blur proxy), `run_trials.py` (paired-trial experiment runner). |
| `wimp/search_loop.py` | The search loop both methods share (D-031), with the turn before a look (D-032.2). |
| `wimp/trial_log.py`, `wimp/fetch_trial.py`, `wimp/filmstrip.py` | Trial evaluation: `TRIAL_METRICS` keys, explored metrics (D-025) and raw log schema; start poses (D-032.4), contact-checked simulation and scoring (D-026); filmstrips of the search-camera images. |
| `wimp/fetch_phone.py`, `wimp/drive_to_goal.py` | The demos above. |
| `view_robot.py` | Robot model viewer. |
| `tests/` | Unit tests. |
| `docs/DECISIONS.md` | Every robotics choice: options, decision, reasoning, planned experiments. |
| `CLAUDE.md` | Project goal and working rules (also read by Claude Code). |
| `Dockerfile`, `docker_run.sh` | Docker setup. |
