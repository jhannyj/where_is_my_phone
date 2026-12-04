# Fix plan before data collection (2026-12-03)

Working notes so any session can pick this up. Decisions live in
`docs/DECISIONS.md`; this file only tracks the order of work.

Branch `housekeeping`. Checkpoint commit `67cd8c1` = test suite + voxel map
in the search loop (D-023). Agents run **one at a time in this checkout**
(Jhanny's choice), each on Opus at xhigh effort, never committing; the
coordinating session reviews, re-runs the fast suite, then commits.

Test commands (Intel Mac, Drake only in Docker; docker CLI is in
`/Applications/Docker.app/Contents/Resources/bin`):

- fast: `./docker_run.sh python -m pytest -q tests`
- slow: `./docker_run.sh python -m pytest -q tests --runslow -m slow`
- If port 7000 is taken by an open `--wait` run, use
  `docker run --rm -v "$PWD":/work -v wimp-drake-cache:/root/.cache wimp-drake <cmd>`.

**Review gate (Jhanny, 2026-12-04):** after each agent, before committing or
starting the next one, give Jhanny a concise summary (problem it set out to
solve, how it solved it, what should look different) with the commands or
files to see it, and wait for their confirmation.

## Status

| # | Agent | Scope | Status |
|---|---|---|---|
| 1 | Tests | regression suite | done (in 67cd8c1) |
| 2 | Voxel map | D-023 | done (in 67cd8c1) |
| 3 | Motion | D-028 skid-steer default; car-planner time budget (K-3); heading wind-up / fast spin / grasp miss (K-2); measure circling (K-1); view banning only when actually looked from | done |
| 4 | Detection + smoke | D-024: detector hit rate vs distance per blur level (incl. clear air), fit planner detection range; fixes robot stalling ~2.4 m away below the red-pixel threshold | done (00c9ddd) |
| 4b | Haze smoke + partial sightings | D-029 distance-based haze for smoke 0/0.3/0.6/0.9 (search + wrist cameras), runner switched to smoke levels; re-run calibration under haze; D-030 count-aware update for partial sightings | done |
| 4c | Cleanup (D-031) | same greedy search loop for both methods; failed plans don't use steps; zero-count term in the count model; window test for "looked at"; near-clip depth bug; must leave nothing known open before agent 5 | done |
| 5 | Metrics + runner | D-025 explored metrics (cells headline, belief-weighted, per-view curve, voxel known-fraction); D-026 collision fields + strict success, keep lift-only success; K-4 Meshcat port clash in `run_trials`; randomize robot start pose per seed (all seeds currently share one search path); D-032 (60-look cap with detection look/time logged, turn before looking) | done (reviewed 2026-12-04) |
| 6 | Scenes | D-027 randomized layouts with adjustable furniture count and aisle width, current room as reference, and reachable phone placement; updated scene-specific tests and verified the slow end-to-end suite; shared reference detection calibration | done (reviewed 2026-12-04) |

## Verification of agents 5 and 6 (2026-12-04)

Jhanny had another model implement agents 5 and 6 (commits 0969aa5 and
6ce9fa5) and asked for independent verification agents that fix or replace
anything wrong. Run one at a time (they edit the same files):

| Verifier | Checks | Status |
|---|---|---|
| V5 | 0969aa5 against D-025, D-026, D-032, K-4 | done |
| V6 | 6ce9fa5 against D-027 and agent 6's scope | **running** |

## If a session ended mid-agent

A subagent stops when its session does. Its partial edits stay uncommitted
in the working tree. To resume: `git status` / `git diff` against the last
commit, read its logs in the scratchpad folder named in the brief, re-run
the fast suite, then either finish the remaining items of that agent's scope
or `git stash` and restart that agent from this table.
