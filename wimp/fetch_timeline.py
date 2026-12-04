"""Phase 3 of both fetch pipelines (visual_fetch, audio_visual_fetch): put the
planned motions on one clock as the base, arm and gripper references the
simulator tracks.

Order of events (fixed 2026-12-03, K-2):
  1. Base drives: search moves, then (audio-visual only) the approach, then
     the drive to the wrist-camera inspection pose. Arm stowed.
  2. Base holds at the inspection pose while the arm moves to the top-down
     camera posture, holds for the snapshot, and returns to stow.
  3. Base drives to the parking pose. Arm stowed.
  4. Base holds. Arm: stow -> pregrasp, straight approach, gripper closes,
     lift, settle.

D-033: a wrist-camera close-up during the search that did not find the phone
holds the base while the arm goes to the camera posture and back
(``search_arm``: (start time, arm trajectory) pairs on the search clock; the
base holds are already in the search's base trajectories). A close-up that
found the phone is the inspection of step 2, as after a normal detection.

Before this, each pipeline built the timeline inline: the arm went to the
inspection posture `inspection_drive_time` seconds after the *start of the
run* (in the middle of the search drive), and the base never stopped at the
inspection pose. The base reference is joined with sim.concat_base, so it is
continuous: no yaw jump for the PD to chase (the K-2 fast spin).
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from pydrake.all import PiecewisePolynomial

from wimp import sim


@dataclass
class FetchTimeline:
    base: PiecewisePolynomial
    arm: PiecewisePolynomial
    gripper: PiecewisePolynomial
    t_inspection: float  # base reaches the inspection pose
    t_parked: float  # base reaches the parking pose (end of all driving)
    t_close: float  # gripper starts closing = time-to-grasp metric
    t_end: float
    t_inspect_end: float = float("nan")  # arm back in stow after the wrist-camera view
    t_lift_start: float = float("nan")   # gripper closed (close_time hold over), lift starts

    def phases(self, t_search: float):
        """[(name, t_start, t_end)] of the executed run (D-026 collision
        phase, per-phase time breakdown). ``t_search`` = simulated duration
        of the search moves (SearchResult.search_time_s).

        search   0 .. t_search             search moves (and D-032.2 turns)
        approach t_search .. t_inspection  drive(s) to the wrist-camera pose
        inspect  .. t_inspect_end          arm to the camera posture and back
        park     .. t_parked               drive to the parking pose
        grasp    .. t_lift_start           arm to pregrasp, straight approach,
                                           gripper closing
        lift     .. t_end                  lift and settle
        """
        bounds = [("search", 0.0, t_search), ("approach", t_search, self.t_inspection),
                  ("inspect", self.t_inspection, self.t_inspect_end),
                  ("park", self.t_inspect_end, self.t_parked),
                  ("grasp", self.t_parked, self.t_lift_start),
                  ("lift", self.t_lift_start, self.t_end)]
        return [(n, float(a), float(b)) for n, a, b in bounds]


def end_pose(traj) -> np.ndarray:
    """Pose at the end of a base trajectory (yaw as executed: unwrapped)."""
    return np.asarray(traj.value(traj.end_time()), float).ravel()


def _with_holds(parts):
    """Drop zero-length holds (a hold needs two distinct break times)."""
    return [p for p in parts if p is not None]


def _hold(q, duration):
    return sim.hold(q, duration) if duration > 1e-9 else None


def arm_during_drive(q_arm_stow, duration, search_arm=()):
    """Arm reference while the base drives (0 .. duration): stowed, except
    for the D-033 close-up excursions in ``search_arm`` [(t_start, arm
    trajectory from stow back to stow)]. Returns the list of segments."""
    parts, t = [], 0.0
    for t0, traj in sorted(search_arm, key=lambda e: e[0]):
        if t0 < t - 1e-9:
            raise ValueError(f"arm excursions overlap at t={t0:.3f} s")
        parts.append(_hold(q_arm_stow, t0 - t))
        parts.append(traj)
        t = t0 + (traj.end_time() - traj.start_time())
    if t > duration + 1e-6:
        raise ValueError(f"arm excursion ends at {t:.3f} s, after the drive ({duration:.3f} s)")
    parts.append(_hold(q_arm_stow, duration - t))
    return _with_holds(parts)


def build_fetch_timeline(
    drive_to_inspection: Sequence[PiecewisePolynomial],
    park_drive: PiecewisePolynomial,
    q_arm_stow: np.ndarray,
    q_arm_inspection: np.ndarray,
    arm_to_inspection: PiecewisePolynomial,
    arm_to_stow: PiecewisePolynomial,
    arm_to_pregrasp: PiecewisePolynomial,
    approach: Sequence[np.ndarray],
    lift: Sequence[np.ndarray],
    dt: float,
    inspection_hold: float = 0.5,
    close_time: float = 1.5,
    settle_time: float = 1.5,
    gripper_ramp: float = 1.0,
    search_arm: Sequence = (),
) -> FetchTimeline:
    """drive_to_inspection: base trajectories from the start pose to the
    inspection pose, in order. park_drive: inspection pose -> parking pose.
    approach / lift: arm samples every dt (diff IK). search_arm: D-033
    close-up arm excursions during the drive [(t_start, trajectory)]."""
    base_to_inspection = sim.concat_base(drive_to_inspection)
    t_inspection = base_to_inspection.end_time()
    q_inspection = end_pose(base_to_inspection)

    arm_inspect = sim.concat([
        arm_to_inspection,
        sim.hold(q_arm_inspection, inspection_hold),
        arm_to_stow,
    ])
    base_parked = sim.concat_base([
        base_to_inspection,
        sim.hold(q_inspection, arm_inspect.end_time()),
        park_drive,
    ])
    t_parked = base_parked.end_time()
    q_parked = end_pose(base_parked)
    park_duration = park_drive.end_time() - park_drive.start_time()

    approach_traj = sim.smooth_samples(approach, dt)
    arm = sim.concat(_with_holds([
        *arm_during_drive(q_arm_stow, t_inspection, search_arm),
        arm_inspect,
        _hold(q_arm_stow, park_duration),
        arm_to_pregrasp,
        approach_traj,
        sim.hold(approach[-1], close_time),
        sim.smooth_samples(lift, dt),
        sim.hold(lift[-1], settle_time),
    ]))
    t_end = arm.end_time()
    base = sim.concat_base([base_parked, sim.hold(q_parked, t_end - t_parked)])

    t_close = (t_parked + arm_to_pregrasp.end_time() - arm_to_pregrasp.start_time()
               + approach_traj.end_time())
    gripper = sim.concat([
        sim.hold(sim.GRIPPER_OPEN, t_close),
        sim.ramp(sim.GRIPPER_OPEN, sim.GRIPPER_CLOSED, gripper_ramp),
        sim.hold(sim.GRIPPER_CLOSED, t_end - t_close - gripper_ramp),
    ])
    return FetchTimeline(base, arm, gripper, t_inspection, t_parked, t_close, t_end,
                         t_inspect_end=t_inspection + arm_inspect.end_time(),
                         t_lift_start=t_close + close_time)
