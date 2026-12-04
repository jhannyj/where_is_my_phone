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


def end_pose(traj) -> np.ndarray:
    """Pose at the end of a base trajectory (yaw as executed: unwrapped)."""
    return np.asarray(traj.value(traj.end_time()), float).ravel()


def _with_holds(parts):
    """Drop zero-length holds (a hold needs two distinct break times)."""
    return [p for p in parts if p is not None]


def _hold(q, duration):
    return sim.hold(q, duration) if duration > 1e-9 else None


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
) -> FetchTimeline:
    """drive_to_inspection: base trajectories from the start pose to the
    inspection pose, in order. park_drive: inspection pose -> parking pose.
    approach / lift: arm samples every dt (diff IK)."""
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
        _hold(q_arm_stow, t_inspection),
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
    return FetchTimeline(base, arm, gripper, t_inspection, t_parked, t_close, t_end)
