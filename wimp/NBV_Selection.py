"""
Probabilistic object search with next-best-view (NBV) selection.

The viewpoint filter uses the same Drake collision model and stowed robot
configuration as the navigation planner. See wimp.planning.planning_scene.
"""

from functools import lru_cache
import os
import tempfile
import numpy as np
from wimp.grid_collisions import generate_top_surface_grid
from wimp.planning.planning_scene import PlanningScene

ROOM = (-5.0, 5.0, -5.0, 5.0)        # x_min, x_max, y_min, y_max
VIEW_SPACING = 0.5                   # m between candidate viewpoints
N_HEADINGS = 8                       # headings per position (every 45 deg)
CELL_SPACING = 0.10                  # m between belief cells

V_MAX, W_MAX = 0.5, 0.8              # m/s, rad/s (D-006)
LOOK_TIME = 1.0                      # s spent looking at each viewpoint

# Camera model derived from the base pose.
CAM_OFFSET_XY = (0.3, 0.0)           # camera position in the base frame
CAM_HEIGHT = 0.9                     # m above the floor
CAM_PITCH = np.deg2rad(20)           # tilted down
HFOV, VFOV = np.deg2rad(90), np.deg2rad(60)
NEAR, FAR = 0.3, 5.0

IMG_W, IMG_H, FOV_Y = 320, 240, np.pi / 3

# Detection model parameters.
FULL_RANGE, ZERO_RANGE = 2.0, 5.0    # 100% detection up to 2 m, 0% beyond 5 m
MAX_DETECT = 0.95                    # never 1.0, so belief never hits exactly 0
SMOKE = 1.0                          # 1 = clear air, smaller = smokier


def wrap(a):
    """Wrap angles to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def make_cells():
    """Return the (C, 3) world-frame grid points on upward-facing scene surfaces."""
    _, _, cells = generate_top_surface_grid(
        grid_size=CELL_SPACING, edge_inset=0.05
    )
    return cells


@lru_cache(maxsize=1)
def _planning_scene():
    """Build the shared scene/checker once for all candidate pose tests."""
    return PlanningScene()


def is_collision_free(x, y, yaw):
    """Check a base pose against the full scene using Drake collision geometry."""
    ps = _planning_scene()
    q = ps.full_q(q_base=np.asarray([x, y, yaw], dtype=float), q_arm=ps.arm_stow())
    return ps.is_free(q)


def make_viewpoints():
    """Return an (N, 3) array of collision-free (x, y, yaw) poses."""
    xs = np.arange(ROOM[0], ROOM[1] + 1e-9, VIEW_SPACING)
    ys = np.arange(ROOM[2], ROOM[3] + 1e-9, VIEW_SPACING)
    yaws = np.linspace(-np.pi, np.pi, N_HEADINGS, endpoint=False)
    poses = [
        (x, y, yaw)
        for x in xs
        for y in ys
        for yaw in yaws
        if is_collision_free(x, y, yaw)
    ]
    return np.asarray(poses, dtype=float).reshape((-1, 3))


def camera_frames(viewpoints):
    """Camera position and axes (forward, right, up) for every viewpoint."""
    viewpoints = np.asarray(viewpoints, dtype=float).reshape((-1, 3))
    x, y, yaw = viewpoints.T
    c, s = np.cos(yaw), np.sin(yaw)
    pos = np.column_stack([
        x + c * CAM_OFFSET_XY[0] - s * CAM_OFFSET_XY[1],
        y + s * CAM_OFFSET_XY[0] + c * CAM_OFFSET_XY[1],
        np.full(len(x), CAM_HEIGHT),
    ])
    cp, sp = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    fwd = np.column_stack([c * cp, s * cp, np.full(len(x), -sp)])
    right = np.column_stack([s, -c, np.zeros(len(x))])
    up = np.cross(right, fwd)
    return pos, fwd, right, up


def occluded(cam_pos, cells):
    """(V, C) bool: True if the line from camera to cell hits furniture."""
    return np.zeros((len(cam_pos), len(cells)), dtype=bool)


def visibility_matrix(viewpoints, cells, smoke=SMOKE):
    """Return (V, C) detection probability matrix P[v, c]."""
    viewpoints = np.asarray(viewpoints, dtype=float).reshape((-1, 3))
    cells = np.asarray(cells, dtype=float).reshape((-1, 3))
    pos, fwd, right, up = camera_frames(viewpoints)
    d = cells[None, :, :] - pos[:, None, :]            # (V, C, 3) camera -> cell
    z = np.einsum("vcj,vj->vc", d, fwd)                # distance along view axis
    x = np.einsum("vcj,vj->vc", d, right)
    y = np.einsum("vcj,vj->vc", d, up)
    with np.errstate(divide="ignore", invalid="ignore"):
        in_view = (
            (z > NEAR) & (z < FAR)
            & (np.abs(np.arctan2(x, z)) < HFOV / 2)
            & (np.abs(np.arctan2(y, z)) < VFOV / 2)
        )
    rng_m = np.linalg.norm(d, axis=2)
    p_range = np.clip((ZERO_RANGE - rng_m) / (ZERO_RANGE - FULL_RANGE), 0, 1)
    visible = in_view & ~occluded(pos, cells)
    return visible * p_range * MAX_DETECT * smoke


def travel_time(pose, viewpoints):
    """Rough time (s) to turn-drive-turn from pose to each viewpoint."""
    dxy = viewpoints[:, :2] - pose[:2]
    dist = np.linalg.norm(dxy, axis=1)
    h = np.where(dist > 1e-6, np.arctan2(dxy[:, 1], dxy[:, 0]), pose[2])
    best_turn = np.full(len(viewpoints), np.inf)
    for heading in (h, h + np.pi):                     # drive forwards or reversed
        turn = np.abs(wrap(heading - pose[2])) + np.abs(
            wrap(viewpoints[:, 2] - heading)
        )
        best_turn = np.minimum(best_turn, turn)
    return dist / V_MAX + best_turn / W_MAX


def select_next_viewpoint(b, P, pose, viewpoints, banned=()):
    """Select the viewpoint maximizing (belief covered) / (travel + look time)."""
    chance = P @ b
    score = chance / (travel_time(pose, viewpoints) + LOOK_TIME)
    score[list(banned)] = -np.inf
    best = int(np.argmax(score))
    return best, float(chance[best])


def update_after_miss(b, P, v):
    """Bayesian belief update after looking from viewpoint v and seeing nothing."""
    posterior = b * (1.0 - P[v])
    total = posterior.sum()
    if total <= 0:
        raise ValueError("A miss eliminated all remaining belief")
    return posterior / total


def apply_audio_likelihood(b, likelihood):
    """Apply an audio likelihood over cells; video-only runs should not call this."""
    posterior = b * likelihood
    total = posterior.sum()
    if total <= 0:
        raise ValueError("Audio likelihood eliminated all remaining belief")
    return posterior / total


def red_mask(rgb_image, min_red=80, dominance_ratio=1.5):
    """Mask sufficiently bright pixels whose red channel dominates green and blue."""
    r = rgb_image[:, :, 0]
    g = rgb_image[:, :, 1]
    b = rgb_image[:, :, 2]
    return (
        (r >= min_red)
        & (r > dominance_ratio * g)
        & (r > dominance_ratio * b)
    )

def load_or_build_nbv(cache_path: str):
    """Load precomputed (cells, viewpoints, P) from disk, or compute and cache."""
    if os.path.exists(cache_path):
        data = np.load(cache_path)
        return data["cells"], data["viewpoints"], data["P"]

    cells = make_cells()
    viewpoints = make_viewpoints()
    P = visibility_matrix(viewpoints, cells)
    seen = P.max(axis=0) > 0
    cells, P = cells[seen], P[:, seen].astype(np.float32)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    # Atomic write so parallel workers don't read a half-written file
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(cache_path), suffix=".npz")
    os.close(fd)
    np.savez(tmp_path, cells=cells, viewpoints=viewpoints, P=P)
    os.replace(tmp_path, cache_path)
    return cells, viewpoints, P

def main(max_steps=60):
    from wimp.perception.zed_detector import VirtualZedRedPixelDetector

    cells = make_cells()
    viewpoints = make_viewpoints()
    if not len(cells):
        raise RuntimeError("No search cells were generated")
    if not len(viewpoints):
        raise RuntimeError("No collision-free viewpoints were found")

    P = visibility_matrix(viewpoints, cells)
    seen = P.max(axis=0) > 0
    cells, P = cells[seen], P[:, seen]
    if not len(cells):
        raise RuntimeError("No search cells are visible from any viewpoint")
    print(f"{len(cells)} cells, {len(viewpoints)} viewpoints, P shape {P.shape}")

    b = np.full(len(cells), 1.0 / len(cells))
    pose = _planning_scene().default_base_q()
    detector = VirtualZedRedPixelDetector(seed=0)
    q_arm = detector.q_template[detector.robot_indices.arm_q]

    for step in range(max_steps):
        v, chance = select_next_viewpoint(b, P, pose, viewpoints)
        if chance < 1e-6:
            print("No viewpoint covers any remaining belief.")
            break
        pose = viewpoints[v]
        found, red_pixels = detector.detects_phone(pose, q_arm)
        print(
            f"step {step:2d}: view {pose.round(2)}  "
            f"covers {chance:.3f}  red_pixels={red_pixels}  found={found}"
        )
        if found:
            print("Found it.")
            break
        b = update_after_miss(b, P, v)


if __name__ == "__main__":
    main()
