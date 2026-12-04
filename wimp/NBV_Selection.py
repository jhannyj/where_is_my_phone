"""
Probabilistic object search with next-best-view (NBV) selection.

The viewpoint filter uses the same Drake collision model and stowed robot
configuration as the navigation planner. See wimp.planning.planning_scene.

Occlusion (D-023): P[v, c] = (frustum x range falloff x MAX_DETECT x smoke)
x expected ray transmission through the voxel map built during search
(wimp/search_voxel_map.py). The first factor does not depend on the map and
is cached on disk (load_or_build_nbv); the transmission is computed online,
only for the viewpoints that can still win (select_next_viewpoint). After a
miss, only cells the actual depth image reached lose belief
(observed_visibility, update_after_observed_miss).
"""

from functools import lru_cache
import hashlib
import os
import tempfile
import numpy as np
from wimp.grid_collisions import generate_top_surface_grid
from wimp.planning.planning_scene import PlanningScene
from wimp.search_voxel_map import cells_reached_by_depth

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


def occluded(cam_pos, cells, voxel_map=None):
    """(V, C) bool: True if the line from camera to cell hits an occupied
    voxel of the search map (D-023). Without a map nothing is known to be
    occupied, so nothing is occluded."""
    cam_pos = np.asarray(cam_pos, dtype=float).reshape((-1, 3))
    cells = np.asarray(cells, dtype=float).reshape((-1, 3))
    if voxel_map is None:
        return np.zeros((len(cam_pos), len(cells)), dtype=bool)
    return np.array([voxel_map.occluded(p, cells) for p in cam_pos],
                    dtype=bool).reshape((len(cam_pos), len(cells)))


def expected_transmission(cam_pos, cells, voxel_map=None):
    """(V, C) expected probability that the ray camera -> cell gets through
    the search map: occupied voxels block, free ones pass, each unknown voxel
    passes with probability UNKNOWN_PASS_PROB (D-023). 1 without a map."""
    cam_pos = np.asarray(cam_pos, dtype=float).reshape((-1, 3))
    cells = np.asarray(cells, dtype=float).reshape((-1, 3))
    if voxel_map is None:
        return np.ones((len(cam_pos), len(cells)))
    return np.array([voxel_map.expected_transmission(p, cells) for p in cam_pos]
                    ).reshape((len(cam_pos), len(cells)))


def visibility_matrix(viewpoints, cells, smoke=SMOKE, voxel_map=None):
    """Return (V, C) detection probability matrix P[v, c].

    P = in frustum x range falloff x MAX_DETECT x smoke, times the expected
    ray transmission through ``voxel_map`` (D-023) when a map is given.
    Without a map this is the map-independent part that is cached on disk.
    """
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
    P = in_view * p_range * MAX_DETECT * smoke
    if voxel_map is not None:
        for v in range(len(viewpoints)):
            cols = np.flatnonzero(P[v] > 0)
            if len(cols):
                P[v, cols] *= voxel_map.expected_transmission(pos[v], cells[cols])
    return P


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


def select_next_viewpoint(b, P, pose, viewpoints, banned=(), voxel_map=None,
                          cells=None, stats=None):
    """Select the viewpoint maximizing (belief covered) / (travel + look time).

    Without ``voxel_map``, ``P`` is the full detection matrix. With a map
    (D-023), ``P`` is the map-independent part (frustum x range x MAX_DETECT
    x smoke) and each viewpoint's chance is
    sum_c P[v, c] * transmission(v, c) * b[c]. Transmission is at most 1, so
    P @ b bounds every viewpoint's score from above; viewpoints are evaluated
    best bound first and the search stops once no remaining bound can beat
    the best exact score. The result is the exact argmax, but the ray
    marching is done for only a few viewpoints instead of all of them.
    ``stats`` (a dict), if given, receives the number of evaluated views.
    """
    # float32 P (the disk cache) times a float32 copy of b avoids a float64
    # copy of the whole matrix on every call.
    bound = np.asarray(P @ np.asarray(b).astype(P.dtype, copy=False), dtype=float)
    time = travel_time(pose, viewpoints) + LOOK_TIME
    if voxel_map is None:
        score = bound / time
        score[list(banned)] = -np.inf
        best = int(np.argmax(score))
        return best, float(bound[best])

    if cells is None:
        raise ValueError("cells are needed to ray-cast against the voxel map")
    cells = np.asarray(cells, dtype=float)
    upper = bound / time
    upper[list(banned)] = -np.inf
    order = np.argsort(-upper, kind="stable")
    best, best_score, best_chance = int(order[0]), -np.inf, 0.0
    weights = np.asarray(b, dtype=float)
    evaluated = 0
    for v in order:
        if upper[v] <= best_score or not np.isfinite(upper[v]) or upper[v] <= 0:
            break
        cols = np.flatnonzero((P[v] > 0) & (weights > 0))
        cam_pos = camera_frames(viewpoints[v])[0][0]
        trans = voxel_map.expected_transmission(cam_pos, cells[cols])
        chance = float(np.sum(P[v, cols] * trans * weights[cols]))
        evaluated += 1
        if chance / time[v] > best_score:
            best, best_score, best_chance = int(v), chance / time[v], chance
    if stats is not None:
        stats["evaluated_views"] = evaluated
    return best, best_chance


# D-020 (rule revised 2026-12-03): a candidate view is banned once the robot
# has actually looked from it, i.e. the pose it reached is within
# LOOKED_FROM_POS_TOL of the view's position AND within LOOKED_FROM_YAW_TOL of
# its heading, or once it is unreachable. Before, a view was banned whenever
# the robot stopped within 0.3 m of it, whatever its heading, so a close-up
# view the robot passed by facing elsewhere was lost. The two tolerances and
# MAX_FAILED_ATTEMPTS are provisional, need team confirmation (D-020).
LOOKED_FROM_POS_TOL = 0.3                  # m (the old ban radius)
LOOKED_FROM_YAW_TOL = np.pi / N_HEADINGS   # 22.5 deg = half the heading spacing
MAX_FAILED_ATTEMPTS = 2                    # failed tries to reach a view


def views_looked_from(pose, viewpoints, pos_tol=LOOKED_FROM_POS_TOL,
                      yaw_tol=LOOKED_FROM_YAW_TOL):
    """Indices of the viewpoints the robot effectively looked from at pose
    (position within pos_tol and heading within yaw_tol; yaw is wrapped)."""
    pose = np.asarray(pose, dtype=float)
    viewpoints = np.asarray(viewpoints, dtype=float).reshape((-1, 3))
    near = np.linalg.norm(viewpoints[:, :2] - pose[:2], axis=1) < pos_tol
    facing = np.abs(wrap(viewpoints[:, 2] - pose[2])) < yaw_tol
    return np.flatnonzero(near & facing)


class ViewBans:
    """Which candidate views the search may no longer choose (D-020).

    Banned: views the robot looked from (views_looked_from the pose it
    reached), views the planner could not reach (unreachable), and views the
    robot tried to reach MAX_FAILED_ATTEMPTS times without ending there (a
    try counts only if the view was within one move of the robot, so a far
    view is not banned while the robot is still on its way to it).
    """

    def __init__(self, viewpoints, max_failed_attempts=MAX_FAILED_ATTEMPTS):
        self.viewpoints = np.asarray(viewpoints, dtype=float).reshape((-1, 3))
        self.max_failed_attempts = max_failed_attempts
        self.banned = set()
        self.failed_attempts = {}

    def unreachable(self, v):
        self.banned.add(int(v))

    def looked(self, pose, target=None, tried_to_reach=False):
        """Record a look from pose, after moving toward view `target`.
        Returns the indices banned because they were looked from."""
        looked = views_looked_from(pose, self.viewpoints)
        self.banned.update(int(i) for i in looked)
        if target is not None and tried_to_reach and int(target) not in self.banned:
            n = self.failed_attempts.get(int(target), 0) + 1
            self.failed_attempts[int(target)] = n
            if n >= self.max_failed_attempts:
                self.banned.add(int(target))
        return looked


def update_after_miss(b, P, v):
    """Bayesian belief update after looking from viewpoint v and seeing nothing."""
    posterior = b * (1.0 - P[v])
    total = posterior.sum()
    if total <= 0:
        raise ValueError("A miss eliminated all remaining belief")
    return posterior / total


def observed_visibility(pose, cells, view, smoke=SMOKE):
    """(C,) detection probability of the view actually taken (D-023).

    Frustum x range falloff x MAX_DETECT x smoke at the actual pose, but only
    for cells the rendered depth image reached (the ray through the cell's
    pixel did not stop in front of it). A cell hidden behind furniture gets 0,
    so a miss never crosses it off.
    """
    cells = np.asarray(cells, dtype=float).reshape((-1, 3))
    p_frustum = visibility_matrix(np.asarray(pose, float)[None, :], cells, smoke)[0]
    reached = cells_reached_by_depth(view.depth, view.X_WC, view.info, cells)
    return p_frustum * reached


def update_after_observed_miss(b, p_seen):
    """Bayesian belief update after a miss, with p_seen = observed_visibility."""
    posterior = b * (1.0 - np.asarray(p_seen, dtype=float))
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

# Bump when the meaning or layout of the cached arrays changes. Format 2
# (D-023): P holds only the map-independent part; occlusion is applied
# online from the voxel map.
NBV_CACHE_FORMAT = 2


def _nbv_cache_inputs():
    """Files whose contents determine cells, viewpoints and the cached P."""
    from wimp import scene

    root = scene.REPO_ROOT
    files = [
        os.path.abspath(__file__),
        os.path.join(root, "wimp", "grid_collisions.py"),
        os.path.join(root, "wimp", "planning", "planning_scene.py"),
        os.path.join(root, "wimp", "scene.py"),
    ]
    for folder in ("living_room_scene", "models"):
        for name in sorted(os.listdir(os.path.join(root, folder))):
            if name.endswith((".sdf", ".yaml", ".urdf", ".obj")):
                files.append(os.path.join(root, folder, name))
    return files


def nbv_cache_key() -> str:
    """Hash of everything the cached (cells, viewpoints, P) depend on.

    Any edit to NBV_Selection.py (camera model, ranges, MAX_DETECT, SMOKE,
    viewpoint grid, ...), the surface-cell generator, the collision model or
    the scene files changes the key, so a stale cache is rebuilt instead of
    silently used.
    """
    h = hashlib.sha256(f"nbv-cache-format-{NBV_CACHE_FORMAT}".encode())
    for path in _nbv_cache_inputs():
        h.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _visibility_matrix_chunked(viewpoints, cells, chunk=64):
    """Map-independent P for many viewpoints without a huge (V, C, 3) array."""
    P = np.zeros((len(viewpoints), len(cells)), dtype=np.float32)
    for start in range(0, len(viewpoints), chunk):
        P[start:start + chunk] = visibility_matrix(viewpoints[start:start + chunk], cells)
    return P


def load_or_build_nbv(cache_path: str):
    """Load precomputed (cells, viewpoints, P) from disk, or compute and cache.

    P is the map-independent part of the detection matrix (frustum x range
    x MAX_DETECT x SMOKE); occlusion comes from the search voxel map at run
    time (D-023). The file stores nbv_cache_key(); a cache written by other
    code or for another scene is rebuilt, never used.
    """
    key = nbv_cache_key()
    if os.path.exists(cache_path):
        with np.load(cache_path) as data:
            stored = str(data["key"]) if "key" in data.files else None
            if stored == key:
                return data["cells"], data["viewpoints"], data["P"]
        print(f"NBV cache {cache_path} is stale (model or scene changed); rebuilding.")

    cells = make_cells()
    viewpoints = make_viewpoints()
    P = _visibility_matrix_chunked(viewpoints, cells)
    seen = P.max(axis=0) > 0
    cells, P = cells[seen], P[:, seen].astype(np.float32)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    # Atomic write so parallel workers don't read a half-written file
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(cache_path), suffix=".npz")
    os.close(fd)
    np.savez(tmp_path, cells=cells, viewpoints=viewpoints, P=P, key=np.array(key))
    os.replace(tmp_path, cache_path)
    return cells, viewpoints, P

def main(max_steps=60):
    from wimp.perception.zed_detector import VirtualZedRedPixelDetector
    from wimp.search_voxel_map import SearchVoxelMap

    cells = make_cells()
    viewpoints = make_viewpoints()
    if not len(cells):
        raise RuntimeError("No search cells were generated")
    if not len(viewpoints):
        raise RuntimeError("No collision-free viewpoints were found")

    P = _visibility_matrix_chunked(viewpoints, cells)
    seen = P.max(axis=0) > 0
    cells, P = cells[seen], P[:, seen]
    if not len(cells):
        raise RuntimeError("No search cells are visible from any viewpoint")
    print(f"{len(cells)} cells, {len(viewpoints)} viewpoints, P shape {P.shape}")

    b = np.full(len(cells), 1.0 / len(cells))
    pose = _planning_scene().default_base_q()
    detector = VirtualZedRedPixelDetector(seed=0)
    q_arm = detector.q_template[detector.robot_indices.arm_q]
    search_map = SearchVoxelMap()
    visited = set()

    for step in range(max_steps):
        # Visited views are banned: with observed visibility, cells inside the
        # planning frustum but outside the rendered image keep their belief,
        # so the view just taken could otherwise win again (travel time 0).
        v, chance = select_next_viewpoint(
            b, P, pose, viewpoints, banned=visited, voxel_map=search_map, cells=cells)
        if chance < 1e-6:
            print("No viewpoint covers any remaining belief.")
            break
        visited.add(v)
        pose = viewpoints[v]
        view = detector.look(pose, q_arm)
        search_map.integrate_view(view)
        print(
            f"step {step:2d}: view {pose.round(2)}  "
            f"covers {chance:.3f}  red_pixels={view.red_pixels}  found={view.found}"
        )
        if view.found:
            print("Found it.")
            break
        b = update_after_observed_miss(b, observed_visibility(pose, cells, view))


if __name__ == "__main__":
    main()
