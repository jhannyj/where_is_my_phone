"""D-033: approach on partial sighting (both methods, inside the shared search
loop of wimp/search_loop.py).

Why: in smoke the red-pixel detector needs the phone within about 1.2 m,
but a phone on the floor slides below the search camera's image (0.9 m up,
pitched 20 deg down) before the robot gets that close. The robot keeps
seeing part of it (partial sightings, D-030) and never reaches the
threshold. The D-030 belief nevertheless becomes confident about where the
phone is, so the robot goes and looks from above with the wrist camera,
the same top-down close-up the D-017 handoff uses after a detection.

What happens (decided by Jhanny, 2026-12-04; values provisional):

1. **Trigger (belief is confident).** After every search look that did not
   detect the phone (after the D-030 count update), ``ApproachTrigger.check``
   computes, for every belief cell c, the belief mass within ``R_APPROACH``
   of c (3-D distance between cell centres). If the largest such mass is at
   least ``P_APPROACH``, the trigger fires on that spot. The next search step
   is the close-up instead of a search-camera look (it uses one step of the
   look budget).
2. **Target.** Provisional, needs team confirmation: if the triggering look
   saw at least ``TARGET_MIN_RED_POINTS`` red pixels with a valid depth
   return, the target is their coordinate-wise median (the D-017 handoff's
   estimator, on the same look); otherwise the belief-weighted mean of the
   cells within ``R_APPROACH`` of the peak cell.
3. **Close-up** (``CloseUp``): ``find_inspection_plan`` (D-017: a reachable
   base pose and arm posture that put the wrist camera 0.5 m above the
   target, looking down), drive there with the arm stowed, move the arm,
   take one wrist RGB-D frame with the trial's smoke. Found = at least
   ``WRIST_MIN_RED_POINTS`` red pixels with valid depth (the amount the
   existing Phase 2 needs to estimate the phone pose); then the fetch
   script continues with the grasp pipeline from that wrist cloud, exactly
   as after a normal detection. Provisional, needs team confirmation: if the
   red pixels touch the image border (within ``EDGE_MARGIN_PX``), the phone
   may be cut off and its pose estimate wrong (the pilot's two grasp
   failures: 5-6 cm and 60-80 deg off, from close-ups 0.37-0.49 m off the
   phone). The close-up then counts as "recenter": the arm returns to stow
   and the next step is one more close-up centred on the median of the red
   cloud (at most one re-centring per trigger; no belief update, the phone
   was seen).
4. **Not found: strong miss, resume search.** Provisional, needs team
   confirmation: every belief cell the wrist depth image reached (D-023
   test, D-031 3 x 3 window) is multiplied by ``CLOSEUP_MISS_FACTOR`` =
   1 - MAX_DETECT = 0.05 relative to the others (the D-020 / D-030 miss
   factor; the D-030 count model at the wrist camera's ~0.5 m gives the
   same factor, because a phone there would show hundreds of red pixels).
   The arm returns to stow along its own path and the search goes on from
   the close-up's base pose.
5. **No immediate re-trigger.** Provisional, needs team confirmation: after
   a close-up (or a close-up that could not be planned), peaks within
   ``R_APPROACH`` of its target cannot trigger again until a new partial
   sighting (a search look with 0 < n < threshold) has been made.

Method A stays audio-free: nothing here uses audio; method B's belief
simply includes its audio updates (D-031), so audio can make the belief
confident too (provisional, see docs/DECISIONS.md, D-033).
"""

from dataclasses import dataclass, field
import time
from typing import Callable, Optional

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from wimp.NBV_Selection import FAR, MAX_DETECT
from wimp.search_voxel_map import SearchView, cells_reached_by_depth

# --- D-033 provisional values (need team confirmation) ----------------------
# Trigger: at least P_APPROACH of the belief within R_APPROACH of one spot.
# 0.5 = "more likely there than anywhere else combined"; 0.3 m is about half
# the wrist camera's footprint at the 0.5 m inspection height (0.58 x 0.77 m),
# so a phone anywhere in the disc is inside the close-up image.
P_APPROACH = 0.5
R_APPROACH = 0.3
# Strong miss of a close-up that did not find the phone: cells the wrist
# depth image reached keep this fraction of their belief relative to the
# rest (never 0, as in D-020 / D-030).
CLOSEUP_MISS_FACTOR = 1.0 - MAX_DETECT
# Red pixels with valid depth the wrist image needs to count as "found": the
# minimum Phase 2 needs to estimate the phone pose (estimate_phone_pose_from_
# top_surface; the same 20 as the D-017 handoff).
WRIST_MIN_RED_POINTS = 20
# Red pixels with valid depth the triggering search look needs for its
# median to be the close-up target (D-017 handoff rule); else the belief peak.
TARGET_MIN_RED_POINTS = 20
# Arm hold at the close-up posture (s), as in wimp/fetch_timeline.py.
INSPECTION_HOLD = 0.5
# Red pixels this close to the wrist image border mean the phone may be cut
# off: re-centre once on the red cloud (module doc, point 3).
EDGE_MARGIN_PX = 3


# ----------------------------------------------------------------- trigger
class BeliefDisc:
    """Belief mass within ``radius`` of every cell: ``mass(b) = W @ b`` with
    W the (sparse) cell-neighbourhood matrix, built once per run."""

    def __init__(self, cells, radius: float = R_APPROACH):
        self.cells = np.asarray(cells, dtype=float).reshape((-1, 3))
        self.radius = float(radius)
        n = len(self.cells)
        pairs = cKDTree(self.cells).query_pairs(self.radius, output_type="ndarray")
        rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)])
        self.W = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    def mass(self, b) -> np.ndarray:
        return np.asarray(self.W @ np.asarray(b, dtype=float)).ravel()

    def members(self, center: int) -> np.ndarray:
        return self.W.indices[self.W.indptr[center]:self.W.indptr[center + 1]]

    def mean(self, b, center: int) -> np.ndarray:
        """Belief-weighted mean position of the cells in center's disc."""
        idx = self.members(center)
        w = np.asarray(b, dtype=float)[idx]
        if w.sum() <= 0:
            return self.cells[center].copy()
        return (w[:, None] * self.cells[idx]).sum(axis=0) / w.sum()


@dataclass
class TriggerCheck:
    """Result of one trigger check (logged on the look that made it)."""

    fired: bool
    mass: float                    # largest disc mass over allowed spots
    peak_xyz: Optional[np.ndarray]
    peak_mass_all: float           # largest disc mass, suppressed spots included
    suppressed: bool               # the overall peak was suppressed (no new evidence)
    target: Optional[np.ndarray] = None
    target_source: str = ""        # "red_depth" | "belief_peak"
    red_points: int = 0            # red pixels with depth in the triggering look

    def record(self) -> dict:
        r = lambda x: None if x is None else [round(float(v), 4) for v in x]
        return {"fired": bool(self.fired), "mass": round(float(self.mass), 6),
                "peak_xyz": r(self.peak_xyz), "peak_mass_all": round(float(self.peak_mass_all), 6),
                "suppressed": bool(self.suppressed), "target": r(self.target),
                "target_source": self.target_source, "red_points": int(self.red_points)}


class ApproachTrigger:
    """D-033 trigger with the re-trigger suppression (module doc)."""

    def __init__(self, cells, p_approach: float = P_APPROACH, radius: float = R_APPROACH):
        self.disc = BeliefDisc(cells, radius)
        self.p_approach = float(p_approach)
        self.radius = float(radius)
        self.suppressed = []           # [(target xyz, partial sightings at that time)]

    def suppress(self, target, partial_sightings: int) -> None:
        """No trigger near ``target`` until a new partial sighting is made."""
        self.suppressed.append((np.asarray(target, dtype=float).copy(), int(partial_sightings)))

    def _blocked(self, partial_sightings: int) -> np.ndarray:
        blocked = np.zeros(len(self.disc.cells), dtype=bool)
        for xyz, partials in self.suppressed:
            if partial_sightings <= partials:      # no new partial sighting since
                blocked |= np.linalg.norm(self.disc.cells - xyz, axis=1) <= self.radius
        return blocked

    def check(self, b, partial_sightings: int) -> TriggerCheck:
        mass = self.disc.mass(b)
        top = int(np.argmax(mass))
        blocked = self._blocked(partial_sightings)
        allowed = np.where(blocked, -np.inf, mass)
        best = int(np.argmax(allowed))
        best_mass = float(allowed[best]) if np.isfinite(allowed[best]) else 0.0
        fired = best_mass >= self.p_approach
        peak = best if np.isfinite(allowed[best]) else top
        return TriggerCheck(fired=fired, mass=best_mass, peak_xyz=self.disc.cells[peak].copy(),
                            peak_mass_all=float(mass[top]), suppressed=bool(blocked[top]),
                            target=self.disc.mean(b, peak) if fired else None,
                            target_source="belief_peak" if fired else "")


def red_touches_border(color, margin: int = EDGE_MARGIN_PX) -> bool:
    """True if any red pixel (the detector's mask) lies within ``margin``
    pixels of the image border."""
    from wimp.NBV_Selection import red_mask

    mask = red_mask(np.asarray(color))
    m = int(margin)
    return bool(mask[:m].any() or mask[-m:].any() or mask[:, :m].any() or mask[:, -m:].any())


def red_depth_target(view, min_points: int = TARGET_MIN_RED_POINTS):
    """(median of the look's red pixels with valid depth, count) or (None,
    count). Uses the look's own colour and depth (no new render)."""
    from wimp.perception.zed_detector import red_pixels_to_world

    if view is None or getattr(view, "color", None) is None:
        return None, 0
    points, _, _ = red_pixels_to_world(view.color, view.depth, view.X_WC, view.info, FAR)
    if len(points) < min_points:
        return None, len(points)
    return np.median(points, axis=0), len(points)


# ----------------------------------------------------------- belief update
def closeup_observed_cells(cells, view):
    """(distance (C,), observed (C,) bool) of a wrist-camera close-up: cells
    the wrist depth image reached (D-023 test with the D-031 window, in front
    of the camera, inside the image), within the camera range."""
    cells = np.asarray(cells, dtype=float).reshape((-1, 3))
    reached = cells_reached_by_depth(view.depth, view.X_WC, view.info, cells)
    d = np.linalg.norm(cells - view.X_WC.translation(), axis=1)
    observed = reached & (d < FAR)
    return np.where(observed, d, np.inf), observed


def update_after_closeup_miss(b, cells, view, miss_factor: float = CLOSEUP_MISS_FACTOR):
    """Strong miss (D-033, provisional): b <- b * (miss_factor on cells the
    close-up observed, 1 elsewhere), normalised. Returns (posterior, info)."""
    rng_m, observed = closeup_observed_cells(cells, view)
    b = np.asarray(b, dtype=float)
    post = b * np.where(observed, miss_factor, 1.0)
    total = post.sum()
    if total <= 0:
        raise ValueError("A close-up eliminated all remaining belief")
    post = post / total
    return post, {"observed": observed, "rng_m": rng_m,
                  "mass_observed_before": float(b[observed].sum()),
                  "mass_observed_after": float(post[observed].sum())}


# ----------------------------------------------------------------- close-up
@dataclass
class CloseUpResult:
    """One D-033 close-up (wrist-camera look from above a target)."""

    status: str                         # "found" | "recenter" | "not_found" | "no_plan"
    target: np.ndarray
    inspection: object = None           # perception.inspection.InspectionPlan
    drive: object = None                # base trajectory to the close-up pose
    arm_to_inspection: object = None    # stow -> camera posture (timed)
    arm_return: object = None           # camera posture -> stow (not "found")
    view: Optional[SearchView] = None   # the wrist frame
    red_pixels: int = 0
    red_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    wall_s: float = 0.0
    recenter_target: Optional[np.ndarray] = None   # "recenter": red-cloud median

    @property
    def found(self) -> bool:
        return self.status == "found"


class CloseUp:
    """Plan and take one D-033 close-up. ``make_wrist_camera()`` builds the
    trial's WristRgbdCamera (with its smoke) on first use; Phase 2 uses the
    same camera (``wrist_camera``), so its smoke dropouts stay one stream."""

    def __init__(self, ps, planner, make_wrist_camera: Callable, seed: int = 0,
                 min_red_points: int = WRIST_MIN_RED_POINTS, hold: float = INSPECTION_HOLD):
        self.ps = ps
        self.planner = planner
        self._make_camera = make_wrist_camera
        self._camera = None
        self.seed = int(seed)
        self.min_red_points = int(min_red_points)
        self.hold = float(hold)
        self.attempts = 0

    @property
    def wrist_camera(self):
        if self._camera is None:
            self._camera = self._make_camera()
        return self._camera

    def __call__(self, q_base, target, recenter: bool = True) -> CloseUpResult:
        from wimp.perception.inspection import find_inspection_plan
        from wimp.planning.arm_planner import time_arm_path

        t0 = time.time()
        target = np.asarray(target, dtype=float)
        seed = self.seed + 1000 * (self.attempts + 1)     # own seed per close-up
        self.attempts += 1
        inspection = find_inspection_plan(self.ps, self.planner, np.asarray(q_base, float),
                                          target, seed=seed)
        if inspection is None:
            return CloseUpResult("no_plan", target, wall_s=time.time() - t0)
        view, points = self.wrist_camera.look(inspection.q_base, inspection.q_arm)
        status = "found" if len(points) >= self.min_red_points else "not_found"
        if status == "found" and recenter and red_touches_border(view.color):
            status = "recenter"
        view.found = status == "found"
        result = CloseUpResult(
            status, target, inspection=inspection,
            drive=inspection.base_plan.trajectory,
            arm_to_inspection=time_arm_path(inspection.arm_path),
            arm_return=None if view.found else time_arm_path(inspection.arm_path[::-1]),
            view=view, red_pixels=int(view.red_pixels), red_points=points,
            recenter_target=np.median(points, axis=0) if status == "recenter" else None)
        result.wall_s = time.time() - t0
        return result


@dataclass
class SearchApproach:
    """What run_search needs for D-033: the trigger and the close-up."""

    trigger: ApproachTrigger
    closeup: CloseUp


def make_search_approach(ps, planner, cells, make_wrist_camera, seed: int = 0):
    """The D-033 approach both fetch scripts pass to run_search."""
    return SearchApproach(ApproachTrigger(cells), CloseUp(ps, planner, make_wrist_camera, seed))
