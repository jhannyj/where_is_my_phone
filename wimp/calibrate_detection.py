"""Calibrate the planner's detection-range model (D-024) and the red-pixel
count model of the belief update (D-030) against the real red-pixel
detector, per sensor condition: the smoke levels (D-029 haze) and the E-9
blur proxies.

    python -m wimp.calibrate_detection              # writes data/calibration/
    python -m wimp.calibrate_detection --locations 1 --out-dir /tmp/cal   # quick check

The viewpoint planner (D-020, ``wimp/NBV_Selection.py``) models the chance
that the search camera detects the phone at distance d as

    p(d) = max_detect * clip((zero_range - d) / (zero_range - full_range), 0, 1)

(times the frustum test and the voxel-map transmission, D-023). This script
measures what the detector actually does and fits ``full_range``,
``zero_range`` and ``max_detect`` for each sensor condition of
``wimp/adding_noise/run_trials.py``: clear air, the smoke levels 0.3 / 0.6 /
0.9 (D-029) and every E-9 blur mode x sigma at the default kernel. The
planner then uses the fitted values of the trial's condition. For the
count-aware belief update (D-030) it also fits, per condition, the count
model by maximum likelihood (``NBV_Selection.CountModel``): a hurdle model
(D-031) with P(n = 0 | d) = expit(a + b d) and, for n >= 1,
n ~ round(LogNormal(median k d^-alpha, sigma)) given n >= 1.

Method:
1. Phone locations are drawn from the planner's own surface cells
   (``NBV_Selection.make_cells``): ``--locations`` on the floor and as many on
   furniture tops between ``FURNITURE_Z`` (any furniture the room has; cells
   whose eight 0.1 m neighbours are on the same surface, so the phone fits).
   Nothing about the current room is hard-coded, so it can be re-run on new
   layouts (D-027).
2. For each location, phone yaw relative to the line of sight
   (``REL_YAWS_DEG``), camera-to-phone distance (``DISTANCES``) and
   horizontal image bearing (``BEARINGS_DEG``), the robot is placed so the
   search camera (D-016) sees the phone at exactly that distance and
   bearing. Approach directions are tried in random order until one passes
   all checks: the base is collision-free with the arm stowed (same checker
   as the planners), the whole phone projects inside the rendered image, and
   every pixel whose ray hits the phone (exact ray/box test) sees the phone
   in the rendered depth image, i.e. nothing (furniture or the robot's own
   gripper) is in front of it: a clear line of sight. Combinations no
   approach direction satisfies (e.g. a floor phone closer than the
   camera's lower field-of-view edge allows) are skipped and counted.
3. Each accepted pose is rendered once without smoke or blur; every
   condition is applied to that same frame exactly as the detector does
   (haze from the rendered depth, then blur) and the red pixels are counted.
   Depth blur and smoke depth dropouts do not change the colour image, so
   depth-blur counts equal clear air.
4. The per-run threshold T is uniform on ``RED_PIXEL_THRESHOLD_RANGE``
   (D-016). The planner uses the hit rate marginalised over T (provisional,
   needs team confirmation, D-024; floor and furniture samples are pooled,
   also provisional): for a count n it is P(T <= n). Least squares over all samples
   fits (full_range, zero_range, max_detect); the planner's max_detect is
   the fitted plateau capped at ``NBV_Selection.MAX_DETECT`` (0.95, so a miss
   never zeroes the belief), with the two ranges refitted at that cap.
   Fits per fixed threshold (20, 40, ..., 100) are stored for reference.
5. Count model (D-030, zero term D-031; provisional form): maximum
   likelihood. The zero part (a, b) is a logistic regression of [n = 0] on
   distance over all samples of the condition; the positive part
   (k, alpha, sigma) is the rounded log-normal conditioned on n >= 1, fitted
   on the samples with n >= 1 (the hurdle likelihood factorises). D-030's
   single log-normal fit is kept in the JSON for comparison
   (``lognormal_only``). ``--refit-only`` refits from the saved CSV.

Outputs (``--out-dir``, default ``data/calibration/``):
* ``detection_counts.csv``: one row per accepted pose, its geometry, and the
  red-pixel count under every blur condition (``red_px_<condition>``), so
  hit rates can be recomputed for any threshold.
* ``detection_range.json``: fitted parameters per condition (loaded by the
  planner, ``NBV_Selection.detection_model``), fit quality, binned hit
  rates, coverage, a background (phone hidden) false-positive check and the
  rendered field of view.
* ``detection_range.png``: hit rate vs distance per condition with the fits
  (top row: smoke levels).
* ``count_model.png``: red-pixel counts vs distance per smoke level with the
  fitted count model (median and 10-90 % band) and P(count = 0) (hurdle,
  D-031; dashed: D-030's log-normal-only model).
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from wimp import NBV_Selection as nbv
from wimp import scene
from wimp.adding_noise.blur import RgbdBlurConfig, blur_color
from wimp.adding_noise.run_trials import (
    BLUR_MODES,
    DEFAULT_KERNEL_SIZE,
    DEFAULT_SIGMAS,
    DEFAULT_SMOKE_LEVELS,
    build_conditions,
    build_smoke_conditions,
)
from wimp.adding_noise.smoke import SmokeConfig, haze_color, ray_length_factor

CALIBRATION_DIR = os.path.dirname(nbv.DETECTION_CALIBRATION)
COUNTS_CSV = "detection_counts.csv"
PARAMS_JSON = os.path.basename(nbv.DETECTION_CALIBRATION)
PLOT_PNG = "detection_range.png"
COUNT_PLOT_PNG = "count_model.png"
FORMAT = 2   # 2: smoke conditions (D-029) and count models (D-030)

# Sampling design. Distances are camera-to-phone-centre (m), as in the
# planner's range term; bearings are the horizontal angle off the optical
# axis (the planner's atan2(x, z)); all bearings lie inside the rendered
# field of view (+-37.6 deg), so the fit measures range, not the field of
# view (measured separately, see rendered_fov).
DISTANCES = (0.6, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0,
             3.5, 4.0, 4.5, 5.0)
BEARINGS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
REL_YAWS_DEG = (0.0, 45.0, 90.0, 135.0)   # 0 = long side faces the camera
N_LOCATIONS = 4                            # per surface class
FURNITURE_Z = (0.10, 0.80)                 # furniture tops the camera looks down on
MIN_SEPARATION = {"floor": 1.0, "furniture": 0.5}   # m between chosen locations
N_APPROACH = 24                            # approach directions tried per sample
LOS_TOL = 0.02                             # m, depth in front of the phone that counts as blocking
IMAGE_MARGIN_PX = 2
N_BACKGROUND_VIEWS = 200
FIT_THRESHOLDS = (20, 40, 60, 80, 100)
BAD_FIT_MAX_BIN_ERROR = 0.10               # flag the linear form if a bin misses by more
# Same phone as the scene (living_room_scene/phone.sdf, D-011).
PHONE_SIZE = (0.075, 0.15, 0.015)
PHONE_LIFT = 0.001                         # as scene.phone_on_table


# --------------------------------------------------------------- conditions
def calibration_conditions():
    """Every condition run_trials can run by default: clear air, the D-029
    smoke levels and the E-9 blur conditions (each alone, not combined)."""
    blur = build_conditions(list(BLUR_MODES), list(DEFAULT_SIGMAS), DEFAULT_KERNEL_SIZE)
    smoke = [c for c in build_smoke_conditions(DEFAULT_SMOKE_LEVELS, DEFAULT_KERNEL_SIZE)
             if c.smoke > 0]
    return blur[:1] + smoke + blur[1:]


def condition_key(mode, sigma, kernel_size, smoke=0.0):
    blur = (RgbdBlurConfig(mode, float(sigma), int(kernel_size))
            if mode != "none" else RgbdBlurConfig())
    return nbv.sensor_condition_key(blur, SmokeConfig(float(smoke)))


def _key(c):
    return condition_key(c.mode, c.sigma, c.kernel_size, getattr(c, "smoke", 0.0))


def _blur_config(condition):
    if condition.mode == "none":
        return RgbdBlurConfig()
    return RgbdBlurConfig(condition.mode, condition.sigma, condition.kernel_size)


def apply_condition(color, depth, condition, ray_factor):
    """The colour image the detector counts on under ``condition``: haze
    (D-029, from the rendered depth) and then blur (E-9), as in
    VirtualZedRedPixelDetector._capture."""
    smoke = SmokeConfig(float(getattr(condition, "smoke", 0.0)))
    return blur_color(haze_color(color, depth, smoke, ray_factor), _blur_config(condition))


# ------------------------------------------------------------- fitting
def marginal_hit_rate(counts, threshold_range):
    """P(T <= n) for T uniform on the integers of threshold_range."""
    low, high = threshold_range
    n = np.asarray(counts, dtype=float)
    return np.clip((n - low + 1.0) / (high - low + 1.0), 0.0, 1.0)


def piecewise_linear(d, full_range, zero_range, max_detect):
    """The planner's range model (D-020 form)."""
    d = np.asarray(d, dtype=float)
    return max_detect * np.clip((zero_range - d) / (zero_range - full_range), 0.0, 1.0)


def _grid_fit(d, h, fulls, zeros, max_detect):
    """Best (sse, full, zero, max) on a grid. Samples are aggregated per
    distinct distance (count, sum and sum of squares of h), so the cost does
    not grow with the number of samples."""
    lv, inv = np.unique(d, return_inverse=True)
    n = np.bincount(inv).astype(float)
    S = np.bincount(inv, weights=h)
    Q = float(np.sum(h * h))
    best = (np.inf, None, None, None)
    for f in fulls:
        z = zeros[zeros > f + 1e-9]
        if not len(z):
            continue
        r = np.clip((z[:, None] - lv[None, :]) / (z - f)[:, None], 0.0, 1.0)
        if max_detect is None:
            rr = (n * r * r).sum(axis=1)
            m = np.clip(np.divide((r * S).sum(axis=1), rr, out=np.ones(len(z)),
                                  where=rr > 0), 0.0, 1.0)
        else:
            m = np.full(len(z), float(max_detect))
        mr = m[:, None] * r
        sse = (n * mr * mr).sum(axis=1) - 2.0 * (mr * S).sum(axis=1) + Q
        i = int(np.argmin(sse))
        if sse[i] < best[0]:
            best = (max(float(sse[i]), 0.0), float(f), float(z[i]), float(m[i]))
    return best


def fit_range(d, h, max_detect=None, d_max=7.0, coarse=0.05, fine=0.005):
    """Least-squares (full_range, zero_range, max_detect) of the
    piecewise-linear model to samples (d, h). ``max_detect=None`` fits it
    too (closed form for each pair of ranges). Coarse grid, then a fine grid
    around the best coarse pair. Returns a dict."""
    d = np.asarray(d, dtype=float)
    h = np.asarray(h, dtype=float)
    _, f0, z0, _ = _grid_fit(d, h, np.arange(0.0, d_max, coarse),
                             np.arange(coarse, d_max + coarse / 2, coarse), max_detect)
    sse, f, z, m = _grid_fit(
        d, h,
        np.arange(max(0.0, f0 - coarse), f0 + coarse + fine / 2, fine),
        np.arange(max(fine, z0 - coarse), z0 + coarse + fine / 2, fine),
        max_detect)
    return {"full_range": round(f, 3), "zero_range": round(z, 3),
            "max_detect": round(m, 3), "rmse_samples": round(float(np.sqrt(sse / len(d))), 4)}


def fit_quality(d, h, params):
    """Binned (per distance level) hit rate vs the fitted curve, and how
    much better any function of distance alone could do."""
    d = np.asarray(d, dtype=float)
    h = np.asarray(h, dtype=float)
    levels = np.unique(np.round(d, 2))
    idx = np.searchsorted(levels, np.round(d, 2))
    means = np.array([h[idx == k].mean() for k in range(len(levels))])
    n = np.array([int(np.sum(idx == k)) for k in range(len(levels))])
    model = piecewise_linear(levels, params["full_range"], params["zero_range"],
                             params["max_detect"])
    err = model - means
    best_any = float(np.sqrt(np.mean((h - means[idx]) ** 2)))
    return {
        "rmse_bins": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "max_abs_bin_error": round(float(np.max(np.abs(err))), 4),
        "max_abs_bin_error_at_m": float(levels[int(np.argmax(np.abs(err)))]),
        "rmse_samples": round(float(np.sqrt(np.mean(
            (piecewise_linear(d, params["full_range"], params["zero_range"],
                              params["max_detect"]) - h) ** 2))), 4),
        "rmse_samples_best_function_of_distance": round(best_any, 4),
        "linear_form_ok": bool(np.max(np.abs(err)) <= BAD_FIT_MAX_BIN_ERROR),
    }


def binned(d, h, mask=None):
    d = np.asarray(d, dtype=float)
    h = np.asarray(h, dtype=float)
    if mask is None:
        mask = np.ones(len(d), dtype=bool)
    levels = np.unique(np.round(d, 2))
    out = []
    for lv in levels:
        sel = mask & (np.round(d, 2) == lv)
        out.append(round(float(h[sel].mean()), 4) if sel.any() else None)
    return [float(x) for x in levels], out


def fit_condition(d, counts, threshold_range, cap=None):
    """All fits for one condition from per-sample distances and counts."""
    cap = nbv.MAX_DETECT if cap is None else cap
    h = marginal_hit_rate(counts, threshold_range)
    free = fit_range(d, h, max_detect=None)
    use_max = min(free["max_detect"], cap)
    used = fit_range(d, h, max_detect=use_max)
    by_threshold = {}
    for t in FIT_THRESHOLDS:
        if threshold_range[0] <= t <= threshold_range[1]:
            hb = (np.asarray(counts) >= t).astype(float)
            ft = fit_range(d, hb, max_detect=min(cap, fit_range(d, hb)["max_detect"]))
            by_threshold[str(t)] = {k: ft[k] for k in ("full_range", "zero_range", "max_detect")}
    return {
        "full_range": used["full_range"],
        "zero_range": used["zero_range"],
        "max_detect": used["max_detect"],
        "fitted_max_detect": free["max_detect"],
        "fit_free_max": free,
        "fit": fit_quality(d, h, used),
        "by_threshold": by_threshold,
    }


def count_logpmf(n, d, k, alpha, sigma):
    """log P(count = n | distance d) of the D-030 log-normal count model
    without the zero term (vectorised; NBV_Selection.lognormal_count_logpmf)."""
    return nbv.lognormal_count_logpmf(n, d, k, alpha, sigma)


# D-031 zero-count term: P(n = 0 | d) = expit(a + b d). Provisional bounds of
# the maximum-likelihood fit (need team confirmation, D-031):
# - b >= 0: a phone never shows up more often from farther away;
# - b <= ZERO_SLOPE_MAX: the measured zero fraction jumps from 0 to 1 within
#   one or two 0.25 m distance steps of the calibration grid (smoke 0.6 / 0.9),
#   where the unbounded maximum-likelihood slope is infinite (separated data).
#   40 /m is a 10-90 % transition of 0.11 m, about half a grid step: as sharp as
#   the measurement can resolve. Alternative: a Firth / weak-prior fit.
# - |a| <= ZERO_INTERCEPT_MAX: with no zero count at all (clear air, blur)
#   the fit runs to this bound and P(0) is ~0 at every distance.
ZERO_SLOPE_MAX = 40.0
ZERO_INTERCEPT_MAX = 300.0


def fit_zero_logistic(d, counts):
    """Maximum-likelihood (a, b) of P(count = 0 | d) = expit(a + b d) (D-031),
    with b in [0, ZERO_SLOPE_MAX] and |a| <= ZERO_INTERCEPT_MAX."""
    from scipy.optimize import minimize
    from scipy.special import expit

    d = np.asarray(d, dtype=float)
    z = (np.asarray(counts) == 0).astype(float)

    def nll(theta):
        eta = theta[0] + theta[1] * d
        return float(np.sum(np.logaddexp(0.0, eta) - z * eta))

    def grad(theta):
        g = expit(theta[0] + theta[1] * d) - z
        return np.array([g.sum(), (g * d).sum()])

    bounds = [(-ZERO_INTERCEPT_MAX, ZERO_INTERCEPT_MAX), (0.0, ZERO_SLOPE_MAX)]
    best = None
    frac = np.clip(z.mean(), 1e-3, 1 - 1e-3)
    for start in ([np.log(frac / (1 - frac)), 0.0], [-10.0, 3.0], [-60.0, 20.0]):
        res = minimize(nll, start, jac=grad, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    a, b = (float(v) for v in best.x)
    return a, b, float(best.fun)


def _fit_lognormal(d, n, truncated):
    """Maximum-likelihood (k, alpha, sigma, nll) of the log-normal count part.
    ``truncated``: fit only the positive counts given n >= 1 (hurdle, D-031);
    otherwise all counts with the log-normal's own zero mass (D-030)."""
    from scipy.optimize import minimize
    from scipy.special import log_ndtr

    pos = n > 0
    if truncated:
        d, n = d[pos], n[pos]
        pos = np.ones(len(n), dtype=bool)
    if pos.sum() >= 3:   # start: least squares on log counts of n > 0
        A = np.column_stack([np.ones(pos.sum()), -np.log(d[pos])])
        (c0, a0), *_ = np.linalg.lstsq(A, np.log(n[pos]), rcond=None)
        s0 = max(float(np.std(np.log(n[pos]) - A @ [c0, a0])), 0.2)
    else:
        c0, a0, s0 = 0.0, 2.0, 1.0

    def nll(theta):
        logk, alpha, logs = theta
        k, sigma = np.exp(logk), np.exp(logs)
        ll = count_logpmf(n, d, k, alpha, sigma)
        if truncated:   # condition on round(X) >= 1, i.e. X >= 0.5
            ll = ll - log_ndtr((np.log(k) - alpha * np.log(d) - np.log(0.5)) / sigma)
        return -float(np.sum(ll))

    best = None
    for start in ([c0, a0, np.log(s0)], [c0, a0 + 2.0, np.log(s0) + 0.5],
                  [np.log(max(np.median(n[d <= 1.0]), 1.0)) if np.any(d <= 1.0) else c0,
                   4.0, 0.0]):
        res = minimize(nll, start, method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 20000, "maxfev": 20000})
        if best is None or res.fun < best.fun:
            best = res
    logk, alpha, logs = best.x
    return float(np.exp(logk)), float(alpha), float(np.exp(logs)), float(best.fun)


def fit_count_model(d, counts):
    """Maximum-likelihood count model of one sensor condition (D-030, D-031
    hurdle form) for samples (distance, red-pixel count), with fit quality.

    Hurdle: P(0 | d) = expit(a + b d) (fit_zero_logistic, all samples);
    positive counts: the log-normal (k, alpha, sigma) given round(X) >= 1,
    fitted on the samples with n >= 1. The likelihood factorises, so the two
    parts are fitted separately. ``lognormal_only`` keeps D-030's single
    log-normal fit for comparison."""
    d = np.asarray(d, dtype=float)
    n = np.asarray(counts, dtype=float)
    a, b, nll_zero = fit_zero_logistic(d, n)
    if np.any(n > 0):
        k, alpha, sigma, nll_pos = _fit_lognormal(d, n, truncated=True)
    else:   # never a red pixel: the positive part is never used
        k, alpha, sigma, nll_pos = 1.0, 2.0, 1.0, 0.0
    k0, alpha0, sigma0, nll0 = _fit_lognormal(d, n, truncated=False)
    model = nbv.CountModel(k, alpha, sigma, a, b)
    fit0 = count_fit_quality(d, n, nbv.CountModel(k0, alpha0, sigma0))
    d50 = -a / b if b > 0 else None
    return {
        "k": round(k, 4), "alpha": round(alpha, 4), "sigma": round(sigma, 4),
        "zero_logit": {"a": round(a, 4), "b": round(b, 4),
                       "d50_m": None if d50 is None or d50 > 100 else round(d50, 3)},
        "neg_log_lik_per_sample": round((nll_zero + nll_pos) / len(n), 4),
        "fit": count_fit_quality(d, n, model),
        "lognormal_only": {"k": round(k0, 4), "alpha": round(alpha0, 4),
                           "sigma": round(sigma0, 4),
                           "neg_log_lik_per_sample": round(nll0 / len(n), 4),
                           # Summary only (the per-distance table is in "fit"
                           # for the hurdle model).
                           "fit": {key: v for key, v in fit0.items()
                                   if key.startswith("max_abs_")}},
    }


def count_fit_quality(d, n, model):
    """Per distance level: measured vs model median count, fraction of
    zero counts vs model P(0), and how many samples fall below the model's
    10 % / above its 90 % quantile (0.10 each if the spread is right)."""
    levels = np.unique(np.round(d, 2))
    rows = {"distance_m": [float(x) for x in levels], "n": [], "median_measured": [],
            "median_model": [], "zero_frac_measured": [], "p_zero_model": [],
            "frac_below_q10": [], "frac_above_q90": []}
    for lv in levels:
        sel = np.round(d, 2) == lv
        q10, q50, q90 = (float(model.quantile(p, lv)) for p in (0.1, 0.5, 0.9))
        rows["n"].append(int(sel.sum()))
        rows["median_measured"].append(float(np.median(n[sel])))
        rows["median_model"].append(round(q50, 2))
        rows["zero_frac_measured"].append(round(float(np.mean(n[sel] == 0)), 4))
        rows["p_zero_model"].append(round(float(model.p_zero(lv)), 4))
        # n = round(X): below the 10 % quantile of X means n + 0.5 < q10.
        rows["frac_below_q10"].append(round(float(np.mean(n[sel] + 0.5 < q10)), 4))
        rows["frac_above_q90"].append(round(float(np.mean(n[sel] - 0.5 > q90)), 4))
    zero_err = np.abs(np.array(rows["zero_frac_measured"]) - np.array(rows["p_zero_model"]))
    med_m = np.array(rows["median_measured"])
    log_med_err = np.abs(np.log((med_m + 0.5) / (np.array(rows["median_model"]) + 0.5)))
    rows["max_abs_zero_frac_error"] = round(float(zero_err.max()), 4)
    rows["max_abs_zero_frac_error_at_m"] = float(levels[int(np.argmax(zero_err))])
    rows["max_abs_log_median_ratio"] = round(float(log_med_err.max()), 4)
    rows["max_abs_log_median_ratio_at_m"] = float(levels[int(np.argmax(log_med_err))])
    # Where the median is 5-300 px (the range the D-030 check looks at).
    mid = (med_m >= 5) & (med_m <= 300)
    rows["max_abs_log_median_ratio_5_300px"] = (
        round(float(log_med_err[mid].max()), 4) if mid.any() else None)
    return rows


# ------------------------------------------------------------ geometry
def interior_cells(cells, spacing=nbv.CELL_SPACING):
    """Cells whose eight neighbours (one cell spacing away) lie on the same
    surface height, so a 15 cm phone centred there rests fully on it."""
    keys = {tuple(np.round(c, 3)) for c in cells}
    keep = []
    for c in cells:
        ok = True
        for dx in (-spacing, 0.0, spacing):
            for dy in (-spacing, 0.0, spacing):
                if (round(c[0] + dx, 3), round(c[1] + dy, 3), round(c[2], 3)) not in keys:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            keep.append(c)
    return np.asarray(keep).reshape((-1, 3))


def bearing_and_elevation(p_cam, cam_pos, cam_yaw):
    """Planner-frame horizontal bearing atan2(x, z) and vertical angle
    atan2(y, z) (rad) of world point p_cam for a camera at cam_pos whose base
    heading is cam_yaw (pitch CAM_PITCH)."""
    cp, sp = np.cos(nbv.CAM_PITCH), np.sin(nbv.CAM_PITCH)
    c, s = np.cos(cam_yaw), np.sin(cam_yaw)
    fwd = np.array([c * cp, s * cp, -sp])
    right = np.array([s, -c, 0.0])
    up = np.cross(right, fwd)
    v = np.asarray(p_cam, float) - np.asarray(cam_pos, float)
    return float(np.arctan2(v @ right, v @ fwd)), float(np.arctan2(v @ up, v @ fwd))


def yaw_for_bearing(cam_pos, target, bearing):
    """Base heading that puts `target` at horizontal image bearing `bearing`
    (rad) for a camera at cam_pos. Bisection on the yaw offset (monotone)."""
    v = np.asarray(target, float) - np.asarray(cam_pos, float)
    a = np.arctan2(v[1], v[0])
    lo, hi = -1.45, 1.45   # yaw = a - phi; bearing decreases as phi grows
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        b, _ = bearing_and_elevation(target, cam_pos, a - mid)
        if b > bearing:
            lo = mid
        else:
            hi = mid
    return float(nbv.wrap(a - 0.5 * (lo + hi)))


def camera_pose_matrix(q_base):
    """World-from-optical rotation and camera position for a base pose
    (same model as NBV_Selection.camera_frames and the detector)."""
    pos, fwd, right, up = nbv.camera_frames(np.asarray(q_base, float))
    return np.column_stack([right[0], -up[0], fwd[0]]), pos[0]


def project(points_W, R_WC, p_WC, info):
    p_C = (np.asarray(points_W, float) - p_WC) @ R_WC
    z = p_C[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = info.focal_x() * p_C[:, 0] / z + info.center_x()
        v = info.focal_y() * p_C[:, 1] / z + info.center_y()
    return u, v, z


def phone_corners(X_WP):
    """The phone's 8 box corners in world."""
    half = np.asarray(PHONE_SIZE) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)]) * half
    return corners @ X_WP.rotation().matrix().T + X_WP.translation()


def in_image(u, v, z, info, margin=IMAGE_MARGIN_PX):
    return bool(np.all(z > 0.05) and np.all(u >= margin) and np.all(u <= info.width() - 1 - margin)
                and np.all(v >= margin) and np.all(v <= info.height() - 1 - margin))


def _ray_box_entry(X_WP, X_WC, info, u, v):
    """Camera depth where the ray through (sub)pixel (u, v) enters the
    phone box (exact slab test), inf where it misses."""
    d_C = np.column_stack([(u - info.center_x()) / info.focal_x(),
                           (v - info.center_y()) / info.focal_y(), np.ones(len(u))])
    R_PW = X_WP.rotation().matrix().T
    d_P = d_C @ (R_PW @ X_WC.rotation().matrix()).T
    o_P = R_PW @ (X_WC.translation() - X_WP.translation())
    half = np.asarray(PHONE_SIZE) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - o_P) / d_P
        t2 = (half - o_P) / d_P
    t_in = np.nanmax(np.minimum(t1, t2), axis=1)
    t_out = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (t_out >= np.maximum(t_in, 0.0)) & np.isfinite(t_in)
    # d_C has z = 1, so the ray parameter is the camera depth.
    return np.where(hit, t_in, np.inf)


def phone_pixels(X_WP, X_WC, info):
    """Pixels whose centre ray hits the phone box: (u, v, near), where near
    is the smallest camera depth of the phone within +-1 px of the pixel
    centre (rays every 0.5 px). The rendered depth of an unoccluded phone
    pixel is never smaller than that, whatever the sub-pixel convention of
    the renderer or how steeply the face is seen."""
    from scipy.ndimage import minimum_filter

    u, v, _ = project(phone_corners(X_WP), X_WC.rotation().matrix(), X_WC.translation(), info)
    u0, u1 = max(int(np.floor(u.min())) - 1, 0), min(int(np.ceil(u.max())) + 1, info.width() - 1)
    v0, v1 = max(int(np.floor(v.min())) - 1, 0), min(int(np.ceil(v.max())) + 1, info.height() - 1)
    fu = np.arange(u0 - 1.0, u1 + 1.01, 0.5)
    fv = np.arange(v0 - 1.0, v1 + 1.01, 0.5)
    gu, gv = np.meshgrid(fu, fv)
    t = _ray_box_entry(X_WP, X_WC, info, gu.ravel(), gv.ravel()).reshape(gu.shape)
    near = minimum_filter(t, size=5, mode="constant", cval=np.inf)
    # Integer pixel centres sit at fine indices 2, 4, ... (offset -1 px, step 0.5).
    centre = t[2:-2:2, 2:-2:2]
    near = near[2:-2:2, 2:-2:2]
    pu, pv = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
    hit = np.isfinite(centre)
    return pu[hit], pv[hit], near[hit]


def line_of_sight_clear(depth, u, v, t, tol=LOS_TOL):
    """Every pixel whose ray hits the phone sees the phone: no rendered
    surface (furniture or the robot itself) more than tol in front of the
    phone there."""
    if len(t) == 0:
        return False
    measured = depth[v, u]
    with np.errstate(invalid="ignore"):
        return bool(np.all(measured >= t - tol))


# ------------------------------------------------------------ rendering
class _Scene:
    """The real search camera (VirtualZedRedPixelDetector, no blur) and the
    planners' collision checker, with the phone movable."""

    def __init__(self):
        from pydrake.all import RigidTransform

        from wimp.perception.zed_detector import VirtualZedRedPixelDetector
        from wimp.planning.planning_scene import PlanningScene

        self.hidden = RigidTransform([0.0, 0.0, -10.0])
        self.detector = VirtualZedRedPixelDetector(phone_pose=self.hidden, seed=0)
        self.q_arm = self.detector.q_template[self.detector.robot_indices.arm_q].copy()
        self.ps = PlanningScene(phone_pose=self.hidden)
        self.info = self.detector.info
        self.ray_factor = ray_length_factor(self.info)

    def base_free(self, q_base):
        return self.ps.is_free(self.ps.full_q(q_base=q_base, q_arm=self.ps.arm_stow()))

    def set_phone(self, X_WP):
        self.detector.set_phone_pose(X_WP)

    def render(self, q_base):
        """Raw frame (this detector has no smoke and no blur)."""
        return self.detector.render(np.asarray(q_base, float), self.q_arm)


def phone_pose(xy, surface_z, yaw):
    from pydrake.all import RigidTransform, RotationMatrix

    return RigidTransform(RotationMatrix.MakeZRotation(yaw),
                          [xy[0], xy[1], surface_z + PHONE_SIZE[2] / 2 + PHONE_LIFT])


def base_from_camera(cam, yaw):
    """Base pose (x, y, yaw) whose search camera is at cam (x, y, .)."""
    ox, oy = nbv.CAM_OFFSET_XY
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([cam[0] - ox * c + oy * s, cam[1] - ox * s - oy * c, yaw])


# Why a (location, yaw, distance, bearing) combination found no pose: the
# furthest check any approach direction reached.
SKIP_REASONS = ("geometry", "outside image", "base collision", "occluded")


def try_sample(sc, loc, rel_yaw, dist, bearing, rng):
    """Find an approach direction giving a clear, in-image view of the phone
    at (dist, bearing). Returns ((record, colour image, depth image, q_base,
    X_WP), None) or (None, reason)."""
    surface_z = loc[2]
    center_z = surface_z + PHONE_SIZE[2] / 2 + PHONE_LIFT
    dz = nbv.CAM_HEIGHT - center_z
    if dist <= abs(dz) + 1e-6:
        return None, SKIP_REASONS[0]
    h = np.sqrt(dist ** 2 - dz ** 2)
    target = np.array([loc[0], loc[1], center_z])
    step = 2 * np.pi / N_APPROACH
    alphas = rng.permutation(N_APPROACH) * step + rng.uniform(0, step)
    stage = 0
    for alpha in alphas:
        cam = np.array([loc[0] + h * np.cos(alpha), loc[1] + h * np.sin(alpha), nbv.CAM_HEIGHT])
        if np.any(np.abs(cam[:2]) > scene.ROOM_HALF_EXTENT):
            continue
        yaw = yaw_for_bearing(cam, target, bearing)
        q_base = base_from_camera(cam, yaw)
        a_los = np.arctan2(loc[1] - cam[1], loc[0] - cam[0])
        X_WP = phone_pose(loc, surface_z, a_los + rel_yaw)
        R_WC, p_WC = camera_pose_matrix(q_base)
        if not in_image(*project(phone_corners(X_WP), R_WC, p_WC, sc.info), sc.info):
            stage = max(stage, 1)   # e.g. below the lower field-of-view edge
            continue
        if not sc.base_free(q_base):
            stage = max(stage, 2)
            continue
        sc.set_phone(X_WP)
        color, depth, X_WC = sc.render(q_base)
        u, v, t = phone_pixels(X_WP, X_WC, sc.info)
        if not line_of_sight_clear(depth, u, v, t):
            stage = max(stage, 3)
            continue
        uc, vc, _ = project(target[None], X_WC.rotation().matrix(), X_WC.translation(), sc.info)
        b, e = bearing_and_elevation(target, X_WC.translation(), yaw)
        rec = {
            "phone_x": round(float(loc[0]), 4), "phone_y": round(float(loc[1]), 4),
            "surface_z": round(float(surface_z), 4),
            "phone_yaw_deg": round(float(np.rad2deg(nbv.wrap(a_los + rel_yaw))), 2),
            "rel_yaw_deg": round(float(np.rad2deg(rel_yaw)), 1),
            "distance_m": round(float(np.linalg.norm(X_WC.translation() - target)), 4),
            "bearing_deg": round(float(np.rad2deg(b)), 2),
            "elevation_deg": round(float(np.rad2deg(e)), 2),
            "approach_deg": round(float(np.rad2deg(alpha)), 1),
            "base_x": round(float(q_base[0]), 4), "base_y": round(float(q_base[1]), 4),
            "base_yaw": round(float(q_base[2]), 5),
            "u_px": round(float(uc[0]), 1), "v_px": round(float(vc[0]), 1),
            "phone_px": int(len(t)),   # pixels whose ray hits the phone (silhouette)
        }
        return (rec, color, depth, q_base, X_WP), None
    return None, SKIP_REASONS[stage]


def choose_locations(sc, cells, rng, n_per_class):
    """Up to n_per_class phone locations on the floor and on furniture tops,
    each with at least one clear view at 2 m (or its closest feasible
    distance), at least MIN_SEPARATION apart."""
    interior = interior_cells(cells)
    classes = {
        "floor": interior[interior[:, 2] < 0.05],
        "furniture": interior[(interior[:, 2] >= FURNITURE_Z[0]) & (interior[:, 2] <= FURNITURE_Z[1])],
    }
    chosen = []
    for surface, cand in classes.items():
        picked = []
        for i in rng.permutation(len(cand)):
            if len(picked) >= n_per_class:
                break
            c = cand[i]
            if any(np.linalg.norm(c[:2] - p[:2]) < MIN_SEPARATION[surface] for p in picked):
                continue
            ok, _ = try_sample(sc, c, 0.0, 2.0, 0.0, rng)
            if ok is None:
                continue
            picked.append(c)
        if not picked:
            print(f"WARNING: no usable {surface} location found", flush=True)
        chosen.extend((surface, p) for p in picked)
    return chosen


def red_counts(color, depth, conditions, ray_factor):
    from wimp.perception.zed_detector import count_red_pixels

    return {_key(c): count_red_pixels(apply_condition(color, depth, c, ray_factor))
            for c in conditions}


def background_check(sc, conditions, rng, n_views):
    """Red pixels with the phone hidden, from random collision-free views."""
    sc.set_phone(sc.hidden)
    vps = nbv.make_viewpoints()
    idx = rng.choice(len(vps), size=min(n_views, len(vps)), replace=False)
    counts = []
    for i in idx:
        color, depth, _ = sc.render(vps[i])
        counts.append(red_counts(color, depth, conditions, sc.ray_factor))
    keys = list(counts[0])
    return {
        "views": int(len(idx)),
        "max_red_px": {k: int(max(c[k] for c in counts)) for k in keys},
        "views_with_any_red_px": {k: int(sum(c[k] > 0 for c in counts)) for k in keys},
    }


def rendered_fov(sc, records):
    """Intrinsics and a rendered sweep: the phone (broadside, 1.5 m, from an
    accepted clear view) is turned out of the image horizontally; the
    bearing where its red count halves is the image edge."""
    from wimp.perception.zed_detector import count_red_pixels

    info = sc.info
    out = {
        "intrinsics_hfov_deg": round(float(np.rad2deg(2 * np.arctan(info.width() / 2 / info.focal_x()))), 2),
        "intrinsics_vfov_deg": round(float(np.rad2deg(2 * np.arctan(info.height() / 2 / info.focal_y()))), 2),
        "planning_hfov_deg": round(float(np.rad2deg(nbv.HFOV)), 2),
        "planning_vfov_deg": round(float(np.rad2deg(nbv.VFOV)), 2),
    }
    pick = [r for r in records if abs(r["distance_m"] - 1.5) < 0.01 and r["bearing_deg"] > 25
            and r["rel_yaw_deg"] == 0.0]
    if not pick:
        return out
    r = pick[0]
    loc = np.array([r["phone_x"], r["phone_y"], r["surface_z"]])
    q0 = np.array([r["base_x"], r["base_y"], r["base_yaw"]])
    R_WC, cam = camera_pose_matrix(q0)
    target = np.array([loc[0], loc[1], loc[2] + PHONE_SIZE[2] / 2 + PHONE_LIFT])
    sc.set_phone(phone_pose(loc, loc[2], np.deg2rad(r["phone_yaw_deg"])))
    sweep = []
    for bdeg in np.arange(25.0, 50.01, 0.25):
        yaw = yaw_for_bearing(cam, target, np.deg2rad(bdeg))
        color, _, _ = sc.render(base_from_camera(cam, yaw))
        sweep.append((float(bdeg), int(count_red_pixels(color))))
    b = np.array([s[0] for s in sweep])
    n = np.array([s[1] for s in sweep])
    ref = n[0]
    half = b[np.argmax(n < ref / 2)] if np.any(n < ref / 2) else None
    last = b[np.flatnonzero(n > 0)[-1]] if np.any(n > 0) else None
    out.update({
        "sweep_distance_m": r["distance_m"],
        "sweep_phone": [r["phone_x"], r["phone_y"], r["surface_z"]],
        "sweep_red_px_at_25deg": int(ref),
        "bearing_where_count_halves_deg": None if half is None else float(half),
        "last_bearing_with_red_px_deg": None if last is None else float(last),
        "measured_hfov_deg": None if half is None else round(2 * float(half), 2),
        "sweep": sweep,
    })
    return out


# ------------------------------------------------------------ provenance
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=scene.REPO_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return ""


def _scene_hash():
    h = hashlib.sha256()
    for folder in ("living_room_scene", "models"):
        for name in sorted(os.listdir(os.path.join(scene.REPO_ROOT, folder))):
            if name.endswith((".sdf", ".yaml", ".urdf", ".obj")):
                with open(os.path.join(scene.REPO_ROOT, folder, name), "rb") as f:
                    h.update(name.encode())
                    h.update(f.read())
    return h.hexdigest()


# ------------------------------------------------------------ csv / fit / plot
def read_counts_csv(path):
    """(rows as dicts with floats where possible, condition keys)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [k[len("red_px_"):] for k in rows[0] if k.startswith("red_px_")] if rows else []
    for r in rows:
        for k, v in r.items():
            if k != "surface":
                r[k] = float(v)
    return rows, keys


def fit_all(rows, keys, threshold_range, conditions):
    d = np.array([r["distance_m"] for r in rows])
    out = []
    for c in conditions:
        key = _key(c)
        n = np.array([r["red_px_" + key] for r in rows])
        h = marginal_hit_rate(n, threshold_range)
        res = fit_condition(d, n, threshold_range)
        res["count_model"] = fit_count_model(d, n)
        levels, all_rate = binned(d, h)
        floor = np.array([r["surface"] == "floor" for r in rows])
        _, floor_rate = binned(d, h, floor)
        _, furn_rate = binned(d, h, ~floor)
        rel = np.array([r["rel_yaw_deg"] for r in rows])
        by_yaw = {str(int(y)): binned(d, h, rel == y)[1] for y in REL_YAWS_DEG}
        out.append({
            "key": key, "smoke": float(getattr(c, "smoke", 0.0)), "mode": c.mode,
            "sigma": float(c.sigma), "kernel_size": int(c.kernel_size),
            **res,
            "binned": {"distance_m": levels, "hit_rate": all_rate, "floor": floor_rate,
                       "furniture": furn_rate, "by_rel_yaw_deg": by_yaw,
                       "n": [int(np.sum(np.round(d, 2) == lv)) for lv in levels]},
        })
    return out


def _style(ax, TEXT2, GRID):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def plot(params, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    conds = params["conditions"]
    by_key = {p["key"]: p for p in conds}
    smokes = sorted({p.get("smoke", 0.0) for p in conds if p.get("smoke", 0.0) > 0})
    sigmas = sorted({p["sigma"] for p in conds if p["mode"] != "none"})
    modes = [m for m in BLUR_MODES if any(p["mode"] == m for p in conds)]
    # Row 0: clear + smoke levels (D-029); then one row per blur mode (E-9).
    grid = []
    if smokes:
        grid.append([by_key["none"]] + [next(p for p in conds if p.get("smoke", 0.0) == s
                                             and p["mode"] == "none") for s in smokes])
    for mode in modes:
        grid.append([by_key["none"]] + [next((q for q in conds if q["mode"] == mode
                                              and abs(q["sigma"] - sg) < 1e-9
                                              and q.get("smoke", 0.0) == 0), None)
                                        for sg in sigmas])
    ncol = max(len(r) for r in grid)
    old = params["uncalibrated_d020"]
    fig, axes = plt.subplots(len(grid), ncol, figsize=(3.3 * ncol, 2.9 * len(grid)),
                             sharex=True, sharey=True, squeeze=False)
    x = np.linspace(0, 5.5, 300)
    for i, row in enumerate(grid):
        for j in range(ncol):
            ax = axes[i, j]
            p = row[j] if j < len(row) else None
            if p is None:
                ax.axis("off")
                continue
            b = p["binned"]
            dist = np.array(b["distance_m"])
            for series, color, marker, label in (("floor", ORANGE, "s", "floor (measured)"),
                                                 ("furniture", AQUA, "^", "furniture top (measured)")):
                y = np.array([np.nan if v is None else v for v in b[series]], dtype=float)
                ax.plot(dist, y, linestyle="none", marker=marker, markersize=4.5, color=color,
                        markerfacecolor="white", markeredgewidth=1.3, label=label)
            ax.plot(dist, b["hit_rate"], linestyle="none", marker="o", markersize=5, color=BLUE,
                    label="all samples (measured)")
            ax.plot(x, piecewise_linear(x, p["full_range"], p["zero_range"], p["max_detect"]),
                    color=BLUE, linewidth=2, label="fitted planner model")
            ax.plot(x, piecewise_linear(x, old["full_range"], old["zero_range"], old["max_detect"]),
                    color=GRAY, linewidth=1.5, linestyle="--", label="old D-020 model (2 m / 5 m)")
            if p["key"] == "none":
                title = "clear air"
            elif p.get("smoke", 0.0) > 0:
                title = f"smoke {p['smoke']:g} (haze, D-029)"
            else:
                title = f"{p['mode']} blur, $\\sigma$={p['sigma']:g} (E-9)"
            ax.set_title(f"{title}\nfull {p['full_range']:.2f} m, zero {p['zero_range']:.2f} m",
                         fontsize=9, color=TEXT)
            _style(ax, TEXT2, GRID)
            ax.set_xlim(0, 5.3)
            ax.set_ylim(-0.02, 1.03)
            if i == len(grid) - 1:
                ax.set_xlabel("camera-to-phone distance (m)", fontsize=8, color=TEXT2)
            if j == 0:
                ax.set_ylabel("hit rate (threshold marginalised)", fontsize=8, color=TEXT2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Red-pixel detector hit rate vs distance per smoke level (top row) and blur "
                 "condition, with the fitted planner range model (D-024, D-029)",
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_counts(params, rows, path):
    """Counts vs distance per smoke level, with the fitted D-030 count model
    (median, 10-90 % band) and P(count = 0) against the measured zero rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    conds = [p for p in params["conditions"] if p["mode"] == "none"]
    conds.sort(key=lambda p: p.get("smoke", 0.0))
    d = np.array([r["distance_m"] for r in rows])
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.05, 0.05, len(d))
    fig, axes = plt.subplots(2, len(conds), figsize=(3.4 * len(conds), 6.2), sharex=True,
                             squeeze=False, gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.linspace(0.55, 5.1, 200)
    for j, p in enumerate(conds):
        m = p["count_model"]
        z = m.get("zero_logit")
        model = nbv.CountModel(m["k"], m["alpha"], m["sigma"],
                               None if z is None else z["a"], None if z is None else z["b"])
        n = np.array([r["red_px_" + p["key"]] for r in rows])
        ax = axes[0, j]
        ax.scatter(d + jitter, n + 0.5, s=4, color=BLUE, alpha=0.25, linewidths=0,
                   label="measured (count + 0.5)")
        q50 = model.quantile(0.5, x)
        ax.plot(x, q50 + 0.5, color=ORANGE, linewidth=2, label="model median (+0.5)")
        ax.fill_between(x, model.quantile(0.1, x) + 0.5, model.quantile(0.9, x) + 0.5,
                        color=ORANGE, alpha=0.15, linewidth=0, label="model 10-90 %")
        lo, hi = params["detector"]["threshold_range"]
        ax.axhspan(lo, hi, color=GRAY, alpha=0.12, linewidth=0, label="threshold range")
        ax.set_yscale("log")
        ax.set_ylim(0.4, 3000)
        title = "clear air" if p["key"] == "none" else f"smoke {p['smoke']:g}"
        zero_txt = ("" if z is None or z.get("d50_m") is None
                    else f", P(0)=0.5 at {z['d50_m']:.2f} m")
        ax.set_title(f"{title}\nk={m['k']:.0f} px, $\\alpha$={m['alpha']:.2f}, "
                     f"$\\sigma$={m['sigma']:.2f}{zero_txt}", fontsize=9, color=TEXT)
        _style(ax, TEXT2, GRID)
        if j == 0:
            ax.set_ylabel("red pixels (+0.5, log)", fontsize=8, color=TEXT2)
        f = m["fit"]
        ax2 = axes[1, j]
        ax2.plot(f["distance_m"], f["zero_frac_measured"], linestyle="none", marker="o",
                 markersize=4.5, color=BLUE, label="measured fraction with 0 px")
        ax2.plot(x, model.p_zero(x), color=ORANGE, linewidth=2,
                 label="model P(0) (hurdle, D-031)")
        if "lognormal_only" in m:
            old = m["lognormal_only"]
            ax2.plot(x, nbv.CountModel(old["k"], old["alpha"], old["sigma"]).p_zero(x),
                     color=GRAY, linewidth=1.5, linestyle="--",
                     label="log-normal only P(0) (D-030)")
        ax2.set_ylim(-0.03, 1.03)
        _style(ax2, TEXT2, GRID)
        ax2.set_xlabel("camera-to-phone distance (m)", fontsize=8, color=TEXT2)
        if j == 0:
            ax2.set_ylabel("P(count = 0)", fontsize=8, color=TEXT2)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Red-pixel count model of the belief update per smoke level (D-030, D-031): "
                 "P(0) logistic in d; count >= 1: round(LogNormal(k d^-alpha, sigma))",
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=CALIBRATION_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--locations", type=int, default=N_LOCATIONS,
                    help="phone locations per surface class (floor, furniture)")
    ap.add_argument("--background-views", type=int, default=N_BACKGROUND_VIEWS)
    ap.add_argument("--refit-only", action="store_true",
                    help="refit and replot from the existing CSV (no rendering)")
    args = ap.parse_args(argv)

    from wimp.perception.zed_detector import (
        RED_DOMINANCE_RATIO,
        RED_MIN_INTENSITY,
        RED_PIXEL_THRESHOLD_RANGE,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, COUNTS_CSV)
    json_path = os.path.join(args.out_dir, PARAMS_JSON)
    conditions = calibration_conditions()
    keys = [_key(c) for c in conditions]
    t_start = time.time()
    extra = {}

    if args.refit_only:
        with open(json_path) as f:
            old = json.load(f)
        extra = {k: old[k] for k in ("samples", "background", "rendered_fov", "generated",
                                     "git_commit", "git_dirty", "scene_files_sha256",
                                     "command") if k in old}
        extra["refit"] = datetime.datetime.now().isoformat(timespec="seconds")
    else:
        rng = np.random.default_rng(args.seed)
        sc = _Scene()
        cells = nbv.make_cells()
        locations = choose_locations(sc, cells, rng, args.locations)
        print(f"{len(locations)} phone locations: "
              + ", ".join(f"{s} {np.round(p, 2).tolist()}" for s, p in locations), flush=True)
        records, skipped = [], {}
        checked_detector = False
        for li, (surface, loc) in enumerate(locations):
            for rel in REL_YAWS_DEG:
                for dist in DISTANCES:
                    for bdeg in BEARINGS_DEG:
                        res, reason = try_sample(sc, loc, np.deg2rad(rel), dist, np.deg2rad(bdeg), rng)
                        if res is None:
                            k = f"{surface}|{dist:g}|{reason}"
                            skipped[k] = skipped.get(k, 0) + 1
                            continue
                        rec, color, depth, q_base, X_WP = res
                        rec = {"sample": len(records), "location": li, "surface": surface, **rec}
                        counts = red_counts(color, depth, conditions, sc.ray_factor)
                        if not checked_detector:
                            _check_matches_detector(q_base, X_WP, conditions, counts)
                            checked_detector = True
                        rec.update({"red_px_" + k: counts[k] for k in keys})
                        records.append(rec)
            print(f"  location {li} ({surface}): {len(records)} samples so far "
                  f"({time.time() - t_start:.0f} s)", flush=True)
        if not records:
            raise SystemExit("no calibration pose passed the checks")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        print(f"wrote {len(records)} samples to {csv_path}", flush=True)
        surf = np.array([r["surface"] for r in records])
        extra["samples"] = {
            "accepted": len(records),
            "accepted_by_surface": {s: int(np.sum(surf == s)) for s in ("floor", "furniture")},
            "skipped": dict(sorted(skipped.items())),
            "locations": [{"surface": s, "xyz": [round(float(v), 3) for v in p]} for s, p in locations],
            "distances_m": list(DISTANCES), "bearings_deg": list(BEARINGS_DEG),
            "rel_yaws_deg": list(REL_YAWS_DEG), "approach_directions": N_APPROACH,
            "los_tolerance_m": LOS_TOL, "seed": args.seed,
        }
        extra["background"] = background_check(sc, conditions, rng, args.background_views)
        print(f"background (phone hidden): {extra['background']}", flush=True)
        extra["rendered_fov"] = rendered_fov(sc, records)
        print("rendered FOV: " + json.dumps({k: v for k, v in extra["rendered_fov"].items()
                                             if k != "sweep"}), flush=True)
        extra["generated"] = datetime.datetime.now().isoformat(timespec="seconds")
        extra["git_commit"] = _git("rev-parse", "HEAD")
        extra["git_dirty"] = bool(_git("status", "--porcelain", "--", "wimp", "models",
                                       "living_room_scene"))
        extra["scene_files_sha256"] = _scene_hash()

    rows, csv_keys = read_counts_csv(csv_path)
    missing = set(keys) - set(csv_keys)
    if missing:
        raise SystemExit(f"{csv_path} lacks conditions {sorted(missing)}; re-run without --refit-only")
    params = {
        "format": FORMAT,
        "description": "Planner detection-range model (D-024) and belief-update count model "
                       "(D-030) per sensor condition (smoke level, D-029; blur, E-9), fitted "
                       "to the rendered red-pixel detector. Regenerate with "
                       "`python -m wimp.calibrate_detection`.",
        "model": "p(d) = max_detect * clip((zero_range - d) / (zero_range - full_range), 0, 1); "
                 "d = camera-to-phone distance (m)",
        "count_model_form": "hurdle (D-031): P(count = 0 | d) = 1 / (1 + exp(-(a + b d))) "
                            "(zero_logit); count >= 1: count = round(X), ln X ~ "
                            "Normal(ln(k * d^-alpha), sigma^2) given X >= 0.5; maximum "
                            "likelihood (zero part on all samples, positive part on "
                            "count >= 1); provisional (D-030, D-031). lognormal_only: "
                            "D-030's single log-normal fit, for comparison",
        "threshold_handling": "hit rate marginalised over the per-run red-pixel threshold "
                              "(uniform integer on detector.threshold_range); provisional (D-024)",
        "command": extra.get("command", " ".join(
            ["python -m wimp.calibrate_detection",
             *(argv if argv is not None else sys.argv[1:])])),
        **{k: extra[k] for k in ("generated", "refit", "git_commit", "git_dirty",
                                 "scene_files_sha256") if k in extra},
        "camera": nbv.camera_signature(),
        "smoke": nbv.smoke_signature(),
        "detector": {"red_min_intensity": RED_MIN_INTENSITY,
                     "red_dominance_ratio": RED_DOMINANCE_RATIO,
                     "threshold_range": list(RED_PIXEL_THRESHOLD_RANGE)},
        "uncalibrated_d020": {"full_range": 2.0, "zero_range": 5.0, "max_detect": 0.95},
        "conditions": fit_all(rows, csv_keys, RED_PIXEL_THRESHOLD_RANGE, conditions),
        **{k: extra[k] for k in ("samples", "background", "rendered_fov") if k in extra},
    }
    with open(json_path, "w") as f:
        json.dump(params, f, indent=1)
        f.write("\n")
    plot(params, os.path.join(args.out_dir, PLOT_PNG))
    plot_counts(params, rows, os.path.join(args.out_dir, COUNT_PLOT_PNG))
    print("\ncondition        full   zero   max   (fitted max)  rmse_bins  max_bin_err  linear_ok")
    for p in params["conditions"]:
        q = p["fit"]
        print(f"{p['key']:<15} {p['full_range']:5.2f}  {p['zero_range']:5.2f}  {p['max_detect']:.2f}"
              f"  ({p['fitted_max_detect']:.2f})        {q['rmse_bins']:.3f}      "
              f"{q['max_abs_bin_error']:.3f} @ {q['max_abs_bin_error_at_m']:g} m   {q['linear_form_ok']}")
    print("\ncount model (D-030/D-031)  k     alpha   sigma   zero a   zero b  d50   "
          "nll/sample (log-normal only)  max|zero err|  max|ln med ratio| 5-300px")
    for p in params["conditions"]:
        m = p["count_model"]
        f = m["fit"]
        z = m["zero_logit"]
        d50 = "  -  " if z["d50_m"] is None else f"{z['d50_m']:5.2f}"
        r5 = f["max_abs_log_median_ratio_5_300px"]
        print(f"{p['key']:<15} {m['k']:9.1f}  {m['alpha']:6.3f}  {m['sigma']:6.3f}  "
              f"{z['a']:8.2f} {z['b']:6.2f} {d50}  {m['neg_log_lik_per_sample']:7.3f} "
              f"({m['lognormal_only']['neg_log_lik_per_sample']:7.3f})       "
              f"{f['max_abs_zero_frac_error']:.3f} @ {f['max_abs_zero_frac_error_at_m']:g} m   "
              f"{'-' if r5 is None else f'{r5:.2f}'}")
    print(f"wrote {json_path} and {os.path.join(args.out_dir, PLOT_PNG)} "
          f"({time.time() - t_start:.0f} s)", flush=True)


def _check_matches_detector(q, X_WP, conditions, counts):
    """Sanity check once: counting on the hazed / blurred raw frame equals
    what a detector built with that smoke and blur reports (look() path)."""
    from wimp.perception.zed_detector import VirtualZedRedPixelDetector

    for c in conditions:
        if c.mode not in ("none", "color"):
            continue
        det = VirtualZedRedPixelDetector(phone_pose=X_WP, seed=0, blur=_blur_config(c),
                                         smoke=SmokeConfig(float(getattr(c, "smoke", 0.0))))
        view = det.look(q, det.q_template[det.robot_indices.arm_q])
        key = _key(c)
        if view.red_pixels != counts[key]:
            raise RuntimeError(f"calibration count {counts[key]} != detector {view.red_pixels} ({key})")


if __name__ == "__main__":
    main()
