"""Distance-based haze: the smoke model of the search and wrist cameras (D-029).

Real smoke degrades far objects more than near ones. Each camera pixel whose
rendered surface is at distance d (along the pixel's ray) sees

    colour' = t * colour + (1 - t) * A,      t = exp(-density * d)

(the standard single-scattering haze / fog model: the surface's light is
attenuated by t, and smoke lit by the room adds (1 - t) of the smoke colour
A), and its depth return drops out (becomes NaN, "no data", which every
depth consumer already treats as invalid) with probability 1 - t, drawn
independently per pixel and frame from the run's seeded generator. There is
no blur. Smoke level 0 is the identity (no random draws either).

Smoke levels are the proposal's 0 / 0.3 / 0.6 / 0.9; the density is linear
in the level (``DENSITY_PER_LEVEL``). The audio sensor is not affected.

Provisional choices (need team confirmation; alternatives in
docs/DECISIONS.md, D-029):
* ``DENSITY_PER_LEVEL`` = 1.0 / m: density (1/m) = smoke level, so smoke 0.9
  still lets the red-pixel detector see the phone at about 1 m (measured:
  hit rate 0.85 at 1 m, 0 from 1.75 m; data/calibration/detection_range.json),
  and smoke 0.3 trims the clear-air range (zero range 3.06 -> 2.10 m).
* ``SMOKE_GREY`` = 64 (25 % grey, RGB 64, 64, 64): about the median brightness
  of the rendered room (67), i.e. smoke lit like the room. It is below the
  red mask's intensity floor (RED_MIN_INTENSITY = 80), so haze can only remove
  red pixels, never add them: every pixel's red test is monotone in t. A
  lighter grey (e.g. 128) brightens the dark-red sides of the phone into the
  mask, so light smoke would *extend* the range, as blur did (D-024; measured
  +25 % red pixels at 1.25-1.5 m with grey 128 at density 0.2 / m).
* Pixels with no depth return (beyond the 5 m depth range) are drawn as pure
  smoke (t = 0): their distance is unknown, and a phone there is outside the
  planner's range anyway.
"""

from dataclasses import dataclass

import numpy as np

SMOKE_LEVELS = (0.0, 0.3, 0.6, 0.9)  # the proposal's levels; run_trials' default
DENSITY_PER_LEVEL = 1.0               # 1/m per unit smoke level (provisional, D-029)
SMOKE_GREY = 64                       # smoke colour A, 0-255 per channel (provisional, D-029)
# Seed tags: each camera draws its depth dropouts from its own stream of the
# run's seed, so adding looks of one camera never changes the other's draws.
SEARCH_CAMERA_STREAM = 29
WRIST_CAMERA_STREAM = 290


@dataclass(frozen=True)
class SmokeConfig:
    """Smoke level of a trial (0 = clear air)."""

    level: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.level) or not 0.0 <= self.level <= 1.0:
            raise ValueError("smoke level must be in [0, 1]")

    @property
    def density(self) -> float:
        """Extinction coefficient beta (1/m)."""
        return float(self.level) * DENSITY_PER_LEVEL

    @property
    def active(self) -> bool:
        return self.level > 0.0


def as_smoke(smoke) -> SmokeConfig:
    """SmokeConfig from a config, a level, or None (clear air)."""
    if smoke is None:
        return SmokeConfig()
    if isinstance(smoke, SmokeConfig):
        return smoke
    return SmokeConfig(float(smoke))


def smoke_rng(seed: int, stream: int) -> np.random.Generator:
    """The run's generator for one camera's depth dropouts."""
    return np.random.default_rng([int(stream), int(seed)])


def ray_length_factor(info) -> np.ndarray:
    """(H, W) ray length per unit optical-axis depth for a pinhole camera
    (rendered depth is z along the optical axis; haze needs the distance
    along the pixel's ray)."""
    u = np.arange(info.width()) - info.center_x()
    v = np.arange(info.height()) - info.center_y()
    x = u[None, :] / info.focal_x()
    y = v[:, None] / info.focal_y()
    return np.sqrt(1.0 + x * x + y * y)


def _depth_plane(depth):
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[2] == 1:
        return depth[:, :, 0], True
    if depth.ndim != 2:
        raise ValueError("depth image must have shape (H, W) or (H, W, 1)")
    return depth, False


def transmission(depth, density: float, ray_factor=None) -> np.ndarray:
    """(H, W) haze transmission t = exp(-density * distance). ``depth`` is
    the rendered optical-axis depth (m); ``ray_factor`` (ray_length_factor)
    turns it into the distance along the ray (default: depth itself).
    No return (inf) or invalid (NaN) -> t = 0; too close (0) -> t = 1."""
    plane, _ = _depth_plane(depth)
    d = np.asarray(plane, dtype=float)
    if float(density) <= 0.0:
        return np.ones(d.shape)
    if ray_factor is not None:
        d = d * ray_factor
    with np.errstate(invalid="ignore"):
        d = np.where(np.isfinite(d), np.maximum(d, 0.0), np.inf)
    return np.exp(-float(density) * d)


def haze_color(color, depth, smoke, ray_factor=None) -> np.ndarray:
    """colour' = t colour + (1 - t) A on the RGB channels (alpha kept),
    same dtype as the input."""
    smoke = as_smoke(smoke)
    image = np.asarray(color)
    if not smoke.active:
        return image.copy()
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("color image must have shape (H, W, 3) or (H, W, 4)")
    t = transmission(depth, smoke.density, ray_factor)[:, :, None]
    out = image.astype(float, copy=True)
    out[:, :, :3] = t * out[:, :, :3] + (1.0 - t) * SMOKE_GREY
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        out = np.clip(np.rint(out), limits.min, limits.max)
    return out.astype(image.dtype, copy=False)


def drop_depth(depth, smoke, rng: np.random.Generator, ray_factor=None) -> np.ndarray:
    """Each finite, positive depth return becomes NaN with probability 1 - t
    (one uniform draw per pixel). No-return (inf) and too-close (0) pixels
    are kept as they are."""
    smoke = as_smoke(smoke)
    image = np.asarray(depth)
    if not smoke.active:
        return image.copy()
    plane, singleton = _depth_plane(image)
    t = transmission(plane, smoke.density, ray_factor)
    u = rng.random(plane.shape)
    with np.errstate(invalid="ignore"):
        returns = np.isfinite(plane) & (plane > 0)
    out = np.array(plane, copy=True)
    out[returns & (u >= t)] = np.nan
    return out[:, :, None] if singleton else out


def apply_smoke(color, depth, smoke, rng: np.random.Generator, ray_factor=None):
    """(colour', depth') of one RGB-D frame in smoke; the haze uses the
    true rendered depth, before any dropout."""
    smoke = as_smoke(smoke)
    if not smoke.active:
        return np.asarray(color).copy(), np.asarray(depth).copy()
    return (haze_color(color, depth, smoke, ray_factor),
            drop_depth(depth, smoke, rng, ray_factor))
