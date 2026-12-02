"""Gaussian blur proxies for rendered RGB and depth camera observations."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

BlurMode = Literal["none", "color", "depth", "both"]


@dataclass(frozen=True)
class RgbdBlurConfig:
    mode: BlurMode = "none"
    sigma: float = 0.0
    kernel_size: int = 5

    def __post_init__(self):
        if self.mode not in ("none", "color", "depth", "both"):
            raise ValueError(f"unsupported blur mode: {self.mode}")
        if not np.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("sigma must be finite and non-negative")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if self.mode != "none" and self.sigma <= 0:
            raise ValueError("sigma must be positive when blur is enabled")


def _gaussian_kernel(sigma: float, kernel_size: int) -> np.ndarray:
    radius = kernel_size // 2
    positions = np.arange(-radius, radius + 1, dtype=float)
    weights = np.exp(-0.5 * (positions / sigma) ** 2)
    return weights / weights.sum()


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    padding = [(0, 0)] * image.ndim
    padding[axis] = (radius, radius)
    pad_mode = "reflect" if image.shape[axis] > 1 else "edge"
    padded = np.pad(image, padding, mode=pad_mode)
    result = np.zeros_like(image, dtype=float)

    for offset, weight in enumerate(kernel):
        selection = [slice(None)] * image.ndim
        selection[axis] = slice(offset, offset + image.shape[axis])
        result += weight * padded[tuple(selection)]
    return result


def _gaussian_blur(image: np.ndarray, config: RgbdBlurConfig) -> np.ndarray:
    kernel = _gaussian_kernel(config.sigma, config.kernel_size)
    blurred = np.asarray(image, dtype=float)
    blurred = _convolve_axis(blurred, kernel, axis=0)
    return _convolve_axis(blurred, kernel, axis=1)


def blur_color(
    color: np.ndarray, config: RgbdBlurConfig
) -> np.ndarray:
    """Blur spatial color channels while preserving the original dtype."""
    image = np.asarray(color)
    if image.ndim not in (2, 3):
        raise ValueError("color image must have shape (H, W) or (H, W, C)")
    if config.mode not in ("color", "both") or config.sigma == 0:
        return image.copy()
    blurred = _gaussian_blur(image, config)
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        blurred = np.clip(np.rint(blurred), limits.min, limits.max)
    return blurred.astype(image.dtype, copy=False)


def blur_depth(
    depth: np.ndarray, config: RgbdBlurConfig
) -> np.ndarray:
    """Blur valid depth values without filling originally invalid pixels."""
    image = np.asarray(depth)
    if image.ndim == 3 and image.shape[2] == 1:
        plane = image[:, :, 0]
        singleton_channel = True
    elif image.ndim == 2:
        plane = image
        singleton_channel = False
    else:
        raise ValueError("depth image must have shape (H, W) or (H, W, 1)")
    if config.mode not in ("depth", "both") or config.sigma == 0:
        return image.copy()

    valid = np.isfinite(plane) & (plane > 0)
    if not valid.any():
        return image.copy()
    numerator = _gaussian_blur(np.where(valid, plane, 0.0), config)
    denominator = _gaussian_blur(valid.astype(float), config)
    blurred = np.array(plane, dtype=float, copy=True)
    np.divide(numerator, denominator, out=blurred, where=valid & (denominator > 0))
    result = blurred.astype(image.dtype, copy=False)
    return result[:, :, None] if singleton_channel else result
