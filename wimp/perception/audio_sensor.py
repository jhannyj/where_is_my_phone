"""Virtual 4-microphone tetrahedral array with realistic room acoustics.

Encapsulates the true phone position so the search planner can only call
listen(X_WM) and never accesses privileged pose information.
"""

import numpy as np
from pydrake.all import RigidTransform

SPEED_OF_SOUND = 343.0  # m/s

MIC_OFFSETS = np.array([
    [0.00, 0.00, 0.00],  # mic 0 (reference)
    [0.15, 0.00, 0.00],  # mic 1 (+x)
    [0.00, 0.15, 0.00],  # mic 2 (+y)
    [0.00, 0.00, 0.15],  # mic 3 (+z)
])


class AudioEnvironment:
    """Black-box acoustic simulator: hides p_phone_true behind listen(X_WM)."""

    def __init__(
        self,
        p_phone_true: np.ndarray,
        rng: np.random.Generator,
        base_tdoa_noise: float = 4e-5,    # ~1.4 cm baseline jitter
        dist_noise_scale: float = 1.5e-5, # extra noise per meter of distance (SNR drop)
        echo_prob: float = 0.15,          # 15% chance of a furniture/wall echo bias
        echo_std: float = 2.0e-4,         # ~7 cm multipath/reverb bias
    ):
        self._p_phone = np.asarray(p_phone_true, float).copy()
        self._rng = rng
        self._base_noise = base_tdoa_noise
        self._dist_scale = dist_noise_scale
        self._echo_prob = echo_prob
        self._echo_std = echo_std

    def listen(self, X_WM: RigidTransform) -> np.ndarray:
        """Return 3 noisy TDOA measurements [t1-t0, t2-t0, t3-t0] in seconds."""
        p_mics = np.array([X_WM.multiply(offset) for offset in MIC_OFFSETS])
        dists = np.linalg.norm(p_mics - self._p_phone, axis=1)
        tdoas = (dists[1:] - dists[0]) / SPEED_OF_SOUND

        # Noise grows with distance (lower SNR far away)
        sigma = self._base_noise + self._dist_scale * float(np.mean(dists))
        meas = tdoas + self._rng.normal(0.0, sigma, size=3)

        # Occasional multipath / reverb corruption
        if self._rng.random() < self._echo_prob:
            meas += self._rng.normal(0.0, self._echo_std, size=3)

        return meas

    def true_error(self, est_xyz: np.ndarray) -> float:
        """Evaluation-only metric (do not use inside the planner)."""
        return float(np.linalg.norm(est_xyz - self._p_phone))
