"""3D Bayesian grid filter for zero-prior sound source localization."""

import numpy as np
from pydrake.all import BaseField, Fields, PointCloud, RigidTransform

from wimp.perception.audio_sensor import MIC_OFFSETS, SPEED_OF_SOUND


class AudioBelief3D:
    def __init__(
        self,
        # half_extent: float = 5.0,
        # z_range: tuple[float, float] = (0.0, 1.6),
        # resolution: float = 0.2,
        # sigma_tdoa: float = 8e-5,
        # outlier_weight: float = 0.05,  # protects against multipath/echo spikes
        half_extent: float = 5.0,
        z_range: tuple[float, float] = (0.0, 1.6),
        resolution: float = 0.2,
        sigma_tdoa: float = 5e-5,     # matches 0.2 m voxel quantization
        outlier_weight: float = 0.01,
    ):
        xs = np.arange(-half_extent, half_extent + 1e-9, resolution)
        ys = np.arange(-half_extent, half_extent + 1e-9, resolution)
        zs = np.arange(z_range[0], z_range[1] + 1e-9, resolution)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

        self.points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        self.prob = np.full(len(self.points), 1.0 / len(self.points))
        self._sig_t = sigma_tdoa
        self._outlier_w = outlier_weight

    @classmethod
    def from_local_box(
        # cls,
        # center_xyz: np.ndarray,
        # half_xy: float = 0.5,
        # half_z: float = 0.3,
        # resolution: float = 0.025,
        # sigma_tdoa: float = 5e-5,
        # outlier_weight: float = 0.05,
        cls,
        center_xyz: np.ndarray,
        half_xy: float = 0.5,
        half_z: float = 0.3,
        resolution: float = 0.025,
        sigma_tdoa: float = 1.5e-5,
        outlier_weight: float = 0.01,
    ):
        """Create a fine-grained 3D grid centered on a coarse audio estimate."""
        obj = cls.__new__(cls)
        cx, cy, cz = center_xyz
        xs = np.arange(cx - half_xy, cx + half_xy + 1e-9, resolution)
        ys = np.arange(cy - half_xy, cy + half_xy + 1e-9, resolution)
        zs = np.arange(max(0.0, cz - half_z), cz + half_z + 1e-9, resolution)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

        obj.points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        obj.prob = np.full(len(obj.points), 1.0 / len(obj.points))
        obj._sig_t = sigma_tdoa
        obj._outlier_w = outlier_weight
        return obj

    def update(self, X_WM: RigidTransform, tdoa_meas: np.ndarray):
        """Robust Bayesian update from a 4-mic TDOA reading [t1-t0, t2-t0, t3-t0]."""
        p_mics = np.array([X_WM.multiply(offset) for offset in MIC_OFFSETS])
        diff = self.points[:, None, :] - p_mics[None, :, :]
        dists = np.linalg.norm(diff, axis=2)

        tdoa_exp = (dists[:, 1:] - dists[:, 0:1]) / SPEED_OF_SOUND
        err = (tdoa_meas[None, :] - tdoa_exp) / self._sig_t
        log_lik = -0.5 * np.sum(err * err, axis=1)
        log_lik -= np.max(log_lik)

        # Mix Gaussian likelihood with a small uniform floor so echoes can't kill the true cell
        lik = (1.0 - self._outlier_w) * np.exp(log_lik) + self._outlier_w / len(self.points)
        self.prob *= lik

        total = np.sum(self.prob)
        if total > 1e-12:
            self.prob /= total
        else:
            self.prob[:] = 1.0 / len(self.prob)

    def estimate(self) -> tuple[np.ndarray, float]:
        """Returns (peak_region_mean_xyz, 3D_std_dev_meters)."""
        p_max = float(np.max(self.prob))
        # Focus on the peak region so cone tails / outlier floor don't bias z downward
        mask = self.prob >= (0.5 * p_max)
        w = self.prob[mask]
        w = w / np.sum(w)
        mean = w @ self.points[mask]

        # Keep full-grid std so Phase 1 still knows when overall uncertainty has collapsed
        full_mean = self.prob @ self.points
        var = np.sum(self.prob * np.sum((self.points - full_mean) ** 2, axis=1))
        return mean, float(np.sqrt(var))

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (prob_copy, est_xyz, std) for logging/visualization."""
        est_xyz, std = self.estimate()
        return self.prob.copy(), est_xyz, std

    def draw_prob_in_meshcat(
        self, meshcat, prob: np.ndarray, path: str, visible: bool = True
    ):
        """Draw any saved probability vector as a red-to-blue 3D point cloud."""
        p_max = np.max(prob)
        mask = prob > (0.1 * p_max)
        pts = self.points[mask]
        norm = prob[mask] / p_max

        colors = np.zeros((len(pts), 3), dtype=np.uint8)
        colors[:, 0] = (255 * norm).astype(np.uint8)
        colors[:, 2] = (255 * (1.0 - norm)).astype(np.uint8)

        pc = PointCloud(len(pts), Fields(BaseField.kXYZs | BaseField.kRGBs))
        pc.mutable_xyzs()[:] = pts.T
        pc.mutable_rgbs()[:] = colors.T
        meshcat.SetObject(path, pc, point_size=0.08)
        meshcat.SetProperty(path, "visible", visible)

    def draw_in_meshcat(self, meshcat, path: str = "belief/audio_3d"):
        """Visualize the current 3D probability cells as a red-to-blue point cloud."""
        self.draw_prob_in_meshcat(meshcat, self.prob, path, visible=True)
