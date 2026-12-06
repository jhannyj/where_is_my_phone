import os
import matplotlib.pyplot as plt
import numpy as np

from wimp.adding_noise.blur import RgbdBlurConfig, blur_color, blur_depth
from wimp.perception.zed_detector import VirtualZedRedPixelDetector
from wimp.scene import phone_on_table


def capture_rgbd(detector: VirtualZedRedPixelDetector, q_base: np.ndarray, q_arm: np.ndarray):
    """Grab raw (rgb, depth) from the detector's internal RgbdSensor."""
    q = detector.q_template.copy()
    q[detector.robot_indices.base_q] = q_base
    q[detector.robot_indices.arm_q] = q_arm

    ctx = detector.diagram.CreateDefaultContext()
    plant_ctx = detector.plant.GetMyContextFromRoot(ctx)
    detector.plant.SetPositions(plant_ctx, q)

    cam = detector.camera  # adjust if named rgbd_sensor in zed_detector.py
    cam_ctx = cam.GetMyContextFromRoot(ctx)
    rgb = cam.color_image_output_port().Eval(cam_ctx).data[:, :, :3].copy()
    depth = cam.depth_image_32F_output_port().Eval(cam_ctx).data.squeeze().copy()
    return rgb, depth


def clean_depth(d: np.ndarray) -> np.ndarray:
    out = d.astype(np.float32).copy()
    out[~np.isfinite(out)] = np.nan
    return out


def main():
    phone_pose = phone_on_table(2.7, 0.2, 135)
    detector = VirtualZedRedPixelDetector(
        phone_pose=phone_pose,
        seed=17,
        blur=RgbdBlurConfig(mode="none", sigma=0.0, kernel_size=5),
    )

    q_arm = detector.q_template[detector.robot_indices.arm_q]
    q_base = np.array([1.5, 0.0, 0.0])  # faces the coffee table

    # 1. Capture clear RGB + depth
    rgb_clear, depth_clear = capture_rgbd(detector, q_base, q_arm)

    # 2. Define all 4 blur conditions
    sigma, k = 1.5, 7
    conditions = [
        ("Clear", RgbdBlurConfig(mode="none", sigma=0.0, kernel_size=k)),
        (f"RGB Blur (σ={sigma})", RgbdBlurConfig(mode="color", sigma=sigma, kernel_size=k)),
        (f"Depth Blur (σ={sigma})", RgbdBlurConfig(mode="depth", sigma=sigma, kernel_size=k)),
        (f"Both (σ={sigma})", RgbdBlurConfig(mode="both", sigma=sigma, kernel_size=k)),
    ]

    d_clear = clean_depth(depth_clear)
    vmin, vmax = np.nanpercentile(d_clear, [2, 98])

    # 3. Plot 2x4 comparison (Row 0: RGB, Row 1: Depth)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))

    for col, (title, cfg) in enumerate(conditions):
        rgb_img = blur_color(rgb_clear, cfg)
        depth_img = clean_depth(blur_depth(depth_clear[..., None], cfg).squeeze())

        axes[0, col].imshow(rgb_img)
        axes[0, col].set_title(f"{title}\n(RGB)")
        axes[0, col].axis("off")

        im = axes[1, col].imshow(depth_img, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[1, col].set_title(f"{title}\n(Depth)")
        axes[1, col].axis("off")

    # fig.colorbar(im, ax=axes[1, :], fraction=0.015, pad=0.02, label="Depth (m)")

    os.makedirs("outputs", exist_ok=True)
    out_path = "outputs/camera_noise_comparison.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved screenshot to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
