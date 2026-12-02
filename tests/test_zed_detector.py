import numpy as np

from wimp.adding_noise.blur import RgbdBlurConfig
from wimp.perception.zed_detector import (
    RED_PIXEL_THRESHOLD_RANGE,
    VirtualZedRedPixelDetector,
    count_red_pixels,
    draw_red_pixel_threshold,
)
from wimp.scene import phone_on_table


def test_red_pixel_count_uses_red_dominance_mask():
    image = np.array(
        [
            [[143, 50, 45], [130, 90, 90], [79, 0, 0]],
            [[255, 255, 255], [0, 0, 0], [220, 100, 100]],
        ],
        dtype=np.uint8,
    )

    assert count_red_pixels(image) == 2


def test_detection_threshold_is_seeded_and_within_configured_range():
    low, high = RED_PIXEL_THRESHOLD_RANGE
    threshold_a = draw_red_pixel_threshold(17)
    threshold_b = draw_red_pixel_threshold(17)

    assert low <= threshold_a <= high
    assert threshold_a == threshold_b


def test_detection_threshold_accepts_a_code_configured_range():
    assert draw_red_pixel_threshold(17, (35, 35)) == 35


def test_virtual_camera_detects_phone_from_rendered_rgb_frame():
    phone_pose = phone_on_table(2.7, 0.2, 135)
    detector = VirtualZedRedPixelDetector(
        phone_pose=phone_pose,
        seed=17,
        blur=RgbdBlurConfig(mode="both", sigma=0.5, kernel_size=5),
    )
    q_arm = detector.q_template[detector.robot_indices.arm_q]
    q_base = np.array([1.5, 0.0, 0.0])

    found, red_pixels = detector.detects_phone(q_base, q_arm)

    assert found
    assert red_pixels >= detector.minimum_red_pixels

    points_world, _ = detector.red_points_world(q_base, q_arm)
    assert len(points_world) >= detector.minimum_red_pixels
    np.testing.assert_array_less(
        np.abs(np.median(points_world, axis=0) - [2.7, 0.2, 0.466]),
        [0.06, 0.06, 0.02],
    )
