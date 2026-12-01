import numpy as np

from wimp.perception.zed_detector import (
    RED_PIXEL_THRESHOLD_RANGE,
    VirtualZedRedPixelDetector,
    count_red_pixels,
    draw_red_pixel_threshold,
)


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
    detector = VirtualZedRedPixelDetector(seed=17)
    q_arm = detector.q_template[detector.robot_indices.arm_q]

    found, red_pixels = detector.detects_phone(np.array([1.5, 0.0, 0.0]), q_arm)

    assert found
    assert red_pixels >= detector.minimum_red_pixels
