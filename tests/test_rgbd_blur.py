import json

import numpy as np
import pytest

from wimp.adding_noise.blur import RgbdBlurConfig, blur_color, blur_depth
from wimp.adding_noise.run_trials import (
    build_conditions,
    parse_trial_metrics,
)


def test_color_blur_softens_edges_and_preserves_dtype_and_channels():
    image = np.zeros((9, 9, 3), dtype=np.uint8)
    image[4, 4, 0] = 255
    config = RgbdBlurConfig(mode="color", sigma=1.0, kernel_size=5)

    blurred = blur_color(image, config)

    assert blurred.dtype == image.dtype
    assert blurred[4, 4, 0] < image[4, 4, 0]
    assert blurred[4, 3, 0] > 0
    assert np.all(blurred[:, :, 1:] == 0)


def test_depth_blur_smooths_valid_depth_without_filling_invalid_pixels():
    depth = np.ones((7, 7, 1), dtype=np.float32)
    depth[3, 3, 0] = 3.0
    depth[0, 0, 0] = np.inf
    config = RgbdBlurConfig(mode="depth", sigma=1.0, kernel_size=3)

    blurred = blur_depth(depth, config)

    assert blurred.shape == depth.shape
    assert blurred.dtype == depth.dtype
    assert 1.0 < blurred[3, 3, 0] < 3.0
    assert np.isinf(blurred[0, 0, 0])
    assert np.isfinite(blurred[0, 1, 0])


def test_blur_mode_only_changes_selected_channel():
    image = np.zeros((5, 5), dtype=np.float32)
    image[2, 2] = 1.0
    color_only = RgbdBlurConfig(mode="color", sigma=1.0, kernel_size=3)
    depth_only = RgbdBlurConfig(mode="depth", sigma=1.0, kernel_size=3)

    np.testing.assert_array_equal(blur_depth(image, color_only), image)
    np.testing.assert_array_equal(blur_color(image, depth_only), image)


@pytest.mark.parametrize("kernel_size", [0, 2, -3])
def test_blur_config_rejects_non_positive_or_even_kernel_sizes(kernel_size):
    with pytest.raises(ValueError, match="positive odd"):
        RgbdBlurConfig(mode="color", sigma=1.0, kernel_size=kernel_size)


def test_conditions_include_clear_baseline_and_all_channel_sigma_pairs():
    conditions = build_conditions(
        ["color", "depth", "both"], [0.5, 1.0, 1.5], kernel_size=7
    )

    assert len(conditions) == 10
    assert conditions[0].mode == "none"
    assert all(condition.kernel_size == 7 for condition in conditions)
    assert {condition.sigma for condition in conditions[1:]} == {0.5, 1.0, 1.5}


def test_trial_metrics_parser_reads_structured_result_line():
    metrics = {
        "success": True,
        "time_to_grasp_s": 42.5,
        "viewpoints_visited": 4,
        "phone_detected": True,
    }

    assert parse_trial_metrics(
        f"some output\nTRIAL_METRICS {json.dumps(metrics)}\n"
    ) == metrics
    assert parse_trial_metrics("failure before grasp planning") is None
