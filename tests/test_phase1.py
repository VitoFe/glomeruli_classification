from __future__ import annotations
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.phase1.config import Phase1Config
from src.phase1.wsi import (
    _compute_expanded_crop,
    extract_background_patch,
)


def test_config_parsing_and_validation():
    from src.phase1.pipeline import build_arg_parser
    parser = build_arg_parser()

    args = parser.parse_args([
        "--input-dir", "tests",
        "--bg-ratio", "0.3",
        "--jitter-ratio", "0.2"
    ])
    config = Phase1Config.from_namespace(args)
    assert config.bg_ratio == 0.3
    assert config.jitter_ratio == 0.2
    config.validate()

    # Invalid bg-ratio
    args_invalid_bg = parser.parse_args([
        "--input-dir", "tests",
        "--bg-ratio", "-0.1"
    ])
    config_invalid_bg = Phase1Config.from_namespace(args_invalid_bg)
    with pytest.raises(ValueError, match="bg_ratio must be >= 0.0"):
        config_invalid_bg.validate()

    # Invalid jitter-ratio
    args_invalid_jitter = parser.parse_args([
        "--input-dir", "tests",
        "--jitter-ratio", "0.6"
    ])
    config_invalid_jitter = Phase1Config.from_namespace(args_invalid_jitter)
    with pytest.raises(ValueError, match="jitter_ratio must be between 0.0 and 0.5"):
        config_invalid_jitter.validate()


def test_compute_expanded_crop_with_jitter():
    x_min, y_min, x_max, y_max = 100.0, 100.0, 200.0, 200.0
    slide_w, slide_h = 1000, 1000
    padding_ratio = 0.2

    # Without jitter
    x0, y0, x1, y1 = _compute_expanded_crop(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        slide_width=slide_w,
        slide_height=slide_h,
        padding_ratio=padding_ratio,
        jitter_ratio=0.0,
    )
    assert x0 == 80  # 100 - 100 * 0.2
    assert y0 == 80
    assert x1 == 220  # 200 + 100 * 0.2
    assert y1 == 220

    # With jitter
    np.random.seed(42)
    x0_j, y0_j, x1_j, y1_j = _compute_expanded_crop(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        slide_width=slide_w,
        slide_height=slide_h,
        padding_ratio=padding_ratio,
        jitter_ratio=0.1,
    )
    # With random seed, it should shift but the original annotation bounding box
    # must still be completely inside the crop.
    assert x0_j <= x_min
    assert y0_j <= y_min
    assert x1_j >= x_max
    assert y1_j >= y_max


def test_extract_background_patch():
    mock_reader = MagicMock()
    mock_image = np.ones((640, 640, 3), dtype=np.uint8) * 128
    mock_reader.read_region_rgb.return_value = mock_image

    sample = extract_background_patch(
        reader=mock_reader,
        x=500,
        y=500,
        tile_size=640,
    )

    mock_reader.read_region_rgb.assert_called_once_with(500, 500, 640, 640)
    assert sample.image.shape == (640, 640, 3)
    assert np.all(sample.mask == 0)
    assert sample.mask.shape == (640, 640)
    assert sample.polygon_norm.shape == (0, 2)
    assert sample.crop_bbox_l0 == (500, 500, 1140, 1140)
    assert sample.source_bbox_l0 == (0, 0, 0, 0)
    assert sample.mask_area_px == 0


def test_jitter_determinism_with_seed():
    x_min, y_min, x_max, y_max = 100.0, 100.0, 200.0, 200.0
    slide_w, slide_h = 1000, 1000
    padding_ratio = 0.2
    jitter_ratio = 0.1

    c1 = _compute_expanded_crop(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        slide_width=slide_w,
        slide_height=slide_h,
        padding_ratio=padding_ratio,
        jitter_ratio=jitter_ratio,
        seed=12345,
    )
    c2 = _compute_expanded_crop(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        slide_width=slide_w,
        slide_height=slide_h,
        padding_ratio=padding_ratio,
        jitter_ratio=jitter_ratio,
        seed=12345,
    )
    assert c1 == c2

    c3 = _compute_expanded_crop(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        slide_width=slide_w,
        slide_height=slide_h,
        padding_ratio=padding_ratio,
        jitter_ratio=jitter_ratio,
        seed=54321,
    )
    assert c1 != c3
