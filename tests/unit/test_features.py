"""Tests for the baseline image features. Images are generated in memory."""

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from aliciadata_vision.models.features import FeatureConfig, extract_features

PIXELS = FeatureConfig(kind="pixels", pixels_size=4)
HOG = FeatureConfig(kind="hog", hog_orientations=9, hog_pixels_per_cell=16, hog_cells_per_block=2)


def _half_black(size: int = 64) -> Image.Image:
    image = Image.new("L", (size, size), 255)
    image.paste(0, (0, 0, size // 2, size))  # left half black
    return image


def test_pixel_features_box_average() -> None:
    features = extract_features(_half_black(), PIXELS)
    assert features.shape == (16,)
    assert features.dtype == np.float32
    grid = features.reshape(4, 4)
    assert grid[:, :2].max() == 0.0  # left half: ink
    assert grid[:, 2:].min() == 1.0  # right half: paper


def test_hog_length_and_determinism() -> None:
    image = _half_black(224)
    first = extract_features(image, HOG)
    # 14 x 14 cells -> 13 x 13 blocks of 2 x 2 cells x 9 orientations.
    assert first.shape == (13 * 13 * 2 * 2 * 9,)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, extract_features(image, HOG))


def test_hog_sees_edge_direction() -> None:
    vertical = _half_black(64)
    horizontal = vertical.rotate(90)
    assert not np.allclose(extract_features(vertical, HOG), extract_features(horizontal, HOG))


def test_hog_rejects_too_small_image() -> None:
    with pytest.raises(ValueError, match="smaller than one HOG block"):
        extract_features(Image.new("L", (20, 20), 255), HOG)


def test_requires_grayscale() -> None:
    with pytest.raises(ValueError, match="mode L"):
        extract_features(Image.new("RGB", (64, 64)), PIXELS)


def test_config_is_hashable_and_strict() -> None:
    assert len({PIXELS, FeatureConfig(kind="pixels", pixels_size=4), HOG}) == 2
    with pytest.raises(ValidationError):
        FeatureConfig(kind="pixels", sharpen=True)  # type: ignore[call-arg]
