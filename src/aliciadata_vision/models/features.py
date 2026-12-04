"""Hand-crafted image features for the classical baselines.

Features are computed from the output of the shared preprocessing
(:meth:`aliciadata_vision.data.preprocess.Preprocessor.prepare`: the square grayscale image
before tensor conversion), so the baselines see exactly the pixels the CNNs see and can be
scored on the photos, which have no metadata.

Two kinds (:class:`FeatureConfig`):

- ``pixels``: the image shrunk to ``pixels_size`` x ``pixels_size`` by box averaging, values
  in [0, 1] (0 = ink), flattened. A pixel-position baseline: with drawings rotated by up to
  360 degrees it is expected to do poorly, which is informative in itself.
- ``hog``: histograms of oriented gradients (scikit-image), which capture local edge
  directions such as bond angles. Orientation-sensitive, so rotation also hurts it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from skimage.feature import hog

FloatArray = npt.NDArray[np.float32]


class FeatureConfig(BaseModel):
    """Which features to compute.

    Attributes:
        kind: ``pixels`` or ``hog``.
        pixels_size: Side of the shrunk image for ``pixels`` (features = side squared).
        hog_orientations: Number of gradient-direction bins per cell.
        hog_pixels_per_cell: Cell side in pixels of the preprocessed image. At 224 px a
            bond is about 24 px long, so 16 px cells hold about one bond.
        hog_cells_per_block: Block side in cells, for contrast normalization (L2-Hys).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pixels", "hog"]
    pixels_size: int = Field(default=32, ge=4, le=512)
    hog_orientations: int = Field(default=9, ge=2, le=36)
    hog_pixels_per_cell: int = Field(default=16, ge=2)
    hog_cells_per_block: int = Field(default=2, ge=1)


def pixel_features(image: Image.Image, size: int) -> FloatArray:
    """Box-average a mode-``L`` image to ``size`` x ``size`` and flatten it.

    Returns:
        Shape ``(size * size,)``, float32, values in [0, 1].
    """
    small = image.resize((size, size), resample=Image.Resampling.BOX)
    return (np.asarray(small, dtype=np.float32) / 255.0).ravel()


def hog_features(image: Image.Image, config: FeatureConfig) -> FloatArray:
    """HOG descriptor of a mode-``L`` image.

    Returns:
        A flat float32 vector; its length depends only on the image size and the settings.
    """
    gray = np.asarray(image, dtype=np.float64) / 255.0
    cell = config.hog_pixels_per_cell
    block = config.hog_cells_per_block
    if min(gray.shape) < cell * block:
        raise ValueError(f"image {gray.shape} is smaller than one HOG block ({cell * block} px)")
    descriptor = hog(
        gray,
        orientations=config.hog_orientations,
        pixels_per_cell=(cell, cell),
        cells_per_block=(block, block),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.asarray(descriptor, dtype=np.float32)


def extract_features(image: Image.Image, config: FeatureConfig) -> FloatArray:
    """Features of one preprocessed mode-``L`` image."""
    if image.mode != "L":
        raise ValueError(f"expected a grayscale (mode L) image, got mode {image.mode}")
    if config.kind == "pixels":
        return pixel_features(image, config.pixels_size)
    return hog_features(image, config)
