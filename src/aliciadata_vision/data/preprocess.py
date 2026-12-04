"""Shared preprocessing: the one path every image takes, synthetic or photo.

Steps, in order (docs/SYSTEM_ARCHITECTURE.md, section 6):

1. EXIF orientation fix (``PIL.ImageOps.exif_transpose``);
2. grayscale (transparent pixels are put on white first);
3. optional contrast step: none, autocontrast, or binarization;
4. aspect-preserving resize, then padding to a square;
5. tensor: values in [0, 1], 1 or 3 channels, optionally normalized for ImageNet backbones.

Everything is set by :class:`PreprocessConfig` and is deterministic. Training-time
augmentation is separate: it is applied to the grayscale image between steps 2 and 3
(:class:`Preprocessor` takes it as an argument), so it never runs at evaluation.

The resize-and-pad transform is returned with each image (:class:`ResizeInfo`), so ring
regions can follow the image (:func:`aliciadata_vision.utils.regions.transform_regions`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.regions import Region, transform_regions

# torchvision's ImageNet statistics, for the pretrained backbones. A grayscale image is
# copied to all three channels and then normalized per channel.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

WHITE = 255

_RESAMPLE = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "box": Image.Resampling.BOX,
}

Augment = Callable[[Image.Image], Image.Image]


class PreprocessConfig(BaseModel):
    """Settings of the shared preprocessing (``configs/preprocess/*.yaml``).

    Attributes:
        image_size: Side of the square output, in pixels. 224 is what the torchvision
            ImageNet backbones were trained at.
        contrast: ``none``; ``autocontrast`` (stretch the gray levels so the darkest and
            lightest pixels become 0 and 255, after clipping ``autocontrast_cutoff`` percent
            at each end); or ``binarize`` (black and white at ``binarize_threshold``, or at
            Otsu's threshold if that is None).
        autocontrast_cutoff: Percent of pixels clipped at each end by ``autocontrast``.
        binarize_threshold: Gray level (0-255); pixels below it become black. None = Otsu.
        resample: Resampling filter for the resize. PIL's filters (except ``nearest``)
            average over the source pixels when shrinking, so thin lines fade rather than
            vanish.
        pad_value: Gray level of the padding (255 = white, like paper and the renders).
        channels: 1 for models built for grayscale; 3 for ImageNet backbones (the gray
            channel is copied three times).
        normalize: ``imagenet`` subtracts the ImageNet mean and divides by its standard
            deviation, per channel (requires 3 channels); ``none`` keeps values in [0, 1].
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_size: int = Field(default=224, ge=8)
    contrast: Literal["none", "autocontrast", "binarize"] = "none"
    autocontrast_cutoff: float = Field(default=0.0, ge=0.0, lt=50.0)
    binarize_threshold: int | None = Field(default=None, ge=1, le=255)
    resample: Literal["nearest", "bilinear", "bicubic", "lanczos", "box"] = "bicubic"
    pad_value: int = Field(default=WHITE, ge=0, le=255)
    channels: Literal[1, 3] = 3
    normalize: Literal["none", "imagenet"] = "imagenet"

    @model_validator(mode="after")
    def _check_normalize(self) -> PreprocessConfig:
        if self.normalize == "imagenet" and self.channels != 3:
            raise ValueError("normalize: imagenet needs channels: 3")
        return self


def load_preprocess_config(path: Path | str) -> PreprocessConfig:
    """Load and validate a preprocessing config YAML file."""
    return load_yaml_config(path, PreprocessConfig)


@dataclass(frozen=True)
class ResizeInfo:
    """How :func:`resize_and_pad` mapped the input to the output.

    A point ``(x, y)`` of the input lands at ``(x * scale + offset[0], y * scale + offset[1])``.
    """

    original_size: tuple[int, int]  # (width, height) before resizing
    scale: float
    offset: tuple[float, float]  # padding on the left and at the top, in output pixels

    def apply_to_regions(self, regions: Iterable[Region]) -> list[Region]:
        """Map regions given in input pixels to output pixels."""
        return transform_regions(regions, scale=self.scale, offset=self.offset)


def load_grayscale(path: Path | str) -> Image.Image:
    """Open an image, apply its EXIF orientation, and return it in grayscale (mode ``L``).

    Transparent pixels are composited onto white first, so a transparent background reads
    as paper, not as black.
    """
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        return to_grayscale(image)


def to_grayscale(image: Image.Image) -> Image.Image:
    """Return ``image`` as mode ``L``, with any transparency composited onto white."""
    if image.mode == "L":
        return image.copy()
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (WHITE, WHITE, WHITE, 255))
        image = Image.alpha_composite(background, rgba)
    return image.convert("L")


def otsu_threshold(gray: npt.NDArray[np.uint8]) -> int:
    """Otsu's threshold for 8-bit gray levels: the level that best separates two classes.

    Returns the smallest level ``t`` maximizing the between-class variance of the classes
    ``< t`` and ``>= t``. A constant image returns 128.
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256, dtype=np.float64)
    weight_low = np.cumsum(hist)[:-1]  # pixels < t for t = 1..255
    weight_high = total - weight_low
    sum_low = np.cumsum(hist * levels)[:-1]
    valid = (weight_low > 0) & (weight_high > 0)
    if not valid.any():
        return 128
    mean_low = np.divide(sum_low, weight_low, out=np.zeros(255), where=valid)
    mean_high = np.divide(
        (hist * levels).sum() - sum_low, weight_high, out=np.zeros(255), where=valid
    )
    between = np.where(valid, weight_low * weight_high * (mean_low - mean_high) ** 2, -1.0)
    return int(np.argmax(between)) + 1


def adjust_contrast(image: Image.Image, config: PreprocessConfig) -> Image.Image:
    """Apply the configured contrast step to a mode-``L`` image."""
    if config.contrast == "none":
        return image
    if config.contrast == "autocontrast":
        return ImageOps.autocontrast(image, cutoff=config.autocontrast_cutoff)
    gray = np.asarray(image, dtype=np.uint8)
    threshold = config.binarize_threshold
    if threshold is None:
        threshold = otsu_threshold(gray)
    binary = np.where(gray < threshold, 0, WHITE).astype(np.uint8)
    return Image.fromarray(binary)  # 2-D uint8 -> mode L


def resize_and_pad(
    image: Image.Image,
    size: int,
    *,
    pad_value: int = WHITE,
    resample: str = "bicubic",
) -> tuple[Image.Image, ResizeInfo]:
    """Scale ``image`` so its longer side is ``size``, then center it on a square canvas.

    Args:
        image: Mode-``L`` image.
        size: Side of the square output.
        pad_value: Gray level of the padding.
        resample: One of ``nearest``, ``bilinear``, ``bicubic``, ``lanczos``, ``box``.

    Returns:
        The ``size`` x ``size`` image and the transform that was applied.
    """
    info, (new_w, new_h) = plan_resize(image.size, size)
    resized = image.resize((new_w, new_h), resample=_RESAMPLE[resample])
    canvas = Image.new("L", (size, size), pad_value)
    canvas.paste(resized, (int(info.offset[0]), int(info.offset[1])))
    return canvas, info


def plan_resize(original_size: tuple[int, int], size: int) -> tuple[ResizeInfo, tuple[int, int]]:
    """The transform :func:`resize_and_pad` applies to an image of ``original_size``.

    Needs only the size, so regions can be mapped without loading the image.

    Returns:
        The transform and the resized (unpadded) size ``(width, height)``.
    """
    width, height = original_size
    if width < 1 or height < 1:
        raise ValueError(f"image has no pixels: {original_size}")
    scale = size / max(width, height)
    new_w = max(1, min(size, round(width * scale)))
    new_h = max(1, min(size, round(height * scale)))
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    # Per-axis scales can differ by rounding; report the x scale (difference < 1 px).
    info = ResizeInfo(
        original_size=(width, height),
        scale=new_w / width,
        offset=(float(left), float(top)),
    )
    return info, (new_w, new_h)


def to_tensor(image: Image.Image, config: PreprocessConfig) -> torch.Tensor:
    """Convert a mode-``L`` image to a float tensor.

    Returns:
        Shape ``(C, H, W)`` with ``C = config.channels``, dtype float32. Values are in
        [0, 1] (0 = black ink, 1 = white paper), or ImageNet-normalized.
    """
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).unsqueeze(0)
    if config.channels == 3:
        tensor = tensor.repeat(3, 1, 1)
    if config.normalize == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std
    return tensor


class Preprocessor:
    """The full preprocessing pipeline for one config.

    Args:
        config: Preprocessing settings.
    """

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config

    def prepare(
        self, image: Image.Image | Path | str, augment: Augment | None = None
    ) -> tuple[Image.Image, ResizeInfo]:
        """Run steps 1-4 and return the square grayscale image and its resize transform.

        Args:
            image: A path (EXIF orientation is applied) or an already-loaded image (used
                as is, then converted to grayscale).
            augment: Training-time augmentation, applied to the grayscale image before the
                contrast step. Its output must keep the input's size if regions are used.
        """
        gray = to_grayscale(image) if isinstance(image, Image.Image) else load_grayscale(image)
        if augment is not None:
            gray = to_grayscale(augment(gray))
        gray = adjust_contrast(gray, self.config)
        return resize_and_pad(
            gray,
            self.config.image_size,
            pad_value=self.config.pad_value,
            resample=self.config.resample,
        )

    def __call__(
        self, image: Image.Image | Path | str, augment: Augment | None = None
    ) -> tuple[torch.Tensor, ResizeInfo]:
        """Run all steps and return the tensor ``(C, H, W)`` and the resize transform."""
        prepared, info = self.prepare(image, augment)
        return to_tensor(prepared, self.config), info
