"""Tests for the shared preprocessing. Images are generated in memory or tmp_path."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from aliciadata_vision.data.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessConfig,
    Preprocessor,
    adjust_contrast,
    load_grayscale,
    load_preprocess_config,
    otsu_threshold,
    plan_resize,
    resize_and_pad,
    to_grayscale,
    to_tensor,
)
from aliciadata_vision.utils.regions import Region

REPO_ROOT = Path(__file__).resolve().parents[2]
EXIF_ORIENTATION = 0x0112


def _gray(width: int, height: int, value: int = 0) -> Image.Image:
    return Image.new("L", (width, height), value)


# --- config -----------------------------------------------------------------------------


def test_default_config_file_validates() -> None:
    config = load_preprocess_config(REPO_ROOT / "configs" / "preprocess" / "default.yaml")
    assert config == PreprocessConfig()
    assert config.image_size == 224


def test_imagenet_normalization_needs_three_channels() -> None:
    with pytest.raises(ValidationError, match="channels: 3"):
        PreprocessConfig(channels=1, normalize="imagenet")
    assert PreprocessConfig(channels=1, normalize="none").channels == 1


def test_unknown_keys_rejected() -> None:
    with pytest.raises(ValidationError):
        PreprocessConfig.model_validate({"image_size": 224, "sharpen": True})


# --- loading ----------------------------------------------------------------------------


def test_exif_orientation_is_applied(tmp_path: Path) -> None:
    # A 40 x 20 image, black on the left half, stored with "rotate 90 CW" (orientation 6).
    image = Image.new("L", (40, 20), 255)
    image.paste(0, (0, 0, 20, 20))
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = 6
    path = tmp_path / "rotated.jpg"
    image.save(path, exif=exif, quality=95)

    loaded = load_grayscale(path)
    assert loaded.mode == "L"
    assert loaded.size == (20, 40)  # turned upright
    pixels = np.asarray(loaded)
    # Rotating 90 degrees clockwise moves the left half to the top.
    assert pixels[:15].mean() < 60
    assert pixels[-15:].mean() > 200


def test_transparency_becomes_white() -> None:
    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))  # fully transparent black
    rgba.putpixel((0, 0), (0, 0, 0, 255))  # one opaque black pixel
    gray = np.asarray(to_grayscale(rgba))
    assert gray[0, 0] == 0
    assert gray[1, 1] == 255


def test_rgb_becomes_single_channel() -> None:
    gray = to_grayscale(Image.new("RGB", (3, 3), (255, 0, 0)))
    assert gray.mode == "L"
    assert 0 < np.asarray(gray)[0, 0] < 255


# --- contrast ---------------------------------------------------------------------------


def test_otsu_separates_two_levels() -> None:
    gray = np.array([[30] * 10 + [200] * 10], dtype=np.uint8)
    threshold = otsu_threshold(gray)
    assert 30 < threshold <= 200
    assert otsu_threshold(np.full((4, 4), 77, dtype=np.uint8)) == 128


def test_binarize() -> None:
    image = Image.fromarray(np.array([[10, 100, 140, 250]], dtype=np.uint8))
    fixed = adjust_contrast(image, PreprocessConfig(contrast="binarize", binarize_threshold=128))
    assert np.asarray(fixed).tolist() == [[0, 0, 255, 255]]
    otsu = np.asarray(adjust_contrast(image, PreprocessConfig(contrast="binarize")))
    assert set(np.unique(otsu).tolist()) <= {0, 255}


def test_autocontrast_stretches_levels() -> None:
    image = Image.fromarray(np.array([[100, 150]], dtype=np.uint8))
    stretched = np.asarray(adjust_contrast(image, PreprocessConfig(contrast="autocontrast")))
    assert stretched.tolist() == [[0, 255]]


def test_no_contrast_step_is_identity() -> None:
    image = Image.fromarray(np.array([[100, 150]], dtype=np.uint8))
    assert adjust_contrast(image, PreprocessConfig()) is image


# --- resize and pad ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "expected_offset", "expected_scale"),
    [((200, 100), (0.0, 25.0), 0.5), ((100, 200), (25.0, 0.0), 0.5), ((50, 50), (0.0, 0.0), 2.0)],
)
def test_resize_and_pad_geometry(
    size: tuple[int, int], expected_offset: tuple[float, float], expected_scale: float
) -> None:
    out, info = resize_and_pad(_gray(*size, value=0), 100, pad_value=255)
    assert out.size == (100, 100)
    assert info.original_size == size
    assert info.offset == expected_offset
    assert info.scale == pytest.approx(expected_scale)
    pixels = np.asarray(out)
    left, top = int(expected_offset[0]), int(expected_offset[1])
    assert pixels[top + 1 : 100 - top - 1, left + 1 : 100 - left - 1].max() == 0  # image
    if top:
        assert pixels[: top - 1].min() == 255  # padding
    if left:
        assert pixels[:, : left - 1].min() == 255


def test_plan_resize_matches_resize_and_pad() -> None:
    _, info = resize_and_pad(_gray(256, 256), 224)
    planned, resized = plan_resize((256, 256), 224)
    assert planned == info
    assert resized == (224, 224)


def test_regions_follow_the_image() -> None:
    # A black square at (40..60, 10..30) in a 200 x 100 image.
    image = Image.new("L", (200, 100), 255)
    image.paste(0, (40, 10, 60, 30))
    out, info = resize_and_pad(image, 100, resample="nearest")
    (region,) = info.apply_to_regions([Region("benzene", (40.0, 10.0, 60.0, 30.0))])
    x0, y0, x1, y1 = (round(v) for v in region.box)
    assert (x0, y0, x1, y1) == (20, 30, 30, 40)
    pixels = np.asarray(out)
    assert pixels[y0:y1, x0:x1].max() == 0
    assert pixels[y0 - 2, x0:x1].min() == 255


def test_empty_image_rejected() -> None:
    with pytest.raises(ValueError, match="no pixels"):
        plan_resize((0, 10), 224)


# --- tensor -----------------------------------------------------------------------------


def test_tensor_unnormalized_range() -> None:
    image = Image.fromarray(np.array([[0, 255]], dtype=np.uint8))
    tensor = to_tensor(image, PreprocessConfig(channels=1, normalize="none"))
    assert tensor.shape == (1, 1, 2)
    assert tensor.dtype == torch.float32
    assert tensor.tolist() == [[[0.0, 1.0]]]


def test_tensor_imagenet_normalized() -> None:
    image = Image.fromarray(np.array([[255]], dtype=np.uint8))
    tensor = to_tensor(image, PreprocessConfig())
    assert tensor.shape == (3, 1, 1)
    expected = [(1.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    assert tensor.flatten().tolist() == pytest.approx(expected)


def test_preprocessor_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "wide.png"
    Image.new("RGB", (300, 150), (255, 255, 255)).save(path)
    tensor, info = Preprocessor(PreprocessConfig(image_size=64))(path)
    assert tensor.shape == (3, 64, 64)
    assert info.offset == (0.0, 16.0)


def test_preprocessor_applies_augment_before_resize() -> None:
    seen: list[tuple[int, int]] = []

    def augment(image: Image.Image) -> Image.Image:
        seen.append(image.size)
        return Image.new("L", image.size, 0)  # all black

    config = PreprocessConfig(image_size=32, channels=1, normalize="none")
    tensor, _ = Preprocessor(config)(_gray(64, 64, value=255), augment)
    assert seen == [(64, 64)]
    assert tensor.max().item() == 0.0


def test_preprocessing_is_deterministic(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    path = tmp_path / "noise.png"
    Image.fromarray(rng.integers(0, 256, (90, 70), dtype=np.uint8)).save(path)
    preprocessor = Preprocessor(PreprocessConfig(image_size=48))
    first, _ = preprocessor(path)
    second, _ = preprocessor(path)
    assert torch.equal(first, second)
