"""Tests for the uint8 input path and image cache (stage F1). tmp_path stand-ins, CPU only."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from aliciadata_vision.data.datasets import SyntheticImageDataset
from aliciadata_vision.data.preprocess import PreprocessConfig, Preprocessor
from aliciadata_vision.training.degradation import DegradationConfig, Degrader
from aliciadata_vision.training.inputs import (
    BatchFinisher,
    CachedImages,
    PreparedImages,
    cache_images,
    to_network_input,
)

CPU = torch.device("cpu")


def _folder(tmp_path: Path, n: int = 6) -> Path:
    """Non-square gray images with varied content, so resize and padding matter."""
    folder = tmp_path / "processed" / "tiny"
    rows = []
    for i in range(n):
        path = folder / "images" / f"img{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("L", (40 + 3 * i, 25), 255)
        image.paste(30 * i, (5, 5, 20 + i, 18))
        image.save(path)
        rows.append(
            {
                "image_id": f"img{i}",
                "file_path": f"images/img{i}.png",
                "source_id": f"M{i}",
                "label": i % 2,
                "split": "train",
                "regions_json": '{"image_size":[1,1],"regions":[]}',
            }
        )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    return folder


CONFIGS = [
    PreprocessConfig(image_size=24),  # 3 channels, ImageNet-normalized (the ResNet setting)
    PreprocessConfig(image_size=24, channels=1, normalize="none"),
    PreprocessConfig(image_size=24, channels=1, normalize="none", contrast="autocontrast"),
]


@pytest.mark.parametrize("config", CONFIGS)
def test_finished_batches_equal_the_standard_path(tmp_path: Path, config: PreprocessConfig) -> None:
    dataset = SyntheticImageDataset(_folder(tmp_path), "train", Preprocessor(config))
    standard = torch.stack([dataset[i][0] for i in range(len(dataset))])
    prepared = PreparedImages(dataset)
    uint8 = torch.stack([prepared[i][0] for i in range(len(prepared))])
    assert uint8.dtype == torch.uint8 and uint8.shape == (len(dataset), 1, 24, 24)
    finished = BatchFinisher(config).eval_batch(uint8)
    # The same float32 operations in the same order: equal up to rounding at most.
    torch.testing.assert_close(finished, standard, rtol=0, atol=1e-6)
    # Without a degrader, a "training" batch is the same.
    torch.testing.assert_close(BatchFinisher(config).train_batch(uint8), finished)


def test_cache_keeps_order_and_labels(tmp_path: Path) -> None:
    config = CONFIGS[1]
    dataset = SyntheticImageDataset(_folder(tmp_path), "train", Preprocessor(config))
    prepared = PreparedImages(dataset)
    cached = cache_images(prepared, batch_size=4, num_workers=0)
    assert len(cached) == len(prepared)
    for i in range(len(prepared)):
        image, label = cached[i]
        expected_image, expected_label = prepared[i]
        assert torch.equal(image, expected_image)
        assert label == expected_label == dataset.labels[i]
        assert isinstance(label, int)


def test_cached_images_checks_lengths() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        CachedImages(torch.zeros(3, 1, 4, 4, dtype=torch.uint8), torch.zeros(2))


def test_degradation_only_on_training_batches() -> None:
    config = CONFIGS[1]
    degrader = Degrader(DegradationConfig(name="d"), CPU, image_size=24, seed=0)
    finisher = BatchFinisher(config, degrader)
    images = torch.full((4, 1, 24, 24), 255, dtype=torch.uint8)
    images[:, :, 8:16, 8:16] = 0
    clean = finisher.eval_batch(images)
    assert torch.equal(clean, to_network_input(images.float() / 255.0, config))
    torch.manual_seed(0)
    assert not torch.equal(finisher.train_batch(images), clean)


def test_degradation_needs_no_contrast_step() -> None:
    degrader = Degrader(DegradationConfig(name="d"), CPU, image_size=24, seed=0)
    with pytest.raises(ValueError, match="contrast: none"):
        BatchFinisher(CONFIGS[2], degrader)
    BatchFinisher(CONFIGS[2])  # without degradation any contrast step is fine


def test_finisher_wants_uint8() -> None:
    with pytest.raises(TypeError, match="uint8"):
        BatchFinisher(CONFIGS[0])(torch.zeros(1, 1, 24, 24))
