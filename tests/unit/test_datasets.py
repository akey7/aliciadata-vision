"""Tests for the PyTorch datasets. Stand-in images and metadata live in tmp_path only."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from aliciadata_vision.data.datasets import (
    PhotoDataset,
    SyntheticImageDataset,
    load_image_metadata,
)
from aliciadata_vision.data.photos import PhotoSetConfig, index_photos
from aliciadata_vision.data.preprocess import PreprocessConfig, Preprocessor
from aliciadata_vision.utils.regions import Region, regions_to_json

PREPROCESSOR = Preprocessor(PreprocessConfig(image_size=32))


def _synthetic(folder: Path) -> Path:
    """Six 64 x 64 renders: two molecules per split, one per class."""
    (folder / "images").mkdir(parents=True)
    rows = []
    for i, split in enumerate(["train", "train", "val", "val", "test", "test"]):
        image_id = f"CHEBI_{i}_r0"
        Image.new("L", (64, 64), 255).save(folder / "images" / f"{image_id}.png")
        regions = regions_to_json([Region("benzene", (16.0, 16.0, 32.0, 32.0))], (64, 64))
        rows.append(
            {
                "image_id": image_id,
                "file_path": f"images/{image_id}.png",
                "source_id": f"CHEBI:{i}",
                "label": i % 2,
                "split": split,
                "regions_json": regions,
            }
        )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    return folder


def test_synthetic_split_and_items(tmp_path: Path) -> None:
    dataset = SyntheticImageDataset(_synthetic(tmp_path), "train", PREPROCESSOR)
    assert len(dataset) == 2
    image, label = dataset[1]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert label == 1
    assert dataset.labels == [0, 1]
    assert set(dataset.metadata["split"]) == {"train"}


def test_test_split_needs_explicit_permission(tmp_path: Path) -> None:
    folder = _synthetic(tmp_path)
    with pytest.raises(ValueError, match="final evaluation only"):
        SyntheticImageDataset(folder, "test", PREPROCESSOR)
    assert len(SyntheticImageDataset(folder, "test", PREPROCESSOR, allow_test=True)) == 2


def test_unknown_split_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="split must be one of"):
        SyntheticImageDataset(_synthetic(tmp_path), "holdout", PREPROCESSOR)


def test_metadata_subset(tmp_path: Path) -> None:
    folder = _synthetic(tmp_path)
    subset = load_image_metadata(folder).query("label == 1")
    dataset = SyntheticImageDataset(folder, "val", PREPROCESSOR, metadata=subset)
    assert dataset.labels == [1]


def test_regions_in_preprocessed_pixels(tmp_path: Path) -> None:
    dataset = SyntheticImageDataset(_synthetic(tmp_path), "val", PREPROCESSOR)
    (region,) = dataset.regions(0)
    assert region.box == pytest.approx((8.0, 8.0, 16.0, 16.0))  # 64 -> 32 px


def test_augment_is_applied(tmp_path: Path) -> None:
    dataset = SyntheticImageDataset(
        _synthetic(tmp_path),
        "train",
        Preprocessor(PreprocessConfig(image_size=32, channels=1, normalize="none")),
        augment=lambda image: Image.new("L", image.size, 0),
    )
    image, _ = dataset[0]
    assert image.max().item() == 0.0


def test_missing_metadata(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="stage 4"):
        load_image_metadata(tmp_path)


def test_missing_columns(tmp_path: Path) -> None:
    pd.DataFrame({"image_id": ["a"]}).to_csv(tmp_path / "image_metadata.csv", index=False)
    with pytest.raises(ValueError, match="lacks columns"):
        load_image_metadata(tmp_path)


def test_photo_dataset(tmp_path: Path) -> None:
    for folder, name, shade in [
        ("0_non_benzene_ring", "non_benzene_ring.0015.jpg", 10),
        ("1_benzene_ring", "benzene_ring_0060.jpg", 200),
    ]:
        (tmp_path / folder).mkdir()
        Image.new("RGB", (40, 20), (shade, shade, shade)).save(tmp_path / folder / name)
    config = PhotoSetConfig(name="t", classes={0: "non_benzene_ring", 1: "benzene_ring"})
    dataset = PhotoDataset(index_photos(tmp_path, config), PREPROCESSOR)
    assert len(dataset) == 2
    image, label = dataset[1]
    assert image.shape == (3, 32, 32)
    assert label == 1
    assert dataset.labels == [0, 1]


def test_photo_dataset_requires_columns() -> None:
    with pytest.raises(ValueError, match="lacks columns"):
        PhotoDataset(pd.DataFrame({"image_id": ["a"]}), PREPROCESSOR)
