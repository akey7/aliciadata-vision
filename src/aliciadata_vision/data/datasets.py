"""PyTorch datasets for the synthetic renders and the textbook photos.

Both return ``(image, label)`` with ``image`` a float tensor ``(C, H, W)`` from the shared
:class:`~aliciadata_vision.data.preprocess.Preprocessor`, so the two sources are
preprocessed identically. Neither needs metadata a photo does not have; the synthetic
dataset keeps its metadata table (``.metadata``) for slicing results afterwards.

The synthetic **test split** is for final evaluation only: asking for it requires
``allow_test=True``, so training and tuning code cannot load it by accident.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from aliciadata_vision.data.preprocess import Augment, Preprocessor, plan_resize
from aliciadata_vision.utils.regions import Region, regions_from_json

METADATA_FILE = "image_metadata.csv"
SPLITS: tuple[str, ...] = ("train", "val", "test")
TEST_SPLIT = "test"
SYNTHETIC_REQUIRED_COLUMNS: tuple[str, ...] = (
    "image_id",
    "file_path",
    "source_id",
    "label",
    "split",
    "regions_json",
)

Sample = tuple[torch.Tensor, int]


def load_image_metadata(folder: Path) -> pd.DataFrame:
    """Read a rendered dataset's ``image_metadata.csv`` (stage 4) and check its columns.

    Args:
        folder: The dataset folder, ``<data>/processed/<config name>``.

    Raises:
        FileNotFoundError: If the metadata file is missing.
        ValueError: If required columns are missing.
    """
    path = folder / METADATA_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Render the dataset first (stage 4): uv run python -m "
            "aliciadata_vision.data.render_molecules --config <data config>"
        )
    metadata = pd.read_csv(path)
    missing = sorted(set(SYNTHETIC_REQUIRED_COLUMNS) - set(metadata.columns))
    if missing:
        raise ValueError(f"{path} lacks columns {missing}; re-run stage 4")
    return metadata


class SyntheticImageDataset(Dataset[Sample]):
    """One split of a rendered synthetic dataset.

    Args:
        folder: The dataset folder, ``<data>/processed/<config name>``.
        split: ``train``, ``val``, or ``test``.
        preprocessor: The shared preprocessing.
        augment: Training-time augmentation (applied before the contrast step), or None.
        allow_test: Must be True to load the test split (final evaluation only).
        metadata: Already-loaded metadata to use instead of reading the folder's file,
            e.g. a subset for a learning curve. It must come from this folder.
    """

    def __init__(
        self,
        folder: Path,
        split: str,
        preprocessor: Preprocessor,
        *,
        augment: Augment | None = None,
        allow_test: bool = False,
        metadata: pd.DataFrame | None = None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if split == TEST_SPLIT and not allow_test:
            raise ValueError(
                "the test split is for final evaluation only; pass allow_test=True there"
            )
        table = load_image_metadata(folder) if metadata is None else metadata
        self.folder = folder
        self.split = split
        self.preprocessor = preprocessor
        self.augment = augment
        self.metadata = table[table["split"] == split].reset_index(drop=True)
        if self.metadata.empty:
            raise ValueError(f"split {split!r} has no images in {folder}")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> Sample:
        row = self.metadata.iloc[index]
        image, _ = self.preprocessor(self.folder / str(row["file_path"]), self.augment)
        return image, int(row["label"])

    @property
    def labels(self) -> list[int]:
        """Labels of all images, in dataset order."""
        return [int(label) for label in self.metadata["label"]]

    def regions(self, index: int) -> list[Region]:
        """Ring regions of image ``index`` in preprocessed-image pixels.

        Valid without augmentation, or with augmentation that keeps the image's size and
        geometry.
        """
        image_size, regions = regions_from_json(str(self.metadata.iloc[index]["regions_json"]))
        info, _ = plan_resize(image_size, self.preprocessor.config.image_size)
        return info.apply_to_regions(regions)


class PhotoDataset(Dataset[Sample]):
    """The textbook photos, as indexed by :func:`aliciadata_vision.data.photos.index_photos`.

    Args:
        photos: The photo index (columns ``image_id``, ``file_path``, ``label``, ...).
        preprocessor: The same shared preprocessing as for the synthetic images.
    """

    def __init__(self, photos: pd.DataFrame, preprocessor: Preprocessor) -> None:
        missing = sorted({"image_id", "file_path", "label"} - set(photos.columns))
        if missing:
            raise ValueError(f"photo index lacks columns {missing}")
        self.photos = photos.reset_index(drop=True)
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.photos)

    def __getitem__(self, index: int) -> Sample:
        row = self.photos.iloc[index]
        image, _ = self.preprocessor(Path(str(row["file_path"])))
        return image, int(row["label"])

    @property
    def labels(self) -> list[int]:
        """Labels of all photos, in dataset order."""
        return [int(label) for label in self.photos["label"]]
