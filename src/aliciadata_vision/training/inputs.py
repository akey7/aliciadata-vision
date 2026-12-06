"""The uint8 input path for training: optional image cache, finishing on the device (stage F1).

The standard path (:class:`~aliciadata_vision.data.preprocess.Preprocessor` in DataLoader
workers) produces finished float tensors on the CPU. This path splits the same steps in two:

1. **On the CPU, once per image:** EXIF orientation, grayscale, contrast step, resize and
   padding (:meth:`Preprocessor.prepare`), kept as uint8 ``(1, S, S)``. With
   ``cache_images`` these are computed once, in a first pass, and held in memory
   (about 50 KB per 224 x 224 image), so later epochs read no files.
2. **On the training device, per batch** (:class:`BatchFinisher`): conversion to [0, 1],
   optional degradation (:class:`~aliciadata_vision.training.degradation.Degrader`, training
   batches only), the copy to 3 channels, and ImageNet normalization.

Without degradation the result equals the standard path's: the same float32 operations
in the same order (a unit test checks agreement to within 1e-6). Evaluation
(:mod:`aliciadata_vision.evaluation`) keeps the standard path.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from aliciadata_vision.data.datasets import SyntheticImageDataset
from aliciadata_vision.data.preprocess import IMAGENET_MEAN, IMAGENET_STD, PreprocessConfig
from aliciadata_vision.training.degradation import Degrader

logger = logging.getLogger(__name__)

Sample = tuple[torch.Tensor, int]


class PreparedImages(Dataset[Sample]):
    """A synthetic split as uint8 images ``(1, S, S)`` after resize and padding.

    Args:
        dataset: The split; its preprocessor's steps 1-4 are applied, nothing after.
    """

    def __init__(self, dataset: SyntheticImageDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        row = self.dataset.metadata.iloc[index]
        prepared, _ = self.dataset.preprocessor.prepare(
            self.dataset.folder / str(row["file_path"]), self.dataset.augment
        )
        array = np.asarray(prepared, dtype=np.uint8).copy()  # mode L -> (S, S)
        return torch.from_numpy(array).unsqueeze(0), int(row["label"])


class CachedImages(Dataset[Sample]):
    """Images and labels held in memory.

    Args:
        images: uint8 ``(N, 1, S, S)``.
        labels: ``(N,)``.
    """

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        if len(images) != len(labels):
            raise ValueError("images and labels differ in length")
        self.images = images
        self.labels = labels.long()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Sample:
        return self.images[index], int(self.labels[index])


def cache_images(dataset: Dataset[Sample], *, batch_size: int, num_workers: int) -> CachedImages:
    """Load every image of ``dataset`` once, in order, and keep them in memory.

    Args:
        dataset: Yields uint8 images ``(1, S, S)`` and labels.
        batch_size: Images per loading batch.
        num_workers: Worker processes for this one pass.

    Returns:
        The same images and labels, in the same order.
    """
    started = time.perf_counter()
    # Its own generator: a DataLoader without one draws its worker seed from torch's global
    # generator, which would shift the run's weight initialization and data order.
    loader: DataLoader[Sample] = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(0),
    )
    images: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for batch_images, batch_labels in loader:
        images.append(batch_images)
        labels.append(batch_labels)
    stacked = torch.cat(images)
    logger.info(
        "Cached %d images (%.0f MB) in %.1f s",
        len(stacked),
        stacked.numel() / 1e6,
        time.perf_counter() - started,
    )
    return CachedImages(stacked, torch.cat(labels))


def to_network_input(images: torch.Tensor, config: PreprocessConfig) -> torch.Tensor:
    """Channel copy and normalization, as in :func:`~aliciadata_vision.data.preprocess.to_tensor`.

    Args:
        images: ``(B, 1, H, W)`` float32 in [0, 1].
        config: The preprocessing settings (``channels``, ``normalize``).

    Returns:
        ``(B, C, H, W)`` float32, ``C = config.channels``; ImageNet-normalized if configured.
    """
    if config.channels == 3:
        images = images.repeat(1, 3, 1, 1)
    if config.normalize == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=images.device)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=images.device)
        images = (images - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    return images


class BatchFinisher(nn.Module):
    """Turns uint8 batches into network input on the device, degrading training batches.

    Args:
        config: The preprocessing settings.
        degrader: Degradation for training batches, or None.
    """

    def __init__(self, config: PreprocessConfig, degrader: Degrader | None = None) -> None:
        super().__init__()
        if degrader is not None and config.contrast != "none":
            raise ValueError(
                "degradation needs contrast: none (a contrast step must follow the "
                "degradation, as it follows the real degradation of the photos)"
            )
        self.config = config
        self.degrader = degrader

    def forward(self, images: torch.Tensor, *, degrade: bool = False) -> torch.Tensor:
        """Finish a batch.

        Args:
            images: uint8 ``(B, 1, H, W)``, already on the device.
            degrade: Apply the degradation (training batches only). Ignored without one.

        Returns:
            ``(B, C, H, W)`` float32 network input.
        """
        if images.dtype != torch.uint8:
            raise TypeError(f"expected uint8 images, got {images.dtype}")
        x = images.float() / 255.0
        if degrade and self.degrader is not None:
            x = self.degrader(x)
        return to_network_input(x, self.config)

    def train_batch(self, images: torch.Tensor) -> torch.Tensor:
        """A training batch: degraded if there is a degrader."""
        return self.forward(images, degrade=True)

    def eval_batch(self, images: torch.Tensor) -> torch.Tensor:
        """A validation batch: never degraded."""
        return self.forward(images, degrade=False)
