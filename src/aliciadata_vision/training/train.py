"""Train a CNN on the synthetic renders, once per seed (stage D).

Plain PyTorch. Each epoch trains on the **train** split and scores the **validation**
split; the checkpoint with the best validation balanced accuracy is kept (ties go to the
earlier epoch), and training stops early after ``early_stopping_patience`` epochs without
improvement. The test split and the photos are never read here: the frozen best
checkpoints are scored once, later, by :mod:`aliciadata_vision.evaluation.evaluate`.

Training and validation images are restricted to the experiment's ``train_styles``
(section 8 depiction-style conditions). Before each validation pass, BatchNorm running
statistics are recomputed on a fixed sample of training images
(``training.bn_recalibration_images``), so evaluation-mode predictions match the current
weights; the saved checkpoints contain these recomputed statistics. Early stopping cannot
end a run before ``training.min_epochs``.

Stage F1: with a ``degradation_config``, training batches (and the BatchNorm recalibration
batches) are degraded on the device (:mod:`aliciadata_vision.training.degradation`);
validation batches never are. With ``training.cache_images``, images are prepared once and
kept in memory (:mod:`aliciadata_vision.training.inputs`). Either one switches to the uint8
input path; without degradation it gives the same network input as the standard path.

Stage F4 (learning curves): ``train_molecules_per_class`` trains on a nested subset of the
training molecules (``subset_rank < n`` per class; validation is never subsampled), and
``training.min_steps_per_epoch`` makes each epoch at least that many optimizer steps by
running whole passes over a small training set before validating. Epoch limits, patience
and the cosine schedule then mean the same number of steps for every subset size.

Writes ``output/runs/<experiment name>/seed_<seed>/``:

- ``config.resolved.yaml``: the experiment, network, preprocessing, and data configs;
- ``environment.json``: Python and package versions, device, git commit, seed;
- ``metrics.csv``: one row per epoch (train loss, validation loss, balanced accuracy,
  ROC-AUC, learning rate, cumulative optimizer steps, seconds);
- ``val_predictions.csv``: the best epoch's validation predictions, per image;
- ``checkpoints/best.pt`` and ``checkpoints/last.pt``: model, optimizer, scheduler and
  scaler state, epoch, config hash, metrics, and the settings needed to rebuild the model;
- ``summary.json``: best epoch and score, epochs run, image counts, data hash.

Usage::

    uv run python -m aliciadata_vision.training.train \\
        --config configs/experiment/small_cnn_mixed.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import DataConfig, load_data_config
from aliciadata_vision.data.datasets import (
    METADATA_FILE,
    SyntheticImageDataset,
    load_image_metadata,
)
from aliciadata_vision.data.preprocess import (
    PreprocessConfig,
    Preprocessor,
    load_preprocess_config,
)
from aliciadata_vision.evaluation.metrics import balanced_accuracy, roc_auc
from aliciadata_vision.models.networks import (
    NetworkConfig,
    ResNetConfig,
    build_network,
    count_parameters,
    load_network_config,
)
from aliciadata_vision.training.config import (
    CNNExperimentConfig,
    load_cnn_config,
    resolve_config_path,
)
from aliciadata_vision.training.degradation import (
    DegradationConfig,
    Degrader,
    load_degradation_config,
)
from aliciadata_vision.training.inputs import BatchFinisher, PreparedImages, cache_images
from aliciadata_vision.utils.device import describe_device, get_device
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit
from aliciadata_vision.utils.seed import make_generator, make_rng, seed_everything, seed_worker

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "runs"
FIT_SPLIT = "train"
EVAL_SPLIT = "val"
CHECKPOINT_DIR = "checkpoints"
BEST_CHECKPOINT = "best.pt"
LAST_CHECKPOINT = "last.pt"
SUMMARY_FILE = "summary.json"
THRESHOLD = 0.5
SUBSET_COLUMN = "subset_rank"

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
# Turns a batch already on the device into network input (the uint8 input path).
Prepare = Callable[[torch.Tensor], torch.Tensor]


def seed_dir(output_dir: Path, experiment: str, seed: int) -> Path:
    """Run folder of one seed: ``<output>/runs/<experiment>/seed_<seed>``."""
    return output_dir / OUTPUT_SUBDIR / experiment / f"seed_{seed}"


def filter_styles(metadata: pd.DataFrame, styles: Sequence[str] | None) -> pd.DataFrame:
    """Keep the rows whose ``aromatic_style`` is in ``styles`` (all rows if None).

    Raises:
        ValueError: If the column is missing or a requested style has no images.
    """
    if styles is None:
        return metadata
    if "aromatic_style" not in metadata.columns:
        raise ValueError("train_styles needs the aromatic_style metadata column")
    present = set(metadata["aromatic_style"].astype(str))
    missing = sorted(set(styles) - present)
    if missing:
        raise ValueError(f"no images with aromatic_style {missing} (present: {sorted(present)})")
    keep = metadata["aromatic_style"].astype(str).isin(list(styles))
    return metadata[keep].reset_index(drop=True)


def training_molecules_per_class(metadata: pd.DataFrame) -> dict[int, int]:
    """Number of distinct training molecules (``source_id``) of each label."""
    train = metadata[metadata["split"] == FIT_SPLIT]
    counts = train.groupby("label")["source_id"].nunique()
    return {int(str(label)): int(n) for label, n in counts.items()}


def select_training_subset(metadata: pd.DataFrame, molecules_per_class: int | None) -> pd.DataFrame:
    """Keep the first ``molecules_per_class`` training molecules of each class.

    A molecule is kept if its ``subset_rank`` (a seeded random order within each class,
    from the split stage) is below ``molecules_per_class``, so the subsets are nested.
    Every render of a kept molecule stays; rows of the other splits are untouched. Apply
    it after :func:`filter_styles`, so the count is of molecules that still have images.

    Args:
        metadata: Image metadata (one row per image) with ``split``, ``label``,
            ``source_id`` and ``subset_rank``.
        molecules_per_class: Molecules per class to keep; None = all rows unchanged.

    Raises:
        ValueError: If ``subset_rank`` is missing or a class would get fewer molecules
            than asked (it has too few, or some of its ranks have no images).
    """
    if molecules_per_class is None:
        return metadata
    if SUBSET_COLUMN not in metadata.columns:
        raise ValueError("train_molecules_per_class needs the subset_rank metadata column")
    is_train = metadata["split"] == FIT_SPLIT
    ranks = metadata[SUBSET_COLUMN].astype(int)
    keep = ~is_train | ((ranks >= 0) & (ranks < molecules_per_class))
    subset = metadata[keep].reset_index(drop=True)
    available = training_molecules_per_class(metadata)
    chosen = training_molecules_per_class(subset)
    for label in sorted(available):
        if chosen.get(label, 0) != molecules_per_class:
            raise ValueError(
                f"class {label}: asked for {molecules_per_class} training molecules, got "
                f"{chosen.get(label, 0)} (the class has {available[label]})"
            )
    return subset


def passes_per_epoch(steps_per_pass: int, min_steps_per_epoch: int | None) -> int:
    """Whole passes over the training set per epoch, so an epoch has enough steps.

    ``ceil(min_steps_per_epoch / steps_per_pass)``, at least 1; 1 when the floor is None.
    """
    if min_steps_per_epoch is None or steps_per_pass >= min_steps_per_epoch:
        return 1
    return math.ceil(min_steps_per_epoch / max(steps_per_pass, 1))


def make_loader(
    dataset: Dataset[tuple[torch.Tensor, int]],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader[tuple[torch.Tensor, int]]:
    """A DataLoader with seeded shuffling and seeded workers."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def _amp_enabled(mixed_precision: bool, device: torch.device) -> bool:
    # float16 autocast with gradient scaling is used on CUDA only. MPS autocast support
    # differs between ops, and CPU float16 is slow, so both stay in float32.
    return mixed_precision and device.type == "cuda"


def _on_device(images: torch.Tensor, device: torch.device, prepare: Prepare | None) -> torch.Tensor:
    images = images.to(device, non_blocking=True)
    return images if prepare is None else prepare(images)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    use_amp: bool,
    grad_clip_norm: float | None,
    prepare: Prepare | None = None,
) -> float:
    """One pass over ``loader``; returns the mean training loss per image.

    ``prepare``, if given, turns each batch into network input on the device (the uint8
    path of :mod:`aliciadata_vision.training.inputs`, with degradation for training).
    """
    model.train()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total, count = 0.0, 0
    for images, labels in loader:
        images = _on_device(images, device, prepare)
        targets = labels.to(device, dtype=torch.float32, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(images), targets)
        scaler.scale(loss / len(targets)).backward()
        if grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach())
        count += len(targets)
    return total / max(count, 1)


def recalibrate_batch_norm(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    prepare: Prepare | None = None,
) -> int:
    """Recompute the running statistics of the BatchNorm layers that are being trained.

    The running averages are reset and replaced by the equal-weighted average over the
    loader's batches of each batch's mean and variance, computed with the current weights
    in training mode, without gradients and in float32. The weights are not changed.
    Dropout layers come after the last BatchNorm in every network here, so they do not
    affect the statistics.

    Only layers that are in training mode after ``model.train()`` are recalibrated. Frozen
    layers of a transfer-learning network stay in evaluation mode, so their ImageNet
    statistics are kept.

    ``prepare`` is applied to each batch as in training (with degradation, if any), so the
    statistics describe the images the network is trained on.

    Returns:
        The number of images used (0 if no BatchNorm layer is trained; the model is then
        left untouched).
    """
    batch_norms = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    was_training = model.training
    model.train()
    layers = [m for m in model.modules() if isinstance(m, batch_norms) and m.training]
    if not layers:
        model.train(was_training)
        return 0
    momenta = [layer.momentum for layer in layers]
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None  # cumulative (equal-weighted) average over the batches
    count = 0
    with torch.no_grad():
        for images, _ in loader:
            model(_on_device(images, device, prepare))
            count += len(images)
    for layer, momentum in zip(layers, momenta, strict=True):
        layer.momentum = momentum
    model.train(was_training)
    return count


def predict_logits(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    prepare: Prepare | None = None,
) -> tuple[IntArray, FloatArray]:
    """Raw logits of every image of ``loader`` (in order), in float32, without gradients.

    Logits keep the ranking of images whose probabilities round to exactly 0 or 1
    (``|logit|`` above about 37), so rank metrics should use them. ``prepare`` turns
    uint8 batches into network input (never degrading: pass an evaluation function).

    Returns:
        Labels ``(N,)`` and logits ``(N,)``.
    """
    model.eval()
    labels: list[IntArray] = []
    logits: list[FloatArray] = []
    with torch.no_grad():
        for images, batch_labels in loader:
            out = model(_on_device(images, device, prepare)).float()
            logits.append(out.cpu().numpy().astype(np.float64))
            labels.append(batch_labels.numpy().astype(np.int64))
    if not logits:
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    return np.concatenate(labels), np.concatenate(logits)


def sigmoid(z: FloatArray) -> FloatArray:
    """Probability of class 1 from logits, accurate and overflow-free for any ``z``.

    Uses ``e = exp(-|z|)`` (never overflows): ``1 / (1 + e)`` for ``z >= 0`` and
    ``e / (1 + e)`` for ``z < 0``. Both keep full relative precision, so small
    probabilities of very negative logits are not lost to cancellation. ``sigmoid(0)`` is
    exactly 0.5.
    """
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(-np.abs(z))
    return np.asarray(np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e)), dtype=np.float64)


def predict(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    prepare: Prepare | None = None,
) -> tuple[IntArray, FloatArray, float]:
    """Score every image of ``loader`` (in order) in float32, without gradients.

    Returns:
        Labels ``(N,)``, probabilities of class 1 ``(N,)``, and the mean BCE loss.
    """
    y, z = predict_logits(model, loader, device, prepare)
    if len(z) == 0:
        return y, z, float("nan")
    proba = sigmoid(z)
    # Numerically stable BCE from logits: max(z, 0) - z * y + log(1 + exp(-|z|)).
    loss = float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))
    return y, proba, loss


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a checkpoint written by :func:`train_seed` (tensors and plain data only)."""
    payload: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    return payload


def config_hash(resolved: dict[str, Any]) -> str:
    """SHA-256 of the resolved configs (JSON with sorted keys)."""
    return hashlib.sha256(json.dumps(resolved, sort_keys=True).encode("utf-8")).hexdigest()


def _resolved_configs(
    config: CNNExperimentConfig,
) -> tuple[dict[str, Any], NetworkConfig, PreprocessConfig, DataConfig, DegradationConfig | None]:
    data_config = load_data_config(resolve_config_path(config.data_config))
    preprocess_config = load_preprocess_config(resolve_config_path(config.preprocess_config))
    network_config = load_network_config(resolve_config_path(config.network_config))
    if network_config.in_channels != preprocess_config.channels:
        raise ValueError(
            f"the network expects {network_config.in_channels} channel(s) but the "
            f"preprocessing produces {preprocess_config.channels}"
        )
    # All four transfer-learning regimes see the same input, the one the ImageNet weights
    # expect, so they differ only in initialization and in what is trained.
    if isinstance(network_config, ResNetConfig) and preprocess_config.normalize != "imagenet":
        raise ValueError("ResNet networks need ImageNet-normalized input (normalize: imagenet)")
    experiment = config.model_dump(mode="json")
    # The stage F4 settings are left out when unset, so the resolved config and its hash
    # stay what they were before the settings existed.
    if config.train_molecules_per_class is None:
        del experiment["train_molecules_per_class"]
    if config.training.min_steps_per_epoch is None:
        del experiment["training"]["min_steps_per_epoch"]
    resolved = {
        "experiment": experiment,
        "network": network_config.model_dump(mode="json"),
        "preprocess": preprocess_config.model_dump(mode="json"),
        "data": data_config.model_dump(mode="json"),
    }
    degradation: DegradationConfig | None = None
    if config.degradation_config is not None:
        degradation = load_degradation_config(resolve_config_path(config.degradation_config))
        if preprocess_config.contrast != "none":
            raise ValueError(
                "degradation needs the preprocessing's contrast: none (a contrast step must "
                "come after the degradation, as it comes after the photos' real degradation)"
            )
        resolved["degradation"] = degradation.model_dump(mode="json")
    return resolved, network_config, preprocess_config, data_config, degradation


def train_seed(
    config: CNNExperimentConfig,
    seed: int,
    *,
    data_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
    commit: str | None = None,
) -> dict[str, Any]:
    """Train one seed of ``config`` and write its run folder.

    Args:
        config: The experiment.
        seed: The seed to train.
        data_dir: The ``data/`` root.
        output_dir: The ``output/`` root.
        overwrite: Replace an existing run folder.
        commit: Git commit to record. :func:`run` reads it once when it starts, because
            the code is loaded once per process: a commit made while training runs must
            not be recorded for the later seeds. None = read it now.

    Returns:
        The run summary (also written to ``summary.json``).

    Raises:
        FileExistsError: If the run folder has results and ``overwrite`` is False.
        ValueError: If a split lacks a class or the configs do not fit together.
    """
    run_dir = seed_dir(output_dir, config.name, seed)
    has_results = (run_dir / SUMMARY_FILE).exists() or (run_dir / CHECKPOINT_DIR).exists()
    if has_results and not overwrite:
        raise FileExistsError(f"{run_dir} already has results; use --overwrite")

    resolved, network_config, preprocess_config, data_config, degradation = _resolved_configs(
        config
    )
    digest = config_hash(resolved)
    training = config.training
    seed_everything(seed, deterministic=training.deterministic)
    device = get_device(training.device)

    folder = data_dir / "processed" / data_config.name
    metadata_sha256 = file_sha256(folder / METADATA_FILE)
    metadata = filter_styles(load_image_metadata(folder), config.train_styles)
    metadata = select_training_subset(metadata, config.train_molecules_per_class)
    preprocessor = Preprocessor(preprocess_config)
    train_set = SyntheticImageDataset(folder, FIT_SPLIT, preprocessor, metadata=metadata)
    val_set = SyntheticImageDataset(folder, EVAL_SPLIT, preprocessor, metadata=metadata)
    for split, dataset in ((FIT_SPLIT, train_set), (EVAL_SPLIT, val_set)):
        if len(set(dataset.labels)) < 2:
            raise ValueError(f"the {split} split lacks a class")

    # Standard path: finished float tensors from the workers. uint8 path (cache and/or
    # degradation): prepared images, finished (and degraded) on the device.
    finisher: BatchFinisher | None = None
    train_source: Dataset[tuple[torch.Tensor, int]] = train_set
    val_source: Dataset[tuple[torch.Tensor, int]] = val_set
    num_workers = training.num_workers
    if training.cache_images or degradation is not None:
        degrader: Degrader | None = None
        if degradation is not None:
            fonts = [data_dir / font.path for font in data_config.render.fonts]
            degrader = Degrader(
                degradation,
                device,
                fonts=fonts,
                image_size=preprocess_config.image_size,
                seed=seed,
            )
        finisher = BatchFinisher(preprocess_config, degrader)
        train_source, val_source = PreparedImages(train_set), PreparedImages(val_set)
        if training.cache_images:
            cache_args = {"batch_size": training.batch_size, "num_workers": num_workers}
            train_source = cache_images(train_source, **cache_args)
            val_source = cache_images(val_source, **cache_args)
            num_workers = 0  # batches are slices of in-memory tensors
    train_prepare = finisher.train_batch if finisher is not None else None
    eval_prepare = finisher.eval_batch if finisher is not None else None

    loader_args: dict[str, Any] = {
        "batch_size": training.batch_size,
        "seed": seed,
        "num_workers": num_workers,
        "device": device,
    }
    train_loader = make_loader(train_source, shuffle=True, **loader_args)
    val_loader = make_loader(val_source, shuffle=False, **loader_args)
    calibration_loader: DataLoader[tuple[torch.Tensor, int]] | None = None
    if training.bn_recalibration_images is not None:
        # The same seeded sample of training images every epoch.
        n_calibration = min(training.bn_recalibration_images, len(train_set))
        chosen = make_rng(seed).choice(len(train_set), size=n_calibration, replace=False)
        calibration_set = Subset(train_source, sorted(int(i) for i in chosen))
        calibration_loader = make_loader(calibration_set, shuffle=False, **loader_args)

    steps_per_pass = len(train_loader)
    passes = passes_per_epoch(steps_per_pass, training.min_steps_per_epoch)

    model = build_network(network_config).to(device)
    # Frozen parameters (transfer-learning regimes) are left out of the optimizer, so
    # weight decay cannot move them either.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=training.learning_rate, weight_decay=training.weight_decay
    )
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    if training.scheduler == "cosine":
        # Stepped after every pass, so it spans max_epochs whatever the passes per epoch.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, training.max_epochs * passes
        )
    use_amp = _amp_enabled(training.mixed_precision, device)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    logger.info(
        "%s seed %d: %d train / %d val images, %d parameters, device %s, AMP %s, "
        "degradation %s, cache %s, %d pass(es) of %d steps per epoch",
        config.name,
        seed,
        len(train_set),
        len(val_set),
        count_parameters(model),
        device,
        use_amp,
        degradation.name if degradation is not None else "none",
        training.cache_images,
        passes,
        steps_per_pass,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / CHECKPOINT_DIR).mkdir(exist_ok=True)
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    if commit is None:
        commit = git_commit()
    environment = {
        **environment_summary(),
        "device": describe_device(device),
        "git_commit": commit,
        "seed": seed,
    }
    (run_dir / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )

    history: list[dict[str, Any]] = []
    best_score, best_epoch = -math.inf, 0
    best_proba: FloatArray | None = None
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, training.max_epochs + 1):
        epoch_start = time.perf_counter()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        pass_losses = []
        for _ in range(passes):
            pass_losses.append(
                train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    scaler,
                    device,
                    use_amp=use_amp,
                    grad_clip_norm=training.grad_clip_norm,
                    prepare=train_prepare,
                )
            )
            if scheduler is not None:
                scheduler.step()
        train_loss = float(np.mean(pass_losses))  # passes have equal sizes
        if calibration_loader is not None:
            recalibrate_batch_norm(model, calibration_loader, device, train_prepare)
        y_val, proba, val_loss = predict(model, val_loader, device, eval_prepare)
        pred = (proba >= THRESHOLD).astype(np.int64)
        score = balanced_accuracy(y_val, pred)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_balanced_accuracy": score,
            "val_roc_auc": roc_auc(y_val, proba),
            "learning_rate": learning_rate,
            "optimizer_steps": epoch * passes * steps_per_pass,
            "seconds": round(time.perf_counter() - epoch_start, 2),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "metrics.csv", index=False)
        improved = score > best_score + training.min_delta
        checkpoint = {
            "experiment": config.name,
            "seed": seed,
            "epoch": epoch,
            "config_hash": digest,
            "metrics": row,
            "network_config": network_config.model_dump(mode="json"),
            "preprocess_config": preprocess_config.model_dump(mode="json"),
            "train_styles": list(config.train_styles) if config.train_styles else None,
            "degradation_config": (
                degradation.model_dump(mode="json") if degradation is not None else None
            ),
            "metadata_sha256": metadata_sha256,
            "train_molecules_per_class": config.train_molecules_per_class,
            "passes_per_epoch": passes,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict(),
        }
        torch.save(checkpoint, run_dir / CHECKPOINT_DIR / LAST_CHECKPOINT)
        if improved:
            best_score, best_epoch, best_proba, stale = score, epoch, proba, 0
            torch.save(checkpoint, run_dir / CHECKPOINT_DIR / BEST_CHECKPOINT)
        else:
            stale += 1
        logger.info(
            "  epoch %d: train loss %.4f, val loss %.4f, val BA %.4f, ROC-AUC %.4f%s",
            epoch,
            train_loss,
            val_loss,
            score,
            row["val_roc_auc"],
            " (best)" if improved else "",
        )
        if epoch >= training.min_epochs and stale >= training.early_stopping_patience:
            logger.info("  early stop: no improvement for %d epochs", stale)
            break

    if best_proba is None:  # epoch 1 always improves on -inf unless the score is NaN
        raise RuntimeError("no epoch produced a valid validation score")
    val_frame = val_set.metadata
    pd.DataFrame(
        {
            "image_id": val_frame["image_id"],
            "source_id": val_frame["source_id"],
            "label": val_set.labels,
            "probability": best_proba,
            "predicted": (best_proba >= THRESHOLD).astype(np.int64),
        }
    ).to_csv(run_dir / "val_predictions.csv", index=False)
    summary: dict[str, Any] = {
        "experiment": config.name,
        "seed": seed,
        "dataset": data_config.name,
        "data_version": data_config.data_version,
        "metadata_sha256": metadata_sha256,
        "train_styles": list(config.train_styles) if config.train_styles else None,
        "degradation": degradation.name if degradation is not None else None,
        "degradation_families": degradation.enabled_families() if degradation else [],
        "cache_images": training.cache_images,
        "fit_split": FIT_SPLIT,
        "selection_split": EVAL_SPLIT,
        "selection_metric": config.selection_metric,
        "test_split_used": False,
        "photos_used": False,
        "images": {FIT_SPLIT: len(train_set), EVAL_SPLIT: len(val_set)},
        "molecules": {
            FIT_SPLIT: int(train_set.metadata["source_id"].nunique()),
            EVAL_SPLIT: int(val_set.metadata["source_id"].nunique()),
        },
        "train_molecules_per_class": config.train_molecules_per_class,
        "train_molecules_by_label": {
            str(label): n for label, n in training_molecules_per_class(metadata).items()
        },
        "steps_per_pass": steps_per_pass,
        "passes_per_epoch": passes,
        "optimizer_steps": len(history) * passes * steps_per_pass,
        "parameters": count_parameters(model),
        "parameters_total": count_parameters(model, trainable_only=False),
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_score,
        "epochs_run": len(history),
        "stopped_early": len(history) < training.max_epochs,
        "train_seconds": round(time.perf_counter() - started, 1),
        "config_hash": digest,
        "git_commit": commit,
    }
    (run_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "%s seed %d: best epoch %d, val balanced accuracy %.4f",
        config.name,
        seed,
        best_epoch,
        best_score,
    )
    return summary


def run(
    config: CNNExperimentConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    seeds: Sequence[int] | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Train every seed of ``config`` (or only ``seeds``); returns the run summaries.

    Raises:
        ValueError: If a requested seed is not in the config.
    """
    chosen = list(config.seeds) if seeds is None else list(seeds)
    unknown = sorted(set(chosen) - set(config.seeds))
    if unknown:
        raise ValueError(f"seeds {unknown} are not in the config's seeds {list(config.seeds)}")
    commit = git_commit()  # once: every seed runs the code loaded at this moment
    return [
        train_seed(
            config,
            seed,
            data_dir=data_dir,
            output_dir=output_dir,
            overwrite=overwrite,
            commit=commit,
        )
        for seed in chosen
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train a CNN experiment (stage D).")
    parser.add_argument("--config", required=True, type=Path, help="CNN experiment config.")
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        help="Train only this seed (repeatable); default: every seed in the config.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing runs.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_cnn_config(args.config),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        seeds=args.seed,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
