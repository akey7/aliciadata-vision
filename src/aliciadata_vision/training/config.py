"""Validated schemas for experiment configs (``configs/experiment/*.yaml``).

Two kinds: :class:`BaselineExperimentConfig` (classical baselines, stage B) and
:class:`CNNExperimentConfig` (a network trained with several seeds, stage D).

An experiment config names the data config (which rendered dataset), the preprocessing
config, the seed, and what to train. Referenced config files are resolved relative to the
project root and copied, resolved, into the run's output folder, so a run records
everything that determined it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aliciadata_vision.models.baselines import BaselineSpec
from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.paths import find_project_root

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def resolve_config_path(path: Path) -> Path:
    """An absolute path as is; a relative one relative to the project root."""
    return path if path.is_absolute() else find_project_root() / path


class BaselineExperimentConfig(BaseModel):
    """Config of a classical-baseline run (``aliciadata_vision.training.fit_baselines``).

    Attributes:
        name: Run name; outputs go to ``output/baselines/<name>/``.
        seed: Seed for the seeded models (stratified dummy, gradient boosting).
        data_config: Data config of the rendered dataset to use (stage 4 output).
        preprocess_config: Shared preprocessing config.
        selection_metric: Validation metric that picks each baseline's hyperparameters.
            Pre-declared; balanced accuracy is the project's primary metric.
        baselines: The baselines, each with its features and grid.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    data_config: Path
    preprocess_config: Path
    selection_metric: Literal["balanced_accuracy"] = "balanced_accuracy"
    baselines: list[BaselineSpec] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_PATTERN.fullmatch(value):
            raise ValueError("name must start with a letter or digit; use only A-Za-z0-9_.-")
        return value

    @model_validator(mode="after")
    def _check_unique(self) -> BaselineExperimentConfig:
        names = [spec.name for spec in self.baselines]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"baseline names must be unique; repeated: {duplicates}")
        return self


def load_baseline_config(path: Path | str) -> BaselineExperimentConfig:
    """Load and validate a baseline experiment config YAML file."""
    return load_yaml_config(path, BaselineExperimentConfig)


class TrainingConfig(BaseModel):
    """Optimization settings of a CNN run (``aliciadata_vision.training.train``).

    Attributes:
        device: ``auto`` (CUDA, then MPS, then CPU) or a specific device.
        batch_size: Images per optimizer step.
        max_epochs: Upper limit on epochs.
        min_epochs: Early stopping cannot end a run before this many epochs, so a run is
            not stopped during an initial plateau.
        early_stopping_patience: Stop after this many epochs without a validation
            balanced-accuracy gain larger than ``min_delta``.
        bn_recalibration_images: Before each validation pass, recompute every BatchNorm
            layer's running statistics on this many training images (a fixed, seeded
            sample; all of them if fewer), with the current weights and no gradients. This
            removes the lag of the running averages behind fast-changing weights. None =
            off. No effect on networks without BatchNorm.
        min_delta: Smallest gain that counts as an improvement.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        scheduler: ``cosine`` (cosine annealing over ``max_epochs``, stepped per epoch) or
            ``none``.
        grad_clip_norm: Clip the gradient's global L2 norm to this value; None = off.
        mixed_precision: float16 autocast with gradient scaling. Used on CUDA only; on MPS
            and CPU the run stays in float32.
        num_workers: DataLoader worker processes (0 = load in the main process). With
            ``cache_images`` they are used only for the one caching pass.
        cache_images: Prepare every training and validation image once (decode, grayscale,
            resize, pad) and keep it in memory as uint8, finishing batches on the device
            (:mod:`aliciadata_vision.training.inputs`). Same results as the standard path,
            faster when the CPU limits training. Memory: about 50 KB per 224 px image.
        deterministic: Request deterministic torch algorithms (slower; see
            :func:`aliciadata_vision.utils.seed.seed_everything` for the CUDA/MPS caveats).
        min_steps_per_epoch: An epoch is at least this many optimizer steps: when one pass
            over the training images is shorter, each epoch makes ``ceil(min_steps_per_epoch
            / steps per pass)`` whole passes before validating (learning curves, stage F4).
            ``max_epochs``, ``min_epochs``, the patience and the cosine schedule then count
            in the same number of steps for every training-set size. None = one pass per
            epoch (also the result whenever one pass is long enough).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    batch_size: int = Field(default=64, ge=1)
    max_epochs: int = Field(default=60, ge=1)
    min_epochs: int = Field(default=1, ge=1)
    early_stopping_patience: int = Field(default=10, ge=1)
    bn_recalibration_images: int | None = Field(default=2000, ge=1)
    min_delta: float = Field(default=0.0, ge=0.0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    scheduler: Literal["cosine", "none"] = "cosine"
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    mixed_precision: bool = True
    num_workers: int = Field(default=4, ge=0)
    cache_images: bool = False
    deterministic: bool = False
    min_steps_per_epoch: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_epochs(self) -> TrainingConfig:
        if self.min_epochs > self.max_epochs:
            raise ValueError("min_epochs must not exceed max_epochs")
        return self


class PrimaryComparison(BaseModel):
    """The pre-declared primary comparison of an experiment (CLAUDE.md, section 9).

    The experiment's seed-averaged ``metric`` on ``dataset`` is compared, by a paired
    bootstrap on the same images, with **either** one classical baseline's **or** another
    CNN experiment's seed-averaged metric (e.g. the same network trained without
    degradation). Everything else is exploratory.

    Attributes:
        baseline: Name of a baseline in the baseline experiment config.
        reference_experiment: Config of the CNN experiment to compare with. It must use
            the same dataset and the same evaluation preprocessing.
        dataset: ``photos`` (the case study) or ``test`` (synthetic test split).
        metric: The primary metric.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline: str | None = Field(default=None, min_length=1)
    reference_experiment: Path | None = None
    dataset: Literal["photos", "test"] = "photos"
    metric: Literal["balanced_accuracy"] = "balanced_accuracy"

    @model_validator(mode="after")
    def _one_reference(self) -> PrimaryComparison:
        if (self.baseline is None) == (self.reference_experiment is None):
            raise ValueError("give exactly one of baseline and reference_experiment")
        return self


class CNNExperimentConfig(BaseModel):
    """Config of a CNN experiment: one network trained with several seeds.

    Attributes:
        name: Experiment name; runs go to ``output/runs/<name>/seed_<seed>/``.
        seeds: One run per seed (at least 5 for headline comparisons).
        data_config: Data config of the rendered dataset (stage 4 output).
        preprocess_config: Preprocessing config; its ``channels`` must match the network.
        network_config: Network config (``configs/model/*.yaml``).
        train_styles: ``aromatic_style`` values used for training **and** validation
            (section 8 depiction-style conditions); None = all images.
        degradation_config: Training-time degradation (``configs/augment/*.yaml``, stage
            F1), applied on the device to training batches only; None = none. Needs the
            preprocessing's ``contrast: none``.
        selection_metric: Validation metric for early stopping and the best checkpoint.
        training: Optimization settings.
        primary_comparison: The pre-declared primary comparison, or None (exploratory).
        train_molecules_per_class: Train on this many molecules of each class (learning
            curves, stage F4): those with ``subset_rank < n``, so every smaller subset is
            inside every larger one. All renders of a chosen molecule are kept (after the
            ``train_styles`` filter). Validation is never subsampled. None = every
            training molecule.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    data_config: Path
    preprocess_config: Path
    network_config: Path
    train_styles: tuple[str, ...] | None = None
    degradation_config: Path | None = None
    selection_metric: Literal["balanced_accuracy"] = "balanced_accuracy"
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    primary_comparison: PrimaryComparison | None = None
    train_molecules_per_class: int | None = Field(default=None, ge=1)

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_PATTERN.fullmatch(value):
            raise ValueError("name must start with a letter or digit; use only A-Za-z0-9_.-")
        return value

    @field_validator("seeds")
    @classmethod
    def _check_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(seed < 0 for seed in value):
            raise ValueError("seeds must be non-negative")
        if len(set(value)) != len(value):
            raise ValueError("seeds must be unique")
        return value

    @field_validator("train_styles")
    @classmethod
    def _check_styles(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is not None and (not value or len(set(value)) != len(value)):
            raise ValueError("train_styles must be a non-empty list of distinct styles")
        return value


def load_cnn_config(path: Path | str) -> CNNExperimentConfig:
    """Load and validate a CNN experiment config YAML file."""
    return load_yaml_config(path, CNNExperimentConfig)
