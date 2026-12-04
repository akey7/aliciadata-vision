"""Validated schema for experiment configs (``configs/experiment/*.yaml``).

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
