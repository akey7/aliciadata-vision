"""Classical baseline classifiers (scikit-learn) and their hyperparameter grids.

The baseline set (decided 2026-12-04; docs/SYSTEM_ARCHITECTURE.md, section 7) is declared
in an experiment config as a list of :class:`BaselineSpec`: a dummy classifier, logistic
regression on pixels or HOG, and histogram gradient boosting on HOG. The small CNN from
scratch is trained with the CNNs (stage D).

Each spec has a small grid of hyperparameters. Every grid point is fitted on the training
split and scored on the validation split; the best by validation balanced accuracy is kept
(ties go to the earlier grid point, so grids list simpler or more regularized settings
first). The test split and the photos play no part in this.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aliciadata_vision.models.features import FeatureConfig

ModelKind = Literal["dummy", "logistic_regression", "hist_gradient_boosting"]
GridValue = float | int | str

# Hyperparameters each model may tune; anything else in a grid is a config error.
TUNABLE: dict[str, frozenset[str]] = {
    "dummy": frozenset({"strategy"}),
    "logistic_regression": frozenset({"C"}),
    "hist_gradient_boosting": frozenset(
        {"learning_rate", "max_iter", "max_leaf_nodes", "l2_regularization", "min_samples_leaf"}
    ),
}
_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class BaselineSpec(BaseModel):
    """One baseline: a model, its input features, and its hyperparameter grid.

    Attributes:
        name: Identifier used in outputs (lowercase letters, digits, underscores).
        model: ``dummy``, ``logistic_regression``, or ``hist_gradient_boosting``.
        features: Image features (:class:`FeatureConfig`). None only for ``dummy``, which
            ignores its input.
        grid: Hyperparameter -> values to try, in order. Empty means the model's defaults.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    model: ModelKind
    features: FeatureConfig | None = None
    grid: dict[str, list[GridValue]] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_PATTERN.fullmatch(value):
            raise ValueError("name must be lowercase letters, digits, and underscores")
        return value

    @model_validator(mode="after")
    def _check_spec(self) -> BaselineSpec:
        if self.model != "dummy" and self.features is None:
            raise ValueError(f"baseline {self.name!r}: {self.model} needs features")
        unknown = sorted(set(self.grid) - TUNABLE[self.model])
        if unknown:
            raise ValueError(
                f"baseline {self.name!r}: {self.model} cannot tune {unknown} "
                f"(allowed: {sorted(TUNABLE[self.model])})"
            )
        for key, values in self.grid.items():
            if not values:
                raise ValueError(f"baseline {self.name!r}: grid {key!r} is empty")
        return self

    def grid_points(self) -> list[dict[str, GridValue]]:
        """Every combination of the grid, first key varying slowest, in listed order."""
        if not self.grid:
            return [{}]
        keys = list(self.grid)
        return [
            dict(zip(keys, values, strict=True))
            for values in itertools.product(*(self.grid[key] for key in keys))
        ]


def build_model(model: ModelKind, params: dict[str, GridValue], seed: int) -> Any:
    """Create an unfitted scikit-learn classifier.

    - ``dummy``: ``DummyClassifier`` (``strategy`` defaults to ``most_frequent``).
    - ``logistic_regression``: standardized features, then L2-penalized logistic
      regression (lbfgs). Deterministic.
    - ``hist_gradient_boosting``: no early stopping (it would carve its own validation set
      out of the training data); seeded.
    """
    if model == "dummy":
        return DummyClassifier(
            strategy=str(params.get("strategy", "most_frequent")), random_state=seed
        )
    if model == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(params.get("C", 1.0)), max_iter=5000),
        )
    if model == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **params)
    raise ValueError(f"unknown model {model!r}")
