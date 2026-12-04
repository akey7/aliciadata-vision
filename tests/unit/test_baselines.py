"""Tests for baseline specs, model construction, and the experiment config."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from aliciadata_vision.models.baselines import BaselineSpec, build_model
from aliciadata_vision.models.features import FeatureConfig
from aliciadata_vision.training.config import (
    BaselineExperimentConfig,
    load_baseline_config,
    resolve_config_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PIXELS = FeatureConfig(kind="pixels")


def test_grid_points_in_listed_order() -> None:
    spec = BaselineSpec(
        name="hgb",
        model="hist_gradient_boosting",
        features=PIXELS,
        grid={"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]},
    )
    assert spec.grid_points() == [
        {"learning_rate": 0.05, "max_leaf_nodes": 15},
        {"learning_rate": 0.05, "max_leaf_nodes": 31},
        {"learning_rate": 0.1, "max_leaf_nodes": 15},
        {"learning_rate": 0.1, "max_leaf_nodes": 31},
    ]
    assert BaselineSpec(name="d", model="dummy").grid_points() == [{}]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": "logistic_regression"}, "needs features"),
        (
            {"model": "logistic_regression", "features": PIXELS, "grid": {"penalty": ["l1"]}},
            "cannot tune",
        ),
        ({"model": "dummy", "grid": {"strategy": []}}, "is empty"),
        ({"model": "dummy", "name": "Bad-Name"}, "lowercase"),
    ],
)
def test_invalid_specs(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        BaselineSpec.model_validate({"name": "x", **kwargs})


def test_build_models() -> None:
    dummy = build_model("dummy", {"strategy": "stratified"}, seed=3)
    assert isinstance(dummy, DummyClassifier)
    assert dummy.strategy == "stratified"
    assert dummy.random_state == 3

    logreg = build_model("logistic_regression", {"C": 0.1}, seed=0)
    assert isinstance(logreg, Pipeline)
    assert logreg[-1].C == 0.1

    hgb = build_model("hist_gradient_boosting", {"max_leaf_nodes": 15}, seed=7)
    assert isinstance(hgb, HistGradientBoostingClassifier)
    assert hgb.max_leaf_nodes == 15
    assert hgb.early_stopping is False
    assert hgb.random_state == 7


def test_repository_experiment_config() -> None:
    config = load_baseline_config(REPO_ROOT / "configs" / "experiment" / "baselines.yaml")
    names = [spec.name for spec in config.baselines]
    assert names == [
        "dummy_most_frequent",
        "dummy_stratified",
        "logreg_pixels",
        "logreg_hog",
        "hgb_hog",
    ]
    assert config.selection_metric == "balanced_accuracy"
    assert resolve_config_path(config.data_config).is_file()
    assert resolve_config_path(config.preprocess_config).is_file()


def test_duplicate_baseline_names_rejected() -> None:
    spec = {"name": "d", "model": "dummy"}
    with pytest.raises(ValidationError, match="unique"):
        BaselineExperimentConfig.model_validate(
            {
                "name": "x",
                "seed": 0,
                "data_config": "a.yaml",
                "preprocess_config": "b.yaml",
                "baselines": [spec, spec],
            }
        )


def test_absolute_paths_are_kept(tmp_path: Path) -> None:
    assert resolve_config_path(tmp_path / "a.yaml") == tmp_path / "a.yaml"
