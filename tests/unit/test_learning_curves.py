"""Tests for the learning-curve summary (stage F4). Stand-in runs and evaluations are
written to tmp_path only; nothing is trained or scored."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from aliciadata_vision.evaluation.learning_curves import (
    Analysis,
    CurveComparison,
    LearningCurveConfig,
    Point,
    check_regime,
    check_step_floor,
    gap_table,
    load_learning_curve_config,
    primary_result,
    run,
    seed_mean_ba,
)
from aliciadata_vision.training.config import CNNExperimentConfig, load_cnn_config
from aliciadata_vision.utils.paths import find_project_root

SEEDS = (0, 1)
TEST_LABELS = [0, 0, 1, 1]
PHOTO_LABELS = [0, 0, 1, 1]


# ---------------------------------------------------------------------------------------
# Stand-in configs, runs and evaluations
# ---------------------------------------------------------------------------------------


def _shared_files(tmp_path: Path) -> dict[str, str]:
    data = tmp_path / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "name": "tiny",
                "data_version": "2",
                "seed": 0,
                "source": {"path": "raw/x.sdf.gz", "release": "t", "id_property": "ChEBI ID"},
            }
        ),
        encoding="utf-8",
    )
    preprocess = tmp_path / "preprocess.yaml"
    preprocess.write_text("image_size: 32\nchannels: 1\nnormalize: none\n", encoding="utf-8")
    network = tmp_path / "network.yaml"
    network.write_text(
        "kind: small_cnn\nin_channels: 1\nwidths: [4, 8]\nnorm_groups: 4\n", encoding="utf-8"
    )
    return {
        "data_config": str(data),
        "preprocess_config": str(preprocess),
        "network_config": str(network),
    }


def _experiment(
    tmp_path: Path, name: str, size: int | None, learning_rate: float = 0.01
) -> CNNExperimentConfig:
    training: dict[str, object] = {
        "device": "cpu",
        "batch_size": 4,
        "learning_rate": learning_rate,
        "num_workers": 0,
    }
    raw: dict[str, object] = {
        "name": name,
        "seeds": list(SEEDS),
        **_shared_files(tmp_path),
        "train_styles": ["kekule", "circle"],
        "training": training,
    }
    if size is not None:
        raw["train_molecules_per_class"] = size
        training["min_steps_per_epoch"] = 1
        training["cache_images"] = True
    return CNNExperimentConfig.model_validate(raw)


def _write_config(tmp_path: Path, config: CNNExperimentConfig) -> Path:
    path = tmp_path / "configs" / f"{config.name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)), encoding="utf-8"
    )
    return path


def _metadata(data_dir: Path) -> None:
    """Two training molecules per class (two renders each) in the image metadata."""
    folder = data_dir / "processed" / "tiny"
    folder.mkdir(parents=True)
    rows = []
    for label in (0, 1):
        for i in range(4):
            rows.append(
                {
                    "image_id": f"train_{label}_{i}",
                    "file_path": f"images/train_{label}_{i}.png",
                    "source_id": f"M:{label}_{i // 2}",
                    "label": label,
                    "split": "train",
                    "subset_rank": i // 2,
                    "aromatic_style": "circle" if i % 2 else "kekule",
                    "regions_json": "{}",
                }
            )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)


def _write_run(out: Path, name: str, train_images: int) -> None:
    for seed in SEEDS:
        run_dir = out / "runs" / name / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        summary = {
            "images": {"train": train_images, "val": 4},
            "molecules": {"train": train_images // 2, "val": 2},
            "epochs_run": 3,
            "best_epoch": 2,
            "best_val_balanced_accuracy": 0.75,
            "stopped_early": True,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _write_evaluation(out: Path, name: str, predicted: list[int]) -> None:
    """Every seed predicts ``predicted`` on both the test images and the photos."""
    folder = out / "evaluation" / name
    folder.mkdir(parents=True)
    test_rows, photo_rows = [], []
    for seed in SEEDS:
        model = f"{name}_seed{seed}"
        for i, label in enumerate(TEST_LABELS):
            test_rows.append(
                {
                    "run_id": name,
                    "model": model,
                    "image_id": f"t{i}",
                    "source_id": f"M:t{i}",
                    "label": label,
                    "logit": 2.0 * predicted[i] - 1.0 + 0.1 * i,
                    "probability": 0.5,
                    "predicted": predicted[i],
                }
            )
        for i, label in enumerate(PHOTO_LABELS):
            photo_rows.append(
                {
                    "run_id": name,
                    "model": model,
                    "image_id": f"p{i}",
                    "file_path": f"/photos/p{i}.jpg",
                    "label": label,
                    "logit": 2.0 * predicted[i] - 1.0 + 0.1 * i,
                    "probability": 0.5,
                    "predicted": predicted[i],
                }
            )
    # A baseline scored alongside must be ignored.
    test_rows.append({**test_rows[0], "model": "dummy", "predicted": 1 - predicted[0]})
    photo_rows.append({**photo_rows[0], "model": "dummy", "predicted": 1 - predicted[0]})
    pd.DataFrame(test_rows).to_csv(folder / "predictions_test.csv", index=False)
    pd.DataFrame(photo_rows).to_csv(folder / "predictions_photos.csv", index=False)
    (folder / "summary.json").write_text(json.dumps({"photo_set": "unit"}), encoding="utf-8")


def _setup(tmp_path: Path) -> tuple[LearningCurveConfig, Path, Path]:
    """Regime ``good`` is always right; regime ``ones`` always predicts class 1."""
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _metadata(data_dir)
    regimes = []
    for regime, rate, predicted in (("good", 0.01, TEST_LABELS), ("ones", 0.001, [1, 1, 1, 1])):
        paths = []
        for size in (1, None):
            name = f"{regime}_n{size}" if size else f"{regime}_full"
            config = _experiment(tmp_path, name, size, learning_rate=rate)
            paths.append(str(_write_config(tmp_path, config)))
            _write_run(out, name, train_images=4 if size else 8)
            _write_evaluation(out, name, list(predicted))
        regimes.append({"name": regime, "experiments": paths})
    config = LearningCurveConfig.model_validate(
        {
            "name": "unit_curves",
            "regimes": regimes,
            "n_bootstrap": 200,
            "primary_comparison": {"regime": "good", "reference": "ones"},
        }
    )
    return config, data_dir, out


# ---------------------------------------------------------------------------------------
# Config and checks
# ---------------------------------------------------------------------------------------


def test_config_validation() -> None:
    regime = {"name": "a", "experiments": ["x.yaml", "y.yaml"]}
    LearningCurveConfig.model_validate({"name": "c", "regimes": [regime]})
    with pytest.raises(ValidationError, match="repeat"):
        LearningCurveConfig.model_validate({"name": "c", "regimes": [regime, regime]})
    with pytest.raises(ValidationError, match="more than one regime"):
        LearningCurveConfig.model_validate(
            {"name": "c", "regimes": [regime, {**regime, "name": "b"}]}
        )
    with pytest.raises(ValidationError, match="unknown regimes"):
        LearningCurveConfig.model_validate(
            {
                "name": "c",
                "regimes": [regime],
                "primary_comparison": {"regime": "a", "reference": "z"},
            }
        )
    with pytest.raises(ValidationError, match="must differ"):
        LearningCurveConfig.model_validate(
            {
                "name": "c",
                "regimes": [regime],
                "primary_comparison": {"regime": "a", "reference": "a"},
            }
        )
    with pytest.raises(ValidationError):
        LearningCurveConfig.model_validate(
            {"name": "c", "regimes": [{"name": "a", "experiments": ["x.yaml"]}]}
        )


def test_check_regime(tmp_path: Path) -> None:
    small, full = _experiment(tmp_path, "a_n1", 1), _experiment(tmp_path, "a_full", None)
    check_regime([small, full])  # differ only in the subset and step settings
    with pytest.raises(ValueError, match="training"):
        check_regime([small, _experiment(tmp_path, "b_full", None, learning_rate=0.5)])
    with pytest.raises(ValueError, match="same size"):
        check_regime([small, _experiment(tmp_path, "a2_n1", 1)])


def test_check_step_floor(tmp_path: Path) -> None:
    small = _experiment(tmp_path, "a_n1", 1).model_copy(
        update={
            "training": _experiment(tmp_path, "a_n1", 1).training.model_copy(
                update={"min_steps_per_epoch": 10}
            )
        }
    )
    full = _experiment(tmp_path, "a_full", None)
    long_enough = [{"experiment": "a_full", "steps_per_pass": 12}]
    check_step_floor("a", long_enough, [small, full])
    with pytest.raises(ValueError, match="below the floor of 10"):
        check_step_floor("a", [{"experiment": "a_full", "steps_per_pass": 9}], [small, full])


# ---------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------


def test_seed_mean_ba() -> None:
    y = np.array([0, 0, 1, 1])
    correct = np.array([[True, True, True, False], [True, False, True, True]])
    weights = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 1.0, 1.0]])
    # Seed 1: (1 + 0.5) / 2; seed 2: (0.5 + 1) / 2. Second weighting: seed 1 (1 + 0.5) / 2,
    # seed 2 (0 + 1) / 2.
    np.testing.assert_allclose(seed_mean_ba(weights, y, correct), [0.75, 0.625])


def test_primary_and_gap_by_hand(tmp_path: Path) -> None:
    def point(regime: str, size: int) -> Point:
        config = _experiment(tmp_path, f"{regime}_{size}", size)
        return Point(regime, config, size, {0: size, 1: size}, {}, {})

    points = [point("a", 1), point("a", 2), point("b", 1), point("b", 2)]
    full = {
        ("a_1", "test"): 0.9,
        ("a_2", "test"): 1.0,
        ("b_1", "test"): 0.6,
        ("b_2", "test"): 0.8,
        ("a_1", "photos"): 0.7,
        ("a_2", "photos"): 0.9,
        ("b_1", "photos"): 0.5,
        ("b_2", "photos"): 0.5,
    }
    boot = {key: np.full(3, value) for key, value in full.items()}
    analysis = Analysis(full, {}, boot)
    result = primary_result(CurveComparison(regime="a", reference="b"), points, analysis)
    # Differences 0.3 and 0.2 at the two sizes: mean 0.25.
    assert result["sizes"] == [1, 2]
    assert result["difference"] == pytest.approx(0.25)
    assert result["regime_value"] == pytest.approx(0.95)
    assert result["reference_value"] == pytest.approx(0.7)
    assert result["difference_ci_low"] == pytest.approx(0.25)
    assert result["p_value"] == 0.0
    assert [r["difference"] for r in result["per_size"]] == pytest.approx([0.3, 0.2])

    gap = gap_table(points, analysis)
    assert list(gap["gap"]) == pytest.approx([0.2, 0.1, 0.1, 0.3])
    assert list(gap["gap_ci_low"]) == pytest.approx([0.2, 0.1, 0.1, 0.3])


# ---------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------


def test_run_end_to_end(tmp_path: Path) -> None:
    config, data_dir, out = _setup(tmp_path)
    summary = run(config, data_dir=data_dir, output_dir=out)
    folder = out / "learning_curves" / "unit_curves"
    for name in (
        "points.csv",
        "gap.csv",
        "differences.csv",
        "training.csv",
        "primary.json",
        "summary.json",
        "learning_curves.png",
    ):
        assert (folder / name).is_file(), name
    assert summary["sizes"] == [1, 2]  # the full point: 2 molecules per class
    assert summary["photo_set"] == "unit"
    assert summary["images"] == {"test": 4, "photos": 4}

    points = pd.read_csv(folder / "points.csv")
    assert len(points) == 2 * 2 * 2  # regimes x sizes x datasets
    good = points[points["regime"] == "good"]
    ones = points[points["regime"] == "ones"]
    assert (good["balanced_accuracy_mean"] == 1.0).all()
    assert (ones["balanced_accuracy_mean"] == 0.5).all()  # the dummy rows were ignored
    assert list(points["full_data"]) == [False, False, True, True] * 2

    primary = json.loads((folder / "primary.json").read_text(encoding="utf-8"))
    assert primary["difference"] == pytest.approx(0.5)
    assert primary["difference_ci_low"] == pytest.approx(0.5)
    assert primary["p_value"] == 0.0
    assert (primary["regime"], primary["reference"], primary["dataset"]) == (
        "good",
        "ones",
        "test",
    )

    training = pd.read_csv(folder / "training.csv")
    assert len(training) == 2 * 2 * len(SEEDS)
    # Old-style summaries: one pass per epoch of ceil(images / batch) steps.
    assert set(training["steps_per_pass"]) == {1, 2}
    assert (training["optimizer_steps"] == 3 * training["steps_per_pass"]).all()

    differences = pd.read_csv(folder / "differences.csv")
    assert len(differences) == 2 * 2  # datasets x sizes, one pair
    assert (differences["status"] == "exploratory").all()

    with pytest.raises(FileExistsError, match="--overwrite"):
        run(config, data_dir=data_dir, output_dir=out)


def test_run_rejects_mismatched_images(tmp_path: Path) -> None:
    config, data_dir, out = _setup(tmp_path)
    path = out / "evaluation" / "ones_full" / "predictions_photos.csv"
    table = pd.read_csv(path)
    table.loc[table["image_id"] == "p3", "image_id"] = "p9"  # another photo set
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="other images"):
        run(config, data_dir=data_dir, output_dir=out)


def test_run_needs_every_evaluation(tmp_path: Path) -> None:
    config, data_dir, out = _setup(tmp_path)
    (out / "evaluation" / "good_n1" / "predictions_test.csv").unlink()
    with pytest.raises(FileNotFoundError, match="evaluate good_n1"):
        run(config, data_dir=data_dir, output_dir=out)


# ---------------------------------------------------------------------------------------
# Repository configs
# ---------------------------------------------------------------------------------------


def test_repository_learning_curve_config() -> None:
    root = find_project_root()
    config = load_learning_curve_config(root / "configs" / "learning_curve" / "resnet18_v1.yaml")
    names = [r.name for r in config.regimes]
    assert names == ["pretrained_full", "scratch", "pretrained_full_degrade"]
    primary = config.primary_comparison
    assert primary is not None
    assert (primary.regime, primary.reference, primary.dataset, primary.metric) == (
        "pretrained_full",
        "scratch",
        "test",
        "balanced_accuracy",
    )
    for regime in config.regimes:
        configs = [load_cnn_config(root / p) for p in regime.experiments]
        check_regime(configs)
        sizes = [c.train_molecules_per_class for c in configs]
        assert sizes == [50, 100, 250, 500, 1000, None]
        full = configs[-1]
        assert full.training.min_steps_per_epoch is None  # the existing experiment
        for subset in configs[:-1]:
            assert subset.training.min_steps_per_epoch == 120
            assert subset.training.cache_images
            assert subset.seeds == full.seeds == (0, 1, 2, 3, 4)
            assert subset.primary_comparison is None
            assert subset.name == f"{full.name}_n{subset.train_molecules_per_class:04d}"
