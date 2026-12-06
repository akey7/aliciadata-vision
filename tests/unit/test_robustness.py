"""Tests for the robustness stage (F2).

Pure functions use hand-made arrays; the end-to-end test builds a tiny dataset and photo
set in tmp_path, trains two tiny experiments on CPU, and scores them under corruptions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from aliciadata_vision.data.photos import PhotoSetConfig
from aliciadata_vision.evaluation import evaluate, robustness
from aliciadata_vision.evaluation.corruptions import Condition
from aliciadata_vision.evaluation.metrics import balanced_accuracy
from aliciadata_vision.evaluation.robustness import (
    RobustnessConfig,
    balanced_accuracy_matrix,
    bootstrap_weights,
    kind_mean,
    load_robustness_config,
    percentile_ci,
    scope_kinds,
    scope_mean,
    two_sided_p,
)
from aliciadata_vision.training import train
from aliciadata_vision.training.config import CNNExperimentConfig, load_cnn_config
from aliciadata_vision.utils.paths import find_project_root
from aliciadata_vision.utils.regions import Region, regions_to_json

PHOTO_CONFIG = PhotoSetConfig(name="photos", classes={0: "non_benzene_ring", 1: "benzene_ring"})

# ---------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------


def test_bootstrap_weights_count_draws() -> None:
    samples = [np.array([0, 0, 2]), np.array([1, 2, 3])]
    np.testing.assert_array_equal(bootstrap_weights(samples, 4), [[2, 0, 1, 0], [0, 1, 1, 1]])


def test_balanced_accuracy_matrix_matches_the_metric() -> None:
    y = np.array([1, 1, 1, 0, 0, 0])
    pred = np.array([[1, 0, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1]])
    correct = pred == y
    keep = np.ones_like(correct)
    full = balanced_accuracy_matrix(np.ones((1, 6)), y, correct, keep)[0]
    np.testing.assert_allclose(full, [balanced_accuracy(y, p) for p in pred])

    # Row weights act like repeated rows; dropped rows do not count.
    rows = np.array([0, 0, 2, 3, 5])
    weights = bootstrap_weights([rows], 6)
    keep = np.array([[True] * 6, [True, True, False, True, True, True]])
    got = balanced_accuracy_matrix(weights, y, correct, keep)[0]
    assert got[0] == pytest.approx(balanced_accuracy(y[rows], pred[0][rows]))
    kept = rows[keep[1][rows]]
    assert got[1] == pytest.approx(balanced_accuracy(y[kept], pred[1][kept]))
    # No positive left: NaN, not an error.
    none = balanced_accuracy_matrix(np.ones((1, 6)), y, correct, keep & (y == 0))
    assert np.isnan(none).all()


CONDITIONS = [
    Condition(0, "clean", 0.0, False),
    Condition(1, "rotation", 15, False),
    Condition(2, "rotation", 90, False),
    Condition(3, "hflip", 1, False),
    Condition(4, "jpeg", 50, True),
]


def test_scopes_weigh_each_kind_equally() -> None:
    assert scope_kinds(CONDITIONS, "unseen") == ["rotation", "hflip"]
    assert scope_kinds(CONDITIONS, "f1_overlap") == ["jpeg"]
    assert scope_kinds(CONDITIONS, "all") == ["rotation", "hflip", "jpeg"]
    values = np.array([[0.9, 0.8, 0.6, 0.5, 0.4], [1.0, 1.0, 1.0, 1.0, 1.0]])
    np.testing.assert_allclose(kind_mean(values, CONDITIONS, "rotation"), [0.7, 1.0])
    np.testing.assert_allclose(scope_mean(values, CONDITIONS, "unseen"), [0.6, 1.0])
    np.testing.assert_allclose(scope_mean(values, CONDITIONS, "all"), [(0.7 + 0.5 + 0.4) / 3, 1])
    with pytest.raises(ValueError, match="no condition"):
        kind_mean(values, CONDITIONS, "zoom_in")
    # Leading axes (bootstrap, seeds) are kept.
    assert scope_mean(np.zeros((7, 3, 5)), CONDITIONS, "unseen").shape == (7, 3)


def test_percentile_ci_and_p_value() -> None:
    values = np.arange(1, 101, dtype=np.float64)
    low, high = percentile_ci(np.append(values, np.nan))
    assert (low, high) == pytest.approx((3.475, 97.525))
    assert np.isnan(percentile_ci(np.array([np.nan]))[0])
    assert two_sided_p(values) == 0.0
    assert two_sided_p(np.array([-1.0, 1.0, 2.0, 3.0])) == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------

SPEC = {"kind": "rotation", "severities": [90], "f1_overlap": False}


def test_config_validation() -> None:
    base = {"name": "r", "experiments": ["a.yaml", "b.yaml"], "corruptions": [SPEC]}
    RobustnessConfig.model_validate(base)
    with pytest.raises(ValidationError, match="once"):
        RobustnessConfig.model_validate({**base, "corruptions": [SPEC, SPEC]})
    with pytest.raises(ValidationError, match="repeat"):
        RobustnessConfig.model_validate({**base, "experiments": ["a.yaml", "a.yaml"]})
    comparison = {"experiment": "a.yaml", "reference": "c.yaml"}
    with pytest.raises(ValidationError, match="unlisted"):
        RobustnessConfig.model_validate({**base, "primary_comparison": comparison})
    same = {"experiment": "a.yaml", "reference": "a.yaml"}
    with pytest.raises(ValidationError, match="must differ"):
        RobustnessConfig.model_validate({**base, "primary_comparison": same})
    overlap_only = [{**SPEC, "f1_overlap": True}]
    with pytest.raises(ValidationError, match="f1_overlap false"):
        RobustnessConfig.model_validate(
            {
                **base,
                "corruptions": overlap_only,
                "primary_comparison": {"experiment": "a.yaml", "reference": "b.yaml"},
            }
        )


def test_repository_config() -> None:
    root = find_project_root()
    config = load_robustness_config(root / "configs" / "robustness" / "corruptions_v1.yaml")
    for path in config.experiments:
        assert (root / path).is_file(), path
    assert config.primary_comparison is not None
    names = {load_cnn_config(root / p).name for p in config.experiments}
    assert {"resnet18_full_mixed", "resnet18_full_mixed_degrade"} <= names
    overlap = {c.kind for c in config.corruptions if c.f1_overlap}
    assert overlap == {"gaussian_noise", "gaussian_blur", "jpeg", "contrast", "downsample"}


# ---------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------

# The positives' "ring": a black square at the centre (even images) or towards the top
# left (odd images). Zooming in by 1.5 pushes the second off the canvas, nothing else
# used below moves either of them off.
CENTRE = (24, 24, 40, 40)
CORNER = (8, 8, 22, 22)
NEGATIVE = (44, 44, 60, 60)


def _image(path: Path, block: tuple[int, int, int, int], mark: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (64, 64), 255)
    image.paste(0, block)
    image.putpixel((60 - mark, 2), 200)  # photos must differ (the index rejects copies)
    image.save(path)


def _ring(block: tuple[int, int, int, int]) -> Region:
    x0, y0, x1, y1 = (float(v) for v in block)
    return Region("benzene", (x0, y0, x1, y1), ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _data(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    folder = data_dir / "processed" / "tiny"
    rows = []
    for split, per_class in (("train", 8), ("val", 4), ("test", 6)):
        for label in (0, 1):
            for i in range(per_class):
                image_id = f"{split}_{label}_{i}"
                block = NEGATIVE if label == 0 else (CENTRE if i % 2 == 0 else CORNER)
                _image(folder / "images" / f"{image_id}.png", block)
                rows.append(
                    {
                        "image_id": image_id,
                        "file_path": f"images/{image_id}.png",
                        "source_id": f"M:{split}_{label}_{i // 2}",
                        "label": label,
                        "split": split,
                        "aromatic_style": "circle" if i % 2 else "kekule",
                        "regions_json": regions_to_json(
                            [_ring(block)] if label else [], (64, 64)
                        ),
                    }
                )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    root = data_dir / "textbook_photos"
    for i in range(3):
        _image(root / "0_non_benzene_ring" / f"non_benzene_ring.{i:04d}.png", NEGATIVE, i)
        _image(root / "1_benzene_ring" / f"benzene_ring_{i:04d}.png", CENTRE, i)
    data_config = tmp_path / "data.yaml"
    data_config.write_text(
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
    return data_dir, data_config


def _experiment(tmp_path: Path, name: str, data_config: Path, lr: float) -> Path:
    preprocess = tmp_path / "preprocess.yaml"
    preprocess.write_text("image_size: 32\nchannels: 1\nnormalize: none\n", encoding="utf-8")
    network = tmp_path / "network.yaml"
    network.write_text(
        "kind: small_cnn\nin_channels: 1\nwidths: [4, 8]\nnorm_groups: 4\n", encoding="utf-8"
    )
    config = CNNExperimentConfig.model_validate(
        {
            "name": name,
            "seeds": [0, 1, 2],
            "data_config": str(data_config),
            "preprocess_config": str(preprocess),
            "network_config": str(network),
            "training": {
                "device": "cpu",
                "batch_size": 4,
                "max_epochs": 2,
                "learning_rate": lr,
                "num_workers": 0,
            },
        }
    )
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    return path


def test_run_end_to_end(tmp_path: Path) -> None:
    data_dir, data_config = _data(tmp_path)
    out = tmp_path / "output"
    paths = {
        name: _experiment(tmp_path, name, data_config, lr)
        for name, lr in (("off", 0.01), ("on", 0.02))
    }
    for name, path in paths.items():
        experiment = load_cnn_config(path)
        train.run(experiment, data_dir=data_dir, output_dir=out)
        if name == "off":  # only one is evaluated: the other has no clean check or photo row
            evaluate.run_cnn(
                experiment, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5
            )
    config = RobustnessConfig.model_validate(
        {
            "name": "unit_rob",
            "experiments": [str(paths["off"]), str(paths["on"])],
            "corruptions": [
                {"kind": "rotation", "severities": [15, 90], "f1_overlap": False},
                {"kind": "zoom_in", "severities": [1.5], "f1_overlap": False},
                {"kind": "hflip", "severities": [1], "f1_overlap": False},
                {"kind": "salt_pepper", "severities": [0.1], "f1_overlap": False},
                {"kind": "jpeg", "severities": [30], "f1_overlap": True},
            ],
            "batch_size": 5,
            "n_bootstrap": 20,
            "n_examples": 1,
            "primary_comparison": {"experiment": str(paths["on"]), "reference": str(paths["off"])},
        }
    )
    summary = robustness.run(config, data_dir=data_dir, output_dir=out)
    result = out / "robustness" / "unit_rob"
    for name in (
        "conditions.csv",
        "metrics.csv",
        "curves.csv",
        "robustness_summary.csv",
        "photo_relation.csv",
        "photo_correlation.csv",
        "primary.json",
        "summary.json",
        "logits.npz",
        "examples/example_1.png",
    ):
        assert (result / name).is_file(), name

    conditions = pd.read_csv(result / "conditions.csv")
    assert conditions["label"].tolist() == [
        "clean",
        "rotation@15",
        "rotation@90",
        "zoom_in@1.5",
        "hflip@1",
        "salt_pepper@0.1",
        "jpeg@30",
    ]
    # Zooming in drops the 3 test positives whose square sits towards the corner.
    dropped = conditions.set_index("label")["n_positives_dropped"]
    assert dropped["zoom_in@1.5"] == 3
    assert (dropped.drop("zoom_in@1.5") == 0).all()

    metrics = pd.read_csv(result / "metrics.csv")
    assert len(metrics) == 2 * 3 * 7  # experiments x seeds x conditions
    assert metrics["balanced_accuracy"].between(0, 1).all()

    table = pd.read_csv(result / "robustness_summary.csv")
    assert set(table["scope"]) == {
        "clean",
        "rotation",
        "zoom_in",
        "hflip",
        "salt_pepper",
        "jpeg",
        "mean_unseen",
        "mean_f1_overlap",
        "mean_all",
    }

    primary = json.loads((result / "primary.json").read_text(encoding="utf-8"))
    assert (primary["experiment"], primary["reference"]) == ("on", "off")
    assert primary["kinds"] == ["rotation", "zoom_in", "hflip", "salt_pepper"]
    assert primary["difference"] == pytest.approx(
        primary["experiment_value"] - primary["reference_value"]
    )
    by_scope = table.set_index(["experiment", "scope"])["balanced_accuracy_mean"]
    assert primary["experiment_value"] == pytest.approx(by_scope[("on", "mean_unseen")])

    # The clean condition reproduces the evaluation's logits (uint8 path = standard path).
    assert summary["clean_check"]["off"] < 1e-3
    assert summary["clean_check"]["on"] is None
    with np.load(result / "logits.npz") as arrays:
        assert arrays["logits_off"].shape == (3, 7, 12)
        assert arrays["keep"].shape == (7, 12)

    relation = pd.read_csv(result / "photo_relation.csv").set_index("experiment")
    assert not np.isnan(relation.loc["off", "photo_balanced_accuracy"])
    assert np.isnan(relation.loc["on", "photo_balanced_accuracy"])

    with pytest.raises(FileExistsError, match="--overwrite"):
        robustness.run(config, data_dir=data_dir, output_dir=out)
