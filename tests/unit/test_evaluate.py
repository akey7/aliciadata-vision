"""Tests for the evaluation script. Stand-in data, photos, and outputs live in tmp_path only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from aliciadata_vision.data.photos import PhotoSetConfig
from aliciadata_vision.evaluation import evaluate
from aliciadata_vision.evaluation.evaluate import evaluate_scores, slice_masks
from aliciadata_vision.training import fit_baselines
from aliciadata_vision.training.config import BaselineExperimentConfig

PHOTO_CONFIG = PhotoSetConfig(name="photos", classes={0: "non_benzene_ring", 1: "benzene_ring"})
# (smiles, n_heteroatoms, has_aromatic_ring) per class; ring heteroatoms: indole and pyridine.
MOLECULES = {
    1: [("Oc1ccccc1", 1, True), ("c1ccc2[nH]ccc2c1", 1, True)],
    0: [("C1CCCCC1", 0, False), ("c1ccncc1", 1, True)],
}


# ---------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------


def _test_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["a0", "a1", "b0", "c0", "d0", "d1"],
            "source_id": ["A", "A", "B", "C", "D", "D"],
            "label": [1, 1, 1, 0, 0, 0],
            "aromatic_style": ["circle", "kekule", "circle", "kekule", "circle", "kekule"],
            "has_aromatic_ring": [True, True, True, False, True, True],
            "n_ring_heteroatoms": [0, 0, 1, 0, 1, 1],
        }
    )


def _photo_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["0_x/p0.jpg", "0_x/p1.jpg", "1_y/p2.jpg", "1_y/p3.jpg"],
            "file_path": ["/p0.jpg", "/p1.jpg", "/p2.jpg", "/p3.jpg"],
            "label": [0, 0, 1, 1],
            "class_name": ["x", "x", "y", "y"],
        }
    )


def test_slice_masks() -> None:
    masks = slice_masks(_test_frame())
    assert list(masks) == [
        "all",
        "aromatic_style=circle",
        "aromatic_style=kekule",
        "negatives_aromatic",
        "negatives_not_aromatic",
        "positives_ring_heteroatoms",
        "positives_no_ring_heteroatoms",
    ]
    assert masks["negatives_aromatic"].tolist() == [False] * 4 + [True, True]
    assert masks["positives_ring_heteroatoms"].tolist() == [False, False, True] + [False] * 3
    # Missing columns: only "all".
    assert list(slice_masks(_test_frame()[["image_id", "label"]])) == ["all"]


def test_evaluate_scores_tables() -> None:
    test, photos = _test_frame(), _photo_frame()
    perfect_test = np.asarray([0.9, 0.8, 0.7, 0.2, 0.1, 0.3])
    always_one_test = np.full(6, 0.6)
    perfect_photos = np.asarray([0.1, 0.2, 0.9, 0.8])
    wrong_photos = np.asarray([0.9, 0.8, 0.1, 0.2])
    tables = evaluate_scores(
        test,
        photos,
        {"perfect": perfect_test, "always_one": always_one_test},
        {"perfect": perfect_photos, "always_one": wrong_photos},
        run_id="unit",
        n_bootstrap=30,
        seed=0,
    )
    m = tables.metrics.set_index(["model", "dataset", "slice"])
    assert m.loc[("perfect", "test", "all"), "balanced_accuracy"] == 1.0
    assert m.loc[("always_one", "test", "all"), "balanced_accuracy"] == 0.5
    assert m.loc[("perfect", "test", "all"), "n_groups"] == 4  # molecules, not images
    # Single-class slice: balanced accuracy = recall of the negatives.
    assert m.loc[("always_one", "test", "negatives_aromatic"), "balanced_accuracy"] == 0.0
    assert m.loc[("always_one", "photos", "all"), "balanced_accuracy"] == 0.0
    low = m.loc[("perfect", "photos", "all"), "balanced_accuracy_ci_low"]
    assert low == 1.0
    assert set(m.index.get_level_values("dataset")) == {"test", "photos"}

    comparisons = tables.comparisons.set_index("dataset")
    assert len(comparisons) == 2  # one pair per dataset
    assert comparisons.loc["photos", "difference"] == 1.0
    assert comparisons.loc["photos", "a_only_correct"] == 4
    assert "mcnemar_p_holm" in comparisons.columns

    gap = tables.gap.set_index("model")
    assert gap.loc["perfect", "gap"] == 0.0
    assert gap.loc["always_one", "gap"] == 0.5

    assert len(tables.predictions_test) == 2 * 6
    assert len(tables.predictions_photos) == 2 * 4
    assert set(tables.predictions_photos.columns) >= {
        "run_id",
        "model",
        "image_id",
        "file_path",
        "label",
        "probability",
        "predicted",
        "correct",
    }
    assert "aromatic_style" in tables.predictions_test.columns
    assert set(tables.calibration["dataset"]) == {"test", "photos"}


def test_evaluate_scores_checks_inputs() -> None:
    test, photos = _test_frame(), _photo_frame()
    with pytest.raises(ValueError, match="same models"):
        evaluate_scores(test, photos, {"a": np.zeros(6)}, {"b": np.zeros(4)}, run_id="x")
    with pytest.raises(ValueError, match="rows"):
        evaluate_scores(test, photos, {"a": np.zeros(5)}, {"a": np.zeros(4)}, run_id="x")


# ---------------------------------------------------------------------------------------
# End to end: fit the baselines on a tiny dataset, then evaluate them
# ---------------------------------------------------------------------------------------


def _image(path: Path, label: int, mark: int = 0) -> None:
    """Positives: a black block at the top left; negatives: at the bottom right.

    ``mark`` greys one pixel in a blank corner so files differ (the photo index rejects
    identical files).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (64, 64), 255)
    image.paste(0, (4, 4, 28, 28) if label == 1 else (36, 36, 60, 60))
    image.putpixel((60 - mark, 2), 200)
    image.save(path)


def _dataset(data_dir: Path) -> Path:
    folder = data_dir / "processed" / "tiny"
    rows = []
    for split, per_class in (("train", 8), ("val", 4), ("test", 4)):
        for label in (0, 1):
            for i in range(per_class):
                image_id = f"{split}_{label}_{i}"
                smiles, n_hetero, aromatic = MOLECULES[label][i % 2]
                _image(folder / "images" / f"{image_id}.png", label)
                rows.append(
                    {
                        "image_id": image_id,
                        "file_path": f"images/{image_id}.png",
                        "source_id": f"M:{split}_{label}_{i // 2}",  # two renders each
                        "smiles": smiles,
                        "label": label,
                        "split": split,
                        "has_aromatic_ring": aromatic,
                        "n_heteroatoms": n_hetero,
                        "aromatic_style": "circle" if i % 2 else "kekule",
                        "regions_json": '{"image_size":[64,64],"regions":[]}',
                    }
                )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    return folder


def _photos(data_dir: Path) -> None:
    root = data_dir / "textbook_photos"
    for i in range(3):
        _image(root / "0_non_benzene_ring" / f"non_benzene_ring.{i:04d}.png", 0, i)
        _image(root / "1_benzene_ring" / f"benzene_ring_{i:04d}.png", 1, i)


def _config(tmp_path: Path) -> BaselineExperimentConfig:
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
    preprocess = tmp_path / "preprocess.yaml"
    preprocess.write_text("image_size: 64\n", encoding="utf-8")
    return BaselineExperimentConfig.model_validate(
        {
            "name": "unit",
            "seed": 1,
            "data_config": str(data_config),
            "preprocess_config": str(preprocess),
            "baselines": [
                {"name": "dummy_most_frequent", "model": "dummy"},
                {
                    "name": "logreg_pixels",
                    "model": "logistic_regression",
                    "features": {"kind": "pixels", "pixels_size": 8},
                    "grid": {"C": [1.0]},
                },
            ],
        }
    )


@pytest.fixture
def fitted(tmp_path: Path) -> tuple[BaselineExperimentConfig, Path, Path]:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    _photos(data_dir)
    config = _config(tmp_path)
    fit_baselines.run(config, data_dir=data_dir, output_dir=out)
    return config, data_dir, out


def test_run_writes_all_outputs(fitted: tuple[BaselineExperimentConfig, Path, Path]) -> None:
    config, data_dir, out = fitted
    tables = evaluate.run(config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=20)
    result = out / "evaluation" / "unit"
    for name in evaluate.OUTPUT_FILES:
        assert (result / name).is_file(), name

    m = tables.metrics.set_index(["model", "dataset", "slice"])
    assert m.loc[("logreg_pixels", "test", "all"), "balanced_accuracy"] == 1.0
    assert m.loc[("logreg_pixels", "photos", "all"), "balanced_accuracy"] == 1.0
    assert m.loc[("dummy_most_frequent", "photos", "all"), "balanced_accuracy"] == 0.5
    # The ring-heteroatom slices come from the SMILES (indole has a ring N, phenol does not).
    assert ("logreg_pixels", "test", "positives_ring_heteroatoms") in m.index
    assert ("logreg_pixels", "test", "negatives_not_aromatic") in m.index

    predictions = pd.read_csv(result / "predictions_photos.csv")
    assert len(predictions) == 2 * 6
    assert set(predictions["run_id"]) == {"unit"}
    assert set(pd.read_csv(result / "predictions_test.csv")["image_id"].str[:4]) == {"test"}

    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["images"] == {"test": 8, "photos": 6}
    assert summary["test_molecules"] == 4
    assert summary["photo_class_balance"] == {"0_non_benzene_ring": 3, "1_benzene_ring": 3}
    assert summary["selection_split"] == "val"
    assert summary["primary_comparison"] is None
    assert summary["models"] == ["dummy_most_frequent", "logreg_pixels"]

    registry = pd.read_csv(out / "evaluation" / "photo_evaluations.csv")
    assert list(registry["model"]) == ["dummy_most_frequent", "logreg_pixels"]


def test_run_refuses_to_overwrite_and_logs_every_evaluation(
    fitted: tuple[BaselineExperimentConfig, Path, Path],
) -> None:
    config, data_dir, out = fitted
    evaluate.run(config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5)
    with pytest.raises(FileExistsError, match="--overwrite"):
        evaluate.run(config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5)
    evaluate.run(
        config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5, overwrite=True
    )
    registry = pd.read_csv(out / "evaluation" / "photo_evaluations.csv")
    assert len(registry) == 2 * 2  # both evaluations are kept


def test_run_rejects_changed_metadata(fitted: tuple[BaselineExperimentConfig, Path, Path]) -> None:
    config, data_dir, out = fitted
    path = data_dir / "processed" / "tiny" / "image_metadata.csv"
    metadata = pd.read_csv(path)
    metadata.loc[0, "split"] = "val"
    metadata.to_csv(path, index=False)
    with pytest.raises(ValueError, match="changed since"):
        evaluate.run(config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5)


def test_run_needs_fitted_models(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    _photos(data_dir)
    with pytest.raises(FileNotFoundError, match="Fit the baselines first"):
        evaluate.run(
            _config(tmp_path),
            PHOTO_CONFIG,
            data_dir=data_dir,
            output_dir=tmp_path / "output",
            n_bootstrap=5,
        )
