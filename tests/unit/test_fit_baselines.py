"""Tests for fitting the baselines. A tiny stand-in dataset is built in tmp_path only."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from aliciadata_vision.training.config import BaselineExperimentConfig
from aliciadata_vision.training.fit_baselines import load_model, run, select_best


def test_select_best_ties_go_first_and_nan_never_wins() -> None:
    assert select_best([0.5, 0.8, 0.8]) == 1
    assert select_best([math.nan, 0.6]) == 1
    with pytest.raises(ValueError, match="no grid point"):
        select_best([math.nan])


def _image(path: Path, label: int) -> None:
    """Positives: a black block at the top left; negatives: at the bottom right."""
    image = Image.new("L", (64, 64), 255)
    box = (4, 4, 28, 28) if label == 1 else (36, 36, 60, 60)
    image.paste(0, box)
    image.save(path)


def _dataset(data_dir: Path) -> Path:
    folder = data_dir / "processed" / "tiny"
    (folder / "images").mkdir(parents=True)
    rows = []
    plan = [("train", 8), ("val", 4), ("test", 2)]
    for split, per_class in plan:
        for label in (0, 1):
            for i in range(per_class):
                image_id = f"{split}_{label}_{i}"
                file_path = f"images/{image_id}.png"
                if split != "test":  # test images are never written: reading one would fail
                    _image(folder / file_path, label)
                rows.append(
                    {
                        "image_id": image_id,
                        "file_path": file_path,
                        "source_id": f"M:{image_id}",
                        "label": label,
                        "split": split,
                        "regions_json": '{"image_size":[64,64],"regions":[]}',
                    }
                )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    (folder / "render_summary.json").write_text('{"render_version": "2"}', encoding="utf-8")
    return folder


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
                    "grid": {"C": [0.01, 1.0]},
                },
                {
                    "name": "hgb_hog",
                    "model": "hist_gradient_boosting",
                    "features": {"kind": "hog", "hog_pixels_per_cell": 16},
                    "grid": {"max_iter": [20], "min_samples_leaf": [2]},
                },
            ],
        }
    )


def test_run_writes_outputs_without_touching_test(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    out = tmp_path / "output"
    scores = run(_config(tmp_path), data_dir=data_dir, output_dir=out)

    result = out / "baselines" / "unit"
    grid = pd.read_csv(result / "grid_scores.csv")
    assert len(grid) == len(scores) == 1 + 2 + 1
    assert grid.groupby("baseline")["selected"].sum().to_dict() == {
        "dummy_most_frequent": 1,
        "hgb_hog": 1,
        "logreg_pixels": 1,
    }
    dummy = grid[grid["baseline"] == "dummy_most_frequent"].iloc[0]
    assert dummy["val_balanced_accuracy"] == 0.5
    logreg = grid[(grid["baseline"] == "logreg_pixels") & grid["selected"]].iloc[0]
    assert logreg["val_balanced_accuracy"] == 1.0  # the block position separates classes

    predictions = pd.read_csv(result / "val_predictions.csv")
    assert len(predictions) == 3 * 8  # three baselines x 8 validation images
    assert set(predictions["image_id"].str.split("_").str[0]) == {"val"}

    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_split_used"] is False
    assert summary["photos_used"] is False
    assert summary["images"] == {"train": 16, "val": 8}
    assert summary["render_version"] == "2"
    assert [item["baseline"] for item in summary["selected"]] == [
        "dummy_most_frequent",
        "logreg_pixels",
        "hgb_hog",
    ]

    payload = load_model(result / "models" / "logreg_pixels.pkl")
    assert payload["spec"]["name"] == "logreg_pixels"
    assert payload["preprocess_config"]["image_size"] == 64
    assert payload["model"].predict(np.zeros((1, 64))).shape == (1,)


def test_run_refuses_to_overwrite(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    out = tmp_path / "output"
    config = _config(tmp_path)
    run(config, data_dir=data_dir, output_dir=out)
    with pytest.raises(FileExistsError, match="--overwrite"):
        run(config, data_dir=data_dir, output_dir=out)
    run(config, data_dir=data_dir, output_dir=out, overwrite=True)


def test_run_needs_both_classes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    folder = _dataset(data_dir)
    metadata = pd.read_csv(folder / "image_metadata.csv")
    metadata = metadata[~((metadata["split"] == "val") & (metadata["label"] == 0))]
    metadata.to_csv(folder / "image_metadata.csv", index=False)
    with pytest.raises(ValueError, match="lacks a class"):
        run(_config(tmp_path), data_dir=data_dir, output_dir=tmp_path / "output")
