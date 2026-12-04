"""Fit the classical baselines on the synthetic training split (stage B).

For every baseline in the experiment config, each grid point is fitted on the **train**
split and scored on the **validation** split; the best by validation balanced accuracy is
kept (ties go to the earlier grid point). The test split and the textbook photos are never
read here: they are scored once, later, by the evaluation script.

Images go through the shared preprocessing (the same as the CNNs) and then through the
baseline's feature extractor (pixels or HOG). Each distinct feature setting is computed
once per image.

Writes ``output/baselines/<experiment name>/``:

- ``grid_scores.csv``: every grid point's validation balanced accuracy and ROC-AUC;
- ``val_predictions.csv``: the selected models' validation predictions, per image;
- ``models/<baseline>.pkl``: each selected, fitted model with its spec and settings;
- ``summary.json``: selections, the resolved configs, data hashes, seed, git commit, and
  environment.

Usage::

    uv run python -m aliciadata_vision.training.fit_baselines \\
        --config configs/experiment/baselines.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import load_data_config
from aliciadata_vision.data.datasets import METADATA_FILE, load_image_metadata
from aliciadata_vision.data.preprocess import Preprocessor, load_preprocess_config
from aliciadata_vision.models.baselines import BaselineSpec, GridValue, build_model
from aliciadata_vision.models.features import FeatureConfig, extract_features
from aliciadata_vision.training.config import (
    BaselineExperimentConfig,
    load_baseline_config,
    resolve_config_path,
)
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit
from aliciadata_vision.utils.seed import seed_everything

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "baselines"
OUTPUT_FILES: tuple[str, ...] = (
    "grid_scores.csv",
    "val_predictions.csv",
    "summary.json",
    "models",
)
FIT_SPLIT = "train"
EVAL_SPLIT = "val"
RENDER_SUMMARY_FILE = "render_summary.json"
LOG_EVERY = 1000

FloatArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]


def compute_features(
    paths: Sequence[Path],
    preprocessor: Preprocessor,
    configs: Sequence[FeatureConfig],
) -> dict[FeatureConfig, FloatArray]:
    """Preprocess each image once and compute every requested feature setting.

    Used for fitting (synthetic train and validation) and, with the same preprocessing,
    for evaluation (synthetic test and photos).

    Args:
        paths: Image files.
        preprocessor: The shared preprocessing.
        configs: Distinct feature settings.

    Returns:
        Feature setting -> array of shape ``(len(paths), n_features)``.
    """
    rows: dict[FeatureConfig, list[FloatArray]] = {config: [] for config in configs}
    for count, path in enumerate(paths, start=1):
        image, _ = preprocessor.prepare(path)
        for config in configs:
            rows[config].append(extract_features(image, config))
        if count % LOG_EVERY == 0:
            logger.info("  features: %d / %d images", count, len(paths))
    return {
        config: np.stack(values) if values else np.zeros((0, 0), dtype=np.float32)
        for config, values in rows.items()
    }


def _paths(frame: pd.DataFrame, folder: Path) -> list[Path]:
    return [folder / str(file_path) for file_path in frame["file_path"]]


def baseline_inputs(
    spec: BaselineSpec, features: dict[FeatureConfig, FloatArray], n_rows: int
) -> FloatArray:
    """The input matrix for ``spec``: its features, or a dummy column for ``dummy``."""
    if spec.features is None:  # dummy: ignores its input
        return np.zeros((n_rows, 1), dtype=np.float32)
    return features[spec.features]


def _roc_auc(y: IntArray, score: npt.NDArray[np.float64]) -> float:
    if len(np.unique(y)) < 2 or len(np.unique(score)) < 2:
        return 0.5 if len(np.unique(y)) == 2 else float("nan")
    return float(roc_auc_score(y, score))


def select_best(scores: Sequence[float]) -> int:
    """Index of the highest score; ties go to the earliest. NaN never wins."""
    best = -1
    for index, score in enumerate(scores):
        if np.isnan(score):
            continue
        if best < 0 or score > scores[best]:
            best = index
    if best < 0:
        raise ValueError("no grid point produced a valid score")
    return best


def fit_baseline(
    spec: BaselineSpec,
    x_fit: FloatArray,
    y_fit: IntArray,
    x_eval: FloatArray,
    y_eval: IntArray,
    seed: int,
) -> tuple[list[dict[str, Any]], int, Any, npt.NDArray[np.float64], IntArray]:
    """Fit every grid point of ``spec`` and pick the best on the evaluation data.

    Returns:
        One score row per grid point, the selected index, the selected fitted model, and
        its probabilities of class 1 and predicted labels on the evaluation data.
    """
    rows: list[dict[str, Any]] = []
    models: list[Any] = []
    probabilities: list[npt.NDArray[np.float64]] = []
    predictions: list[IntArray] = []
    for params in spec.grid_points():
        start = time.perf_counter()
        model = build_model(spec.model, params, seed).fit(x_fit, y_fit)
        seconds = time.perf_counter() - start
        proba = np.asarray(model.predict_proba(x_eval)[:, 1], dtype=np.float64)
        pred = np.asarray(model.predict(x_eval), dtype=np.int64)
        rows.append(
            {
                "baseline": spec.name,
                "model": spec.model,
                "features": spec.features.model_dump_json() if spec.features else "",
                "params": json.dumps(params, sort_keys=True),
                "val_balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
                "val_roc_auc": _roc_auc(y_eval, proba),
                "fit_seconds": round(seconds, 3),
            }
        )
        models.append(model)
        probabilities.append(proba)
        predictions.append(pred)
        logger.info(
            "  %s %s: val balanced accuracy %.4f",
            spec.name,
            params,
            rows[-1]["val_balanced_accuracy"],
        )
    best = select_best([row["val_balanced_accuracy"] for row in rows])
    for index, row in enumerate(rows):
        row["selected"] = index == best
    return rows, best, models[best], probabilities[best], predictions[best]


def _labels(frame: pd.DataFrame) -> IntArray:
    return np.asarray(frame["label"], dtype=np.int64)


def _read_render_version(folder: Path) -> str | None:
    path = folder / RENDER_SUMMARY_FILE
    if not path.is_file():
        return None
    version = json.loads(path.read_text(encoding="utf-8")).get("render_version")
    return str(version) if version is not None else None


def save_model(path: Path, payload: dict[str, Any]) -> None:
    """Pickle a fitted baseline with its spec and settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_model(path: Path) -> dict[str, Any]:
    """Load a file written by :func:`save_model`.

    Unpickling runs code from the file, so only load files this project wrote.
    """
    with path.open("rb") as handle:
        payload: dict[str, Any] = pickle.load(handle)
    return payload


def run(
    config: BaselineExperimentConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Fit all baselines in ``config`` and write the outputs.

    Returns:
        The grid-score table (one row per baseline and grid point).

    Raises:
        FileExistsError: If outputs exist and ``overwrite`` is False.
        ValueError: If the train or validation split lacks a class.
    """
    data_config = load_data_config(resolve_config_path(config.data_config))
    preprocess_config = load_preprocess_config(resolve_config_path(config.preprocess_config))
    out_dir = output_dir / OUTPUT_SUBDIR / config.name
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains {existing}; use --overwrite")

    seed_everything(config.seed)
    folder = data_dir / "processed" / data_config.name
    metadata = load_image_metadata(folder)
    fit = metadata[metadata["split"] == FIT_SPLIT].reset_index(drop=True)
    ev = metadata[metadata["split"] == EVAL_SPLIT].reset_index(drop=True)  # test never used
    y_fit, y_eval = _labels(fit), _labels(ev)
    for split, y in ((FIT_SPLIT, y_fit), (EVAL_SPLIT, y_eval)):
        if len(np.unique(y)) < 2:
            raise ValueError(f"the {split} split of {folder} lacks a class")

    preprocessor = Preprocessor(preprocess_config)
    feature_configs = list(
        dict.fromkeys(spec.features for spec in config.baselines if spec.features is not None)
    )
    logger.info(
        "Computing %d feature setting(s) for %d train images", len(feature_configs), len(fit)
    )
    fit_features = compute_features(_paths(fit, folder), preprocessor, feature_configs)
    logger.info("Computing features for %d validation images", len(ev))
    eval_features = compute_features(_paths(ev, folder), preprocessor, feature_configs)

    score_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    selected: list[dict[str, Any]] = []
    for spec in config.baselines:
        logger.info("Baseline %s (%s)", spec.name, spec.model)
        rows, best, model, proba, pred = fit_baseline(
            spec,
            baseline_inputs(spec, fit_features, len(fit)),
            y_fit,
            baseline_inputs(spec, eval_features, len(ev)),
            y_eval,
            config.seed,
        )
        score_rows.extend(rows)
        params: dict[str, GridValue] = spec.grid_points()[best]
        save_model(
            out_dir / "models" / f"{spec.name}.pkl",
            {
                "spec": spec.model_dump(mode="json"),
                "params": params,
                "seed": config.seed,
                "preprocess_config": preprocess_config.model_dump(mode="json"),
                "model": model,
            },
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "image_id": ev["image_id"],
                    "source_id": ev["source_id"],
                    "label": y_eval,
                    "baseline": spec.name,
                    "probability": proba,
                    "predicted": pred,
                }
            )
        )
        selected.append(
            {
                "baseline": spec.name,
                "model": spec.model,
                "params": params,
                "val_balanced_accuracy": rows[best]["val_balanced_accuracy"],
                "val_roc_auc": rows[best]["val_roc_auc"],
            }
        )

    scores = pd.DataFrame(score_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / "grid_scores.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        out_dir / "val_predictions.csv", index=False
    )
    summary: dict[str, Any] = {
        "experiment": config.name,
        "dataset": data_config.name,
        "data_version": data_config.data_version,
        "render_version": _read_render_version(folder),
        "fit_split": FIT_SPLIT,
        "selection_split": EVAL_SPLIT,
        "selection_metric": config.selection_metric,
        "test_split_used": False,
        "photos_used": False,
        "images": {FIT_SPLIT: len(fit), EVAL_SPLIT: len(ev)},
        "metadata_sha256": file_sha256(folder / METADATA_FILE),
        "seed": config.seed,
        "selected": selected,
        "git_commit": git_commit(),
        "environment": environment_summary(),
        "config": config.model_dump(mode="json"),
        "data_config": data_config.model_dump(mode="json"),
        "preprocess_config": preprocess_config.model_dump(mode="json"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for item in selected:
        logger.info(
            "Selected %s %s: val balanced accuracy %.4f, ROC-AUC %.4f",
            item["baseline"],
            item["params"],
            item["val_balanced_accuracy"],
            item["val_roc_auc"],
        )
    logger.info("Wrote %s", out_dir)
    return scores


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Fit the classical baselines (stage B).")
    parser.add_argument("--config", required=True, type=Path, help="Experiment config YAML.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_baseline_config(args.config),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
