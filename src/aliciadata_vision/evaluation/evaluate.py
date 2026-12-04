"""Score frozen models once on the synthetic test split and the textbook photos (stage C).

The models were selected on synthetic validation data only (stage B for the classical
baselines). This script makes **no choices**: the threshold is fixed at 0.5, nothing is
refitted or tuned, and every model evaluated is reported. It is the only place that reads
the synthetic test split (CLAUDE.md, section 2).

For each model it reports, on each dataset (``test``, ``photos``) and slice:

- balanced accuracy (primary), accuracy, ROC-AUC, PR-AUC, F1, MCC, ECE, and the confusion
  counts, with 95% bootstrap CIs for balanced accuracy and ROC-AUC. The bootstrap resamples
  **molecules** on the test split (all renders of a molecule move together) and single
  **images** on the photos (there is no per-photo grouping information).
- Test-split slices (from the image metadata, when the columns exist): each
  ``aromatic_style``; negatives with and without an aromatic ring; positives with and
  without ring heteroatoms. A slice with one class reports the recall of that class as its
  balanced accuracy.
- Pairwise comparisons on the same images: exact McNemar test and a paired bootstrap of
  the balanced-accuracy difference, Holm-adjusted within each dataset. Exploratory unless
  an experiment config pre-declares a primary comparison.
- The synthetic-to-real gap: test balanced accuracy minus photo balanced accuracy, with a
  bootstrap CI (independent resamples of the two sets).

Writes ``output/evaluation/<experiment name>/``: ``predictions_test.csv``,
``predictions_photos.csv`` (the input to the human review), ``metrics.csv``,
``comparisons.csv``, ``calibration.csv``, ``gap.csv``, ``photo_index.csv`` and
``summary.json``. Every photo evaluation is also appended to
``output/evaluation/photo_evaluations.csv``, so all variants scored on the photos can be
reported, not only the best.

Usage::

    uv run python -m aliciadata_vision.evaluation.evaluate \\
        --experiment configs/experiment/baselines.yaml \\
        --photos configs/photos/textbook.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import load_data_config
from aliciadata_vision.data.datasets import METADATA_FILE, TEST_SPLIT, load_image_metadata
from aliciadata_vision.data.photos import (
    PhotoSetConfig,
    class_balance,
    index_photos,
    load_photo_config,
    photo_root,
)
from aliciadata_vision.data.preprocess import PreprocessConfig, Preprocessor
from aliciadata_vision.evaluation.cue_baselines import add_heteroatom_split
from aliciadata_vision.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    balanced_accuracy,
    binary_metrics,
    bootstrap_ci,
    bootstrap_samples,
    calibration_table,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_difference,
    roc_auc,
)
from aliciadata_vision.models.baselines import BaselineSpec
from aliciadata_vision.training.config import (
    BaselineExperimentConfig,
    load_baseline_config,
    resolve_config_path,
)
from aliciadata_vision.training.fit_baselines import OUTPUT_SUBDIR as BASELINE_SUBDIR
from aliciadata_vision.training.fit_baselines import (
    baseline_inputs,
    compute_features,
    load_model,
)
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit
from aliciadata_vision.utils.seed import seed_everything

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "evaluation"
REGISTRY_FILE = "photo_evaluations.csv"
OUTPUT_FILES: tuple[str, ...] = (
    "predictions_test.csv",
    "predictions_photos.csv",
    "metrics.csv",
    "comparisons.csv",
    "calibration.csv",
    "gap.csv",
    "photo_index.csv",
    "summary.json",
)
TEST = "test"
PHOTOS = "photos"
ALL = "all"
PRIMARY_METRIC = "balanced_accuracy"
DEFAULT_N_BOOTSTRAP = 2000
CI_LEVEL = 0.95
# Copied from the metadata into predictions_test.csv (when present) for later slicing.
TEST_SLICE_COLUMNS: tuple[str, ...] = (
    "aromatic_style",
    "has_aromatic_ring",
    "n_ring_heteroatoms",
    "n_nonring_heteroatoms",
    "n_heteroatoms",
    "heavy_atoms",
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class EvaluationTables:
    """Everything :func:`evaluate_scores` computes (all plain DataFrames)."""

    predictions_test: pd.DataFrame
    predictions_photos: pd.DataFrame
    metrics: pd.DataFrame
    comparisons: pd.DataFrame
    calibration: pd.DataFrame
    gap: pd.DataFrame


# ---------------------------------------------------------------------------------------
# Slices
# ---------------------------------------------------------------------------------------


def slice_masks(test: pd.DataFrame) -> dict[str, BoolArray]:
    """Named row masks over the test split; slices whose columns are missing are skipped.

    Args:
        test: Test-split metadata, one row per image (``label`` required).

    Returns:
        ``all`` first, then ``aromatic_style=<value>`` for each style, then
        ``negatives_aromatic`` / ``negatives_not_aromatic`` (by ``has_aromatic_ring``), then
        ``positives_ring_heteroatoms`` / ``positives_no_ring_heteroatoms`` (by
        ``n_ring_heteroatoms``). Empty slices are dropped.
    """
    label = np.asarray(test["label"], dtype=np.int64)
    slices: dict[str, BoolArray] = {ALL: np.ones(len(test), dtype=np.bool_)}
    if "aromatic_style" in test.columns:
        styles = test["aromatic_style"].astype(str)
        for style in sorted(styles.unique()):
            slices[f"aromatic_style={style}"] = np.asarray(styles == style, dtype=np.bool_)
    if "has_aromatic_ring" in test.columns:
        aromatic = np.asarray(test["has_aromatic_ring"].astype(bool), dtype=np.bool_)
        slices["negatives_aromatic"] = (label == 0) & aromatic
        slices["negatives_not_aromatic"] = (label == 0) & ~aromatic
    if "n_ring_heteroatoms" in test.columns:
        ring_hetero = np.asarray(test["n_ring_heteroatoms"], dtype=np.int64) > 0
        slices["positives_ring_heteroatoms"] = (label == 1) & ring_hetero
        slices["positives_no_ring_heteroatoms"] = (label == 1) & ~ring_hetero
    return {name: mask for name, mask in slices.items() if mask.any()}


# ---------------------------------------------------------------------------------------
# Metrics over scored predictions (pure: no file I/O)
# ---------------------------------------------------------------------------------------


def _predict(proba: FloatArray) -> IntArray:
    return (proba >= DEFAULT_THRESHOLD).astype(np.int64)


def _ba_statistic(y: IntArray, pred: IntArray) -> Callable[[IntArray], float]:
    return lambda rows: balanced_accuracy(y[rows], pred[rows])


def _auc_statistic(y: IntArray, proba: FloatArray) -> Callable[[IntArray], float]:
    return lambda rows: roc_auc(y[rows], proba[rows])


def _metric_rows(
    dataset: str,
    y: IntArray,
    groups: Sequence[Any],
    probabilities: dict[str, FloatArray],
    slices: dict[str, BoolArray],
    *,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    group_array = np.asarray(groups, dtype=object)
    for slice_index, (slice_name, mask) in enumerate(slices.items()):
        y_slice = y[mask]
        slice_groups = group_array[mask]
        # The same resamples for every model, so the CIs are comparable.
        samples = bootstrap_samples(
            list(slice_groups), n_bootstrap=n_bootstrap, seed=seed + slice_index
        )
        for model, proba in probabilities.items():
            p_slice = proba[mask]
            pred = _predict(p_slice)
            ba_low, ba_high = bootstrap_ci(samples, _ba_statistic(y_slice, pred), CI_LEVEL)
            auc_low, auc_high = bootstrap_ci(samples, _auc_statistic(y_slice, p_slice), CI_LEVEL)
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "slice": slice_name,
                    "n_groups": len(set(slice_groups)),
                    **binary_metrics(y_slice, p_slice),
                    "balanced_accuracy_ci_low": ba_low,
                    "balanced_accuracy_ci_high": ba_high,
                    "roc_auc_ci_low": auc_low,
                    "roc_auc_ci_high": auc_high,
                }
            )
    return rows


def _comparison_rows(
    dataset: str,
    y: IntArray,
    groups: Sequence[Any],
    probabilities: dict[str, FloatArray],
    *,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    samples = bootstrap_samples(groups, n_bootstrap=n_bootstrap, seed=seed)
    predictions = {model: _predict(proba) for model, proba in probabilities.items()}
    rows: list[dict[str, Any]] = []
    for model_a, model_b in itertools.combinations(probabilities, 2):
        pred_a, pred_b = predictions[model_a], predictions[model_b]
        mcnemar = mcnemar_exact(pred_a == y, pred_b == y)
        difference = paired_bootstrap_difference(
            samples, _ba_statistic(y, pred_a), _ba_statistic(y, pred_b), CI_LEVEL
        )
        ba_a, ba_b = balanced_accuracy(y, pred_a), balanced_accuracy(y, pred_b)
        rows.append(
            {
                "dataset": dataset,
                "model_a": model_a,
                "model_b": model_b,
                "balanced_accuracy_a": ba_a,
                "balanced_accuracy_b": ba_b,
                "difference": ba_a - ba_b,
                "difference_ci_low": difference["ci_low"],
                "difference_ci_high": difference["ci_high"],
                "bootstrap_p": difference["p_value"],
                "a_only_correct": mcnemar["a_only"],
                "b_only_correct": mcnemar["b_only"],
                "mcnemar_p": mcnemar["p_value"],
            }
        )
    for column in ("bootstrap_p", "mcnemar_p"):
        adjusted = holm_adjust([row[column] for row in rows])
        for row, value in zip(rows, adjusted, strict=True):
            row[f"{column}_holm"] = value
    return rows


def _calibration_rows(
    dataset: str, y: IntArray, probabilities: dict[str, FloatArray]
) -> list[dict[str, Any]]:
    return [
        {"model": model, "dataset": dataset, **row}
        for model, proba in probabilities.items()
        for row in calibration_table(y, proba)
    ]


def _gap_rows(
    test: pd.DataFrame,
    photos: pd.DataFrame,
    test_proba: dict[str, FloatArray],
    photo_proba: dict[str, FloatArray],
    *,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    y_test = np.asarray(test["label"], dtype=np.int64)
    y_photo = np.asarray(photos["label"], dtype=np.int64)
    test_samples = bootstrap_samples(list(test["source_id"]), n_bootstrap=n_bootstrap, seed=seed)
    photo_samples = bootstrap_samples(
        list(photos["image_id"]), n_bootstrap=n_bootstrap, seed=seed + 1
    )
    rows: list[dict[str, Any]] = []
    for model in test_proba:
        pred_test, pred_photo = _predict(test_proba[model]), _predict(photo_proba[model])
        on_test, on_photos = _ba_statistic(y_test, pred_test), _ba_statistic(y_photo, pred_photo)
        gaps = np.asarray(
            [on_test(t) - on_photos(p) for t, p in zip(test_samples, photo_samples, strict=True)],
            dtype=np.float64,
        )
        gaps = gaps[~np.isnan(gaps)]
        low, high = float("nan"), float("nan")
        if gaps.size:
            tail = (1.0 - CI_LEVEL) / 2.0 * 100.0
            low, high = (float(v) for v in np.percentile(gaps, [tail, 100.0 - tail]))
        ba_test = balanced_accuracy(y_test, pred_test)
        ba_photo = balanced_accuracy(y_photo, pred_photo)
        rows.append(
            {
                "model": model,
                "test_balanced_accuracy": ba_test,
                "photo_balanced_accuracy": ba_photo,
                "gap": ba_test - ba_photo,
                "gap_ci_low": low,
                "gap_ci_high": high,
            }
        )
    return rows


def _prediction_frame(
    base: pd.DataFrame, probabilities: dict[str, FloatArray], run_id: str
) -> pd.DataFrame:
    frames = []
    for model, proba in probabilities.items():
        frame = base.copy()
        frame.insert(0, "run_id", run_id)
        frame.insert(1, "model", model)
        frame["probability"] = proba
        frame["predicted"] = _predict(proba)
        frame["correct"] = frame["predicted"] == frame["label"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def evaluate_scores(
    test: pd.DataFrame,
    photos: pd.DataFrame,
    test_proba: dict[str, FloatArray],
    photo_proba: dict[str, FloatArray],
    *,
    run_id: str,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
) -> EvaluationTables:
    """Compute every evaluation table from per-image probabilities.

    Args:
        test: Test-split metadata (``image_id``, ``source_id``, ``label``, and optionally
            the slice columns), one row per image.
        photos: Photo index (``image_id``, ``file_path``, ``label``, ``class_name``).
        test_proba: Model name -> probability of class 1 per test row, shape ``(len(test),)``.
        photo_proba: Model name -> probability per photo row; same model names and order.
        run_id: Written into the prediction tables (the evaluation's name).
        n_bootstrap: Bootstrap resamples for every CI and paired comparison.
        seed: Seed for the bootstrap resamples.

    Raises:
        ValueError: If the model names differ between the two sets or an array length is
            wrong.
    """
    if list(test_proba) != list(photo_proba):
        raise ValueError("test_proba and photo_proba must have the same models in order")
    for name, frame, scores in ((TEST, test, test_proba), (PHOTOS, photos, photo_proba)):
        for model, proba in scores.items():
            if proba.shape != (len(frame),):
                raise ValueError(f"{model} on {name}: {proba.shape} for {len(frame)} rows")

    y_test = np.asarray(test["label"], dtype=np.int64)
    y_photo = np.asarray(photos["label"], dtype=np.int64)
    test_groups = list(test["source_id"])  # molecules
    photo_groups = list(photos["image_id"])  # single images
    photo_slices = {ALL: np.ones(len(photos), dtype=np.bool_)}

    metrics = _metric_rows(
        TEST,
        y_test,
        test_groups,
        test_proba,
        slice_masks(test),
        n_bootstrap=n_bootstrap,
        seed=seed,
    ) + _metric_rows(
        PHOTOS,
        y_photo,
        photo_groups,
        photo_proba,
        photo_slices,
        n_bootstrap=n_bootstrap,
        seed=seed + 1000,
    )
    comparisons = _comparison_rows(
        TEST, y_test, test_groups, test_proba, n_bootstrap=n_bootstrap, seed=seed + 2000
    ) + _comparison_rows(
        PHOTOS, y_photo, photo_groups, photo_proba, n_bootstrap=n_bootstrap, seed=seed + 3000
    )
    calibration = _calibration_rows(TEST, y_test, test_proba) + _calibration_rows(
        PHOTOS, y_photo, photo_proba
    )
    gap = _gap_rows(test, photos, test_proba, photo_proba, n_bootstrap=n_bootstrap, seed=seed)

    test_columns = ["image_id", "source_id", "label"] + [
        c for c in TEST_SLICE_COLUMNS if c in test.columns
    ]
    photo_columns = ["image_id", "file_path", "label", "class_name"]
    return EvaluationTables(
        predictions_test=_prediction_frame(test[test_columns], test_proba, run_id),
        predictions_photos=_prediction_frame(photos[photo_columns], photo_proba, run_id),
        metrics=pd.DataFrame(metrics),
        comparisons=pd.DataFrame(comparisons),
        calibration=pd.DataFrame(calibration),
        gap=pd.DataFrame(gap),
    )


# ---------------------------------------------------------------------------------------
# Scoring the classical baselines
# ---------------------------------------------------------------------------------------


def _check_baseline_run(model_dir: Path, dataset: str, metadata_sha256: str) -> dict[str, Any]:
    """Read the stage-B summary and check it was fitted on the current dataset."""
    path = model_dir / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Fit the baselines first: uv run python -m "
            "aliciadata_vision.training.fit_baselines --config <experiment config>"
        )
    summary: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("dataset") != dataset:
        raise ValueError(f"{path} was fitted on {summary.get('dataset')!r}, not {dataset!r}")
    if summary.get("metadata_sha256") != metadata_sha256:
        raise ValueError(
            f"the image metadata changed since the baselines in {model_dir} were fitted; "
            "refit them before evaluating"
        )
    return summary


def score_baselines(
    config: BaselineExperimentConfig,
    model_dir: Path,
    test_paths: Sequence[Path],
    photo_paths: Sequence[Path],
) -> tuple[dict[str, FloatArray], dict[str, FloatArray], PreprocessConfig]:
    """Load each fitted baseline and compute its probabilities on the test split and photos.

    Each image is preprocessed once (with the preprocessing the models were fitted with) and
    each distinct feature setting is computed once.

    Returns:
        Test probabilities and photo probabilities (model name -> array, in config order)
        and the preprocessing used.

    Raises:
        FileNotFoundError: If a model file is missing.
        ValueError: If a model file does not match the config, or the models were fitted
            with different preprocessing.
    """
    payloads: dict[str, dict[str, Any]] = {}
    for spec in config.baselines:
        path = model_dir / "models" / f"{spec.name}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; refit the baselines")
        payload = load_model(path)
        if BaselineSpec.model_validate(payload["spec"]) != spec:
            raise ValueError(f"{path} was fitted with a different spec than the config")
        payloads[spec.name] = payload
    preprocess_dumps = {
        json.dumps(payload["preprocess_config"], sort_keys=True) for payload in payloads.values()
    }
    if len(preprocess_dumps) != 1:
        raise ValueError(f"the models in {model_dir} used different preprocessing")
    preprocess_config = PreprocessConfig.model_validate(
        next(iter(payloads.values()))["preprocess_config"]
    )
    preprocessor = Preprocessor(preprocess_config)
    feature_configs = list(
        dict.fromkeys(spec.features for spec in config.baselines if spec.features is not None)
    )
    logger.info("Computing features for %d test images", len(test_paths))
    test_features = compute_features(test_paths, preprocessor, feature_configs)
    logger.info("Computing features for %d photos", len(photo_paths))
    photo_features = compute_features(photo_paths, preprocessor, feature_configs)

    test_proba: dict[str, FloatArray] = {}
    photo_proba: dict[str, FloatArray] = {}
    for spec in config.baselines:
        model = payloads[spec.name]["model"]
        for features, n_rows, out in (
            (test_features, len(test_paths), test_proba),
            (photo_features, len(photo_paths), photo_proba),
        ):
            x = baseline_inputs(spec, features, n_rows)
            out[spec.name] = np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)
    return test_proba, photo_proba, preprocess_config


# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------


def _append_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to the photo-evaluation registry (created with a header if new)."""
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, mode="a", header=not path.is_file(), index=False)


def run(
    config: BaselineExperimentConfig,
    photo_config: PhotoSetConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    overwrite: bool = False,
) -> EvaluationTables:
    """Evaluate the fitted baselines of ``config`` on the test split and the photos.

    Returns:
        The evaluation tables (also written to ``output/evaluation/<config.name>/``).

    Raises:
        FileExistsError: If outputs exist and ``overwrite`` is False.
        ValueError: If the test split or the photos lack a class, or the fitted models do
            not match the config or data.
    """
    data_config = load_data_config(resolve_config_path(config.data_config))
    out_dir = output_dir / OUTPUT_SUBDIR / config.name
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains {existing}; use --overwrite")

    seed_everything(config.seed)
    folder = data_dir / "processed" / data_config.name
    metadata_sha256 = file_sha256(folder / METADATA_FILE)
    model_dir = output_dir / BASELINE_SUBDIR / config.name
    baseline_summary = _check_baseline_run(model_dir, data_config.name, metadata_sha256)

    metadata = load_image_metadata(folder)
    test = metadata[metadata["split"] == TEST_SPLIT].reset_index(drop=True)
    if {"smiles", "n_heteroatoms"} <= set(test.columns):
        test = add_heteroatom_split(test)
    else:
        logger.warning("no smiles/n_heteroatoms columns: skipping the ring-heteroatom slices")
    photos = index_photos(photo_root(photo_config, data_dir), photo_config)
    for name, frame in ((TEST, test), (PHOTOS, photos)):
        if frame["label"].nunique() < 2:
            raise ValueError(f"the {name} set lacks a class")

    test_paths = [folder / str(p) for p in test["file_path"]]
    photo_paths = [Path(str(p)) for p in photos["file_path"]]
    test_proba, photo_proba, preprocess_config = score_baselines(
        config, model_dir, test_paths, photo_paths
    )
    tables = evaluate_scores(
        test,
        photos,
        test_proba,
        photo_proba,
        run_id=config.name,
        n_bootstrap=n_bootstrap,
        seed=config.seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tables.predictions_test.to_csv(out_dir / "predictions_test.csv", index=False)
    tables.predictions_photos.to_csv(out_dir / "predictions_photos.csv", index=False)
    tables.metrics.to_csv(out_dir / "metrics.csv", index=False)
    tables.comparisons.to_csv(out_dir / "comparisons.csv", index=False)
    tables.calibration.to_csv(out_dir / "calibration.csv", index=False)
    tables.gap.to_csv(out_dir / "gap.csv", index=False)
    photos.to_csv(out_dir / "photo_index.csv", index=False)

    commit = git_commit()
    evaluated_at = datetime.now(UTC).isoformat(timespec="seconds")
    summary: dict[str, Any] = {
        "experiment": config.name,
        "model_family": "classical_baselines",
        "model_dir": str(model_dir),
        "selection_split": baseline_summary.get("selection_split"),
        "dataset": data_config.name,
        "data_version": data_config.data_version,
        "metadata_sha256": metadata_sha256,
        "photo_set": photo_config.name,
        "photo_sources": list(photo_config.sources),
        "photo_class_balance": class_balance(photos),
        "test_class_balance": {
            str(k): int(v) for k, v in test["label"].value_counts().sort_index().items()
        },
        "images": {TEST: len(test), PHOTOS: len(photos)},
        "test_molecules": int(test["source_id"].nunique()),
        "threshold": DEFAULT_THRESHOLD,
        "primary_metric": PRIMARY_METRIC,
        "primary_comparison": None,  # none pre-declared: all comparisons are exploratory
        "bootstrap": {
            "n": n_bootstrap,
            "level": CI_LEVEL,
            "test_groups": "source_id (molecule)",
            "photo_groups": "image_id (single photo)",
        },
        "models": list(test_proba),
        "gap": tables.gap.to_dict(orient="records"),
        "seed": config.seed,
        "evaluated_at": evaluated_at,
        "git_commit": commit,
        "environment": environment_summary(),
        "config": config.model_dump(mode="json"),
        "preprocess_config": preprocess_config.model_dump(mode="json"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    photo_all = tables.metrics[
        (tables.metrics["dataset"] == PHOTOS) & (tables.metrics["slice"] == ALL)
    ]
    _append_registry(
        output_dir / OUTPUT_SUBDIR / REGISTRY_FILE,
        [
            {
                "evaluated_at": evaluated_at,
                "experiment": config.name,
                "model": row["model"],
                "n_photos": int(row["n"]),
                "balanced_accuracy": row["balanced_accuracy"],
                "balanced_accuracy_ci_low": row["balanced_accuracy_ci_low"],
                "balanced_accuracy_ci_high": row["balanced_accuracy_ci_high"],
                "roc_auc": row["roc_auc"],
                "git_commit": commit,
            }
            for row in photo_all.to_dict(orient="records")
        ],
    )
    for row in photo_all.to_dict(orient="records"):
        logger.info(
            "%s on photos: balanced accuracy %.4f (95%% CI %.4f-%.4f)",
            row["model"],
            row["balanced_accuracy"],
            row["balanced_accuracy_ci_low"],
            row["balanced_accuracy_ci_high"],
        )
    logger.info("Wrote %s", out_dir)
    return tables


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate frozen models on the synthetic test split and the photos."
    )
    parser.add_argument(
        "--experiment", required=True, type=Path, help="Experiment config YAML (baselines)."
    )
    parser.add_argument("--photos", required=True, type=Path, help="Photo-set config YAML.")
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=f"Bootstrap resamples (default {DEFAULT_N_BOOTSTRAP}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    if args.n_bootstrap < 1:
        parser.error("--n-bootstrap must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_baseline_config(args.experiment),
        load_photo_config(args.photos),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        n_bootstrap=args.n_bootstrap,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
