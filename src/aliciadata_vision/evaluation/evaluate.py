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

Two kinds of experiment:

- **Classical baselines** (stage B): the fitted models in ``output/baselines/<name>/``.
- **CNN experiments** (stage D): each seed's best checkpoint in
  ``output/runs/<name>/seed_<seed>/``, one model per seed, optionally with the baselines
  scored alongside (``--baselines``) so comparisons are paired. Adds ``seed_summary.csv``
  (mean and SD over seeds) and, if the config declares one, ``primary.json`` (the
  pre-declared primary comparison: the seed-averaged metric vs one baseline, or vs another
  CNN experiment's seed-averaged metric, whose checkpoints are then scored too). The
  prediction tables also hold each network's raw ``logit``, and ROC-AUC / PR-AUC are
  computed from the logits (``rank_score`` in ``metrics.csv``), because probabilities that
  saturate to exactly 0 or 1 tie and lose the ranking.

Usage::

    uv run python -m aliciadata_vision.evaluation.evaluate \\
        --experiment configs/experiment/baselines.yaml \\
        --photos configs/photos/textbook.yaml

    uv run python -m aliciadata_vision.evaluation.evaluate \\
        --experiment configs/experiment/small_cnn_mixed.yaml \\
        --photos configs/photos/textbook.yaml \\
        --baselines configs/experiment/baselines.yaml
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
import yaml

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import DataConfig, load_data_config
from aliciadata_vision.data.datasets import (
    METADATA_FILE,
    TEST_SPLIT,
    PhotoDataset,
    SyntheticImageDataset,
    load_image_metadata,
)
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
    pr_auc,
    roc_auc,
)
from aliciadata_vision.models.baselines import BaselineSpec
from aliciadata_vision.models.networks import build_network, parse_network_config
from aliciadata_vision.training.config import (
    BaselineExperimentConfig,
    CNNExperimentConfig,
    PrimaryComparison,
    load_baseline_config,
    load_cnn_config,
    resolve_config_path,
)
from aliciadata_vision.training.fit_baselines import OUTPUT_SUBDIR as BASELINE_SUBDIR
from aliciadata_vision.training.fit_baselines import (
    baseline_inputs,
    compute_features,
    load_model,
)
from aliciadata_vision.training.train import (
    BEST_CHECKPOINT,
    CHECKPOINT_DIR,
    load_checkpoint,
    make_loader,
    predict_logits,
    seed_dir,
    sigmoid,
)
from aliciadata_vision.training.train import OUTPUT_SUBDIR as RUNS_SUBDIR
from aliciadata_vision.utils.device import get_device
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
# Written by CNN evaluations only.
CNN_OUTPUT_FILES: tuple[str, ...] = ("seed_summary.csv", "primary.json")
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
    rank_scores: dict[str, FloatArray] | None = None,
) -> list[dict[str, Any]]:
    """One metrics row per model and slice.

    ``rank_scores`` (model -> raw logit per row) replace the probabilities for ROC-AUC,
    PR-AUC and the ROC-AUC CI: the ranking is the same, but logits keep apart images whose
    float probabilities saturate to exactly 0 or 1 (ties would push the AUC towards 0.5).
    """
    rank_scores = rank_scores or {}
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
            has_logits = model in rank_scores
            r_slice = rank_scores[model][mask] if has_logits else p_slice
            metrics = binary_metrics(y_slice, p_slice)
            metrics["roc_auc"] = roc_auc(y_slice, r_slice)
            metrics["pr_auc"] = pr_auc(y_slice, r_slice)
            ba_low, ba_high = bootstrap_ci(samples, _ba_statistic(y_slice, pred), CI_LEVEL)
            auc_low, auc_high = bootstrap_ci(samples, _auc_statistic(y_slice, r_slice), CI_LEVEL)
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "slice": slice_name,
                    "n_groups": len(set(slice_groups)),
                    "rank_score": "logit" if has_logits else "probability",
                    **metrics,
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
    base: pd.DataFrame,
    probabilities: dict[str, FloatArray],
    run_id: str,
    logits: dict[str, FloatArray],
) -> pd.DataFrame:
    frames = []
    for model, proba in probabilities.items():
        frame = base.copy()
        frame.insert(0, "run_id", run_id)
        frame.insert(1, "model", model)
        # Raw logit for networks; NaN for the classical baselines (they have none).
        frame["logit"] = logits.get(model, np.nan)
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
    test_logits: dict[str, FloatArray] | None = None,
    photo_logits: dict[str, FloatArray] | None = None,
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
        test_logits: Optional raw logits (model name -> array like ``test_proba``) for the
            models that have them (the networks). Used for ROC-AUC and PR-AUC instead of the
            probabilities, and written to the prediction tables as ``logit``.
        photo_logits: The same for the photos; must name the same models in order.

    Raises:
        ValueError: If the model names differ between the two sets, an array length is
            wrong, or the logits name unknown models or differ between the two sets.
    """
    test_logits = test_logits or {}
    photo_logits = photo_logits or {}
    if list(test_proba) != list(photo_proba):
        raise ValueError("test_proba and photo_proba must have the same models in order")
    if list(test_logits) != list(photo_logits):
        raise ValueError("test_logits and photo_logits must have the same models in order")
    if not set(test_logits) <= set(test_proba):
        raise ValueError("logits given for models without probabilities")
    for name, frame, scores in (
        (TEST, test, test_proba),
        (PHOTOS, photos, photo_proba),
        (TEST, test, test_logits),
        (PHOTOS, photos, photo_logits),
    ):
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
        rank_scores=test_logits,
    ) + _metric_rows(
        PHOTOS,
        y_photo,
        photo_groups,
        photo_proba,
        photo_slices,
        n_bootstrap=n_bootstrap,
        seed=seed + 1000,
        rank_scores=photo_logits,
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
        predictions_test=_prediction_frame(test[test_columns], test_proba, run_id, test_logits),
        predictions_photos=_prediction_frame(
            photos[photo_columns], photo_proba, run_id, photo_logits
        ),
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


@dataclass(frozen=True)
class EvaluationData:
    """The images every model is scored on, loaded once."""

    folder: Path
    data_config: DataConfig
    metadata_sha256: str
    test: pd.DataFrame
    photos: pd.DataFrame


def _out_dir(output_dir: Path, name: str, overwrite: bool) -> Path:
    out_dir = output_dir / OUTPUT_SUBDIR / name
    existing = [f for f in OUTPUT_FILES + CNN_OUTPUT_FILES if (out_dir / f).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains {existing}; use --overwrite")
    return out_dir


def load_evaluation_data(
    data_config_path: Path, photo_config: PhotoSetConfig, data_dir: Path
) -> EvaluationData:
    """Load the synthetic test split (with slice columns) and index the photos.

    Raises:
        ValueError: If either set lacks a class.
    """
    data_config = load_data_config(resolve_config_path(data_config_path))
    folder = data_dir / "processed" / data_config.name
    metadata_sha256 = file_sha256(folder / METADATA_FILE)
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
    return EvaluationData(folder, data_config, metadata_sha256, test, photos)


def _baseline_scores(
    config: BaselineExperimentConfig, data: EvaluationData, output_dir: Path
) -> tuple[dict[str, FloatArray], dict[str, FloatArray], PreprocessConfig, dict[str, Any]]:
    model_dir = output_dir / BASELINE_SUBDIR / config.name
    baseline_summary = _check_baseline_run(model_dir, data.data_config.name, data.metadata_sha256)
    test_paths = [data.folder / str(p) for p in data.test["file_path"]]
    photo_paths = [Path(str(p)) for p in data.photos["file_path"]]
    test_proba, photo_proba, preprocess_config = score_baselines(
        config, model_dir, test_paths, photo_paths
    )
    return test_proba, photo_proba, preprocess_config, baseline_summary


def _write_outputs(
    out_dir: Path,
    output_dir: Path,
    experiment: str,
    tables: EvaluationTables,
    data: EvaluationData,
    summary: dict[str, Any],
    extra: dict[str, pd.DataFrame] | None = None,
) -> None:
    """Write the tables, the photo index, ``summary.json``, and the registry rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables.predictions_test.to_csv(out_dir / "predictions_test.csv", index=False)
    tables.predictions_photos.to_csv(out_dir / "predictions_photos.csv", index=False)
    tables.metrics.to_csv(out_dir / "metrics.csv", index=False)
    tables.comparisons.to_csv(out_dir / "comparisons.csv", index=False)
    tables.calibration.to_csv(out_dir / "calibration.csv", index=False)
    tables.gap.to_csv(out_dir / "gap.csv", index=False)
    data.photos.to_csv(out_dir / "photo_index.csv", index=False)
    for file_name, frame in (extra or {}).items():
        frame.to_csv(out_dir / file_name, index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    photo_all = tables.metrics[
        (tables.metrics["dataset"] == PHOTOS) & (tables.metrics["slice"] == ALL)
    ].to_dict(orient="records")
    _append_registry(
        output_dir / OUTPUT_SUBDIR / REGISTRY_FILE,
        [
            {
                "evaluated_at": summary["evaluated_at"],
                "experiment": experiment,
                "model": row["model"],
                "n_photos": int(row["n"]),
                "balanced_accuracy": row["balanced_accuracy"],
                "balanced_accuracy_ci_low": row["balanced_accuracy_ci_low"],
                "balanced_accuracy_ci_high": row["balanced_accuracy_ci_high"],
                "roc_auc": row["roc_auc"],
                "git_commit": summary["git_commit"],
            }
            for row in photo_all
        ],
    )
    for row in photo_all:
        logger.info(
            "%s on photos: balanced accuracy %.4f (95%% CI %.4f-%.4f)",
            row["model"],
            row["balanced_accuracy"],
            row["balanced_accuracy_ci_low"],
            row["balanced_accuracy_ci_high"],
        )
    logger.info("Wrote %s", out_dir)


def _common_summary(
    data: EvaluationData, models: list[str], gap: pd.DataFrame, n_bootstrap: int
) -> dict[str, Any]:
    return {
        "dataset": data.data_config.name,
        "data_version": data.data_config.data_version,
        "metadata_sha256": data.metadata_sha256,
        "photo_class_balance": class_balance(data.photos),
        "test_class_balance": {
            str(k): int(v) for k, v in data.test["label"].value_counts().sort_index().items()
        },
        "images": {TEST: len(data.test), PHOTOS: len(data.photos)},
        "test_molecules": int(data.test["source_id"].nunique()),
        "threshold": DEFAULT_THRESHOLD,
        "primary_metric": PRIMARY_METRIC,
        "bootstrap": {
            "n": n_bootstrap,
            "level": CI_LEVEL,
            "test_groups": "source_id (molecule)",
            "photo_groups": "image_id (single photo)",
        },
        "models": models,
        "gap": gap.to_dict(orient="records"),
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "environment": environment_summary(),
    }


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
    out_dir = _out_dir(output_dir, config.name, overwrite)
    seed_everything(config.seed)
    data = load_evaluation_data(config.data_config, photo_config, data_dir)
    test_proba, photo_proba, preprocess_config, baseline_summary = _baseline_scores(
        config, data, output_dir
    )
    tables = evaluate_scores(
        data.test,
        data.photos,
        test_proba,
        photo_proba,
        run_id=config.name,
        n_bootstrap=n_bootstrap,
        seed=config.seed,
    )
    summary = {
        "experiment": config.name,
        "model_family": "classical_baselines",
        "model_dir": str(output_dir / BASELINE_SUBDIR / config.name),
        "selection_split": baseline_summary.get("selection_split"),
        "photo_set": photo_config.name,
        "primary_comparison": None,  # none pre-declared: all comparisons are exploratory
        **_common_summary(data, list(test_proba), tables.gap, n_bootstrap),
        "photo_sources": list(photo_config.sources),
        "seed": config.seed,
        "config": config.model_dump(mode="json"),
        "preprocess_config": preprocess_config.model_dump(mode="json"),
    }
    _write_outputs(out_dir, output_dir, config.name, tables, data, summary)
    return tables


# ---------------------------------------------------------------------------------------
# CNN experiments
# ---------------------------------------------------------------------------------------


def cnn_model_name(experiment: str, seed: int) -> str:
    """Name of one seed's model in the evaluation tables."""
    return f"{experiment}_seed{seed}"


@dataclass(frozen=True)
class CNNScores:
    """Per-image outputs of every seed's best checkpoint (model name -> array, seed order)."""

    test_logits: dict[str, FloatArray]
    photo_logits: dict[str, FloatArray]
    preprocess_config: PreprocessConfig

    @property
    def test_proba(self) -> dict[str, FloatArray]:
        """Probabilities of class 1 on the test split (sigmoid of the logits)."""
        return {name: sigmoid(z) for name, z in self.test_logits.items()}

    @property
    def photo_proba(self) -> dict[str, FloatArray]:
        """Probabilities of class 1 on the photos (sigmoid of the logits)."""
        return {name: sigmoid(z) for name, z in self.photo_logits.items()}


def score_cnn_runs(
    config: CNNExperimentConfig, data: EvaluationData, output_dir: Path
) -> CNNScores:
    """Score each seed's best checkpoint on the test split and the photos.

    Returns:
        Raw logits on both sets (probabilities are derived from them) and the
        preprocessing used.

    Raises:
        FileNotFoundError: If a seed has no best checkpoint.
        ValueError: If a checkpoint belongs to another experiment, was trained on different
            image metadata, or the seeds used different preprocessing.
    """
    checkpoints: dict[int, dict[str, Any]] = {}
    for seed in config.seeds:
        path = seed_dir(output_dir, config.name, seed) / CHECKPOINT_DIR / BEST_CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Train first: uv run python -m "
                "aliciadata_vision.training.train --config <experiment config>"
            )
        checkpoint = load_checkpoint(path)
        if checkpoint.get("experiment") != config.name or checkpoint.get("seed") != seed:
            raise ValueError(f"{path} belongs to another experiment or seed")
        if checkpoint.get("metadata_sha256") != data.metadata_sha256:
            raise ValueError(
                f"the image metadata changed since {path} was trained; retrain before evaluating"
            )
        checkpoints[seed] = checkpoint
    preprocess_dumps = {
        json.dumps(c["preprocess_config"], sort_keys=True) for c in checkpoints.values()
    }
    if len(preprocess_dumps) != 1:
        raise ValueError(f"the seeds of {config.name} used different preprocessing")
    preprocess_config = PreprocessConfig.model_validate(
        next(iter(checkpoints.values()))["preprocess_config"]
    )
    preprocessor = Preprocessor(preprocess_config)
    device = get_device(config.training.device)
    loader_args: dict[str, Any] = {
        "batch_size": config.training.batch_size,
        "shuffle": False,
        "seed": config.seeds[0],
        "num_workers": config.training.num_workers,
        "device": device,
    }
    test_set = SyntheticImageDataset(
        data.folder, TEST_SPLIT, preprocessor, allow_test=True, metadata=data.test
    )
    loaders = {
        TEST: make_loader(test_set, **loader_args),
        PHOTOS: make_loader(PhotoDataset(data.photos, preprocessor), **loader_args),
    }
    expected = {TEST: data.test["label"], PHOTOS: data.photos["label"]}

    test_logits: dict[str, FloatArray] = {}
    photo_logits: dict[str, FloatArray] = {}
    for seed, checkpoint in checkpoints.items():
        # The checkpoint holds every weight: no ImageNet download needed.
        network = build_network(
            parse_network_config(checkpoint["network_config"]), load_pretrained=False
        )
        network.load_state_dict(checkpoint["model_state"])
        network.to(device)
        name = cnn_model_name(config.name, seed)
        logger.info("Scoring %s (best epoch %s)", name, checkpoint.get("epoch"))
        for dataset, out in ((TEST, test_logits), (PHOTOS, photo_logits)):
            y, logits = predict_logits(network, loaders[dataset], device)
            if not np.array_equal(y, np.asarray(expected[dataset], dtype=np.int64)):
                raise RuntimeError(f"{dataset} images were scored out of order")
            out[name] = logits
    return CNNScores(test_logits, photo_logits, preprocess_config)


SUMMARY_METRICS: tuple[str, ...] = (
    "balanced_accuracy",
    "accuracy",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "ece",
)


def seed_summary(metrics: pd.DataFrame, experiment: str, models: Sequence[str]) -> pd.DataFrame:
    """Mean and SD (ddof = 1) over seeds of each metric, per dataset and slice."""
    rows = metrics[metrics["model"].isin(list(models))]
    out: list[dict[str, Any]] = []
    for (dataset, slice_name), group in rows.groupby(["dataset", "slice"], sort=False):
        row: dict[str, Any] = {
            "experiment": experiment,
            "dataset": dataset,
            "slice": slice_name,
            "n_seeds": len(group),
        }
        for metric in SUMMARY_METRICS:
            values = group[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def primary_comparison_result(
    comparison: PrimaryComparison,
    data: EvaluationData,
    seed_proba: dict[str, FloatArray],
    reference_proba: Sequence[FloatArray],
    *,
    experiment: str,
    reference: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """The pre-declared primary comparison: seed-averaged metric vs a reference.

    The reference is one classical baseline (``reference_proba`` has one entry) or another
    CNN experiment (one entry per seed, averaged like the experiment's). A paired
    bootstrap over the same resamples: each resample computes the experiment's mean
    balanced accuracy over seeds minus the reference's. One pre-declared test, so no
    multiple-comparison correction.
    """
    if not reference_proba:
        raise ValueError("the reference has no scores")
    frame = data.photos if comparison.dataset == PHOTOS else data.test
    y = np.asarray(frame["label"], dtype=np.int64)
    groups = list(frame["image_id"] if comparison.dataset == PHOTOS else frame["source_id"])
    samples = bootstrap_samples(groups, n_bootstrap=n_bootstrap, seed=seed)
    preds = [_predict(p) for p in seed_proba.values()]
    reference_preds = [_predict(p) for p in reference_proba]

    def experiment_statistic(rows: IntArray) -> float:
        return float(np.mean([balanced_accuracy(y[rows], p[rows]) for p in preds]))

    def reference_statistic(rows: IntArray) -> float:
        return float(np.mean([balanced_accuracy(y[rows], p[rows]) for p in reference_preds]))

    every_row = np.arange(len(y), dtype=np.int64)
    per_seed = [balanced_accuracy(y, p) for p in preds]
    reference_per_seed = [balanced_accuracy(y, p) for p in reference_preds]
    reference_value = reference_statistic(every_row)
    is_baseline = comparison.baseline is not None
    difference = paired_bootstrap_difference(
        samples, experiment_statistic, reference_statistic, CI_LEVEL
    )
    return {
        "experiment": experiment,
        "reference": reference,
        "reference_kind": "baseline" if is_baseline else "experiment",
        "baseline": comparison.baseline,
        "dataset": comparison.dataset,
        "metric": comparison.metric,
        "n_seeds": len(preds),
        "experiment_mean": experiment_statistic(every_row),
        "experiment_sd": float(np.std(per_seed, ddof=1)) if len(preds) > 1 else float("nan"),
        "experiment_per_seed": per_seed,
        "reference_value": reference_value,
        "reference_sd": (
            float(np.std(reference_per_seed, ddof=1)) if len(reference_preds) > 1 else float("nan")
        ),
        "reference_per_seed": reference_per_seed,
        "baseline_value": reference_value if is_baseline else None,
        "difference": experiment_statistic(every_row) - reference_value,
        "difference_ci_low": difference["ci_low"],
        "difference_ci_high": difference["ci_high"],
        "p_value": difference["p_value"],
        "n_bootstrap": n_bootstrap,
        "note": "pre-declared primary comparison; a single test, not multiplicity-corrected",
    }


def run_cnn(
    config: CNNExperimentConfig,
    photo_config: PhotoSetConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    baselines: BaselineExperimentConfig | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    overwrite: bool = False,
) -> EvaluationTables:
    """Evaluate every seed of a CNN experiment (and optionally the baselines alongside).

    The baselines, when given, are scored on the same images so the pairwise comparisons
    and the primary comparison are paired. Writes ``output/evaluation/<config.name>/``: the
    same files as :func:`run`, plus ``seed_summary.csv`` (mean and SD over seeds) and, if a
    primary comparison is declared, ``primary.json``.

    A primary comparison with a ``reference_experiment`` scores that experiment's
    checkpoints too (they must exist) on the same images; it is used only for
    ``primary.json`` and is not added to the other tables.

    Raises:
        FileExistsError: If outputs exist and ``overwrite`` is False.
        ValueError: If the primary comparison needs baselines that were not given, its
            reference experiment does not fit (other dataset or preprocessing), or the
            checkpoints or baselines do not match the data.
    """
    primary = config.primary_comparison
    reference_config: CNNExperimentConfig | None = None
    if primary is not None and primary.reference_experiment is not None:
        reference_config = load_cnn_config(resolve_config_path(primary.reference_experiment))
        if reference_config.name == config.name:
            raise ValueError(f"{config.name} cannot be its own reference experiment")
        reference_data = load_data_config(resolve_config_path(reference_config.data_config))
        own_data = load_data_config(resolve_config_path(config.data_config))
        if reference_data.name != own_data.name:
            raise ValueError(
                f"the reference experiment {reference_config.name} uses dataset "
                f"{reference_data.name!r}, {config.name} {own_data.name!r}"
            )
    if primary is not None and primary.baseline is not None:
        if baselines is None:
            raise ValueError(
                f"{config.name} declares a primary comparison with {primary.baseline!r}; "
                "pass --baselines <baseline experiment config>"
            )
        if primary.baseline not in [spec.name for spec in baselines.baselines]:
            raise ValueError(f"baseline {primary.baseline!r} is not in {baselines.name}")
    out_dir = _out_dir(output_dir, config.name, overwrite)
    bootstrap_seed = config.seeds[0]
    seed_everything(bootstrap_seed)
    data = load_evaluation_data(config.data_config, photo_config, data_dir)
    if baselines is not None:
        baseline_data = load_data_config(resolve_config_path(baselines.data_config))
        if baseline_data.name != data.data_config.name:
            raise ValueError(
                f"the baselines use dataset {baseline_data.name!r}, the CNN "
                f"{data.data_config.name!r}"
            )

    cnn = score_cnn_runs(config, data, output_dir)
    preprocess_config = cnn.preprocess_config
    cnn_test = cnn.test_proba
    test_proba, photo_proba = dict(cnn_test), cnn.photo_proba
    baseline_preprocess: dict[str, Any] | None = None
    if baselines is not None:
        b_test, b_photo, b_preprocess, _ = _baseline_scores(baselines, data, output_dir)
        test_proba.update(b_test)
        photo_proba.update(b_photo)
        baseline_preprocess = b_preprocess.model_dump(mode="json")

    tables = evaluate_scores(
        data.test,
        data.photos,
        test_proba,
        photo_proba,
        run_id=config.name,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
        test_logits=cnn.test_logits,
        photo_logits=cnn.photo_logits,
    )
    seeds_table = seed_summary(tables.metrics, config.name, list(cnn_test))
    primary_result: dict[str, Any] | None = None
    if primary is not None:
        scores = photo_proba if primary.dataset == PHOTOS else test_proba
        if reference_config is not None:
            # The reference's frozen checkpoints, scored on the same images.
            reference_scores = score_cnn_runs(reference_config, data, output_dir)
            if reference_scores.preprocess_config != preprocess_config:
                raise ValueError(
                    f"{reference_config.name} was evaluated with different preprocessing"
                )
            by_dataset = (
                reference_scores.photo_proba
                if primary.dataset == PHOTOS
                else reference_scores.test_proba
            )
            reference_name = reference_config.name
            reference_proba = list(by_dataset.values())
        else:
            assert primary.baseline is not None  # validated: exactly one reference
            reference_name = primary.baseline
            reference_proba = [scores[primary.baseline]]
        primary_result = primary_comparison_result(
            primary,
            data,
            {name: scores[name] for name in cnn_test},
            reference_proba,
            experiment=config.name,
            reference=reference_name,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed + 4000,
        )
    cnn_gap = tables.gap[tables.gap["model"].isin(list(cnn_test))]["gap"]
    summary = {
        "experiment": config.name,
        "model_family": "cnn",
        "seeds": list(config.seeds),
        "train_styles": list(config.train_styles) if config.train_styles else None,
        "runs_dir": str(output_dir / RUNS_SUBDIR / config.name),
        "selection_split": "val",
        "baselines": baselines.name if baselines is not None else None,
        "photo_set": photo_config.name,
        "primary_comparison": primary_result,
        **_common_summary(data, list(test_proba), tables.gap, n_bootstrap),
        "photo_sources": list(photo_config.sources),
        "gap_over_seeds": {
            "mean": float(cnn_gap.mean()),
            "sd": float(cnn_gap.std(ddof=1)) if len(cnn_gap) > 1 else float("nan"),
        },
        "bootstrap_seed": bootstrap_seed,
        "config": config.model_dump(mode="json"),
        "preprocess_config": preprocess_config.model_dump(mode="json"),
        "baseline_preprocess_config": baseline_preprocess,
    }
    if primary_result is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "primary.json").write_text(
            json.dumps(primary_result, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "Primary: %s mean %s %.4f vs %s %.4f, difference %.4f (95%% CI %.4f-%.4f), p %.4f",
            config.name,
            primary.metric if primary is not None else "",
            primary_result["experiment_mean"],
            primary_result["reference"],
            primary_result["reference_value"],
            primary_result["difference"],
            primary_result["difference_ci_low"],
            primary_result["difference_ci_high"],
            primary_result["p_value"],
        )
    _write_outputs(
        out_dir,
        output_dir,
        config.name,
        tables,
        data,
        summary,
        extra={"seed_summary.csv": seeds_table},
    )
    return tables


def _is_baseline_config(path: Path) -> bool:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return isinstance(raw, dict) and "baselines" in raw


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate frozen models on the synthetic test split and the photos."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        type=Path,
        help="Experiment config YAML: classical baselines or a CNN experiment.",
    )
    parser.add_argument("--photos", required=True, type=Path, help="Photo-set config YAML.")
    parser.add_argument(
        "--baselines",
        type=Path,
        help="CNN experiments only: baseline experiment config to score alongside (needed "
        "for a declared primary comparison).",
    )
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
    photo_config = load_photo_config(args.photos)
    if _is_baseline_config(args.experiment):
        if args.baselines is not None:
            parser.error("--baselines is only for CNN experiments")
        run(
            load_baseline_config(args.experiment),
            photo_config,
            data_dir=get_data_dir(),
            output_dir=get_output_dir(),
            n_bootstrap=args.n_bootstrap,
            overwrite=args.overwrite,
        )
    else:
        run_cnn(
            load_cnn_config(args.experiment),
            photo_config,
            data_dir=get_data_dir(),
            output_dir=get_output_dir(),
            baselines=load_baseline_config(args.baselines) if args.baselines else None,
            n_bootstrap=args.n_bootstrap,
            overwrite=args.overwrite,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
