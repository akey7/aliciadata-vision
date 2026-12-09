"""Descriptive diagnostic: do simple image statistics track a network's logits?

Hypothesis under test (from the stage-D1 results, CLAUDE.md section 6): photos differ from
the clean renders in overall grey level and ink coverage (grey paper, shadows, texture,
surrounding text), and the network may read "more dark pixels" as "benzene", which would
push every photo to a confident positive. This script measures, on the **preprocessed**
images the network actually sees, a few global statistics and sets them beside each image's
seed-averaged logit.

It changes nothing: no model, threshold, preprocessing or augmentation is chosen here, and
it reads only outputs of an evaluation that already ran (frozen models, threshold 0.5). It
reads the synthetic test split, which has already been used for that final evaluation, for
description only. Results are correlations, not causes: an intervention (e.g., a
degradation augmentation, stage F) is needed to test the hypothesis.

Per image (``image_stats.csv``), on the preprocessed ``L`` image scaled to [0, 1]:

- ``mean_intensity``, ``std_intensity`` and ``dark_fraction`` (pixels below the dark
  threshold, 0.5 by default) over the whole network input, padding included;
- ``content_mean_intensity`` and ``content_dark_fraction`` over the resized image only
  (padding excluded), and ``pad_fraction``;
- ``mean_logit`` and ``sd_logit`` over the seeds, and ``n_predicted_positive``.

Summaries: ``group_summary.csv`` (per dataset and label: mean and quantiles),
``correlations.csv`` (Spearman correlation of each statistic with ``mean_logit``, per
dataset and within each label, so the class difference does not drive it), and
``coverage.csv`` (fraction of photos inside the test split's central 98% of each
statistic). Written to ``output/evaluation/<experiment>/diagnostics/``.

Usage::

    uv run python -m aliciadata_vision.evaluation.photo_diagnostics \\
        --experiment configs/experiment/small_cnn_mixed.yaml \\
        --photos configs/photos/textbook.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image

from aliciadata_vision.data.photos import PhotoSetConfig, load_photo_config
from aliciadata_vision.data.preprocess import PreprocessConfig, Preprocessor, ResizeInfo
from aliciadata_vision.evaluation.evaluate import (
    OUTPUT_SUBDIR,
    PHOTOS,
    TEST,
    cnn_model_name,
    load_evaluation_data,
)
from aliciadata_vision.training.config import CNNExperimentConfig, load_cnn_config
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import git_commit

logger = logging.getLogger(__name__)

DIAGNOSTICS_SUBDIR = "diagnostics"
OUTPUT_FILES: tuple[str, ...] = (
    "image_stats.csv",
    "group_summary.csv",
    "correlations.csv",
    "coverage.csv",
    "summary.json",
)
# Midpoint between black ink (0) and white paper (1): a pixel darker than this reads as ink.
DEFAULT_DARK_THRESHOLD = 0.5
STATISTICS: tuple[str, ...] = (
    "mean_intensity",
    "std_intensity",
    "dark_fraction",
    "content_mean_intensity",
    "content_dark_fraction",
    "pad_fraction",
)
# The test split's central range used for coverage.csv (1st to 99th percentile).
COVERAGE_QUANTILES = (0.01, 0.99)


# ---------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------


def content_box(info: ResizeInfo, size: int) -> tuple[int, int, int, int]:
    """Pixel box ``(left, top, right, bottom)`` of the resized image inside the padding.

    Args:
        info: The resize transform returned by the preprocessing.
        size: Side length of the square preprocessed image.
    """
    width, height = info.original_size
    left = round(info.offset[0])
    top = round(info.offset[1])
    right = min(size, left + max(1, round(width * info.scale)))
    bottom = min(size, top + max(1, round(height * info.scale)))
    return left, top, right, bottom


def image_statistics(
    image: Image.Image,
    box: tuple[int, int, int, int] | None = None,
    *,
    dark_threshold: float = DEFAULT_DARK_THRESHOLD,
) -> dict[str, float]:
    """Global grey-level statistics of one preprocessed image.

    Args:
        image: Mode-``L`` image; values are scaled to [0, 1] (0 = black, 1 = white).
        box: The content box ``(left, top, right, bottom)`` (padding outside it); None
            means the whole image is content.
        dark_threshold: A pixel strictly below this value counts as dark.

    Returns:
        The values named in :data:`STATISTICS`.
    """
    if image.mode != "L":
        raise ValueError(f"expected a mode-L image, got {image.mode}")
    pixels = np.asarray(image, dtype=np.float64) / 255.0
    height, width = pixels.shape
    left, top, right, bottom = box if box is not None else (0, 0, width, height)
    content = pixels[top:bottom, left:right]
    if content.size == 0:
        raise ValueError(f"empty content box {box} for a {width}x{height} image")
    return {
        "mean_intensity": float(pixels.mean()),
        "std_intensity": float(pixels.std()),
        "dark_fraction": float(np.mean(pixels < dark_threshold)),
        "content_mean_intensity": float(content.mean()),
        "content_dark_fraction": float(np.mean(content < dark_threshold)),
        "pad_fraction": float(1.0 - content.size / pixels.size),
    }


def spearman(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Spearman rank correlation (average ranks for ties); NaN if undefined.

    Undefined when fewer than 3 values remain after dropping NaN pairs, or when either
    variable is constant.
    """
    frame = pd.DataFrame(
        {"x": np.asarray(x, dtype=np.float64), "y": np.asarray(y, dtype=np.float64)}
    ).dropna()
    if len(frame) < 3:
        return float("nan")
    rx = frame["x"].rank(method="average").to_numpy()
    ry = frame["y"].rank(method="average").to_numpy()
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _same_images(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same ``image_id`` (as text) and ``label`` values, in the same order."""
    ids_a, ids_b = a["image_id"].astype(str).tolist(), b["image_id"].astype(str).tolist()
    labels_a, labels_b = a["label"].astype(int).tolist(), b["label"].astype(int).tolist()
    return ids_a == ids_b and labels_a == labels_b


def seed_logits(predictions: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Seed-averaged logits per image from one evaluation's prediction table.

    Args:
        predictions: ``predictions_<dataset>.csv`` (columns ``model``, ``image_id``,
            ``label``, ``logit``, ``predicted``).
        models: The seed models to average (all must be present, with logits).

    Returns:
        One row per image, in first-appearance order: ``image_id``, ``label``,
        ``mean_logit``, ``sd_logit`` (NaN with one seed), ``n_predicted_positive``.

    Raises:
        ValueError: If the ``logit`` column or a model is missing, a logit is NaN, or the
            models scored different images or labels.
    """
    if "logit" not in predictions.columns:
        raise ValueError(
            "the predictions have no logit column; re-run the evaluation with --overwrite"
        )
    rows = predictions[predictions["model"].isin(models)]
    missing = sorted(set(models) - set(rows["model"]))
    if missing:
        raise ValueError(f"models {missing} are not in the predictions")
    if rows["logit"].isna().any():
        raise ValueError("some logits are missing; re-run the evaluation with --overwrite")
    per_model = [rows[rows["model"] == m].reset_index(drop=True) for m in models]
    first = per_model[0]
    for frame in per_model[1:]:
        if not _same_images(frame, first):
            raise ValueError("the seed models scored different images or labels")
    logits = np.stack([f["logit"].to_numpy(dtype=np.float64) for f in per_model])
    predicted = np.stack([f["predicted"].to_numpy(dtype=np.int64) for f in per_model])
    return pd.DataFrame(
        {
            "image_id": first["image_id"].astype(str),
            "label": first["label"].astype(np.int64),
            "mean_logit": logits.mean(axis=0),
            "sd_logit": logits.std(axis=0, ddof=1) if len(models) > 1 else np.nan,
            "n_predicted_positive": predicted.sum(axis=0),
        }
    )


def group_summary(stats: pd.DataFrame) -> pd.DataFrame:
    """Per dataset and label: count, mean, and 10th/50th/90th percentiles of each value."""
    rows: list[dict[str, Any]] = []
    for _, group in stats.groupby(["dataset", "label"], sort=True):
        for column in (*STATISTICS, "mean_logit"):
            values = group[column].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "dataset": str(group["dataset"].iloc[0]),
                    "label": int(group["label"].iloc[0]),
                    "value": column,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "q10": float(np.quantile(values, 0.1)),
                    "median": float(np.median(values)),
                    "q90": float(np.quantile(values, 0.9)),
                }
            )
    return pd.DataFrame(rows)


def correlation_table(stats: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of each statistic with ``mean_logit``.

    Computed per dataset over all images (``label`` = ``all``) and within each label. The
    within-label rows matter most: across labels, any statistic that differs between the
    classes correlates with the logit even if the network ignores it.
    """
    rows: list[dict[str, Any]] = []
    for dataset, by_dataset in stats.groupby("dataset", sort=True):
        groups: list[tuple[str, pd.DataFrame]] = [("all", by_dataset)]
        groups.extend((str(label), g) for label, g in by_dataset.groupby("label", sort=True))
        for label, group in groups:
            for column in STATISTICS:
                rows.append(
                    {
                        "dataset": dataset,
                        "label": label,
                        "statistic": column,
                        "n": len(group),
                        "spearman": spearman(group[column], group["mean_logit"]),
                    }
                )
    return pd.DataFrame(rows)


def coverage_table(stats: pd.DataFrame) -> pd.DataFrame:
    """How many photos fall inside the test split's central range of each statistic.

    A low fraction means the photos lie outside what the network saw in synthetic data on
    that statistic (a measured shift, not a cause of errors).
    """
    test = stats[stats["dataset"] == TEST]
    photos = stats[stats["dataset"] == PHOTOS]
    low_q, high_q = COVERAGE_QUANTILES
    rows: list[dict[str, Any]] = []
    for column in STATISTICS:
        low, high = (float(test[column].quantile(q)) for q in (low_q, high_q))
        values = photos[column].to_numpy(dtype=np.float64)
        inside = (values >= low) & (values <= high)
        rows.append(
            {
                "statistic": column,
                "test_low": low,
                "test_high": high,
                "quantiles": f"{low_q:g}-{high_q:g}",
                "n_photos": len(values),
                "photos_below": int(np.sum(values < low)),
                "photos_above": int(np.sum(values > high)),
                "photos_inside_fraction": float(inside.mean()) if len(values) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------------------


def _measure(
    paths: Sequence[Path], preprocessor: Preprocessor, dark_threshold: float
) -> pd.DataFrame:
    size = preprocessor.config.image_size
    rows = []
    for path in paths:
        image, info = preprocessor.prepare(path)
        box = content_box(info, size)
        rows.append(image_statistics(image, box, dark_threshold=dark_threshold))
    return pd.DataFrame(rows, columns=list(STATISTICS))


def _evaluation_dir(output_dir: Path, experiment: str) -> Path:
    folder = output_dir / OUTPUT_SUBDIR / experiment
    if not (folder / "summary.json").is_file():
        raise FileNotFoundError(
            f"{folder / 'summary.json'} not found. Evaluate first: uv run python -m "
            "aliciadata_vision.evaluation.evaluate --experiment <config> --photos <config>"
        )
    return folder


def run(
    config: CNNExperimentConfig,
    photo_config: PhotoSetConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    dark_threshold: float = DEFAULT_DARK_THRESHOLD,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compute and write the diagnostic for one evaluated CNN experiment.

    Returns:
        The summary written to ``summary.json``.

    Raises:
        FileNotFoundError: If the experiment has not been evaluated.
        FileExistsError: If diagnostics exist and ``overwrite`` is False.
        ValueError: If the evaluation lacks logits, or its images, labels or image metadata
            no longer match the data.
    """
    eval_dir = _evaluation_dir(output_dir, config.name)
    out_dir = eval_dir / DIAGNOSTICS_SUBDIR
    existing = [f for f in OUTPUT_FILES if (out_dir / f).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains {existing}; use --overwrite")

    eval_summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    data = load_evaluation_data(config.data_config, photo_config, data_dir)
    if eval_summary.get("metadata_sha256") != data.metadata_sha256:
        raise ValueError("the image metadata changed since the evaluation; re-run it first")
    preprocess_config = PreprocessConfig.model_validate(eval_summary["preprocess_config"])
    preprocessor = Preprocessor(preprocess_config)
    models = [cnn_model_name(config.name, seed) for seed in config.seeds]

    frames = []
    for dataset, index, paths in (
        (TEST, data.test, [data.folder / str(p) for p in data.test["file_path"]]),
        (PHOTOS, data.photos, [Path(str(p)) for p in data.photos["file_path"]]),
    ):
        predictions = pd.read_csv(eval_dir / f"predictions_{dataset}.csv")
        logits = seed_logits(predictions, models)
        if not _same_images(logits, index):
            raise ValueError(
                f"the {dataset} predictions do not match the current images and labels; "
                "re-run the evaluation"
            )
        logger.info("Measuring %d %s images", len(paths), dataset)
        stats = _measure(paths, preprocessor, dark_threshold)
        frame = pd.concat([logits, stats], axis=1)
        frame.insert(0, "dataset", dataset)
        if dataset == TEST and "aromatic_style" in index.columns:
            frame["aromatic_style"] = index["aromatic_style"].astype(str).to_numpy()
        frames.append(frame)
    image_stats = pd.concat(frames, ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    image_stats.to_csv(out_dir / "image_stats.csv", index=False)
    group_summary(image_stats).to_csv(out_dir / "group_summary.csv", index=False)
    correlation_table(image_stats).to_csv(out_dir / "correlations.csv", index=False)
    coverage_table(image_stats).to_csv(out_dir / "coverage.csv", index=False)
    summary: dict[str, Any] = {
        "experiment": config.name,
        "models": models,
        "evaluation_dir": str(eval_dir),
        "evaluated_at": eval_summary.get("evaluated_at"),
        "metadata_sha256": data.metadata_sha256,
        "preprocess_config": preprocess_config.model_dump(mode="json"),
        "dark_threshold": dark_threshold,
        "coverage_quantiles": list(COVERAGE_QUANTILES),
        "images": {TEST: len(data.test), PHOTOS: len(data.photos)},
        "purpose": "descriptive diagnostic only; nothing is selected or tuned on these numbers",
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Compare preprocessed image statistics with a CNN's logits."
    )
    parser.add_argument("--experiment", required=True, type=Path, help="CNN experiment YAML.")
    parser.add_argument("--photos", required=True, type=Path, help="Photo-set config YAML.")
    parser.add_argument(
        "--dark-threshold",
        type=float,
        default=DEFAULT_DARK_THRESHOLD,
        help=f"Pixels below this value (0-1) count as dark (default {DEFAULT_DARK_THRESHOLD}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    if not 0.0 < args.dark_threshold < 1.0:
        parser.error("--dark-threshold must be between 0 and 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_cnn_config(args.experiment),
        load_photo_config(args.photos),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        dark_threshold=args.dark_threshold,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
