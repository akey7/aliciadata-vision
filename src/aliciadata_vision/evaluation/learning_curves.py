"""Learning curves (stage F4): accuracy against training-set size, per training regime.

Each point of a curve is an ordinary CNN experiment trained on a nested subset of the
training molecules (``train_molecules_per_class``; the largest point may be the existing
full-data experiment) and evaluated by :mod:`aliciadata_vision.evaluation.evaluate`. This
module trains and scores nothing: it reads the existing evaluation predictions and run
summaries and puts them side by side. Every point uses the same validation split (for
checkpoint selection), the same synthetic test split, and the same photos, so the curves
are comparable and every comparison is paired.

For every point and dataset (``test``, ``photos``) it reports the seed-mean balanced
accuracy (threshold 0.5) with a bootstrap CI, the seed SD, and the seed-mean ROC-AUC
(from the logits). The bootstrap resamples **molecules** on the test split and single
**images** on the photos; one set of resamples per dataset is shared by every number, so
differences between regimes and sizes are paired.

**Primary comparison** (pre-declared in the config): on one dataset, the seed-mean
balanced accuracy of one regime minus another's at each size, averaged over the sizes
(each size weighs the same). Everything else is exploratory: the photo curves, the
synthetic-to-real gap at each point (test minus photos, independent resamples of the two
sets), and the pairwise regime differences at each size (Holm-adjusted within each
dataset).

Outputs (``output/learning_curves/<name>/``):

- ``points.csv``: per regime, size, and dataset;
- ``gap.csv``: per regime and size;
- ``differences.csv``: per size, dataset, and pair of regimes (exploratory);
- ``training.csv``: per point and seed, from the run summaries (passes per epoch,
  optimizer steps, best epoch, best validation balanced accuracy);
- ``primary.json``, ``summary.json``, ``learning_curves.png``.

Usage::

    uv run python -m aliciadata_vision.evaluation.learning_curves \\
        --config configs/learning_curve/resnet18_v1.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aliciadata_vision.data.config import load_data_config
from aliciadata_vision.data.datasets import load_image_metadata
from aliciadata_vision.evaluation.evaluate import OUTPUT_SUBDIR as EVALUATION_SUBDIR
from aliciadata_vision.evaluation.evaluate import cnn_model_name
from aliciadata_vision.evaluation.metrics import bootstrap_samples, holm_adjust, roc_auc
from aliciadata_vision.evaluation.robustness import (
    balanced_accuracy_matrix,
    bootstrap_weights,
    percentile_ci,
    two_sided_p,
)
from aliciadata_vision.training.config import (
    CNNExperimentConfig,
    load_cnn_config,
    resolve_config_path,
)
from aliciadata_vision.training.train import (
    SUMMARY_FILE,
    filter_styles,
    seed_dir,
    training_molecules_per_class,
)
from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

OUTPUT_SUBDIR = "learning_curves"
TEST = "test"
PHOTOS = "photos"
DATASETS: tuple[str, ...] = (TEST, PHOTOS)
FIGURE_FILE = "learning_curves.png"
# Settings a curve's points may differ in. cache_images changes speed, not the input.
POINT_SETTINGS = frozenset({"name", "train_molecules_per_class", "primary_comparison"})
POINT_TRAINING_SETTINGS = frozenset({"min_steps_per_epoch", "cache_images"})
# Categorical slots 1-3 of the reference palette (dataviz skill), in fixed order.
SERIES_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
SERIES_MARKERS: tuple[str, ...] = ("o", "s", "^", "D")
TEXT_SECONDARY = "#666666"


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


class Regime(BaseModel):
    """One curve: the experiment configs of its points (any order; sorted by size)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    experiments: tuple[Path, ...] = Field(min_length=2)

    @field_validator("experiments")
    @classmethod
    def _distinct(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if len(set(value)) != len(value):
            raise ValueError("experiments repeat")
        return value


class CurveComparison(BaseModel):
    """The pre-declared primary comparison: ``regime`` minus ``reference``, mean over sizes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    regime: str
    reference: str
    dataset: Literal["test", "photos"] = "test"
    metric: Literal["balanced_accuracy"] = "balanced_accuracy"


class LearningCurveConfig(BaseModel):
    """Config of a learning-curve summary (``configs/learning_curve/*.yaml``).

    Attributes:
        name: Run name; outputs go to ``output/learning_curves/<name>/``.
        regimes: The curves. Every regime must have the same sizes.
        seed: Seed of the bootstrap resamples.
        n_bootstrap: Bootstrap resamples.
        primary_comparison: The pre-declared comparison, or None.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    regimes: tuple[Regime, ...] = Field(min_length=1)
    seed: int = Field(default=0, ge=0)
    n_bootstrap: int = Field(default=2000, ge=1)
    primary_comparison: CurveComparison | None = None

    @model_validator(mode="after")
    def _check(self) -> LearningCurveConfig:
        names = [r.name for r in self.regimes]
        if len(set(names)) != len(names):
            raise ValueError("regime names repeat")
        paths = [p for r in self.regimes for p in r.experiments]
        if len(set(paths)) != len(paths):
            raise ValueError("an experiment appears in more than one regime")
        comparison = self.primary_comparison
        if comparison is not None:
            if comparison.regime == comparison.reference:
                raise ValueError("primary comparison: regime and reference must differ")
            missing = {comparison.regime, comparison.reference} - set(names)
            if missing:
                raise ValueError(f"primary comparison names unknown regimes: {sorted(missing)}")
        return self


def load_learning_curve_config(path: Path | str) -> LearningCurveConfig:
    """Load and validate a learning-curve config YAML file."""
    return load_yaml_config(path, LearningCurveConfig)


# ---------------------------------------------------------------------------------------
# Points: configs, sizes, run summaries, predictions
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    """One experiment of a curve and its per-image results."""

    regime: str
    config: CNNExperimentConfig
    molecules_per_class: int  # the smaller class's count when the classes differ
    molecules_by_label: dict[int, int]
    correct: dict[str, BoolArray]  # dataset -> (seeds, N)
    logits: dict[str, FloatArray]  # dataset -> (seeds, N)

    @property
    def name(self) -> str:
        """The experiment name."""
        return self.config.name


def _shared_settings(config: CNNExperimentConfig) -> dict[str, Any]:
    dump = config.model_dump(mode="json", exclude=set(POINT_SETTINGS))
    for key in POINT_TRAINING_SETTINGS:
        dump["training"].pop(key, None)
    return dump


def check_regime(configs: Sequence[CNNExperimentConfig]) -> None:
    """The points of a curve may differ only in their subset and step settings.

    Raises:
        ValueError: If two points differ in anything else, or two have the same size.
    """
    reference = _shared_settings(configs[0])
    for config in configs[1:]:
        shared = _shared_settings(config)
        if shared != reference:
            keys = reference.keys() | shared.keys()
            differing = sorted(k for k in keys if reference.get(k) != shared.get(k))
            raise ValueError(
                f"{config.name} differs from {configs[0].name} in more than the training "
                f"subset: {differing}"
            )
    sizes = [c.train_molecules_per_class for c in configs]
    if len(set(sizes)) != len(sizes):
        raise ValueError(f"two points have the same size: {[c.name for c in configs]}")


def training_counts(config: CNNExperimentConfig, metadata: pd.DataFrame) -> dict[int, int]:
    """Training molecules per label that ``config`` trains on."""
    if config.train_molecules_per_class is not None:
        labels = sorted(training_molecules_per_class(metadata))
        return {label: config.train_molecules_per_class for label in labels}
    return training_molecules_per_class(filter_styles(metadata, config.train_styles))


def training_table(
    regime: str, config: CNNExperimentConfig, output_dir: Path
) -> list[dict[str, Any]]:
    """One row per seed from its ``summary.json``.

    Runs trained before stage F4 have no step fields: one pass per epoch, of
    ``ceil(train images / batch size)`` steps.

    Raises:
        FileNotFoundError: If a seed has no summary (not trained).
    """
    rows = []
    batch = config.training.batch_size
    for seed in config.seeds:
        path = seed_dir(output_dir, config.name, seed) / SUMMARY_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; train {config.name} first")
        summary = json.loads(path.read_text(encoding="utf-8"))
        steps_per_pass = summary.get("steps_per_pass") or math.ceil(
            summary["images"]["train"] / batch
        )
        passes = summary.get("passes_per_epoch") or 1
        epochs = int(summary["epochs_run"])
        steps = summary.get("optimizer_steps") or epochs * passes * steps_per_pass
        rows.append(
            {
                "regime": regime,
                "experiment": config.name,
                "seed": seed,
                "train_images": summary["images"]["train"],
                "train_molecules": summary["molecules"]["train"],
                "steps_per_pass": steps_per_pass,
                "passes_per_epoch": passes,
                "epochs_run": epochs,
                "optimizer_steps": steps,
                "best_epoch": summary["best_epoch"],
                "best_val_balanced_accuracy": summary["best_val_balanced_accuracy"],
                "stopped_early": summary["stopped_early"],
            }
        )
    return rows


def check_step_floor(
    regime: str, rows: Sequence[dict[str, Any]], configs: Sequence[CNNExperimentConfig]
) -> None:
    """A point without ``min_steps_per_epoch`` must already have epochs that long.

    The full-data point is normally the existing experiment, trained before the floor
    existed. It is comparable only if its one pass per epoch is at least the floor the
    other points use; otherwise it must be retrained with the floor.

    Raises:
        ValueError: If such a point's epochs are shorter than the regime's floor.
    """
    floors = [c.training.min_steps_per_epoch for c in configs]
    floor = max((f for f in floors if f is not None), default=None)
    if floor is None:
        return
    for config in configs:
        if config.training.min_steps_per_epoch is not None:
            continue
        own = [r for r in rows if r["experiment"] == config.name]
        short = [r for r in own if r["steps_per_pass"] < floor]
        if short:
            raise ValueError(
                f"{regime}: {config.name} has {short[0]['steps_per_pass']} steps per epoch, "
                f"below the floor of {floor} used by the other points; set "
                "min_steps_per_epoch in its config and retrain it"
            )


def read_predictions(output_dir: Path, config: CNNExperimentConfig, dataset: str) -> pd.DataFrame:
    """Per-image predictions of every seed of ``config`` from its evaluation.

    Returns:
        Rows of the evaluation's ``predictions_<dataset>.csv`` for this experiment's
        seeds only (the baselines scored alongside are dropped).

    Raises:
        FileNotFoundError: If the experiment has not been evaluated.
        ValueError: If a seed is missing from the evaluation.
    """
    path = output_dir / EVALUATION_SUBDIR / config.name / f"predictions_{dataset}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; evaluate {config.name} first")
    table = pd.read_csv(path)
    models = [cnn_model_name(config.name, seed) for seed in config.seeds]
    missing = sorted(set(models) - set(table["model"]))
    if missing:
        raise ValueError(f"{path} has no predictions for {missing}")
    return table[table["model"].isin(models)]


def seed_arrays(
    table: pd.DataFrame, config: CNNExperimentConfig, image_ids: Sequence[str]
) -> tuple[npt.NDArray[np.int64], BoolArray, FloatArray]:
    """Labels ``(N,)``, correctness ``(seeds, N)`` and logits ``(seeds, N)`` in image order.

    Raises:
        ValueError: If a seed's images differ from ``image_ids`` or the labels disagree.
    """
    correct: list[BoolArray] = []
    logits: list[FloatArray] = []
    labels: npt.NDArray[np.int64] | None = None
    for seed in config.seeds:
        rows = table[table["model"] == cnn_model_name(config.name, seed)]
        if sorted(rows["image_id"].astype(str)) != sorted(image_ids) or len(rows) != len(image_ids):
            raise ValueError(f"{config.name} seed {seed} was scored on other images")
        rows = rows.set_index(rows["image_id"].astype(str)).loc[list(image_ids)]
        y = rows["label"].to_numpy(dtype=np.int64)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"{config.name}: labels differ between seeds")
        correct.append(rows["predicted"].to_numpy(dtype=np.int64) == y)
        logits.append(rows["logit"].to_numpy(dtype=np.float64))
    assert labels is not None  # a config has at least one seed
    return labels, np.stack(correct), np.stack(logits)


# ---------------------------------------------------------------------------------------
# Statistics (pure)
# ---------------------------------------------------------------------------------------


def seed_mean_ba(weights: FloatArray, y: npt.NDArray[np.int64], correct: BoolArray) -> FloatArray:
    """Seed-mean balanced accuracy under each weighting: ``(B,)`` from ``(B, N)``, ``(S, N)``."""
    keep = np.ones_like(correct, dtype=np.bool_)
    return np.asarray(balanced_accuracy_matrix(weights, y, correct, keep).mean(axis=1))


@dataclass(frozen=True)
class Analysis:
    """Seed-mean balanced accuracy of every point, on all data and on each resample."""

    full: dict[tuple[str, str], float]  # (experiment, dataset) -> value
    per_seed: dict[tuple[str, str], FloatArray]  # (experiment, dataset) -> (S,)
    boot: dict[tuple[str, str], FloatArray]  # (experiment, dataset) -> (B,)


def analyse(
    points: Sequence[Point],
    labels: dict[str, npt.NDArray[np.int64]],
    weights: dict[str, FloatArray],
) -> Analysis:
    """Balanced accuracy of each point on each dataset, overall and per resample."""
    full: dict[tuple[str, str], float] = {}
    per_seed: dict[tuple[str, str], FloatArray] = {}
    boot: dict[tuple[str, str], FloatArray] = {}
    for point in points:
        for dataset in DATASETS:
            y, correct = labels[dataset], point.correct[dataset]
            ones = np.ones((1, len(y)))
            keep = np.ones_like(correct, dtype=np.bool_)
            seeds = balanced_accuracy_matrix(ones, y, correct, keep)[0]
            key = (point.name, dataset)
            per_seed[key] = seeds
            full[key] = float(seeds.mean())
            boot[key] = seed_mean_ba(weights[dataset], y, correct)
    return Analysis(full, per_seed, boot)


def points_table(
    points: Sequence[Point], analysis: Analysis, labels: dict[str, npt.NDArray[np.int64]]
) -> pd.DataFrame:
    """One row per point and dataset: balanced accuracy and ROC-AUC over seeds."""
    rows = []
    for point in points:
        for dataset in DATASETS:
            key = (point.name, dataset)
            seeds = analysis.per_seed[key]
            low, high = percentile_ci(analysis.boot[key])
            aucs = [roc_auc(labels[dataset], z) for z in point.logits[dataset]]
            several = len(seeds) > 1
            rows.append(
                {
                    "regime": point.regime,
                    "experiment": point.name,
                    "molecules_per_class": point.molecules_per_class,
                    "full_data": point.config.train_molecules_per_class is None,
                    "molecules_by_label": json.dumps(point.molecules_by_label),
                    "dataset": dataset,
                    "n_images": len(labels[dataset]),
                    "n_seeds": len(seeds),
                    "balanced_accuracy_mean": analysis.full[key],
                    "balanced_accuracy_sd": float(np.std(seeds, ddof=1)) if several else math.nan,
                    "balanced_accuracy_ci_low": low,
                    "balanced_accuracy_ci_high": high,
                    "balanced_accuracy_per_seed": ";".join(f"{v:.6f}" for v in seeds),
                    "roc_auc_mean": float(np.mean(aucs)),
                    "roc_auc_sd": float(np.std(aucs, ddof=1)) if several else math.nan,
                }
            )
    return pd.DataFrame(rows)


def gap_table(points: Sequence[Point], analysis: Analysis) -> pd.DataFrame:
    """Synthetic-to-real gap per point: test minus photo seed-mean balanced accuracy.

    The CI pairs the k-th test resample with the k-th photo resample; the two sets are
    resampled independently, so this is the CI of a difference of independent estimates.
    """
    rows = []
    for point in points:
        test, photos = (point.name, TEST), (point.name, PHOTOS)
        boot = analysis.boot[test] - analysis.boot[photos]
        low, high = percentile_ci(boot)
        rows.append(
            {
                "regime": point.regime,
                "experiment": point.name,
                "molecules_per_class": point.molecules_per_class,
                "test_balanced_accuracy": analysis.full[test],
                "photos_balanced_accuracy": analysis.full[photos],
                "gap": analysis.full[test] - analysis.full[photos],
                "gap_ci_low": low,
                "gap_ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def by_size(points: Sequence[Point]) -> dict[str, dict[int, Point]]:
    """Regime -> size -> point."""
    table: dict[str, dict[int, Point]] = {}
    for point in points:
        table.setdefault(point.regime, {})[point.molecules_per_class] = point
    return table


def differences_table(
    points: Sequence[Point], analysis: Analysis, regimes: Sequence[str]
) -> pd.DataFrame:
    """Exploratory paired differences between regimes at each size and dataset.

    Holm-adjusted within each dataset over every pair and size.
    """
    grid = by_size(points)
    sizes = sorted(grid[regimes[0]])
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        block: list[dict[str, Any]] = []
        for size in sizes:
            for a, b in itertools.combinations(regimes, 2):
                pa, pb = grid[a][size], grid[b][size]
                boot = analysis.boot[(pa.name, dataset)] - analysis.boot[(pb.name, dataset)]
                low, high = percentile_ci(boot)
                block.append(
                    {
                        "dataset": dataset,
                        "molecules_per_class": size,
                        "regime": a,
                        "reference": b,
                        "regime_value": analysis.full[(pa.name, dataset)],
                        "reference_value": analysis.full[(pb.name, dataset)],
                        "difference": analysis.full[(pa.name, dataset)]
                        - analysis.full[(pb.name, dataset)],
                        "ci_low": low,
                        "ci_high": high,
                        "p_value": two_sided_p(boot),
                    }
                )
        adjusted = holm_adjust([r["p_value"] for r in block])
        for row, p in zip(block, adjusted, strict=True):
            row["p_holm"] = p
            row["status"] = "exploratory"
        rows.extend(block)
    return pd.DataFrame(rows)


def primary_result(
    comparison: CurveComparison, points: Sequence[Point], analysis: Analysis
) -> dict[str, Any]:
    """The pre-declared comparison: mean over sizes of the paired seed-mean difference.

    Every size weighs the same. One bootstrap, shared by all sizes and both regimes, so
    the CI accounts for the correlation between sizes (the same test images throughout).
    """
    grid = by_size(points)
    sizes = sorted(grid[comparison.regime])
    dataset = comparison.dataset
    per_size = []
    boots = []
    for size in sizes:
        a, b = grid[comparison.regime][size], grid[comparison.reference][size]
        boot = analysis.boot[(a.name, dataset)] - analysis.boot[(b.name, dataset)]
        boots.append(boot)
        low, high = percentile_ci(boot)
        per_size.append(
            {
                "molecules_per_class": size,
                "regime_experiment": a.name,
                "reference_experiment": b.name,
                "regime_value": analysis.full[(a.name, dataset)],
                "reference_value": analysis.full[(b.name, dataset)],
                "difference": analysis.full[(a.name, dataset)] - analysis.full[(b.name, dataset)],
                "ci_low": low,
                "ci_high": high,
            }
        )
    mean_boot = np.mean(np.stack(boots), axis=0)
    low, high = percentile_ci(mean_boot)
    regime_mean = float(np.mean([r["regime_value"] for r in per_size]))
    reference_mean = float(np.mean([r["reference_value"] for r in per_size]))
    return {
        "regime": comparison.regime,
        "reference": comparison.reference,
        "dataset": dataset,
        "metric": comparison.metric,
        "statistic": "seed-mean balanced accuracy, regime minus reference, mean over sizes",
        "sizes": sizes,
        "regime_value": regime_mean,
        "reference_value": reference_mean,
        "difference": regime_mean - reference_mean,
        "difference_ci_low": low,
        "difference_ci_high": high,
        "p_value": two_sided_p(mean_boot),
        "per_size": per_size,
        "note": "pre-declared primary comparison; a single test, not multiplicity-corrected",
    }


# ---------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------


def curve_figure(
    points_frame: pd.DataFrame, gap_frame: pd.DataFrame, regimes: Sequence[str]
) -> Figure:
    """Three panels: test and photo balanced accuracy, and the gap, against size (log x).

    Lines are seed means; bands are bootstrap 95% CIs. The full-data point is plotted at
    its molecule count.
    """
    figure = Figure(figsize=(13, 4.2), layout="constrained")
    axes = figure.subplots(1, 3, sharex=True)
    accuracy = ("balanced_accuracy_mean", "balanced_accuracy_ci_low", "balanced_accuracy_ci_high")
    panels = (
        (axes[0], points_frame[points_frame["dataset"] == TEST], accuracy, "Synthetic test"),
        (axes[1], points_frame[points_frame["dataset"] == PHOTOS], accuracy, "Textbook photos"),
        (axes[2], gap_frame, ("gap", "gap_ci_low", "gap_ci_high"), "Gap (test minus photos)"),
    )
    for axis, frame, columns, title in panels:
        for k, regime in enumerate(regimes):
            rows = frame[frame["regime"] == regime].sort_values("molecules_per_class")
            x = rows["molecules_per_class"].to_numpy(dtype=np.float64)
            mean, low, high = (rows[c].to_numpy(dtype=np.float64) for c in columns)
            color = SERIES_COLORS[k % len(SERIES_COLORS)]
            axis.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
            axis.plot(
                x,
                mean,
                color=color,
                linewidth=2,
                marker=SERIES_MARKERS[k % len(SERIES_MARKERS)],
                markersize=6,
                label=regime,
            )
        axis.set_xscale("log")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Training molecules per class")
        axis.grid(True, color="#e6e6e6", linewidth=0.6)
        axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Balanced accuracy (seed mean, 95% CI)")
    axes[2].axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    return figure


# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------


def _check_same_photo_set(output_dir: Path, names: Sequence[str]) -> str:
    sets: dict[str, Any] = {}
    for name in names:
        path = output_dir / EVALUATION_SUBDIR / name / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        sets[name] = summary.get("photo_set")
    if len(set(sets.values())) != 1:
        raise ValueError(f"the points were evaluated on different photo sets: {sets}")
    return str(next(iter(sets.values())))


def run(
    config: LearningCurveConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Collect every point's evaluation and write ``output/learning_curves/<name>/``.

    Raises:
        FileExistsError: If outputs exist and ``overwrite`` is False.
        FileNotFoundError: If a point is not trained or not evaluated.
        ValueError: If the points do not fit together (settings, sizes, datasets, images).
    """
    out_dir = output_dir / OUTPUT_SUBDIR / config.name
    if (out_dir / "summary.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already has results; use --overwrite")

    regimes = [r.name for r in config.regimes]
    configs = {
        r.name: [load_cnn_config(resolve_config_path(p)) for p in r.experiments]
        for r in config.regimes
    }
    every = [c for group in configs.values() for c in group]
    names = [c.name for c in every]
    if len(set(names)) != len(names):
        raise ValueError(f"experiment names repeat: {names}")
    data_configs = {resolve_config_path(c.data_config).resolve() for c in every}
    if len(data_configs) != 1:
        raise ValueError("the points must use the same data config")
    data_config = load_data_config(next(iter(data_configs)))
    metadata = load_image_metadata(data_dir / "processed" / data_config.name)

    training_rows: list[dict[str, Any]] = []
    for regime, group in configs.items():
        check_regime(group)
        rows = [row for c in group for row in training_table(regime, c, output_dir)]
        check_step_floor(regime, rows, group)
        training_rows.extend(rows)

    photo_set = _check_same_photo_set(output_dir, names)
    # Image order and bootstrap groups come from the first point; every other point must
    # have scored the same images with the same labels.
    first = every[0]
    image_ids: dict[str, list[str]] = {}
    groups: dict[str, list[Any]] = {}
    for dataset in DATASETS:
        frame = read_predictions(output_dir, first, dataset).drop_duplicates("image_id")
        image_ids[dataset] = [str(v) for v in frame["image_id"]]
        # Molecules on the test split (all renders move together); single photos.
        groups[dataset] = list(frame["source_id" if dataset == TEST else "image_id"])
    labels: dict[str, npt.NDArray[np.int64]] = {}
    points: list[Point] = []
    for regime, group in configs.items():
        for c in group:
            correct: dict[str, BoolArray] = {}
            logits: dict[str, FloatArray] = {}
            for dataset in DATASETS:
                table = read_predictions(output_dir, c, dataset)
                y, correct[dataset], logits[dataset] = seed_arrays(table, c, image_ids[dataset])
                if dataset not in labels:
                    labels[dataset] = y
                elif not np.array_equal(labels[dataset], y):
                    raise ValueError(f"{c.name}: {dataset} labels differ from {first.name}")
            counts = training_counts(c, metadata)
            points.append(Point(regime, c, min(counts.values()), counts, correct, logits))
    sizes = {r: sorted(p.molecules_per_class for p in points if p.regime == r) for r in regimes}
    if len({tuple(s) for s in sizes.values()}) != 1:
        raise ValueError(f"the regimes have different sizes: {sizes}")
    points.sort(key=lambda p: (regimes.index(p.regime), p.molecules_per_class))

    weights: dict[str, FloatArray] = {}
    for k, dataset in enumerate(DATASETS):
        samples = bootstrap_samples(
            groups[dataset], n_bootstrap=config.n_bootstrap, seed=config.seed + k
        )
        weights[dataset] = bootstrap_weights(samples, len(labels[dataset]))
    analysis = analyse(points, labels, weights)
    points_frame = points_table(points, analysis, labels)
    gap_frame = gap_table(points, analysis)
    differences = differences_table(points, analysis, regimes)

    out_dir.mkdir(parents=True, exist_ok=True)
    points_frame.to_csv(out_dir / "points.csv", index=False)
    gap_frame.to_csv(out_dir / "gap.csv", index=False)
    differences.to_csv(out_dir / "differences.csv", index=False)
    pd.DataFrame(training_rows).to_csv(out_dir / "training.csv", index=False)
    figure = curve_figure(points_frame, gap_frame, regimes)
    figure.savefig(out_dir / FIGURE_FILE, dpi=150)

    primary: dict[str, Any] | None = None
    if config.primary_comparison is not None:
        primary = primary_result(config.primary_comparison, points, analysis)
        (out_dir / "primary.json").write_text(
            json.dumps(primary, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "Primary: %s minus %s, %s balanced accuracy averaged over sizes: %.4f "
            "(95%% CI %.4f-%.4f), p %.4f",
            primary["regime"],
            primary["reference"],
            primary["dataset"],
            primary["difference"],
            primary["difference_ci_low"],
            primary["difference_ci_high"],
            primary["p_value"],
        )

    summary: dict[str, Any] = {
        "name": config.name,
        "regimes": {r: [c.name for c in configs[r]] for r in regimes},
        "sizes": sizes[regimes[0]],
        "dataset": data_config.name,
        "data_version": data_config.data_version,
        "photo_set": photo_set,
        "images": {d: len(labels[d]) for d in DATASETS},
        "test_molecules": len(set(groups[TEST])),
        "primary_comparison": primary,
        "config": config.model_dump(mode="json"),
        "environment": environment_summary(),
        "git_commit": git_commit(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Learning curves (stage F4).")
    parser.add_argument("--config", required=True, type=Path, help="Learning-curve config YAML.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_learning_curve_config(args.config),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
