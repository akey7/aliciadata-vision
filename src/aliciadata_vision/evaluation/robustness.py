"""Robustness to test-time corruptions (stage F2): degradation curves without retraining.

Every seed's best checkpoint of each listed experiment is scored on the synthetic test
split, clean and under each corruption of :mod:`aliciadata_vision.evaluation.corruptions`
at each severity. Nothing is trained, selected, or tuned, and the photos are not used:
their existing evaluation results are only read, for an exploratory comparison at the end.

How it runs:

1. The test images are prepared once (resize and padding, as uint8) and kept in memory.
   This needs every experiment's preprocessing to share ``contrast: none`` and the same
   size, resampling, and padding (true for all current experiments); the channel copy and
   normalization still follow each experiment's own config.
2. For each condition and batch, the images are corrupted once, on the device, and every
   network of every experiment scores the same corrupted batch.
3. Metrics per seed and condition: balanced accuracy (threshold 0.5), accuracy, ROC-AUC,
   on the images whose label the condition preserves.
4. Statistics: one bootstrap over molecules (``source_id``), shared by every number, so
   differences between experiments are paired. Robustness scores are seed means.

**Aggregate robustness.** For a set of corruption kinds: per kind, the mean balanced
accuracy over its severities; then the mean over the kinds. Every kind weighs the same,
whatever its number of severities. Scopes: ``unseen`` (kinds with ``f1_overlap: false``),
``f1_overlap``, and ``all``.

**Primary comparison** (pre-declared in the config): the ``unseen`` aggregate, seed mean,
experiment minus reference, paired bootstrap over molecules. Everything else is
exploratory, including the comparison with photo accuracy across experiments (as many
points as experiments, so it is descriptive).

Outputs (``output/robustness/<name>/``):

- ``conditions.csv``: each condition, its F1 overlap, and the images it keeps;
- ``metrics.csv``: per experiment, seed, and condition;
- ``curves.csv``: per experiment and condition: seed mean and SD, bootstrap CI;
- ``robustness_summary.csv``: per experiment and scope (clean, each kind, the aggregates);
- ``photo_relation.csv`` and ``photo_correlation.csv``: exploratory, see above;
- ``primary.json``, ``summary.json``;
- ``logits.npz``: every logit (``<experiment>``: ``(seeds, conditions, images)``), the
  labels, image IDs, and label-preservation masks;
- ``examples/example_<k>.png``: seeded random test positives under every condition.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import load_data_config
from aliciadata_vision.data.datasets import (
    METADATA_FILE,
    TEST_SPLIT,
    SyntheticImageDataset,
    load_image_metadata,
)
from aliciadata_vision.data.preprocess import Preprocessor
from aliciadata_vision.evaluation.attribution import Experiment, load_experiment, spearman
from aliciadata_vision.evaluation.corruptions import (
    CLEAN,
    Condition,
    CorruptionSpec,
    build_conditions,
    corrupt,
    image_parameters,
    label_preserved,
)
from aliciadata_vision.evaluation.evaluate import OUTPUT_SUBDIR as EVALUATION_SUBDIR
from aliciadata_vision.evaluation.evaluate import EvaluationData, cnn_model_name
from aliciadata_vision.evaluation.metrics import bootstrap_samples, roc_auc
from aliciadata_vision.training.config import load_cnn_config, resolve_config_path
from aliciadata_vision.training.inputs import PreparedImages, cache_images, to_network_input
from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.device import get_device
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit
from aliciadata_vision.utils.seed import make_rng, seed_everything

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

OUTPUT_SUBDIR = "robustness"
EXAMPLES_SUBDIR = "examples"
REGION_KIND = "benzene"
CI_LEVEL = 0.95
SCOPES: tuple[str, ...] = ("unseen", "f1_overlap", "all")


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


class RobustnessComparison(BaseModel):
    """The pre-declared primary comparison: ``unseen`` robustness, experiment minus reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment: Path
    reference: Path


class RobustnessConfig(BaseModel):
    """Config of a robustness run (``configs/robustness/*.yaml``).

    Attributes:
        name: Run name; outputs go to ``output/robustness/<name>/``.
        experiments: CNN experiment configs to score (trained already).
        corruptions: The corruptions and their severities (one entry per kind).
        seed: Seed of the corruptions' randomness, the bootstrap, and the examples.
        batch_size: Images per batch (part of what fixes the pixel noise).
        n_bootstrap: Bootstrap resamples over molecules.
        n_examples: Test positives drawn for the example figures.
        primary_comparison: The pre-declared comparison, or None.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    experiments: tuple[Path, ...] = Field(min_length=1)
    corruptions: tuple[CorruptionSpec, ...] = Field(min_length=1)
    seed: int = Field(default=0, ge=0)
    batch_size: int = Field(default=128, ge=1)
    n_bootstrap: int = Field(default=2000, ge=1)
    n_examples: int = Field(default=2, ge=0)
    primary_comparison: RobustnessComparison | None = None

    @field_validator("experiments")
    @classmethod
    def _distinct(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if len(set(value)) != len(value):
            raise ValueError("experiments repeat")
        return value

    @model_validator(mode="after")
    def _check(self) -> RobustnessConfig:
        kinds = [c.kind for c in self.corruptions]
        if len(set(kinds)) != len(kinds):
            raise ValueError("each corruption kind may appear once")
        comparison = self.primary_comparison
        if comparison is not None:
            if comparison.experiment == comparison.reference:
                raise ValueError("primary comparison: experiment and reference must differ")
            missing = {comparison.experiment, comparison.reference} - set(self.experiments)
            if missing:
                raise ValueError(f"primary comparison names unlisted experiments: {missing}")
            if all(c.f1_overlap for c in self.corruptions):
                raise ValueError("the primary comparison needs a corruption with f1_overlap false")
        return self


def load_robustness_config(path: Path | str) -> RobustnessConfig:
    """Load and validate a robustness config YAML file."""
    return load_yaml_config(path, RobustnessConfig)


# ---------------------------------------------------------------------------------------
# Statistics (pure)
# ---------------------------------------------------------------------------------------


def bootstrap_weights(samples: Sequence[npt.NDArray[np.int64]], n: int) -> FloatArray:
    """How often each row is drawn in each resample: ``(B, n)``."""
    return np.stack([np.bincount(s, minlength=n).astype(np.float64) for s in samples])


def balanced_accuracy_matrix(
    weights: FloatArray, y: npt.NDArray[np.int64], correct: BoolArray, keep: BoolArray
) -> FloatArray:
    """Balanced accuracy of many prediction sets under many row weightings at once.

    Args:
        weights: ``(B, N)`` row weights (counts of a resample, or ones for the full data).
        y: ``(N,)`` labels.
        correct: ``(K, N)`` whether each prediction set is right on each row.
        keep: ``(K, N)`` which rows count for each set.

    Returns:
        ``(B, K)``: the mean of the two class recalls; NaN if a class has no weight.
    """
    pos = (y == 1)[None, :] & keep
    neg = (y == 0)[None, :] & keep
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = (weights @ (pos & correct).T.astype(np.float64)) / (weights @ pos.T.astype(float))
        tnr = (weights @ (neg & correct).T.astype(np.float64)) / (weights @ neg.T.astype(float))
    return np.asarray(0.5 * (tpr + tnr), dtype=np.float64)


def scope_kinds(conditions: Sequence[Condition], scope: str) -> list[str]:
    """Corruption kinds of a scope (``unseen``, ``f1_overlap``, ``all``), in order."""
    kinds: list[str] = []
    for c in conditions:
        if c.kind == CLEAN or c.kind in kinds:
            continue
        if scope == "all" or (scope == "f1_overlap") == c.f1_overlap:
            kinds.append(c.kind)
    return kinds


def kind_mean(values: FloatArray, conditions: Sequence[Condition], kind: str) -> FloatArray:
    """Mean over a kind's severities, along the last axis (one entry per condition)."""
    index = [c.index for c in conditions if c.kind == kind]
    if not index:
        raise ValueError(f"no condition of kind {kind!r}")
    return np.asarray(values[..., index].mean(axis=-1), dtype=np.float64)


def scope_mean(values: FloatArray, conditions: Sequence[Condition], scope: str) -> FloatArray:
    """Mean over a scope's kinds of each kind's mean over severities (last axis)."""
    kinds = scope_kinds(conditions, scope)
    if not kinds:
        return np.full(values.shape[:-1], np.nan)
    return np.asarray(
        np.mean([kind_mean(values, conditions, k) for k in kinds], axis=0), dtype=np.float64
    )


def percentile_ci(values: FloatArray) -> tuple[float, float]:
    """Percentile CI of bootstrap replicates (NaNs dropped)."""
    finite = values[~np.isnan(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    tail = (1.0 - CI_LEVEL) / 2.0 * 100.0
    low, high = np.percentile(finite, [tail, 100.0 - tail])
    return float(low), float(high)


def two_sided_p(differences: FloatArray) -> float:
    """Twice the smaller share of replicates on either side of zero (capped at 1)."""
    finite = differences[~np.isnan(differences)]
    if finite.size == 0:
        return float("nan")
    return min(1.0, 2.0 * min(float(np.mean(finite <= 0)), float(np.mean(finite >= 0))))


# ---------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """Logits of every network under every condition, and what each condition keeps."""

    logits: dict[str, FloatArray]  # experiment -> (seeds, conditions, N)
    keep: BoolArray  # (conditions, N)
    labels: npt.NDArray[np.int64]


def _test_data(data_config_path: Path, data_dir: Path) -> EvaluationData:
    data_config = load_data_config(resolve_config_path(data_config_path))
    folder = data_dir / "processed" / data_config.name
    metadata = load_image_metadata(folder)
    test = metadata[metadata["split"] == TEST_SPLIT].reset_index(drop=True)
    if test["label"].nunique() < 2:
        raise ValueError("the test split lacks a class")
    # The photos are not used here; load_experiment needs only the metadata hash.
    photos = pd.DataFrame(columns=["image_id", "file_path", "label"])
    return EvaluationData(folder, data_config, file_sha256(folder / METADATA_FILE), test, photos)


def _check_preprocessing(experiments: Sequence[Experiment]) -> None:
    first = experiments[0].preprocess_config
    for experiment in experiments:
        config = experiment.preprocess_config
        if config.contrast != "none":
            raise ValueError(
                f"{experiment.config.name}: robustness needs contrast: none (corruptions are "
                "applied after resizing, where a contrast step would have come before)"
            )
        shared = ("image_size", "resample", "pad_value")
        if any(getattr(config, f) != getattr(first, f) for f in shared):
            raise ValueError("the experiments must share image_size, resample, and pad_value")


def ring_points(dataset: SyntheticImageDataset) -> list[list[FloatArray]]:
    """Per test image, the benzene rings' outlines (polygon, else box corners) in pixels."""
    rings: list[list[FloatArray]] = []
    for i in range(len(dataset)):
        outlines: list[FloatArray] = []
        for region in dataset.regions(i):
            if region.kind != REGION_KIND:
                continue
            if region.polygon:
                outlines.append(np.asarray(region.polygon, dtype=np.float64))
            else:
                x0, y0, x1, y1 = region.box
                outlines.append(np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
        rings.append(outlines)
    return rings


def score_conditions(
    experiments: Sequence[Experiment],
    images: torch.Tensor,
    labels: Sequence[int],
    rings: Sequence[Sequence[FloatArray]],
    conditions: Sequence[Condition],
    *,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> Scored:
    """Score every network on every condition; each corrupted batch is made once.

    Args:
        experiments: Loaded experiments (networks in evaluation mode on ``device``).
        images: uint8 ``(N, 1, S, S)`` prepared test images.
        labels: ``(N,)``.
        rings: Per image, benzene ring outlines (for label preservation).
        conditions: From :func:`build_conditions`.
        seed: Corruption seed.
        batch_size: Images per batch.
        device: Where to corrupt and score.
    """
    n, size = len(images), int(images.shape[-1])
    logits = {
        e.config.name: np.zeros((len(e.networks), len(conditions), n), dtype=np.float64)
        for e in experiments
    }
    keep = np.ones((len(conditions), n), dtype=bool)
    for condition in conditions:
        params = image_parameters(condition, n, seed)
        keep[condition.index] = label_preserved(condition, params, labels, rings, size)
        generator = torch.Generator().manual_seed(seed * 1_000_003 + condition.index)
        logger.info(
            "Condition %d/%d %s: %d of %d images keep their label",
            condition.index + 1,
            len(conditions),
            condition.label,
            int(keep[condition.index].sum()),
            n,
        )
        with torch.no_grad():
            for start in range(0, n, batch_size):
                stop = min(n, start + batch_size)
                batch = images[start:stop].to(device).float() / 255.0
                corrupted = corrupt(batch, condition, params[start:stop], generator)
                for experiment in experiments:
                    network_input = to_network_input(corrupted, experiment.preprocess_config)
                    out = logits[experiment.config.name]
                    for k, network in enumerate(experiment.networks.values()):
                        z = network(network_input).float().cpu().numpy()
                        out[k, condition.index, start:stop] = z
    return Scored(logits, keep, np.asarray(labels, dtype=np.int64))


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------


def _correct(logits: FloatArray, y: npt.NDArray[np.int64]) -> BoolArray:
    """Right or wrong at probability 0.5 (logit 0), as in the evaluation stage."""
    return np.asarray((logits >= 0.0).astype(np.int64) == y, dtype=bool)


@dataclass(frozen=True)
class Analysis:
    """Balanced accuracy per experiment: full data and bootstrap, per seed and condition."""

    names: list[str]
    seeds: dict[str, list[int]]
    full: dict[str, FloatArray]  # (seeds, conditions)
    boot: dict[str, FloatArray]  # (B, seeds, conditions)


def analyse(
    scored: Scored,
    seeds: dict[str, list[int]],
    samples: Sequence[npt.NDArray[np.int64]],
) -> Analysis:
    """Balanced accuracy of every seed under every condition, on the full data and on each
    bootstrap resample (the same resamples for every experiment)."""
    y = scored.labels
    weights = bootstrap_weights(samples, len(y))
    ones = np.ones((1, len(y)), dtype=np.float64)
    full: dict[str, FloatArray] = {}
    boot: dict[str, FloatArray] = {}
    for name, logits in scored.logits.items():
        n_seeds, n_conditions, n = logits.shape
        correct = _correct(logits, y).reshape(n_seeds * n_conditions, n)
        keep = np.tile(scored.keep, (n_seeds, 1))
        full[name] = balanced_accuracy_matrix(ones, y, correct, keep)[0].reshape(
            n_seeds, n_conditions
        )
        boot[name] = balanced_accuracy_matrix(weights, y, correct, keep).reshape(
            len(samples), n_seeds, n_conditions
        )
    return Analysis(list(scored.logits), seeds, full, boot)


def conditions_table(
    conditions: Sequence[Condition], keep: BoolArray, y: npt.NDArray[np.int64]
) -> pd.DataFrame:
    """Each condition and how many images (and positives) it keeps."""
    rows = []
    for c in conditions:
        kept = keep[c.index]
        rows.append(
            {
                "condition": c.index,
                "label": c.label,
                "kind": c.kind,
                "severity": c.severity,
                "f1_overlap": c.f1_overlap,
                "n_images": int(kept.sum()),
                "n_positives": int((kept & (y == 1)).sum()),
                "n_positives_dropped": int((~kept & (y == 1)).sum()),
            }
        )
    return pd.DataFrame(rows)


def metrics_table(
    scored: Scored, analysis: Analysis, conditions: Sequence[Condition]
) -> pd.DataFrame:
    """Per experiment, seed, and condition: balanced accuracy, accuracy, ROC-AUC."""
    y = scored.labels
    rows = []
    for name in analysis.names:
        logits = scored.logits[name]
        for k, seed in enumerate(analysis.seeds[name]):
            for c in conditions:
                kept = scored.keep[c.index]
                z = logits[k, c.index][kept]
                yk = y[kept]
                rows.append(
                    {
                        "experiment": name,
                        "seed": seed,
                        "condition": c.index,
                        "label": c.label,
                        "kind": c.kind,
                        "severity": c.severity,
                        "f1_overlap": c.f1_overlap,
                        "n": int(kept.sum()),
                        "balanced_accuracy": float(analysis.full[name][k, c.index]),
                        "accuracy": float(np.mean((z >= 0.0).astype(np.int64) == yk)),
                        "roc_auc": roc_auc(yk, z),
                    }
                )
    return pd.DataFrame(rows)


def curves_table(
    metrics: pd.DataFrame, analysis: Analysis, conditions: Sequence[Condition]
) -> pd.DataFrame:
    """Per experiment and condition: seed mean and SD, and a CI for the seed mean."""
    rows = []
    for name in analysis.names:
        for c in conditions:
            group = metrics[(metrics["experiment"] == name) & (metrics["condition"] == c.index)]
            rows.append(_curve_row(name, c, group, analysis.boot[name][:, :, c.index]))
    return pd.DataFrame(rows)


def _curve_row(
    name: str, c: Condition, group: pd.DataFrame, replicates: FloatArray
) -> dict[str, Any]:
    low, high = percentile_ci(replicates.mean(axis=1))
    return {
        "experiment": name,
        "condition": c.index,
        "label": c.label,
        "kind": c.kind,
        "severity": c.severity,
        "f1_overlap": c.f1_overlap,
        "n": int(group["n"].iloc[0]),
        "n_seeds": len(group),
        "balanced_accuracy_mean": float(group["balanced_accuracy"].mean()),
        "balanced_accuracy_sd": float(group["balanced_accuracy"].std(ddof=1)),
        "balanced_accuracy_ci_low": low,
        "balanced_accuracy_ci_high": high,
        "roc_auc_mean": float(group["roc_auc"].mean()),
        "roc_auc_sd": float(group["roc_auc"].std(ddof=1)),
    }


def summary_table(analysis: Analysis, conditions: Sequence[Condition]) -> pd.DataFrame:
    """Per experiment: clean, each kind, and each scope; seed mean, SD, and CI."""
    kinds = scope_kinds(conditions, "all")
    rows = []
    for name in analysis.names:
        full, boot = analysis.full[name], analysis.boot[name]
        clean_full = full[:, 0]
        scopes: list[tuple[str, str, FloatArray, FloatArray]] = [
            ("clean", "clean", clean_full, boot[:, :, 0])
        ]
        for kind in kinds:
            overlap = next(c.f1_overlap for c in conditions if c.kind == kind)
            kind_scope = "f1_overlap" if overlap else "unseen"
            scopes.append(
                (
                    kind,
                    kind_scope,
                    kind_mean(full, conditions, kind),
                    kind_mean(boot, conditions, kind),
                )
            )
        for scope in SCOPES:
            scopes.append(
                (
                    f"mean_{scope}",
                    scope,
                    scope_mean(full, conditions, scope),
                    scope_mean(boot, conditions, scope),
                )
            )
        for label, scope, per_seed, replicates in scopes:
            low, high = percentile_ci(replicates.mean(axis=1))
            mean = float(np.mean(per_seed))
            rows.append(
                {
                    "experiment": name,
                    "scope": label,
                    "scope_kind": scope,
                    "n_seeds": len(per_seed),
                    "balanced_accuracy_mean": mean,
                    "balanced_accuracy_sd": (
                        float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else math.nan
                    ),
                    "balanced_accuracy_ci_low": low,
                    "balanced_accuracy_ci_high": high,
                    "relative_to_clean": mean / float(np.mean(clean_full)),
                }
            )
    return pd.DataFrame(rows)


def primary_result(
    analysis: Analysis,
    conditions: Sequence[Condition],
    *,
    experiment: str,
    reference: str,
    n_molecules: int,
) -> dict[str, Any]:
    """The pre-declared comparison: ``unseen`` aggregate, seed mean, experiment minus reference."""

    def value(name: str) -> float:
        return float(scope_mean(analysis.full[name], conditions, "unseen").mean())

    def replicates(name: str) -> FloatArray:
        return scope_mean(analysis.boot[name], conditions, "unseen").mean(axis=1)

    differences = replicates(experiment) - replicates(reference)
    low, high = percentile_ci(differences)
    return {
        "experiment": experiment,
        "reference": reference,
        "dataset": "synthetic test split, corrupted",
        "metric": "balanced_accuracy",
        "scope": "unseen",
        "aggregate": (
            "per kind, mean over severities; mean over kinds; mean over seeds "
            "(labels preserved only)"
        ),
        "kinds": scope_kinds(conditions, "unseen"),
        "experiment_value": value(experiment),
        "reference_value": value(reference),
        "difference": value(experiment) - value(reference),
        "difference_ci_low": low,
        "difference_ci_high": high,
        "p_value": two_sided_p(differences),
        "n_bootstrap": len(differences),
        "n_molecules": n_molecules,
        "clean_experiment": float(analysis.full[experiment][:, 0].mean()),
        "clean_reference": float(analysis.full[reference][:, 0].mean()),
        "note": "pre-declared primary comparison; a single test, not multiplicity-corrected",
    }


def _photo_accuracy(output_dir: Path, name: str) -> tuple[float, str]:
    """Seed-mean photo balanced accuracy from the experiment's evaluation, if any."""
    folder = output_dir / EVALUATION_SUBDIR / name
    path = folder / "seed_summary.csv"
    if not path.is_file():
        logger.warning("%s not found: no photo accuracy for %s", path, name)
        return math.nan, ""
    table = pd.read_csv(path)
    row = table[(table["dataset"] == "photos") & (table["slice"] == "all")]
    if row.empty:
        return math.nan, ""
    balance = ""
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        balance = json.dumps(summary.get("photo_class_balance", ""), sort_keys=True)
    return float(row["balanced_accuracy_mean"].iloc[0]), balance


def photo_tables(
    summary: pd.DataFrame, output_dir: Path, names: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Robustness next to photo accuracy, and their Spearman correlation across experiments.

    Exploratory: one point per experiment. Photo accuracy is read from the existing
    evaluation (``seed_summary.csv``), with that evaluation's photo class balance.
    """
    measures = list(dict.fromkeys(str(s) for s in summary["scope"]))
    rows = []
    for name in names:
        photo, balance = _photo_accuracy(output_dir, name)
        own = summary[summary["experiment"] == name]
        values = dict(zip(own["scope"].astype(str), own["balanced_accuracy_mean"], strict=True))
        rows.append(
            {
                "experiment": name,
                "photo_balanced_accuracy": photo,
                "photo_class_balance": balance,
                **{m: float(values[m]) for m in measures},
            }
        )
    relation = pd.DataFrame(rows)
    correlations = []
    usable = relation[relation["photo_balanced_accuracy"].notna()]
    for measure in measures:
        correlations.append(
            {
                "measure": measure,
                "n_experiments": len(usable),
                "spearman_with_photo": (
                    spearman(
                        usable[measure].to_numpy(dtype=np.float64),
                        usable["photo_balanced_accuracy"].to_numpy(dtype=np.float64),
                    )
                    if len(usable) >= 3
                    else math.nan
                ),
            }
        )
    return relation, pd.DataFrame(correlations)


# ---------------------------------------------------------------------------------------
# Example figures
# ---------------------------------------------------------------------------------------


def write_examples(
    images: torch.Tensor,
    indices: Sequence[int],
    image_ids: Sequence[str],
    conditions: Sequence[Condition],
    *,
    seed: int,
    out_dir: Path,
) -> list[Path]:
    """One figure per image: a row per corruption kind, a column per severity.

    Geometric and parameter draws match the scored images; pixel noise is drawn afresh,
    so noise patterns are illustrative.
    """
    kinds = scope_kinds(conditions, "all")
    columns = 1 + max(sum(c.kind == k for c in conditions) for k in kinds)
    n = len(images)
    params = {c.index: image_parameters(c, n, seed) for c in conditions}
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for number, index in enumerate(indices, start=1):
        clean = images[index : index + 1].float() / 255.0
        figure = Figure(figsize=(1.7 * columns, 1.8 * len(kinds) + 0.6), dpi=100)
        axes = figure.subplots(len(kinds), columns, squeeze=False)
        for row, kind in enumerate(kinds):
            members = [c for c in conditions if c.kind == kind]
            overlap = " (F1)" if members[0].f1_overlap else ""
            for column in range(columns):
                axis = axes[row][column]
                axis.set_xticks([])
                axis.set_yticks([])
                if column == 0:
                    shown, title = clean, "clean"
                    axis.set_ylabel(f"{kind}{overlap}", fontsize=8)
                elif column - 1 < len(members):
                    c = members[column - 1]
                    generator = torch.Generator().manual_seed(seed + c.index)
                    shown = corrupt(clean, c, params[c.index][index : index + 1], generator)
                    title = f"{c.severity:g}"
                else:
                    axis.axis("off")
                    continue
                axis.imshow(shown[0, 0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
                axis.set_title(title, fontsize=8)
        figure.suptitle(
            f"{image_ids[index]}: test-time corruptions by severity; (F1) = similar effect "
            "in F1 training",
            fontsize=9,
        )
        path = out_dir / f"example_{number}.png"
        figure.savefig(path)
        written.append(path)
    return written


# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------


def run(
    config: RobustnessConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Score every experiment under every condition and write ``output/robustness/<name>/``.

    Raises:
        FileExistsError: If outputs exist and ``overwrite`` is False.
        FileNotFoundError: If an experiment is not trained.
        ValueError: If the experiments use different datasets or incompatible preprocessing.
    """
    out_dir = output_dir / OUTPUT_SUBDIR / config.name
    if (out_dir / "summary.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already has results; use --overwrite")
    experiment_configs = [load_cnn_config(resolve_config_path(p)) for p in config.experiments]
    names = [e.name for e in experiment_configs]
    if len(set(names)) != len(names):
        raise ValueError(f"experiment names repeat: {names}")
    datasets = {resolve_config_path(e.data_config).resolve() for e in experiment_configs}
    if len(datasets) != 1:
        raise ValueError("the experiments must use the same data config")
    seed_everything(config.seed)
    device = get_device(experiment_configs[0].training.device)
    data = _test_data(experiment_configs[0].data_config, data_dir)
    experiments = [load_experiment(e, data, output_dir, device) for e in experiment_configs]
    _check_preprocessing(experiments)

    preprocessor = Preprocessor(experiments[0].preprocess_config)
    dataset = SyntheticImageDataset(
        data.folder, TEST_SPLIT, preprocessor, allow_test=True, metadata=data.test
    )
    cached = cache_images(
        PreparedImages(dataset),
        batch_size=config.batch_size,
        num_workers=experiment_configs[0].training.num_workers,
    )
    labels = [int(v) for v in data.test["label"]]
    if cached.labels.tolist() != labels:
        raise RuntimeError("test images were cached out of order")
    rings = ring_points(dataset)
    conditions = build_conditions(config.corruptions)
    logger.info(
        "Scoring %d experiments (%d networks) on %d images x %d conditions",
        len(experiments),
        sum(len(e.networks) for e in experiments),
        len(labels),
        len(conditions),
    )
    scored = score_conditions(
        experiments,
        cached.images.to(device),
        labels,
        rings,
        conditions,
        seed=config.seed,
        batch_size=config.batch_size,
        device=device,
    )

    seeds = {e.config.name: list(e.networks) for e in experiments}
    groups = list(data.test["source_id"])
    samples = bootstrap_samples(groups, n_bootstrap=config.n_bootstrap, seed=config.seed + 4000)
    analysis = analyse(scored, seeds, samples)
    condition_frame = conditions_table(conditions, scored.keep, scored.labels)
    metrics = metrics_table(scored, analysis, conditions)
    curves = curves_table(metrics, analysis, conditions)
    summary_frame = summary_table(analysis, conditions)
    relation, correlation = photo_tables(summary_frame, output_dir, names)
    clean_check = _clean_check(scored, seeds, output_dir, data.test)

    out_dir.mkdir(parents=True, exist_ok=True)
    condition_frame.to_csv(out_dir / "conditions.csv", index=False)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    curves.to_csv(out_dir / "curves.csv", index=False)
    summary_frame.to_csv(out_dir / "robustness_summary.csv", index=False)
    relation.to_csv(out_dir / "photo_relation.csv", index=False)
    correlation.to_csv(out_dir / "photo_correlation.csv", index=False)
    arrays: dict[str, Any] = {f"logits_{k}": v.astype(np.float32) for k, v in scored.logits.items()}
    np.savez_compressed(
        out_dir / "logits.npz",
        labels=scored.labels,
        keep=scored.keep,
        image_id=np.asarray(data.test["image_id"], dtype=str),
        **arrays,
    )

    primary: dict[str, Any] | None = None
    comparison = config.primary_comparison
    if comparison is not None:
        primary = primary_result(
            analysis,
            conditions,
            experiment=load_cnn_config(resolve_config_path(comparison.experiment)).name,
            reference=load_cnn_config(resolve_config_path(comparison.reference)).name,
            n_molecules=len(set(groups)),
        )
        (out_dir / "primary.json").write_text(
            json.dumps(primary, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "Primary: unseen robustness %s %.4f vs %s %.4f, difference %.4f "
            "(95%% CI %.4f-%.4f), p %.4f",
            primary["experiment"],
            primary["experiment_value"],
            primary["reference"],
            primary["reference_value"],
            primary["difference"],
            primary["difference_ci_low"],
            primary["difference_ci_high"],
            primary["p_value"],
        )

    positives = [i for i, label in enumerate(labels) if label == 1]
    rng = make_rng(config.seed + 5000)
    n_examples = min(config.n_examples, len(positives))
    picked = sorted(int(i) for i in rng.choice(positives, size=n_examples, replace=False))
    examples = write_examples(
        cached.images,
        picked,
        [str(v) for v in data.test["image_id"]],
        conditions,
        seed=config.seed,
        out_dir=out_dir / EXAMPLES_SUBDIR,
    )

    summary: dict[str, Any] = {
        "name": config.name,
        "experiments": names,
        "dataset": data.data_config.name,
        "data_version": data.data_config.data_version,
        "metadata_sha256": data.metadata_sha256,
        "images": len(labels),
        "test_molecules": len(set(groups)),
        "conditions": len(conditions),
        "device": str(device),
        "primary_comparison": primary,
        "clean_check": clean_check,
        "examples": [str(p.relative_to(out_dir)) for p in examples],
        "config": config.model_dump(mode="json"),
        "environment": environment_summary(),
        "git_commit": git_commit(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_dir)
    return summary


def _clean_check(
    scored: Scored, seeds: dict[str, list[int]], output_dir: Path, test: pd.DataFrame
) -> dict[str, float | None]:
    """Largest |logit difference| on clean images against the stage D/F evaluation.

    The uint8 input path equals the evaluation's to within float rounding; a large value
    means the networks or images differ from those evaluated. None: no evaluation found.
    """
    result: dict[str, float | None] = {}
    for name, logits in scored.logits.items():
        path = output_dir / EVALUATION_SUBDIR / name / "predictions_test.csv"
        if not path.is_file():
            result[name] = None
            continue
        table = pd.read_csv(path, usecols=["model", "image_id", "logit"])
        largest = 0.0
        for k, seed in enumerate(seeds[name]):
            rows = table[table["model"] == cnn_model_name(name, seed)].set_index("image_id")
            if rows.empty:
                continue
            expected = rows["logit"].reindex(test["image_id"]).to_numpy(dtype=np.float64)
            largest = max(largest, float(np.nanmax(np.abs(expected - logits[k, 0]))))
        result[name] = largest
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Robustness to test-time corruptions (F2).")
    parser.add_argument("--config", required=True, type=Path, help="Robustness config YAML.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_robustness_config(args.config),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
