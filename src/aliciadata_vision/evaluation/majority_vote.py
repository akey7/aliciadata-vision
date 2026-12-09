"""Majority vote over the seeds of one CNN experiment, scored against the folder labels.

The ground truth for every photo is the class folder it sits in under
``data/textbook_photos/`` (CLAUDE.md, section 10): the human sorted the photos into
``0_non_benzene_ring`` and ``1_benzene_ring`` before any model existed, so that sort is
already an independent, blinded judgment. There is no manual labelling step; this script
compares the ensemble's answer with the folder label and lays the results out for
inspection. It never changes a label: an image the seeds unanimously "disagree" with is
listed among the errors, and what to make of it is the human's decision.

It reads only an evaluation that already ran (``output/evaluation/<experiment>/``: frozen
models, threshold 0.5) and chooses nothing: no threshold, model or seed is selected here.

**The ensemble.** With an odd number of seeds ``n`` (ties are impossible):

- ``votes`` = seeds predicting class 1 (probability >= 0.5); ``vote`` = 1 if
  ``votes > n / 2``. Thresholded metrics (balanced accuracy, accuracy, F1, MCC, confusion
  counts) use the vote.
- ``mean_logit`` = the seeds' mean raw logit. Rank metrics (ROC-AUC, PR-AUC) use it,
  because ``votes`` takes only ``n + 1`` values. ``ensemble_probability`` is its sigmoid,
  shown on the contact sheets; it is not used for any decision.
- ``unanimous``: all seeds agree. ``outcome``: ``TP``, ``TN``, ``FP`` or ``FN`` against the
  folder label.

**Outputs**, in ``output/evaluation/<experiment>/vote/``:

- ``votes_test.csv``, ``votes_photos.csv``: one row per image;
- ``metrics.csv``: per dataset, with 95% bootstrap CIs (molecules resampled on the test
  split, single photos on the photo set) for balanced accuracy and ROC-AUC;
- ``comparisons.csv``: the vote against every other model in the evaluation (each seed,
  and the baselines if they were scored alongside), on the same images: exact McNemar
  test and paired bootstrap of the balanced-accuracy difference, Holm-adjusted per dataset;
- ``gap.csv``: test minus photo balanced accuracy, with a bootstrap CI;
- ``contact_sheets/``: PNG grids of the photos per outcome. ``FP`` and ``FN`` show every
  photo, most confident first; ``TP`` and ``TN`` show a seeded random sample (the
  documented selection rule of CLAUDE.md section 8, never hand-picked);
- ``review_counts.csv``, only if the human's optional review file exists (below);
- ``summary.json``.

The vote's photo result is also appended to ``output/evaluation/photo_evaluations.csv``,
so it is reported with every other photo evaluation.

**Optional error categories.** The human may record why the ensemble got photos wrong in
``reviews/<experiment>_vote.csv`` at the repository root (columns ``image_id``,
``error_category``, ``notes``). If that file exists, its categories are counted per
outcome. The code only reads it; no label is taken from it.

Usage::

    uv run python -m aliciadata_vision.evaluation.majority_vote \\
        --experiment configs/experiment/resnet18_full_mixed.yaml \\
        --photos configs/photos/textbook.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import f1_score, matthews_corrcoef

from aliciadata_vision.data.photos import PhotoSetConfig, load_photo_config
from aliciadata_vision.data.preprocess import load_grayscale
from aliciadata_vision.evaluation.evaluate import (
    CI_LEVEL,
    DEFAULT_N_BOOTSTRAP,
    OUTPUT_SUBDIR,
    PHOTOS,
    REGISTRY_FILE,
    TEST,
    _append_registry,
    cnn_model_name,
    load_evaluation_data,
)
from aliciadata_vision.evaluation.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    bootstrap_samples,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_difference,
    pr_auc,
    roc_auc,
)
from aliciadata_vision.evaluation.photo_diagnostics import _same_images, seed_logits
from aliciadata_vision.training.config import CNNExperimentConfig, load_cnn_config
from aliciadata_vision.training.train import sigmoid
from aliciadata_vision.utils.paths import find_project_root, get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import git_commit
from aliciadata_vision.utils.seed import make_rng

logger = logging.getLogger(__name__)

VOTE_SUBDIR = "vote"
CONTACT_SUBDIR = "contact_sheets"
OUTPUT_FILES: tuple[str, ...] = (
    "votes_test.csv",
    "votes_photos.csv",
    "metrics.csv",
    "comparisons.csv",
    "gap.csv",
    "summary.json",
)
REVIEW_COUNTS_FILE = "review_counts.csv"
OUTCOMES: tuple[str, ...] = ("FP", "FN", "TP", "TN")
# Errors are shown in full; correct photos as a seeded random sample of at most this many.
DEFAULT_SAMPLE_CORRECT = 48
SHEET_COLUMNS = 8
SHEET_ROWS = 6
REVIEWS_DIR = "reviews"
REVIEW_COLUMNS: tuple[str, ...] = ("image_id", "error_category", "notes")
# The last two were added on 2026-12-07, before any photo was categorized, from the stage F3
# Grad-CAM review: close-up crops where the ring is larger than any training ring (false
# negatives), and lines and/or letters close to any ring, benzene or not, for a false
# positive or negative (the definition as the human applied it; docs/SYSTEM_ARCHITECTURE.md
# section 10).
ERROR_CATEGORIES: tuple[str, ...] = (
    "caption_text",
    "unusual_depiction",
    "label_ambiguous",
    "poor_photo_quality",
    "other",
    "close_up_scale",
    "ring_adjacent_label",
)
UNREVIEWED = "(none recorded)"


def vote_model_name(experiment: str) -> str:
    """Name of the ensemble in the tables and the photo-evaluation registry."""
    return f"{experiment}_vote"


# ---------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------


def _outcome(label: int, vote: int) -> str:
    if vote == 1:
        return "TP" if label == 1 else "FP"
    return "TN" if label == 0 else "FN"


def vote_table(predictions: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Majority vote per image over the seed models of one prediction table.

    Args:
        predictions: ``predictions_<dataset>.csv`` of a CNN evaluation (columns ``model``,
            ``image_id``, ``label``, ``logit``, ``predicted``, plus any per-image columns such
            as ``file_path``, ``class_name`` or ``source_id``, which are carried over).
        models: The seed models; an odd number, all present with logits.

    Returns:
        One row per image, in the table's order: the carried-over columns, then
        ``n_seeds``, ``votes``, ``vote``, ``unanimous``, ``mean_logit``, ``sd_logit``,
        ``ensemble_probability`` and ``outcome``.

    Raises:
        ValueError: If the number of models is not odd, or (from
            :func:`~aliciadata_vision.evaluation.photo_diagnostics.seed_logits`) a model or
            logit is missing or the models scored different images.
    """
    n = len(models)
    if n % 2 == 0:
        raise ValueError(f"a majority vote needs an odd number of seeds, got {n}")
    per_seed = seed_logits(predictions, list(models))
    first = predictions[predictions["model"] == models[0]].reset_index(drop=True)
    carried = [
        c
        for c in first.columns
        if c not in {"run_id", "model", "logit", "probability", "predicted", "correct"}
    ]
    frame = first[carried].copy()
    frame["image_id"] = frame["image_id"].astype(str)
    votes = per_seed["n_predicted_positive"].to_numpy(dtype=np.int64)
    vote = (2 * votes > n).astype(np.int64)
    mean_logit = per_seed["mean_logit"].to_numpy(dtype=np.float64)
    frame["n_seeds"] = n
    frame["votes"] = votes
    frame["vote"] = vote
    frame["unanimous"] = (votes == 0) | (votes == n)
    frame["mean_logit"] = mean_logit
    frame["sd_logit"] = per_seed["sd_logit"].to_numpy(dtype=np.float64)
    frame["ensemble_probability"] = sigmoid(mean_logit)
    labels = frame["label"].astype(np.int64).tolist()
    frame["outcome"] = [_outcome(y, v) for y, v in zip(labels, vote.tolist(), strict=True)]
    return frame


def _ba_statistic(
    y: npt.NDArray[np.int64], pred: npt.NDArray[np.int64]
) -> Callable[[npt.NDArray[np.int64]], float]:
    """Balanced accuracy of ``pred`` on a bootstrap sample of row indices."""
    return lambda rows: balanced_accuracy(y[rows], pred[rows])


def _groups(votes: pd.DataFrame, dataset: str) -> list[Any]:
    """Bootstrap groups: molecules on the test split, single images on the photos."""
    if dataset == TEST and "source_id" in votes.columns:
        return list(votes["source_id"])
    return list(votes["image_id"])


def vote_metrics(
    votes: pd.DataFrame, dataset: str, *, model: str, n_bootstrap: int, seed: int
) -> dict[str, Any]:
    """Headline metrics of the vote on one dataset, with 95% bootstrap CIs.

    Thresholded metrics use ``vote``; ROC-AUC and PR-AUC use ``mean_logit``.
    """
    y = votes["label"].to_numpy(dtype=np.int64)
    pred = votes["vote"].to_numpy(dtype=np.int64)
    score = votes["mean_logit"].to_numpy(dtype=np.float64)
    both = bool(np.any(y == 0) and np.any(y == 1))
    groups = _groups(votes, dataset)
    samples = bootstrap_samples(groups, n_bootstrap=n_bootstrap, seed=seed)
    ba_low, ba_high = bootstrap_ci(
        samples, lambda rows: balanced_accuracy(y[rows], pred[rows]), CI_LEVEL
    )
    auc_low, auc_high = bootstrap_ci(samples, lambda rows: roc_auc(y[rows], score[rows]), CI_LEVEL)
    return {
        "model": model,
        "dataset": dataset,
        "n": len(y),
        "n_positive": int(np.sum(y == 1)),
        "n_groups": len(set(groups)),
        "n_seeds": int(votes["n_seeds"].iloc[0]) if len(votes) else 0,
        "rank_score": "mean_logit",
        "balanced_accuracy": balanced_accuracy(y, pred),
        "balanced_accuracy_ci_low": ba_low,
        "balanced_accuracy_ci_high": ba_high,
        "accuracy": float(np.mean(pred == y)) if len(y) else float("nan"),
        "roc_auc": roc_auc(y, score),
        "roc_auc_ci_low": auc_low,
        "roc_auc_ci_high": auc_high,
        "pr_auc": pr_auc(y, score),
        "f1": float(f1_score(y, pred, zero_division=0.0)) if both else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if both else float("nan"),
        "tn": int(np.sum((y == 0) & (pred == 0))),
        "fp": int(np.sum((y == 0) & (pred == 1))),
        "fn": int(np.sum((y == 1) & (pred == 0))),
        "tp": int(np.sum((y == 1) & (pred == 1))),
        "n_unanimous": int(votes["unanimous"].sum()),
        "n_unanimous_wrong": int((votes["unanimous"] & (pred != y)).sum()),
    }


def vote_comparisons(
    votes: pd.DataFrame,
    predictions: pd.DataFrame,
    dataset: str,
    *,
    model: str,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    """The vote against every model in ``predictions``, on the same images.

    Exact McNemar test and a paired bootstrap of the balanced-accuracy difference (vote
    minus other); both p-values Holm-adjusted over this dataset's comparisons.

    Raises:
        ValueError: If a model scored different images or labels than the vote.
    """
    y = votes["label"].to_numpy(dtype=np.int64)
    pred = votes["vote"].to_numpy(dtype=np.int64)
    samples = bootstrap_samples(_groups(votes, dataset), n_bootstrap=n_bootstrap, seed=seed)
    rows: list[dict[str, Any]] = []
    for other in dict.fromkeys(predictions["model"]):
        frame = predictions[predictions["model"] == other].reset_index(drop=True)
        if not _same_images(frame, votes):
            raise ValueError(f"{other} scored different {dataset} images or labels than the vote")
        other_pred = frame["predicted"].to_numpy(dtype=np.int64)
        mcnemar = mcnemar_exact(pred == y, other_pred == y)
        difference = paired_bootstrap_difference(
            samples,
            _ba_statistic(y, pred),
            _ba_statistic(y, other_pred),
            CI_LEVEL,
        )
        ba_vote, ba_other = balanced_accuracy(y, pred), balanced_accuracy(y, other_pred)
        rows.append(
            {
                "dataset": dataset,
                "model_a": model,
                "model_b": str(other),
                "balanced_accuracy_a": ba_vote,
                "balanced_accuracy_b": ba_other,
                "difference": ba_vote - ba_other,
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


def vote_gap(
    test_votes: pd.DataFrame,
    photo_votes: pd.DataFrame,
    *,
    model: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Synthetic-to-real gap of the vote: test minus photo balanced accuracy, with a CI.

    The two sets are resampled independently (molecules and single photos).
    """
    y_t = test_votes["label"].to_numpy(dtype=np.int64)
    p_t = test_votes["vote"].to_numpy(dtype=np.int64)
    y_p = photo_votes["label"].to_numpy(dtype=np.int64)
    p_p = photo_votes["vote"].to_numpy(dtype=np.int64)
    test_samples = bootstrap_samples(_groups(test_votes, TEST), n_bootstrap=n_bootstrap, seed=seed)
    photo_samples = bootstrap_samples(
        _groups(photo_votes, PHOTOS), n_bootstrap=n_bootstrap, seed=seed + 1
    )
    gaps = np.asarray(
        [
            balanced_accuracy(y_t[t], p_t[t]) - balanced_accuracy(y_p[p], p_p[p])
            for t, p in zip(test_samples, photo_samples, strict=True)
        ],
        dtype=np.float64,
    )
    gaps = gaps[~np.isnan(gaps)]
    low, high = float("nan"), float("nan")
    if gaps.size:
        tail = (1.0 - CI_LEVEL) / 2.0 * 100.0
        low, high = (float(v) for v in np.percentile(gaps, [tail, 100.0 - tail]))
    ba_test, ba_photo = balanced_accuracy(y_t, p_t), balanced_accuracy(y_p, p_p)
    return {
        "model": model,
        "test_balanced_accuracy": ba_test,
        "photo_balanced_accuracy": ba_photo,
        "gap": ba_test - ba_photo,
        "gap_ci_low": low,
        "gap_ci_high": high,
    }


def sheet_selection(
    votes: pd.DataFrame, outcome: str, *, sample_correct: int, seed: int
) -> pd.DataFrame:
    """The photos shown on one outcome's contact sheets, in display order.

    Errors (``FP``, ``FN``) are all shown, most confident first: ``FP`` by descending
    ``mean_logit``, ``FN`` by ascending. Correct photos (``TP``, ``TN``) are a seeded random
    sample of at most ``sample_correct`` (all if fewer), then sorted the same way (``TP``
    descending, ``TN`` ascending). The rule is fixed in advance; nothing is hand-picked.

    Raises:
        ValueError: If ``outcome`` is unknown or ``sample_correct`` is negative.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}; expected one of {OUTCOMES}")
    if sample_correct < 0:
        raise ValueError("sample_correct must be >= 0")
    rows = votes[votes["outcome"] == outcome]
    if outcome in {"TP", "TN"} and len(rows) > sample_correct:
        rng = make_rng(seed + OUTCOMES.index(outcome))
        chosen = np.sort(rng.choice(len(rows), size=sample_correct, replace=False))
        rows = rows.iloc[chosen]
    descending = outcome in {"FP", "TP"}
    return rows.sort_values(
        ["mean_logit", "image_id"], ascending=[not descending, True], kind="stable"
    ).reset_index(drop=True)


def check_review(review: pd.DataFrame, votes: pd.DataFrame) -> pd.DataFrame:
    """Validate the human's optional review file against the photo votes.

    Args:
        review: The review file (columns ``image_id``, ``error_category``, ``notes``).
        votes: ``votes_photos`` (one row per photo).

    Returns:
        The review with ``error_category`` normalised (stripped; empty -> ``""``).

    Raises:
        ValueError: On missing columns, duplicate or unknown image IDs, or unknown
            categories. Nothing is corrected or dropped silently.
    """
    missing = [c for c in REVIEW_COLUMNS if c not in review.columns]
    if missing:
        raise ValueError(f"the review file lacks columns {missing}; expected {REVIEW_COLUMNS}")
    review = review.copy()
    review["image_id"] = review["image_id"].astype(str)
    duplicated = sorted(set(review.loc[review["image_id"].duplicated(), "image_id"]))
    if duplicated:
        raise ValueError(f"the review file lists these photos more than once: {duplicated}")
    unknown = sorted(set(review["image_id"]) - set(votes["image_id"].astype(str)))
    if unknown:
        raise ValueError(f"the review file names photos that are not in the set: {unknown}")
    review["error_category"] = review["error_category"].fillna("").astype(str).str.strip()
    bad = sorted(set(review["error_category"]) - {"", *ERROR_CATEGORIES})
    if bad:
        raise ValueError(f"unknown error categories {bad}; expected one of {ERROR_CATEGORIES}")
    return review


def review_counts(review: pd.DataFrame, votes: pd.DataFrame) -> pd.DataFrame:
    """Count error categories per outcome (photos with no category: ``(none recorded)``).

    Every photo of every outcome is counted once, so each outcome's counts add up to its
    number of photos. Labels come from the votes table (the folder), never the review.
    """
    merged = votes[["image_id", "outcome"]].merge(
        check_review(review, votes)[["image_id", "error_category"]], on="image_id", how="left"
    )
    category = merged["error_category"].fillna("").replace("", UNREVIEWED)
    counts = (
        pd.DataFrame({"outcome": merged["outcome"], "error_category": category})
        .value_counts()
        .rename("n")
        .reset_index()
    )
    order = {name: i for i, name in enumerate(OUTCOMES)}
    counts["_order"] = counts["outcome"].map(order)
    return (
        counts.sort_values(["_order", "n", "error_category"], ascending=[True, False, True])
        .drop(columns="_order")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------------------
# Contact sheets
# ---------------------------------------------------------------------------------------


def _caption(row: pd.Series[Any]) -> str:
    name = Path(str(row["image_id"])).name
    if len(name) > 22:
        name = name[:10] + "..." + name[-9:]
    return f"{name}\nvotes {row['votes']}/{row['n_seeds']}  p={row['ensemble_probability']:.2f}"


def write_contact_sheets(
    selection: pd.DataFrame,
    out_dir: Path,
    *,
    outcome: str,
    n_total: int,
    title: str,
    sources: Sequence[str],
) -> list[Path]:
    """Write one outcome's photos as PNG grids (``SHEET_ROWS`` x ``SHEET_COLUMNS`` per page).

    Each photo is shown as stored (EXIF orientation fixed, grayscale), not as the
    network's preprocessed input, with its file name, vote count and ensemble probability.
    The header names the experiment, the outcome and the textbook sources.

    Returns:
        The written files, ``<outcome>_<page>.png`` (none if the selection is empty).
    """
    per_page = SHEET_ROWS * SHEET_COLUMNS
    n_pages = math.ceil(len(selection) / per_page)
    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    shown = f"all {n_total}" if len(selection) == n_total else f"{len(selection)} of {n_total}"
    for page in range(n_pages):
        rows = selection.iloc[page * per_page : (page + 1) * per_page]
        n_rows = math.ceil(len(rows) / SHEET_COLUMNS)
        figure = Figure(figsize=(2.0 * SHEET_COLUMNS, 2.3 * n_rows + 1.0), dpi=100)
        header = f"{title}: {outcome}, {shown} photos, page {page + 1} of {n_pages}"
        if sources:
            header += "\nSources: " + "; ".join(sources)
        figure.suptitle(header, fontsize=9)
        axes = figure.subplots(n_rows, SHEET_COLUMNS, squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, row) in zip(axes.flat, rows.iterrows(), strict=False):
            pixels = np.asarray(load_grayscale(Path(str(row["file_path"]))))
            # Fixed 0-255 range: no per-photo contrast stretch, so photos look as stored.
            ax.imshow(pixels, cmap="gray", vmin=0, vmax=255)
            ax.set_title(_caption(row), fontsize=6)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.6 / figure.get_figheight()))
        path = out_dir / f"{outcome}_{page + 1:02d}.png"
        figure.savefig(path)
        written.append(path)
    return written


# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------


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
    reviews_dir: Path | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    sample_correct: int = DEFAULT_SAMPLE_CORRECT,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compute and write the majority vote of one evaluated CNN experiment.

    Args:
        config: The CNN experiment (its seeds are the voters; their number must be odd).
        photo_config: The photo set; labels come from its class folders.
        data_dir: The ``data/`` root.
        output_dir: The ``output/`` root.
        reviews_dir: Folder of the human's optional review files (default: ``reviews/`` at
            the repository root). Only read.
        n_bootstrap: Bootstrap resamples for every CI and paired comparison.
        sample_correct: Correct photos shown per outcome on the contact sheets.
        overwrite: Replace existing outputs.

    Returns:
        The summary written to ``summary.json``.

    Raises:
        FileNotFoundError: If the experiment has not been evaluated.
        FileExistsError: If outputs exist and ``overwrite`` is False.
        ValueError: If the seed count is even, the evaluation lacks logits, its images or
            labels no longer match the data, or the review file is malformed.
    """
    eval_dir = _evaluation_dir(output_dir, config.name)
    out_dir = eval_dir / VOTE_SUBDIR
    existing = [f for f in OUTPUT_FILES if (out_dir / f).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains {existing}; use --overwrite")
    if len(config.seeds) % 2 == 0:
        raise ValueError(
            f"{config.name} has {len(config.seeds)} seeds; a majority vote needs an odd number"
        )

    eval_summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    data = load_evaluation_data(config.data_config, photo_config, data_dir)
    if eval_summary.get("metadata_sha256") != data.metadata_sha256:
        raise ValueError("the image metadata changed since the evaluation; re-run it first")
    models = [cnn_model_name(config.name, seed) for seed in config.seeds]
    name = vote_model_name(config.name)
    seed = config.seeds[0]

    votes: dict[str, pd.DataFrame] = {}
    metrics: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for offset, (dataset, index) in enumerate(((TEST, data.test), (PHOTOS, data.photos))):
        predictions = pd.read_csv(eval_dir / f"predictions_{dataset}.csv")
        table = vote_table(predictions, models)
        if not _same_images(table, index):
            raise ValueError(
                f"the {dataset} predictions do not match the current images and folder "
                "labels; re-run the evaluation"
            )
        if dataset == PHOTOS:
            # The photos as they are now (same IDs and folder labels, checked above).
            table["file_path"] = index["file_path"].astype(str).to_numpy()
        votes[dataset] = table
        metrics.append(
            vote_metrics(
                table, dataset, model=name, n_bootstrap=n_bootstrap, seed=seed + 1000 * offset
            )
        )
        comparisons.extend(
            vote_comparisons(
                table,
                predictions,
                dataset,
                model=name,
                n_bootstrap=n_bootstrap,
                seed=seed + 2000 + 1000 * offset,
            )
        )
    gap = vote_gap(votes[TEST], votes[PHOTOS], model=name, n_bootstrap=n_bootstrap, seed=seed)

    review_path = (reviews_dir or find_project_root() / REVIEWS_DIR) / f"{name}.csv"
    counts: pd.DataFrame | None = None
    if review_path.is_file():
        counts = review_counts(pd.read_csv(review_path, dtype=str), votes[PHOTOS])
        logger.info("Counted the error categories in %s", review_path)
    else:
        logger.info("No review file at %s: error categories not counted", review_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    votes[TEST].to_csv(out_dir / "votes_test.csv", index=False)
    votes[PHOTOS].to_csv(out_dir / "votes_photos.csv", index=False)
    pd.DataFrame(metrics).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out_dir / "comparisons.csv", index=False)
    pd.DataFrame([gap]).to_csv(out_dir / "gap.csv", index=False)
    stale_counts = out_dir / REVIEW_COUNTS_FILE
    if counts is not None:
        counts.to_csv(stale_counts, index=False)
    elif stale_counts.exists():
        stale_counts.unlink()  # from an earlier run whose review file is gone

    sheet_dir = out_dir / CONTACT_SUBDIR
    for old in sheet_dir.glob("*.png") if sheet_dir.is_dir() else []:
        old.unlink()  # outcome counts can change between runs: no stale pages
    sheets: dict[str, list[str]] = {}
    photo_votes = votes[PHOTOS]
    for outcome in OUTCOMES:
        selection = sheet_selection(photo_votes, outcome, sample_correct=sample_correct, seed=seed)
        written = write_contact_sheets(
            selection,
            sheet_dir,
            outcome=outcome,
            n_total=int((photo_votes["outcome"] == outcome).sum()),
            title=name,
            sources=photo_config.sources,
        )
        sheets[outcome] = [p.name for p in written]

    photo_metrics = metrics[1]
    evaluated_at = datetime.now(UTC).isoformat(timespec="seconds")
    commit = git_commit()
    summary: dict[str, Any] = {
        "experiment": config.name,
        "model": name,
        "seeds": list(config.seeds),
        "voters": models,
        "rule": "vote = 1 if more than half of the seeds predict probability >= 0.5",
        "rank_score": "mean logit over seeds (ROC-AUC, PR-AUC)",
        "ground_truth": "photo class folders (data/textbook_photos/<label>_<class name>/)",
        "evaluation_dir": str(eval_dir),
        "evaluation_evaluated_at": eval_summary.get("evaluated_at"),
        "metadata_sha256": data.metadata_sha256,
        "photo_set": photo_config.name,
        "photo_sources": list(photo_config.sources),
        "images": {TEST: len(votes[TEST]), PHOTOS: len(photo_votes)},
        "bootstrap": {
            "n": n_bootstrap,
            "level": CI_LEVEL,
            "test_groups": "source_id (molecule)",
            "photo_groups": "image_id (single photo)",
        },
        "photo_metrics": photo_metrics,
        "gap": gap,
        "contact_sheets": {
            "files": sheets,
            "rule": "FP and FN: all photos, most confident first; TP and TN: seeded random "
            f"sample of at most {sample_correct} (seed {seed}), most confident first",
        },
        "review_file": str(review_path) if counts is not None else None,
        "selection_note": "exploratory: nothing is selected or tuned here; compare the vote "
        "of every regime, not only the best one on the photos",
        "computed_at": evaluated_at,
        "git_commit": commit,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _append_registry(
        output_dir / OUTPUT_SUBDIR / REGISTRY_FILE,
        [
            {
                "evaluated_at": evaluated_at,
                "experiment": config.name,
                "model": name,
                "n_photos": photo_metrics["n"],
                "balanced_accuracy": photo_metrics["balanced_accuracy"],
                "balanced_accuracy_ci_low": photo_metrics["balanced_accuracy_ci_low"],
                "balanced_accuracy_ci_high": photo_metrics["balanced_accuracy_ci_high"],
                "roc_auc": photo_metrics["roc_auc"],
                "git_commit": commit,
            }
        ],
    )
    logger.info(
        "%s on photos: balanced accuracy %.4f (95%% CI %.4f-%.4f), %d FP, %d FN",
        name,
        photo_metrics["balanced_accuracy"],
        photo_metrics["balanced_accuracy_ci_low"],
        photo_metrics["balanced_accuracy_ci_high"],
        photo_metrics["fp"],
        photo_metrics["fn"],
    )
    logger.info("Wrote %s", out_dir)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Majority vote over a CNN experiment's seeds, scored against the photo "
        "class folders."
    )
    parser.add_argument("--experiment", required=True, type=Path, help="CNN experiment YAML.")
    parser.add_argument("--photos", required=True, type=Path, help="Photo-set config YAML.")
    parser.add_argument(
        "--reviews-dir",
        type=Path,
        help=f"Folder of optional review files (default: {REVIEWS_DIR}/ at the repo root).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=f"Bootstrap resamples (default {DEFAULT_N_BOOTSTRAP}).",
    )
    parser.add_argument(
        "--sample-correct",
        type=int,
        default=DEFAULT_SAMPLE_CORRECT,
        help="Correct photos (TP, TN) shown per outcome on the contact sheets "
        f"(default {DEFAULT_SAMPLE_CORRECT}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    if args.n_bootstrap < 1:
        parser.error("--n-bootstrap must be at least 1")
    if args.sample_correct < 0:
        parser.error("--sample-correct must be >= 0")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_cnn_config(args.experiment),
        load_photo_config(args.photos),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        reviews_dir=args.reviews_dir,
        n_bootstrap=args.n_bootstrap,
        sample_correct=args.sample_correct,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
