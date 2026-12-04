"""Classification metrics, bootstrap confidence intervals, and paired model comparisons.

All functions take NumPy arrays: ``y`` true labels (0/1), ``proba`` predicted probability of
class 1, ``pred`` predicted labels. Positive class = 1 (benzene ring).

- :func:`binary_metrics`: balanced accuracy (primary), ROC-AUC, PR-AUC, F1, MCC, accuracy,
  expected calibration error, and the confusion matrix.
- :func:`bootstrap_ci`: percentile CI that resamples **groups** (molecules for the synthetic
  test set, so all renders of a molecule move together; single images for the photos).
- :func:`mcnemar_exact` and :func:`paired_bootstrap_difference`: compare two models on the
  same images. :func:`holm_adjust` corrects a family of p-values for multiple comparisons.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

from aliciadata_vision.utils.seed import make_rng

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

DEFAULT_THRESHOLD = 0.5
DEFAULT_CALIBRATION_BINS = 10


def _both_classes(y: IntArray) -> bool:
    return bool(np.any(y == 0) and np.any(y == 1))


def balanced_accuracy(y: IntArray, pred: IntArray) -> float:
    """Mean of the recall of each class present; NaN if no rows."""
    recalls = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(recalls)) if recalls else float("nan")


def roc_auc(y: IntArray, proba: FloatArray) -> float:
    """ROC-AUC, or NaN if only one class is present."""
    return float(roc_auc_score(y, proba)) if _both_classes(y) else float("nan")


def pr_auc(y: IntArray, proba: FloatArray) -> float:
    """Average precision (area under the precision-recall curve) for class 1."""
    return float(average_precision_score(y, proba)) if _both_classes(y) else float("nan")


def calibration_table(
    y: IntArray, proba: FloatArray, n_bins: int = DEFAULT_CALIBRATION_BINS
) -> list[dict[str, float]]:
    """Reliability table: confidence vs accuracy in equal-width confidence bins.

    Confidence is the probability of the **predicted** class (``max(p, 1 - p)``), so it
    lies in [0.5, 1]; the bins split [0.5, 1] into ``n_bins`` equal parts.

    Returns:
        One dict per non-empty bin: ``low``, ``high``, ``n``, ``mean_confidence``,
        ``accuracy``.
    """
    pred = (proba >= DEFAULT_THRESHOLD).astype(np.int64)
    confidence = np.where(pred == 1, proba, 1.0 - proba)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    index = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = index == b
        if mask.any():
            rows.append(
                {
                    "low": float(edges[b]),
                    "high": float(edges[b + 1]),
                    "n": float(mask.sum()),
                    "mean_confidence": float(confidence[mask].mean()),
                    "accuracy": float(correct[mask].mean()),
                }
            )
    return rows


def expected_calibration_error(
    y: IntArray, proba: FloatArray, n_bins: int = DEFAULT_CALIBRATION_BINS
) -> float:
    """ECE: bin-size-weighted mean of |accuracy - confidence| over :func:`calibration_table`."""
    rows = calibration_table(y, proba, n_bins)
    total = sum(row["n"] for row in rows)
    if total == 0:
        return float("nan")
    return float(
        sum(row["n"] * abs(row["accuracy"] - row["mean_confidence"]) for row in rows) / total
    )


def binary_metrics(
    y: IntArray, proba: FloatArray, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, float]:
    """All headline metrics for one model on one set of images.

    Rank metrics (ROC-AUC, PR-AUC) and MCC/F1 are NaN when only one class is present; then
    ``accuracy`` (the recall of that class) is the meaningful number.
    """
    pred = (proba >= threshold).astype(np.int64)
    both = _both_classes(y)
    return {
        "n": float(len(y)),
        "n_positive": float(np.sum(y == 1)),
        "balanced_accuracy": balanced_accuracy(y, pred),
        "accuracy": float(np.mean(pred == y)) if len(y) else float("nan"),
        "roc_auc": roc_auc(y, proba),
        "pr_auc": pr_auc(y, proba),
        "f1": float(f1_score(y, pred, zero_division=0.0)) if both else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if both else float("nan"),
        "ece": expected_calibration_error(y, proba),
        "tn": float(np.sum((y == 0) & (pred == 0))),
        "fp": float(np.sum((y == 0) & (pred == 1))),
        "fn": float(np.sum((y == 1) & (pred == 0))),
        "tp": float(np.sum((y == 1) & (pred == 1))),
    }


def _group_index(groups: Sequence[Any]) -> list[IntArray]:
    """Row indices of each group, in first-appearance order."""
    positions: dict[Any, list[int]] = {}
    for row, group in enumerate(groups):
        positions.setdefault(group, []).append(row)
    return [np.asarray(rows, dtype=np.int64) for rows in positions.values()]


def bootstrap_samples(groups: Sequence[Any], *, n_bootstrap: int, seed: int) -> list[IntArray]:
    """Row-index samples that draw whole groups with replacement.

    Each sample draws as many groups as there are, with replacement, and returns the rows
    of the drawn groups (a group drawn twice contributes its rows twice).
    """
    index = _group_index(groups)
    if not index:
        return [np.zeros(0, dtype=np.int64) for _ in range(n_bootstrap)]
    rng = make_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        drawn = rng.integers(0, len(index), len(index))
        samples.append(np.concatenate([index[g] for g in drawn]))
    return samples


def bootstrap_ci(
    samples: Sequence[IntArray],
    statistic: Callable[[IntArray], float],
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile CI of ``statistic`` (a function of row indices) over bootstrap samples.

    Samples where the statistic is NaN (e.g. a class missing) are dropped. Returns NaNs if
    no sample is left.
    """
    values = [statistic(sample) for sample in samples]
    finite = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    if finite.size == 0:
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(finite, [tail, 100.0 - tail])
    return float(low), float(high)


def mcnemar_exact(
    correct_a: npt.NDArray[np.bool_], correct_b: npt.NDArray[np.bool_]
) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired correctness of two models.

    Returns:
        ``a_only`` (A right, B wrong), ``b_only``, and the two-sided ``p_value``.
    """
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    n = a_only + b_only
    if n == 0:
        p_value = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        p_value = min(1.0, 2 * tail / 2**n)
    return {"a_only": float(a_only), "b_only": float(b_only), "p_value": float(p_value)}


def paired_bootstrap_difference(
    samples: Sequence[IntArray],
    statistic_a: Callable[[IntArray], float],
    statistic_b: Callable[[IntArray], float],
    level: float = 0.95,
) -> dict[str, float]:
    """Bootstrap the difference ``A - B`` of a statistic on the same resampled rows.

    Returns:
        ``ci_low``, ``ci_high``, and a two-sided ``p_value``: twice the smaller share of
        replicates on either side of zero (capped at 1).
    """
    diffs = []
    for sample in samples:
        diff = statistic_a(sample) - statistic_b(sample)
        if not math.isnan(diff):
            diffs.append(diff)
    if not diffs:
        return {"ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    values = np.asarray(diffs, dtype=np.float64)
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    p_value = min(1.0, 2.0 * min(float(np.mean(values <= 0)), float(np.mean(values >= 0))))
    return {"ci_low": float(low), "ci_high": float(high), "p_value": p_value}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input; NaNs stay NaN)."""
    indexed = [(p, i) for i, p in enumerate(p_values) if not math.isnan(p)]
    indexed.sort()
    m = len(indexed)
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted
