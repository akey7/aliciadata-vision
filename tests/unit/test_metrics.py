"""Tests for the evaluation metrics, against hand-computed values."""

import math

import numpy as np
import pytest

from aliciadata_vision.evaluation.metrics import (
    balanced_accuracy,
    binary_metrics,
    bootstrap_ci,
    bootstrap_samples,
    calibration_table,
    expected_calibration_error,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_difference,
)


def _ints(*values: int) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _floats(*values: float) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def test_balanced_accuracy_is_mean_class_recall() -> None:
    # Recall of class 0 = 1/2, of class 1 = 2/2.
    assert balanced_accuracy(_ints(0, 0, 1, 1), _ints(0, 1, 1, 1)) == 0.75
    assert balanced_accuracy(_ints(1, 1, 1), _ints(1, 0, 1)) == pytest.approx(2 / 3)
    assert math.isnan(balanced_accuracy(_ints(), _ints()))


def test_binary_metrics_perfect_model() -> None:
    m = binary_metrics(_ints(0, 0, 1, 1), _floats(0.1, 0.2, 0.8, 0.9))
    for key in ("balanced_accuracy", "accuracy", "roc_auc", "pr_auc", "f1", "mcc"):
        assert m[key] == pytest.approx(1.0), key
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 0, 0, 2)
    assert m["n"] == 4 and m["n_positive"] == 2
    # Confidences 0.9, 0.8, 0.8, 0.9, all correct: ECE = mean(1 - confidence) = 0.15.
    assert m["ece"] == pytest.approx(0.15)


def test_binary_metrics_threshold_is_inclusive() -> None:
    m = binary_metrics(_ints(0, 1), _floats(0.5, 0.5))
    assert (m["fp"], m["tp"]) == (1, 1)  # 0.5 counts as class 1


def test_binary_metrics_single_class_reports_recall() -> None:
    m = binary_metrics(_ints(1, 1), _floats(0.7, 0.3))
    assert m["balanced_accuracy"] == 0.5
    assert m["accuracy"] == 0.5
    for key in ("roc_auc", "pr_auc", "f1", "mcc"):
        assert math.isnan(m[key]), key


def test_calibration_table_bins_and_edges() -> None:
    # Confidence 0.5 (p=0.5, predicted 1) -> first bin; 1.0 (p=0.0) -> last bin.
    rows = calibration_table(_ints(1, 0, 1), _floats(0.5, 0.0, 0.74), n_bins=5)
    assert [row["low"] for row in rows] == pytest.approx([0.5, 0.7, 0.9])
    assert [row["n"] for row in rows] == [1.0, 1.0, 1.0]
    assert rows[0]["accuracy"] == 1.0 and rows[0]["mean_confidence"] == 0.5
    assert rows[-1]["high"] == 1.0


def test_expected_calibration_error_overconfident() -> None:
    # Two predictions at confidence 0.9, one right and one wrong: |0.5 - 0.9| = 0.4.
    assert expected_calibration_error(_ints(1, 0), _floats(0.9, 0.9)) == pytest.approx(0.4)
    assert math.isnan(expected_calibration_error(_ints(), _floats()))


def test_bootstrap_samples_keep_groups_together() -> None:
    groups = ["a", "a", "b", "c"]
    samples = bootstrap_samples(groups, n_bootstrap=50, seed=3)
    assert len(samples) == 50
    for sample in samples:
        counts = np.bincount(sample, minlength=4)
        assert counts[0] == counts[1]  # rows 0 and 1 are one molecule
        assert counts.sum() == len(sample)
    again = bootstrap_samples(groups, n_bootstrap=50, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(samples, again, strict=True))
    assert all(len(s) == 0 for s in bootstrap_samples([], n_bootstrap=2, seed=0))


def test_bootstrap_ci_drops_nan() -> None:
    samples = bootstrap_samples(list(range(5)), n_bootstrap=20, seed=0)
    assert bootstrap_ci(samples, lambda rows: 0.25) == (0.25, 0.25)
    assert all(math.isnan(v) for v in bootstrap_ci(samples, lambda rows: float("nan")))


def test_mcnemar_exact_hand_computed() -> None:
    a = np.array([True] * 3 + [False] * 5)
    b = np.array([True] * 3 + [True] * 5)
    result = mcnemar_exact(a, b)
    assert (result["a_only"], result["b_only"]) == (0, 5)
    assert result["p_value"] == pytest.approx(2 / 2**5)  # 0.0625
    assert mcnemar_exact(a, a)["p_value"] == 1.0
    balanced = mcnemar_exact(np.array([True, False]), np.array([False, True]))
    assert balanced["p_value"] == 1.0


def test_paired_bootstrap_difference_constant() -> None:
    samples = bootstrap_samples(list(range(4)), n_bootstrap=10, seed=1)
    result = paired_bootstrap_difference(samples, lambda r: 0.8, lambda r: 0.7)
    assert result["ci_low"] == pytest.approx(0.1)
    assert result["ci_high"] == pytest.approx(0.1)
    assert result["p_value"] == 0.0
    tied = paired_bootstrap_difference(samples, lambda r: 0.5, lambda r: 0.5)
    assert tied["p_value"] == 1.0


def test_holm_adjust_hand_computed() -> None:
    # Sorted: 0.01*3 = 0.03; 0.03*2 = 0.06; 0.04*1 = 0.04 -> raised to 0.06 (monotone).
    adjusted = holm_adjust([0.01, 0.04, 0.03, float("nan")])
    assert adjusted[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert math.isnan(adjusted[3])
    assert holm_adjust([0.9, 0.8]) == [1.0, 1.0]
