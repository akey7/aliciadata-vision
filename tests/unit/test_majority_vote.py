"""Tests for the majority vote's pure functions and contact sheets (tmp_path stand-ins only).

The end-to-end run is tested in test_evaluate.py, which has the tiny dataset fixtures.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from aliciadata_vision.evaluation.majority_vote import (
    UNREVIEWED,
    check_review,
    review_counts,
    sheet_selection,
    vote_comparisons,
    vote_gap,
    vote_metrics,
    vote_table,
    write_contact_sheets,
)

SEEDS = ["s0", "s1", "s2"]
# Logits per seed for images a (label 0), b (1), c (0), d (1). Predicted = logit >= 0:
# votes a 1/3 -> TN, b 3/3 -> TP, c 3/3 -> FP, d 1/3 -> FN.
LOGITS = {"s0": [-2.0, 3.0, 1.0, -1.0], "s1": [-1.0, 2.0, 2.0, -3.0], "s2": [1.0, 1.0, 3.0, 2.0]}


def _predictions(with_baseline: bool = True) -> pd.DataFrame:
    frames = []
    for model, logits in LOGITS.items():
        z = np.asarray(logits)
        frames.append(
            pd.DataFrame(
                {
                    "run_id": "exp",
                    "model": model,
                    "image_id": ["a", "b", "c", "d"],
                    "file_path": ["/a.png", "/b.png", "/c.png", "/d.png"],
                    "label": [0, 1, 0, 1],
                    "class_name": ["neg", "pos", "neg", "pos"],
                    "logit": z,
                    "probability": 1 / (1 + np.exp(-z)),
                    "predicted": (z >= 0).astype(int),
                }
            )
        )
    if with_baseline:  # a perfect classical baseline: no logits
        frames.append(
            frames[0].assign(
                model="baseline",
                logit=np.nan,
                probability=[0.1, 0.9, 0.1, 0.9],
                predicted=[0, 1, 0, 1],
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_vote_table() -> None:
    table = vote_table(_predictions(), SEEDS)
    assert list(table["image_id"]) == ["a", "b", "c", "d"]
    assert table["votes"].tolist() == [1, 3, 3, 1]
    assert table["vote"].tolist() == [0, 1, 1, 0]
    assert table["outcome"].tolist() == ["TN", "TP", "FP", "FN"]
    assert table["unanimous"].tolist() == [False, True, True, False]
    np.testing.assert_allclose(table["mean_logit"], [-2 / 3, 2.0, 2.0, -2 / 3])
    np.testing.assert_allclose(
        table["ensemble_probability"], 1 / (1 + np.exp(-table["mean_logit"]))
    )
    assert set(table["n_seeds"]) == {3}
    # Per-image columns are carried over; per-model ones are not.
    assert {"file_path", "class_name", "label"} <= set(table.columns)
    assert not {"model", "logit", "probability", "predicted", "run_id"} & set(table.columns)


def test_vote_table_errors() -> None:
    with pytest.raises(ValueError, match="odd number"):
        vote_table(_predictions(), ["s0", "s1"])
    with pytest.raises(ValueError, match="logits are missing"):
        vote_table(_predictions(), ["s0", "s1", "baseline"])
    with pytest.raises(ValueError, match="not in the predictions"):
        vote_table(_predictions(), ["s0", "s1", "s9"])


def test_vote_metrics() -> None:
    table = vote_table(_predictions(), SEEDS)
    m = vote_metrics(table, "photos", model="exp_vote", n_bootstrap=50, seed=0)
    assert (m["tn"], m["tp"], m["fp"], m["fn"]) == (1, 1, 1, 1)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    # Mean logits: positives 2 and -2/3, negatives -2/3 and 2 -> two ties, one win, one loss.
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["rank_score"] == "mean_logit"
    assert (m["n_unanimous"], m["n_unanimous_wrong"]) == (2, 1)
    assert m["n_groups"] == 4
    low, high = m["balanced_accuracy_ci_low"], m["balanced_accuracy_ci_high"]
    assert low <= m["balanced_accuracy"] <= high


def test_vote_metrics_resample_molecules_on_the_test_split() -> None:
    table = vote_table(_predictions(), SEEDS).assign(source_id=["M1", "M1", "M2", "M2"])
    assert vote_metrics(table, "test", model="v", n_bootstrap=5, seed=0)["n_groups"] == 2
    assert vote_metrics(table, "photos", model="v", n_bootstrap=5, seed=0)["n_groups"] == 4


def test_vote_comparisons() -> None:
    predictions = _predictions()
    table = vote_table(predictions, SEEDS)
    result = vote_comparisons(
        table, predictions, "photos", model="exp_vote", n_bootstrap=50, seed=0
    )
    rows = {r["model_b"]: r for r in result}
    assert list(rows) == ["s0", "s1", "s2", "baseline"]
    baseline = rows["baseline"]
    assert (baseline["a_only_correct"], baseline["b_only_correct"]) == (0, 2)
    assert baseline["difference"] == pytest.approx(0.5 - 1.0)
    assert all(r["mcnemar_p_holm"] >= r["mcnemar_p"] for r in rows.values())
    shuffled = predictions.copy()
    shuffled.loc[shuffled["model"] == "baseline", "image_id"] = ["b", "a", "c", "d"]
    with pytest.raises(ValueError, match="different photos images"):
        vote_comparisons(table, shuffled, "photos", model="v", n_bootstrap=5, seed=0)


def test_vote_gap() -> None:
    photos = vote_table(_predictions(), SEEDS)
    perfect = photos.assign(vote=photos["label"], source_id=["M1", "M1", "M2", "M2"])
    gap = vote_gap(perfect, photos, model="v", n_bootstrap=50, seed=0)
    assert gap["test_balanced_accuracy"] == 1.0
    assert gap["photo_balanced_accuracy"] == pytest.approx(0.5)
    assert gap["gap"] == pytest.approx(0.5)
    assert gap["gap_ci_low"] <= gap["gap_ci_high"]


def _many(n: int, outcome: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"{outcome}{i:02d}" for i in range(n)],
            "outcome": outcome,
            "mean_logit": np.linspace(-3, 3, n),
        }
    )


def test_sheet_selection_shows_all_errors_most_confident_first() -> None:
    votes = pd.concat([_many(5, "FP"), _many(5, "FN")], ignore_index=True)
    fp = sheet_selection(votes, "FP", sample_correct=1, seed=0)
    assert len(fp) == 5  # errors are never sampled
    assert fp["mean_logit"].is_monotonic_decreasing
    fn = sheet_selection(votes, "FN", sample_correct=1, seed=0)
    assert fn["mean_logit"].is_monotonic_increasing


def test_sheet_selection_samples_correct_photos_reproducibly() -> None:
    votes = pd.concat([_many(30, "TP"), _many(30, "TN")], ignore_index=True)
    first = sheet_selection(votes, "TP", sample_correct=10, seed=3)
    assert len(first) == 10
    assert first["mean_logit"].is_monotonic_decreasing
    pd.testing.assert_frame_equal(first, sheet_selection(votes, "TP", sample_correct=10, seed=3))
    assert set(first["image_id"]) != set(
        sheet_selection(votes, "TP", sample_correct=10, seed=4)["image_id"]
    )
    assert len(sheet_selection(votes, "TN", sample_correct=100, seed=0)) == 30
    with pytest.raises(ValueError, match="unknown outcome"):
        sheet_selection(votes, "XX", sample_correct=1, seed=0)
    with pytest.raises(ValueError, match=">= 0"):
        sheet_selection(votes, "TP", sample_correct=-1, seed=0)


def test_write_contact_sheets(tmp_path: Path) -> None:
    rows = []
    for i in range(10):
        path = tmp_path / "photos" / f"p{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (30, 20), 255 - 10 * i).save(path)
        rows.append(
            {
                "image_id": f"1_benzene_ring/p{i}.png",
                "file_path": str(path),
                "votes": 1,
                "n_seeds": 3,
                "ensemble_probability": 0.2,
            }
        )
    selection = pd.DataFrame(rows)
    written = write_contact_sheets(
        selection,
        tmp_path / "sheets",
        outcome="FN",
        n_total=10,
        title="exp_vote",
        sources=["Book A"],
    )
    assert [p.name for p in written] == ["FN_01.png"]
    assert Image.open(written[0]).size[0] > 0
    empty = write_contact_sheets(
        selection.iloc[:0], tmp_path / "empty", outcome="TP", n_total=0, title="t", sources=[]
    )
    assert empty == []


def _review(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"image_id": [r[0] for r in rows], "error_category": [r[1] for r in rows], "notes": ""}
    )


def test_review_counts_per_outcome() -> None:
    votes = vote_table(_predictions(), SEEDS)  # a TN, b TP, c FP, d FN
    review = _review([("c", "caption_text"), ("d", " poor_photo_quality "), ("a", "")])
    counts = review_counts(review, votes)
    table = {(r.outcome, r.error_category): r.n for r in counts.itertuples()}
    assert table == {
        ("FP", "caption_text"): 1,
        ("FN", "poor_photo_quality"): 1,
        ("TP", UNREVIEWED): 1,
        ("TN", UNREVIEWED): 1,
    }
    assert list(dict.fromkeys(counts["outcome"])) == ["FP", "FN", "TP", "TN"]
    assert counts["n"].sum() == len(votes)  # every photo counted once
    # Labels come from the votes (folders): the review file has no label column to use.
    assert "label" not in review.columns


def test_check_review_rejects_bad_files() -> None:
    votes = vote_table(_predictions(), SEEDS)
    with pytest.raises(ValueError, match="lacks columns"):
        check_review(pd.DataFrame({"image_id": ["a"]}), votes)
    with pytest.raises(ValueError, match="more than once"):
        check_review(_review([("a", ""), ("a", "other")]), votes)
    with pytest.raises(ValueError, match="not in the set"):
        check_review(_review([("zzz", "other")]), votes)
    with pytest.raises(ValueError, match="unknown error categories"):
        check_review(_review([("a", "label_wrong")]), votes)
    review = _review([("a", "")])
    check_review(review, votes)
    assert review.loc[0, "error_category"] == ""  # the caller's frame is not modified
