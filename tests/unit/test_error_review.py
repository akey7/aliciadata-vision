"""Tests for the error-review tabulation. Stand-in votes and review files only; the real
reviews/ folder is read by one test and never written."""

from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

from aliciadata_vision.evaluation.error_review import (
    CHANGE_STATUSES,
    category_counts,
    change_counts,
    check_review_against,
    counts_figure,
    markdown_table,
    read_review,
)
from aliciadata_vision.evaluation.majority_vote import UNREVIEWED
from aliciadata_vision.utils.paths import find_project_root

IDS = ["n1", "n2", "n3", "p1", "p2"]


def _votes(outcomes: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"image_id": IDS, "outcome": outcomes})


# a: n1 FP, n2 FP, p1 FN. b: n2 FP, n3 FP, p2 FN.
VOTES = {
    "a": _votes(["FP", "FP", "TN", "FN", "TP"]),
    "b": _votes(["TN", "FP", "FP", "TP", "FN"]),
}


def _review(rows: list[tuple[str, str]], **extra: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "image_id": [r[0] for r in rows],
            "error_category": [r[1] for r in rows],
            "notes": [""] * len(rows),
        }
    )
    for column, values in extra.items():
        frame[column] = values
    return frame


def _as_dict(counts: pd.DataFrame) -> dict[tuple[str, str, str], int]:
    return {
        (str(r.experiment), str(r.outcome), str(r.error_category)): int(r.n)
        for r in counts.itertuples()
    }


def test_category_counts_per_experiment_and_outcome() -> None:
    review = _review(
        [("n1", "caption_text"), ("n2", "ring_adjacent_label"), ("p2", "close_up_scale")]
    )
    counts = category_counts(review, VOTES)
    assert _as_dict(counts) == {
        ("a", "FP", "caption_text"): 1,
        ("a", "FP", "ring_adjacent_label"): 1,
        ("a", "FN", UNREVIEWED): 1,
        ("b", "FP", "ring_adjacent_label"): 1,
        ("b", "FP", UNREVIEWED): 1,
        ("b", "FN", "close_up_scale"): 1,
    }
    # Each experiment's counts add up to its errors; FP rows come before FN rows.
    assert counts.groupby("experiment")["n"].sum().to_dict() == {"a": 3, "b": 3}
    assert counts["outcome"].tolist()[:3] == ["FP", "FP", "FN"]


def test_correct_photos_are_never_counted() -> None:
    # p1 is correct in b; its category must only count for a.
    counts = category_counts(_review([("p1", "poor_photo_quality")]), VOTES)
    rows = counts[counts["error_category"] == "poor_photo_quality"]
    assert rows[["experiment", "outcome", "n"]].values.tolist() == [["a", "FN", 1]]


def test_change_counts_fixed_kept_new() -> None:
    review = _review([("n1", "caption_text"), ("n2", "caption_text"), ("n3", "other")])
    table = change_counts(review, ("a", VOTES["a"]), ("b", VOTES["b"]))
    rows = {r["error_category"]: r for r in table.to_dict("records")}
    assert list(table.columns) == ["error_category", *CHANGE_STATUSES, "total"]
    # n1 fixed, n2 kept (caption_text); n3 new (other); p1 fixed, p2 new (none recorded).
    assert (rows["caption_text"]["wrong in both"], rows["caption_text"]["fixed"]) == (1, 1)
    assert rows["other"]["new"] == 1
    assert (rows[UNREVIEWED]["fixed"], rows[UNREVIEWED]["new"]) == (1, 1)
    assert table["total"].sum() == 5  # the union of both experiments' errors


def test_change_counts_rejects_different_photo_sets() -> None:
    other = pd.DataFrame({"image_id": ["x"], "outcome": ["FP"]})
    with pytest.raises(ValueError, match="different photos"):
        change_counts(_review([]), ("a", VOTES["a"]), ("x", other))


def test_review_must_be_valid() -> None:
    with pytest.raises(ValueError, match="unknown error categories"):
        category_counts(_review([("n1", "glare")]), VOTES)
    with pytest.raises(ValueError, match="not in the set"):
        category_counts(_review([("zz", "other")]), VOTES)
    with pytest.raises(ValueError, match="more than once"):
        category_counts(_review([("n1", "other"), ("n1", "other")]), VOTES)


def test_recorded_outcomes_must_match_the_votes() -> None:
    good = _review([("n1", "other"), ("n2", "")], outcome_a=["FP", "FP"])
    check_review_against(good, VOTES)
    stale = _review([("n1", "other"), ("n2", "")], outcome_a=["FP", "TN"])
    with pytest.raises(ValueError, match="outcome_a differs"):
        check_review_against(stale, VOTES)


def test_read_review_keeps_text(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text("image_id,error_category,notes\n0012,,\n", encoding="utf-8")
    review = read_review(path)
    assert review["image_id"].tolist() == ["0012"]
    assert review["error_category"].tolist() == [""]
    with pytest.raises(FileNotFoundError):
        read_review(tmp_path / "missing.csv")


def test_figure_and_markdown() -> None:
    counts = category_counts(_review([("n1", "caption_text")]), VOTES)
    assert isinstance(counts_figure(counts, {"a": "A", "b": "B"}), Figure)
    lines = markdown_table(pd.DataFrame({"x": [1], "y": ["z"]}))
    assert lines == ["| x | y |", "|---|---|", "| 1 | z |"]


def test_repository_review_template_is_valid() -> None:
    path = find_project_root() / "reviews" / "photo_errors.csv"
    if not path.is_file():
        pytest.skip("no review file in this checkout")
    review = read_review(path)
    assert {"image_id", "error_category", "notes"} <= set(review.columns)
    assert not review["image_id"].duplicated().any()
