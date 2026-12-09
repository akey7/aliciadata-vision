"""Tabulate the human's error categories for the photo errors of majority votes.

The human records *why* photos were misclassified in a review file they own (default
``reviews/photo_errors.csv``; CLAUDE.md section 10). One file covers several votes, so a
photo that two models get wrong has one category. This module only reads that file and the
votes; it never writes to the file, takes no label from it, and changes no label.

Review file columns:

- ``image_id``: as in ``votes_photos.csv``;
- ``error_category``: empty, or one of
  :data:`aliciadata_vision.evaluation.majority_vote.ERROR_CATEGORIES`;
- ``notes``: free text (not analysed);
- optional ``outcome_<experiment>`` columns: the outcomes the reviewer saw. If present they
  must match the current votes, so a review made against other votes is not silently reused.

Outcomes always come from the votes (folder label against vote), never from the file.
Errors with no category are counted as ``(none recorded)``.

Tables (pure functions; :mod:`aliciadata_vision.evaluation.blog_figures` writes them):

- :func:`category_counts`: per experiment, outcome (FP, FN), and category;
- :func:`change_counts`: for two experiments, per category, the photos wrong in both, wrong
  only in the first (fixed by the second), and wrong only in the second (new).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from aliciadata_vision.evaluation.learning_curves import SERIES_COLORS, TEXT_SECONDARY
from aliciadata_vision.evaluation.majority_vote import (
    ERROR_CATEGORIES,
    UNREVIEWED,
    check_review,
)

ERRORS: tuple[str, ...] = ("FP", "FN")
OUTCOME_PREFIX = "outcome_"
CHANGE_STATUSES: tuple[str, ...] = ("wrong in both", "fixed", "new")
# Display order of the categories: the human's list, then photos with no category.
CATEGORY_ORDER: tuple[str, ...] = (*ERROR_CATEGORIES, UNREVIEWED)


def read_review(path: Path) -> pd.DataFrame:
    """Read the review file as text (IDs and categories are never parsed as numbers).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; it is the human's review file")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_review_against(review: pd.DataFrame, votes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Validate the review against every vote it is tabulated with.

    Args:
        review: The review file.
        votes: Experiment name -> its ``votes_photos`` table.

    Returns:
        The review with ``error_category`` normalised (see
        :func:`aliciadata_vision.evaluation.majority_vote.check_review`).

    Raises:
        ValueError: On a malformed review (missing columns, duplicates, unknown photos or
            categories), or if an ``outcome_<experiment>`` column disagrees with the votes.
    """
    if not votes:
        raise ValueError("no votes to check the review against")
    checked = review
    for experiment, table in votes.items():
        checked = check_review(review, table)
        column = OUTCOME_PREFIX + experiment
        if column not in review.columns:
            continue
        current = table.set_index(table["image_id"].astype(str))["outcome"].astype(str)
        recorded = checked.set_index("image_id")[column].astype(str).str.strip()
        stale = sorted(i for i in recorded.index if recorded[i] != current.get(i))
        if stale:
            raise ValueError(
                f"{column} differs from the current vote for {len(stale)} photo(s), e.g. "
                f"{stale[:3]}: the review was made against other votes"
            )
    return checked


def _categories(review: pd.DataFrame, image_ids: pd.Series[Any]) -> pd.Series[Any]:
    """Category per photo (``(none recorded)`` if absent or empty), aligned to ``image_ids``."""
    lookup = review.set_index("image_id")["error_category"]
    values = image_ids.astype(str).map(lookup).fillna("").replace("", UNREVIEWED)
    return values.astype(str)


def _ordered(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    keys = frame["error_category"].map(rank)
    return (
        frame.assign(_rank=keys)
        .sort_values([*columns, "_rank"], kind="stable")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def category_counts(review: pd.DataFrame, votes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Errors per experiment, outcome, and category.

    Returns:
        Columns ``experiment``, ``outcome`` (FP or FN), ``error_category``, ``n``. Each
        experiment's counts add up to its number of photo errors; categories with no photos
        are left out.
    """
    review = check_review_against(review, votes)
    rows: list[pd.DataFrame] = []
    for experiment, table in votes.items():
        errors = table[table["outcome"].isin(ERRORS)]
        frame = pd.DataFrame(
            {
                "experiment": experiment,
                "outcome": errors["outcome"].astype(str).to_numpy(),
                "error_category": _categories(review, errors["image_id"]).to_numpy(),
            }
        )
        rows.append(frame)
    counts = (
        pd.concat(rows, ignore_index=True)
        .value_counts(["experiment", "outcome", "error_category"])
        .rename("n")
        .reset_index()
    )
    order = {name: i for i, name in enumerate(votes)}
    counts["_experiment"] = counts["experiment"].map(order)
    counts["_outcome"] = counts["outcome"].map({o: i for i, o in enumerate(ERRORS)})
    counts = _ordered(counts, ["_experiment", "_outcome"])
    return counts.drop(columns=["_experiment", "_outcome"])


def change_counts(
    review: pd.DataFrame, before: tuple[str, pd.DataFrame], after: tuple[str, pd.DataFrame]
) -> pd.DataFrame:
    """Which errors the second experiment fixed, kept, or added, per category.

    Args:
        review: The review file.
        before: ``(experiment, votes_photos)`` of the reference (e.g. degradation off).
        after: ``(experiment, votes_photos)`` of the comparison (e.g. degradation on).

    Returns:
        Columns ``error_category`` and one count column per status of
        :data:`CHANGE_STATUSES` (``wrong in both``, ``fixed``: wrong only before, ``new``:
        wrong only after), plus ``total``. One row per category with at least one photo.

    Raises:
        ValueError: If the two votes did not score the same photos.
    """
    (name_a, votes_a), (name_b, votes_b) = before, after
    review = check_review_against(review, {name_a: votes_a, name_b: votes_b})
    a = votes_a.set_index(votes_a["image_id"].astype(str))["outcome"].astype(str)
    b = votes_b.set_index(votes_b["image_id"].astype(str))["outcome"].astype(str)
    if set(a.index) != set(b.index):
        raise ValueError(f"{name_a} and {name_b} scored different photos")
    b = b.reindex(a.index)
    wrong_a, wrong_b = a.isin(ERRORS), b.isin(ERRORS)
    status = pd.Series(
        np.select(
            [wrong_a & wrong_b, wrong_a & ~wrong_b, ~wrong_a & wrong_b],
            list(CHANGE_STATUSES),
            default="",
        ),
        index=a.index,
    )
    status = status[status != ""]
    frame = pd.DataFrame(
        {
            "error_category": _categories(review, pd.Series(status.index)).to_numpy(),
            "status": status.to_numpy(),
        }
    )
    table = (
        pd.crosstab(frame["error_category"], frame["status"])
        .reindex(columns=list(CHANGE_STATUSES), fill_value=0)
        .reset_index()
    )
    table.columns.name = None
    table["total"] = table[list(CHANGE_STATUSES)].sum(axis=1)
    return _ordered(table, [])


def counts_figure(counts: pd.DataFrame, labels: dict[str, str]) -> Figure:
    """Photo errors per category: one panel per outcome (FP, FN), one bar per experiment."""
    present = set(counts["error_category"])
    categories = [c for c in CATEGORY_ORDER if c in present]
    figure = Figure(figsize=(10, 0.42 * len(categories) + 1.6), layout="constrained")
    axes = figure.subplots(1, len(ERRORS), sharey=True)
    n = len(labels)
    height = 0.8 / n
    y = np.arange(len(categories), dtype=np.float64)
    for axis, outcome in zip(axes, ERRORS, strict=True):
        top = 0
        for k, (experiment, label) in enumerate(labels.items()):
            rows = counts[(counts["experiment"] == experiment) & (counts["outcome"] == outcome)]
            by_category = dict(zip(rows["error_category"], rows["n"], strict=True))
            values = np.array([int(by_category.get(c, 0)) for c in categories])
            top = max(top, int(values.max(initial=0)))
            offset = (k - (n - 1) / 2) * height
            bars = axis.barh(
                y + offset,
                values,
                height=height * 0.92,
                color=SERIES_COLORS[k % len(SERIES_COLORS)],
                label=f"{label} ({int(values.sum())})",
            )
            # No "0" labels: an empty row already says that no photo is in the category.
            axis.bar_label(
                bars,
                [str(v) if v else "" for v in values],
                fontsize=6,
                color=TEXT_SECONDARY,
                padding=2,
            )
        axis.set_yticks(y, [c.replace("_", " ") for c in categories], fontsize=8)
        axis.set_xlim(0, max(top, 1) * 1.15)
        axis.set_title(
            "False positives (no ring, called ring)"
            if outcome == "FP"
            else "False negatives (ring, called no ring)",
            fontsize=10,
        )
        axis.set_xlabel("Photos")
        axis.legend(fontsize=7, frameon=False, loc="upper right")
        axis.grid(True, axis="x", color="#e6e6e6", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].invert_yaxis()
    return figure


def markdown_table(frame: pd.DataFrame) -> list[str]:
    """A DataFrame as Markdown table lines (no index)."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return [header, rule, *body]
