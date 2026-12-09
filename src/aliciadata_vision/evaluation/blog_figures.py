"""Figures for the "Methods and Results" blog post, written to ``figures_and_tables/``.

This module trains and scores nothing. It reads results that already exist under
``output/`` (written by the evaluation, majority-vote, learning-curve, attribution, and
robustness stages) and a few synthetic renders under ``data/``, and draws the figures the
post uses. Every number in a figure comes from those files; the manifest it writes,
``FIGURES.md``, lists each figure's source files.

**No figure shows a textbook photograph.** Whether to publish photos (copyright) is the
human's decision; photo results appear only as numbers (accuracies, confusion counts,
Grad-CAM scores).

Figures (file names in ``figures_and_tables/``):

0. ``fig00_benzene_notation.png``: benzene drawn in the two notations the renders use
   (Kekulé and a circle inside the hexagon), with the renderer's default settings and no
   randomization, for readers who are not chemists.
1. ``fig01_synthetic_examples.png``: training renders per class and aromatic depiction
   style, drawn at random with the config's seed (not hand-picked).
2. ``fig02_degradation_examples.png``: one render per class and style, clean and after
   independent draws of the stage F1 training degradation (computed here on the CPU).
3. ``fig03_photo_gap.png``: balanced accuracy on the synthetic test split and on the photos,
   for the baselines and the CNNs trained on the full training set.
4. ``fig04_photo_confusion.png``: photo confusion matrices of the 5-seed majority votes.
5. ``fig05_learning_curves.png``: balanced accuracy against training-set size (stage F4).
6. ``fig06_gradcam_scores.png``: Grad-CAM localization scores on synthetic test positives,
   and the photo edge mass by vote outcome (stage F3).
7. ``fig07_gradcam_examples_<experiment>.png``: copies of the attribution stage's synthetic
   contact sheets (test positives only, never the photo sheets).
8. ``fig08_robustness_curves.png``: balanced accuracy against corruption severity (F2).
9. ``fig09_robustness_vs_photos.png``: robustness to unseen corruptions against photo
   balanced accuracy, one point per experiment (exploratory; few points).
10. ``fig10_error_categories.png`` and ``ERROR_REVIEW.md``: the photo errors of the majority
    votes by the human's error category (:mod:`aliciadata_vision.evaluation.error_review`),
    only if a review file is configured. The review file is read, never written.

Usage::

    uv run python -m aliciadata_vision.evaluation.blog_figures --config configs/figures/blog.yaml

Existing figures are not replaced unless ``--overwrite`` is given.
"""

from __future__ import annotations

import argparse
import io
import logging
import math
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from aliciadata_vision.data.config import AromaticStyle, RenderConfig, load_data_config
from aliciadata_vision.data.datasets import load_image_metadata
from aliciadata_vision.data.depiction import RenderParams, render_molecule
from aliciadata_vision.data.molecules import compile_query
from aliciadata_vision.data.preprocess import Preprocessor, load_preprocess_config
from aliciadata_vision.data.render_molecules import resolve_fonts
from aliciadata_vision.evaluation.attribution import OUTPUT_SUBDIR as ATTRIBUTION_SUBDIR
from aliciadata_vision.evaluation.attribution import SHEETS_SUBDIR
from aliciadata_vision.evaluation.error_review import (
    category_counts,
    change_counts,
    counts_figure,
    markdown_table,
    read_review,
)
from aliciadata_vision.evaluation.evaluate import OUTPUT_SUBDIR as EVALUATION_SUBDIR
from aliciadata_vision.evaluation.learning_curves import OUTPUT_SUBDIR as CURVES_SUBDIR
from aliciadata_vision.evaluation.learning_curves import (
    SERIES_COLORS,
    SERIES_MARKERS,
    TEXT_SECONDARY,
)
from aliciadata_vision.evaluation.majority_vote import UNREVIEWED, VOTE_SUBDIR
from aliciadata_vision.evaluation.robustness import OUTPUT_SUBDIR as ROBUSTNESS_SUBDIR
from aliciadata_vision.training.config import resolve_config_path
from aliciadata_vision.training.degradation import Degrader, load_degradation_config
from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.seed import make_rng, seed_everything

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

TEST = "test"
PHOTOS = "photos"
ALL = "all"
MANIFEST_FILE = "FIGURES.md"
CLASS_NAMES: dict[int, str] = {1: "Benzene ring", 0: "No benzene ring"}
STYLE_NAMES: dict[str, str] = {"kekule": "Kekulé", "circle": "aromatic circle"}
STYLE_COLUMN = "aromatic_style"
DATASET_LABELS: dict[str, str] = {TEST: "Synthetic test", PHOTOS: "Textbook photos"}
GRID_COLOR = "#e6e6e6"
CHANCE = 0.5
# One hue for the confusion matrices (sequential use of categorical slot 1).
CONFUSION_CMAP = "Blues"


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


class BlogFiguresConfig(BaseModel):
    """Which outputs to draw, and how to label them (``configs/figures/*.yaml``).

    Every mapping is ``output name -> label shown in the figure``; figures draw the entries
    in the order given.

    Attributes:
        name: Name of this figure set (recorded in the manifest).
        out_dir: Folder for the figures; a relative path is relative to the project root.
        dpi: Resolution of the PNG files.
        seed: Seed of the random example selection and of the degradation draws.
        data_config: Data config of the rendered synthetic dataset.
        preprocess_config: Shared preprocessing (the degradation works on its output).
        degradation_config: Stage F1 degradation shown in figure 2.
        examples_per_cell: Synthetic examples per class and depiction style (figure 1).
        degraded_draws: Independent degradation draws per example (figure 2).
        baseline_evaluation: Evaluation folder of the classical baselines.
        baselines: Baseline models (``model`` column of its ``metrics.csv``).
        cnn_experiments: CNN experiments with a ``seed_summary.csv``.
        vote_experiments: Experiments with a majority vote (``vote/metrics.csv``).
        learning_curve: Folder under ``output/learning_curves/``.
        learning_curve_regimes: Regimes of the learning curve to draw.
        attribution: Folder under ``output/attribution/``.
        attribution_experiments: Experiments of the attribution stage.
        robustness: Folder under ``output/robustness/``.
        robustness_experiments: Experiments whose corruption curves figure 8 draws.
        review_file: The human's error-review file (relative to the project root), read
            only; None skips the error review (figure 10 and ``ERROR_REVIEW.md``).
        review_experiments: Votes whose photo errors are tabulated. With exactly two, the
            first is the reference for the fixed / kept / new table.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    out_dir: Path = Path("figures_and_tables")
    dpi: int = Field(default=200, ge=50, le=600)
    seed: int = 0
    data_config: Path
    preprocess_config: Path
    degradation_config: Path
    examples_per_cell: int = Field(default=2, ge=1, le=6)
    degraded_draws: int = Field(default=3, ge=1, le=6)
    baseline_evaluation: str = Field(min_length=1)
    baselines: dict[str, str]
    cnn_experiments: dict[str, str]
    vote_experiments: dict[str, str]
    learning_curve: str = Field(min_length=1)
    learning_curve_regimes: dict[str, str]
    attribution: str = Field(min_length=1)
    attribution_experiments: dict[str, str]
    robustness: str = Field(min_length=1)
    robustness_experiments: dict[str, str]
    review_file: Path | None = None
    review_experiments: dict[str, str] = Field(default_factory=dict)

    @field_validator(
        "baselines",
        "cnn_experiments",
        "vote_experiments",
        "learning_curve_regimes",
        "attribution_experiments",
        "robustness_experiments",
    )
    @classmethod
    def _not_empty(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("must list at least one entry")
        return value


def load_blog_figures_config(path: Path | str) -> BlogFiguresConfig:
    """Read and validate a blog-figures config YAML."""
    return load_yaml_config(path, BlogFiguresConfig)


# ---------------------------------------------------------------------------------------
# Reading outputs
# ---------------------------------------------------------------------------------------


def read_csv(path: Path) -> pd.DataFrame:
    """Read an output table, with a hint about which stage writes it if it is missing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run the stage that writes it first "
            "(docs/INSTALLATION_AND_EXECUTION.md)."
        )
    return pd.read_csv(path)


def one_row(frame: pd.DataFrame, what: str, **conditions: Any) -> pd.Series[Any]:
    """The single row of ``frame`` matching every ``column=value`` condition.

    Raises:
        ValueError: If no row or more than one row matches.
    """
    mask = np.ones(len(frame), dtype=bool)
    for column, value in conditions.items():
        if column not in frame.columns:
            raise ValueError(f"{what}: no column {column!r}")
        mask &= (frame[column].astype(str) == str(value)).to_numpy()
    rows = frame[mask]
    if len(rows) != 1:
        raise ValueError(f"{what}: expected one row with {conditions}, found {len(rows)}")
    return rows.iloc[0]


# ---------------------------------------------------------------------------------------
# Shared styling
# ---------------------------------------------------------------------------------------


def style_axis(axis: Axes, *, grid_axis: Literal["both", "x", "y"] = "both") -> None:
    """Light grid, muted ticks, no top or right spine."""
    axis.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def color(k: int) -> str:
    """Categorical color ``k`` of the shared palette."""
    return SERIES_COLORS[k % len(SERIES_COLORS)]


def slug(text: str) -> str:
    """A file-name-safe version of ``text``."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# ---------------------------------------------------------------------------------------
# Figure 0: benzene in both notations
# ---------------------------------------------------------------------------------------

BENZENE_SMILES = "c1ccccc1"
NOTATION_TITLES: dict[AromaticStyle, str] = {
    "kekule": "Kekulé structure\n(alternating double bonds)",
    "circle": "Aromatic circle\n(circle inside the hexagon)",
}


def default_params(render: RenderConfig, style: AromaticStyle) -> RenderParams:
    """Rendering parameters with every randomization family off: ``render.defaults``.

    The defaults are close to the ACS Document 1996 style (docs/SYSTEM_ARCHITECTURE.md,
    section 6): no rotation or mirror image, standard line width and bond spacing.
    """
    d = render.defaults
    return RenderParams(
        aromatic_style=style,
        depictor=d.depictor,
        rotation_deg=d.rotation_deg,
        mirror=d.mirror,
        line_width_fraction=d.line_width_fraction,
        bond_offset_fraction=d.bond_offset_fraction,
        font_index=d.font_index,
        font_size_fraction=d.font_size_fraction,
        explicit_methyl=d.explicit_methyl,
        explicit_carbons=d.explicit_carbons,
        comic=d.comic,
        padding=d.padding,
        circle_radius_fraction=d.circle_radius_fraction,
    )


def notation_images(
    render: RenderConfig, font_path: Path, smarts: str, smiles: str = BENZENE_SMILES
) -> list[tuple[npt.NDArray[np.uint8], str]]:
    """Render ``smiles`` once per notation with the default (non-random) settings.

    Returns:
        ``(image (H, W) uint8, title)`` per style in :data:`NOTATION_TITLES` order.
    """
    query = compile_query(smarts)
    tiles: list[tuple[npt.NDArray[np.uint8], str]] = []
    for style, title in NOTATION_TITLES.items():
        rendered = render_molecule(
            smiles,
            default_params(render, style),
            render=render,
            font_path=font_path,
            query=query,
        )
        with Image.open(io.BytesIO(rendered.png)) as image:
            tiles.append((np.asarray(image.convert("L"), dtype=np.uint8), title))
    return tiles


def notation_figure(tiles: Sequence[tuple[npt.NDArray[np.uint8], str]]) -> Figure:
    """Figure 0: the same molecule in each notation, side by side."""
    figure = image_grid([list(tiles)], tile_inches=2.2)
    for axis in figure.axes:
        axis.title.set_fontsize(9)
    return figure


# ---------------------------------------------------------------------------------------
# Figures 1 and 2: synthetic examples and degradation
# ---------------------------------------------------------------------------------------


def select_examples(metadata: pd.DataFrame, per_cell: int, seed: int) -> pd.DataFrame:
    """Draw ``per_cell`` training images per class and depiction style, at random.

    The rule (random, seeded, training split only) is documented so the examples are not
    hand-picked (CLAUDE.md, section 8). Rows come back ordered by class (positive first),
    then style, then draw.

    Raises:
        ValueError: If the style column is missing or a cell has too few images.
    """
    if STYLE_COLUMN not in metadata.columns:
        raise ValueError(f"the image metadata has no {STYLE_COLUMN!r} column")
    train = metadata[metadata["split"] == "train"]
    rng = make_rng(seed)
    chosen: list[pd.DataFrame] = []
    for label in CLASS_NAMES:
        for style in STYLE_NAMES:
            cell = train[(train["label"] == label) & (train[STYLE_COLUMN] == style)]
            if len(cell) < per_cell:
                raise ValueError(f"only {len(cell)} training images for class {label}, {style}")
            picks = rng.choice(len(cell), size=per_cell, replace=False)
            chosen.append(cell.iloc[np.sort(picks)])
    return pd.concat(chosen, ignore_index=True)


def example_title(row: pd.Series[Any]) -> str:
    """Two-line tile title: class and style, then the molecule's ChEBI ID."""
    return (
        f"{CLASS_NAMES[int(row['label'])]}\n{STYLE_NAMES[str(row[STYLE_COLUMN])]}, "
        f"{row['source_id']}"
    )


def image_grid(
    tiles: Sequence[Sequence[tuple[npt.NDArray[Any], str]]], *, tile_inches: float = 1.9
) -> Figure:
    """A grid of grayscale images; ``tiles[r][c]`` is ``(image (H, W), title)``."""
    n_rows, n_cols = len(tiles), max(len(r) for r in tiles)
    figure = Figure(
        figsize=(tile_inches * n_cols, (tile_inches + 0.45) * n_rows), layout="constrained"
    )
    axes = figure.subplots(n_rows, n_cols, squeeze=False)
    for r in range(n_rows):
        for c in range(n_cols):
            axis = axes[r][c]
            axis.set_axis_off()
            if c < len(tiles[r]):
                image, title = tiles[r][c]
                axis.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
                axis.set_title(title, fontsize=7, color=TEXT_SECONDARY)
    return figure


def examples_figure(examples: pd.DataFrame, folder: Path) -> Figure:
    """Figure 1: rows are classes, columns are styles x draws (renders as stored)."""
    per_row = len(examples) // len(CLASS_NAMES)
    tiles: list[list[tuple[npt.NDArray[Any], str]]] = []
    for r in range(len(CLASS_NAMES)):
        row_tiles: list[tuple[npt.NDArray[Any], str]] = []
        for _, row in examples.iloc[r * per_row : (r + 1) * per_row].iterrows():
            image = load_gray(folder / str(row["file_path"]))
            row_tiles.append((image, example_title(row)))
        tiles.append(row_tiles)
    return image_grid(tiles)


def load_gray(path: Path) -> npt.NDArray[np.uint8]:
    """An image file as a grayscale uint8 array ``(H, W)``."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def degrade_examples(
    images: npt.NDArray[np.uint8], degrader: Callable[[torch.Tensor], torch.Tensor], draws: int
) -> list[npt.NDArray[np.uint8]]:
    """Independent degradation draws of a batch.

    Args:
        images: ``(B, H, W)`` uint8 preprocessed images (0 = ink, 255 = paper).
        degrader: Maps ``(B, 1, H, W)`` float in [0, 1] to the same shape and range.
        draws: Number of independent draws.

    Returns:
        ``draws`` arrays ``(B, H, W)`` uint8.
    """
    batch = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)
    out: list[npt.NDArray[np.uint8]] = []
    for _ in range(draws):
        degraded = degrader(batch).squeeze(1).cpu().numpy()
        out.append(np.round(degraded * 255.0).clip(0, 255).astype(np.uint8))
    return out


def degradation_figure(
    clean: npt.NDArray[np.uint8], degraded: Sequence[npt.NDArray[np.uint8]], titles: Sequence[str]
) -> Figure:
    """Figure 2: one row per image; the clean input, then each degradation draw."""
    tiles: list[list[tuple[npt.NDArray[Any], str]]] = []
    for b, title in enumerate(titles):
        row: list[tuple[npt.NDArray[Any], str]] = [(clean[b], f"{title}\nclean input")]
        row += [(draws[b], f"degraded, draw {d + 1}") for d, draws in enumerate(degraded)]
        tiles.append(row)
    return image_grid(tiles, tile_inches=1.7)


# ---------------------------------------------------------------------------------------
# Figure 3: synthetic-to-real gap
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bar:
    """One bar of figure 3: a value with the lower and upper ends of its error bar."""

    label: str
    dataset: str
    value: float
    low: float
    high: float


def baseline_bars(metrics: pd.DataFrame, models: dict[str, str]) -> list[Bar]:
    """Bars of single fitted baselines: balanced accuracy with its bootstrap 95% CI."""
    bars = []
    for model, label in models.items():
        for dataset in (TEST, PHOTOS):
            row = one_row(metrics, f"baseline {model}", model=model, dataset=dataset, slice=ALL)
            value = float(row["balanced_accuracy"])
            low, high = row.get("balanced_accuracy_ci_low"), row.get("balanced_accuracy_ci_high")
            if low is None or high is None or pd.isna(low) or pd.isna(high):
                low = high = value
            bars.append(Bar(label, dataset, value, float(low), float(high)))
    return bars


def seed_bars(summary: pd.DataFrame, label: str) -> list[Bar]:
    """Bars of a multi-seed experiment: seed-mean balanced accuracy, +/- one seed SD."""
    bars = []
    for dataset in (TEST, PHOTOS):
        row = one_row(summary, label, dataset=dataset, slice=ALL)
        mean, sd = float(row["balanced_accuracy_mean"]), float(row["balanced_accuracy_sd"])
        bars.append(Bar(label, dataset, mean, mean - sd, mean + sd))
    return bars


def gap_figure(bars: Sequence[Bar]) -> Figure:
    """Figure 3: paired horizontal bars per model, test and photos, with error bars."""
    labels = list(dict.fromkeys(b.label for b in bars))
    figure = Figure(figsize=(7.5, 0.55 * len(labels) + 1.4), layout="constrained")
    axis = figure.subplots()
    height = 0.38
    y = np.arange(len(labels), dtype=np.float64)
    for k, dataset in enumerate((TEST, PHOTOS)):
        rows = {b.label: b for b in bars if b.dataset == dataset}
        values = np.array([rows[label].value for label in labels])
        errors = np.array(
            [
                [rows[label].value - rows[label].low for label in labels],
                [rows[label].high - rows[label].value for label in labels],
            ]
        )
        offset = (k - 0.5) * height
        axis.barh(
            y + offset,
            values,
            height=height * 0.92,
            color=color(k),
            label=DATASET_LABELS[dataset],
            xerr=errors,
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 0.8, "capsize": 2},
        )
    axis.axvline(CHANCE, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
    axis.set_yticks(y, labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Balanced accuracy (dashed line: chance)")
    axis.legend(fontsize=8, frameon=False, loc="upper right")
    axis.set_title(
        "Baselines: single model, bootstrap 95% CI. CNNs: mean of 5 seeds, +/- 1 SD.",
        fontsize=7,
        color=TEXT_SECONDARY,
        loc="left",
    )
    style_axis(axis, grid_axis="x")
    return figure


# ---------------------------------------------------------------------------------------
# Figure 4: photo confusion matrices
# ---------------------------------------------------------------------------------------


def confusion_counts(metrics: pd.DataFrame, what: str) -> npt.NDArray[np.int64]:
    """``[[TN, FP], [FN, TP]]`` of the photo row of a vote's ``metrics.csv``."""
    row = one_row(metrics, what, dataset=PHOTOS)
    return np.array(
        [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]], dtype=np.int64
    )


def confusion_figure(matrices: dict[str, npt.NDArray[np.int64]]) -> Figure:
    """Figure 4: one confusion matrix per experiment; shading is the share of each row."""
    n = len(matrices)
    figure = Figure(figsize=(2.3 * n + 0.6, 2.9), layout="constrained")
    axes = figure.subplots(1, n, squeeze=False)[0]
    ticks = ["No ring", "Ring"]
    for axis, (label, counts) in zip(axes, matrices.items(), strict=True):
        totals = counts.sum(axis=1, keepdims=True)
        shares = np.divide(counts, np.maximum(totals, 1))
        axis.imshow(shares, cmap=CONFUSION_CMAP, vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                axis.text(
                    j,
                    i,
                    str(counts[i, j]),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if shares[i, j] > 0.6 else "#1a1a1a",
                )
        axis.set_xticks([0, 1], ticks, fontsize=8)
        axis.set_yticks([0, 1], ticks, fontsize=8)
        axis.set_xlabel("Predicted (vote)", fontsize=8)
        axis.set_title(label, fontsize=9)
        axis.tick_params(colors=TEXT_SECONDARY, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Folder label", fontsize=8)
    return figure


# ---------------------------------------------------------------------------------------
# Figure 5: learning curves
# ---------------------------------------------------------------------------------------


def learning_curve_figure(points: pd.DataFrame, regimes: dict[str, str]) -> Figure:
    """Figure 5: test and photo balanced accuracy against molecules per class (log x)."""
    figure = Figure(figsize=(10, 4.0), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for axis, dataset in zip(axes, (TEST, PHOTOS), strict=True):
        frame = points[points["dataset"] == dataset]
        sizes: set[int] = set()
        for k, (regime, label) in enumerate(regimes.items()):
            rows = frame[frame["regime"] == regime].sort_values("molecules_per_class")
            if rows.empty:
                raise ValueError(f"learning curve: no {dataset} points for regime {regime!r}")
            x = rows["molecules_per_class"].to_numpy(dtype=np.float64)
            sizes.update(int(v) for v in x)
            mean = rows["balanced_accuracy_mean"].to_numpy(dtype=np.float64)
            low = rows["balanced_accuracy_ci_low"].to_numpy(dtype=np.float64)
            high = rows["balanced_accuracy_ci_high"].to_numpy(dtype=np.float64)
            axis.fill_between(x, low, high, color=color(k), alpha=0.15, linewidth=0)
            axis.plot(
                x,
                mean,
                color=color(k),
                linewidth=2,
                marker=SERIES_MARKERS[k % len(SERIES_MARKERS)],
                markersize=5,
                label=label,
            )
        axis.axhline(CHANCE, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
        axis.set_xscale("log")
        ordered = sorted(sizes)
        axis.set_xticks(ordered, [f"{s:,}" for s in ordered])
        axis.minorticks_off()
        axis.set_title(DATASET_LABELS[dataset], fontsize=10)
        axis.set_xlabel("Training molecules per class")
        style_axis(axis)
    axes[0].set_ylabel("Balanced accuracy (mean of 5 seeds, 95% CI)")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    return figure


# ---------------------------------------------------------------------------------------
# Figure 6: Grad-CAM scores
# ---------------------------------------------------------------------------------------

GRADCAM_SCORES: dict[str, str] = {
    "ring_mass": "Ring mass",
    "pointing_hit": "Pointing game",
    "edge_mass": "Edge mass",
}
PHOTO_OUTCOMES: tuple[str, ...] = ("TP", "FN", "TN", "FP")


def gradcam_figure(
    synthetic: pd.DataFrame, photos: pd.DataFrame, experiments: dict[str, str]
) -> Figure:
    """Figure 6: synthetic localization scores (seed means, seeds as dots) and photo edge
    mass by vote outcome (with the border band's area: the edge mass of a uniform map)."""
    figure = Figure(figsize=(10, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2, width_ratios=(1.0, 1.1))
    n = len(experiments)
    width = 0.8 / n
    rng = make_rng(0)  # horizontal jitter of the seed dots only
    synthetic_all = synthetic[synthetic["slice"] == ALL]
    for k, (experiment, label) in enumerate(experiments.items()):
        rows = synthetic_all[synthetic_all["experiment"] == experiment]
        if rows.empty:
            raise ValueError(f"Grad-CAM: no synthetic scores for {experiment!r}")
        x = np.arange(len(GRADCAM_SCORES)) + (k - (n - 1) / 2) * width
        means = [float(rows[score].mean()) for score in GRADCAM_SCORES]
        left.bar(x, means, width=width * 0.92, color=color(k), label=label)
        for j, score in enumerate(GRADCAM_SCORES):
            seeds = rows[score].to_numpy(dtype=np.float64)
            jitter = rng.uniform(-0.15, 0.15, size=len(seeds)) * width
            left.scatter(np.full(len(seeds), x[j]) + jitter, seeds, s=8, color="#1a1a1a", zorder=3)
    ring_area = float(synthetic_all["ring_area"].mean())
    left.axhline(ring_area, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    left.set_xticks(range(len(GRADCAM_SCORES)), list(GRADCAM_SCORES.values()), fontsize=8)
    left.set_ylim(0.0, 1.0)
    left.set_ylabel("Score (bars: mean of seeds; dots: seeds)")
    left.set_title("Synthetic test positives (dotted: ring area)", fontsize=10)
    left.legend(fontsize=8, frameon=False, loc="upper right")
    style_axis(left, grid_axis="y")

    band_area: float | None = None
    for k, (experiment, label) in enumerate(experiments.items()):
        x = np.arange(len(PHOTO_OUTCOMES)) + (k - (n - 1) / 2) * width
        values: list[float] = []
        counts: list[int] = []
        for outcome in PHOTO_OUTCOMES:
            row = one_row(photos, "Grad-CAM photos", experiment=experiment, outcome=outcome)
            values.append(float(row["edge_mass_mean"]))
            counts.append(int(row["n"]))
            band_area = float(row["band_area"])
        bars = right.bar(x, values, width=width * 0.92, color=color(k), label=label)
        right.bar_label(bars, [f"n={c}" for c in counts], fontsize=6, color=TEXT_SECONDARY)
    if band_area is not None:
        right.axhline(band_area, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    right.set_xticks(range(len(PHOTO_OUTCOMES)), list(PHOTO_OUTCOMES), fontsize=8)
    right.set_ylim(0.0, 1.0)
    right.set_ylabel("Edge mass (mean over photos)")
    right.set_title("Photos by vote outcome (dotted: border-band area)", fontsize=10)
    style_axis(right, grid_axis="y")
    return figure


# ---------------------------------------------------------------------------------------
# Figures 8 and 9: robustness
# ---------------------------------------------------------------------------------------


# Appended to the panel title of a corruption kind that has a similar effect in the
# photo-like training degradation (the ``f1_overlap`` column of ``curves.csv``).
OVERLAP_MARK = " *"


def severity_text(value: float) -> str:
    """Compact severity label (``15``, ``0.05``)."""
    return f"{value:g}"


def robustness_figure(curves: pd.DataFrame, experiments: dict[str, str]) -> Figure:
    """Figure 8: one panel per corruption kind, balanced accuracy against severity.

    Severities are evenly spaced positions in the order of the robustness config (mildest
    first); dashed lines are each experiment's clean accuracy. Kinds marked
    :data:`OVERLAP_MARK` have a similar effect in the photo-like training degradation.
    """
    kinds = [str(k) for k in dict.fromkeys(curves["kind"]) if str(k) != "clean"]
    n_cols = 5
    n_rows = math.ceil(len(kinds) / n_cols)
    figure = Figure(figsize=(2.3 * n_cols, 2.1 * n_rows + 0.5), layout="constrained")
    axes = figure.subplots(n_rows, n_cols, sharey=True, squeeze=False).ravel()
    for axis, kind in zip(axes, kinds, strict=False):
        overlap = False
        ticks: list[str] = []
        for k, (experiment, label) in enumerate(experiments.items()):
            rows = curves[(curves["experiment"] == experiment) & (curves["kind"] == kind)]
            clean = curves[(curves["experiment"] == experiment) & (curves["kind"] == "clean")]
            if rows.empty or clean.empty:
                raise ValueError(f"robustness: no {kind!r} or clean rows for {experiment!r}")
            rows = rows.sort_values("condition")
            x = np.arange(len(rows), dtype=np.float64)
            axis.fill_between(
                x,
                rows["balanced_accuracy_ci_low"].to_numpy(dtype=np.float64),
                rows["balanced_accuracy_ci_high"].to_numpy(dtype=np.float64),
                color=color(k),
                alpha=0.15,
                linewidth=0,
            )
            axis.plot(
                x,
                rows["balanced_accuracy_mean"].to_numpy(dtype=np.float64),
                color=color(k),
                linewidth=1.6,
                marker=SERIES_MARKERS[k % len(SERIES_MARKERS)],
                markersize=3.5,
                label=label,
            )
            axis.axhline(
                float(clean["balanced_accuracy_mean"].iloc[0]),
                color=color(k),
                linewidth=0.8,
                linestyle="--",
            )
            if "f1_overlap" in rows.columns:
                overlap = overlap or bool(rows["f1_overlap"].astype(str).eq("True").any())
            ticks = [severity_text(float(v)) for v in rows["severity"]]
        axis.set_xticks(np.arange(len(ticks)), ticks, fontsize=7)
        if len(ticks) == 1:
            axis.set_xlim(-0.5, 0.5)
        axis.set_title(kind.replace("_", " ") + (OVERLAP_MARK if overlap else ""), fontsize=9)
        style_axis(axis)
    for axis in axes[len(kinds) :]:
        axis.set_axis_off()
    axes[0].set_ylim(0.4, 1.0)
    for r in range(n_rows):
        axes[r * n_cols].set_ylabel("Balanced accuracy", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    figure.suptitle(
        "Synthetic test split under test-time corruptions (5-seed mean, 95% CI; dashed: "
        f"clean;{OVERLAP_MARK}: similar effect in the training degradation)",
        fontsize=9,
        color=TEXT_SECONDARY,
    )
    return figure


def relation_figure(
    relation: pd.DataFrame, correlation: pd.DataFrame | None, labels: dict[str, str]
) -> Figure:
    """Figure 9: mean balanced accuracy under unseen corruptions against photo balanced
    accuracy, one point per experiment, with the Spearman correlation if recorded."""
    figure = Figure(figsize=(5.6, 4.2), layout="constrained")
    axis = figure.subplots()
    x = relation["mean_unseen"].to_numpy(dtype=np.float64)
    y = relation["photo_balanced_accuracy"].to_numpy(dtype=np.float64)
    axis.scatter(x, y, s=36, color=color(0), zorder=3)
    # Label placement: to the left of points in the right quarter (so long labels stay
    # inside the axes), and below a point whose left neighbour has nearly the same y.
    names = [str(n) for n in relation["experiment"]]
    span = max(float(np.ptp(x)), 1e-9) if len(x) else 1.0
    previous: int | None = None
    for i in np.argsort(x, kind="stable"):
        crowded = (
            previous is not None
            and abs(y[i] - y[previous]) < 0.04
            and x[i] - x[previous] < 0.3 * span
        )
        on_right = x[i] > float(x.min()) + 0.75 * span
        axis.annotate(
            labels.get(names[i], names[i]),
            (x[i], y[i]),
            xytext=(-6 if on_right else 6, -11 if crowded else 4),
            textcoords="offset points",
            ha="right" if on_right else "left",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
        previous = int(i)
    axis.axhline(CHANCE, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
    axis.set_xlabel("Synthetic test, mean over unseen corruptions (balanced accuracy)")
    axis.set_ylabel("Textbook photos (balanced accuracy)")
    title = "One point per experiment (exploratory)"
    if correlation is not None:
        rows = correlation[correlation["measure"] == "mean_unseen"]
        if not rows.empty:
            rho = float(rows["spearman_with_photo"].iloc[0])
            n = int(rows["n_experiments"].iloc[0])
            title += f"; Spearman {rho:.2f}, n = {n}"
    axis.set_title(title, fontsize=9)
    style_axis(axis)
    return figure


# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Written:
    """One file written to the figure folder, for the manifest."""

    file: str
    shows: str
    sources: tuple[str, ...]


def out_dir_path(config: BlogFiguresConfig) -> Path:
    """The figure folder: absolute as given, or relative to the project root."""
    return resolve_config_path(config.out_dir)


def _relative(path: Path, root: Path, prefix: str) -> str:
    try:
        return f"{prefix}/{path.relative_to(root).as_posix()}"
    except ValueError:
        return path.as_posix()


def _save(figure: Figure, path: Path, dpi: int, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use --overwrite")
    figure.savefig(path, dpi=dpi, facecolor="white")
    logger.info("Wrote %s", path)


def write_manifest(out_dir: Path, config: BlogFiguresConfig, written: Sequence[Written]) -> Path:
    """Write ``FIGURES.md``: each figure, what it shows, and the files it was drawn from."""
    lines = [
        "# Figures for the blog post",
        "",
        "Generated by `aliciadata_vision.evaluation.blog_figures` "
        f"(figure set `{config.name}`; usage in",
        "docs/INSTALLATION_AND_EXECUTION.md). Do not edit by hand: re-run the script. Every",
        "number comes from the source files listed; paths are relative to the repository root.",
        "No figure shows a textbook photograph.",
        "",
        "| File | Shows | Sources |",
        "|---|---|---|",
    ]
    for item in written:
        sources = "<br>".join(f"`{s}`" for s in item.sources)
        lines.append(f"| `{item.file}` | {item.shows} | {sources} |")
    path = out_dir / MANIFEST_FILE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", path)
    return path


def error_review_outputs(
    config: BlogFiguresConfig, output_dir: Path, out_dir: Path, overwrite: bool
) -> list[Written]:
    """Figure 10 and ``ERROR_REVIEW.md``: the human's error categories, tabulated.

    The review file is read only; outcomes come from the votes (CLAUDE.md section 10).
    """
    if config.review_file is None:
        raise ValueError("no review file configured")
    review_path = resolve_config_path(config.review_file)
    review = read_review(review_path)
    votes: dict[str, pd.DataFrame] = {}
    sources = [config.review_file.as_posix()]
    for experiment in config.review_experiments:
        path = output_dir / EVALUATION_SUBDIR / experiment / VOTE_SUBDIR / "votes_photos.csv"
        votes[experiment] = read_csv(path)
        sources.append(_relative(path, output_dir, "output"))
    counts = category_counts(review, votes)

    figure_name = "fig10_error_categories.png"
    figure = counts_figure(counts, config.review_experiments)
    _save(figure, out_dir / figure_name, config.dpi, overwrite)

    labels = config.review_experiments
    shown = counts.assign(experiment=counts["experiment"].map(labels))
    lines = [
        "# Error review: photo errors by category",
        "",
        f"Generated by `aliciadata_vision.evaluation.blog_figures` from `{sources[0]}` (the",
        "human's categories, read only) and the majority votes. Outcomes come from the votes;",
        f"errors with no category are counted as `{UNREVIEWED}`. Do not edit by hand.",
        "",
        "## Errors per experiment, outcome, and category",
        "",
        *markdown_table(shown),
    ]
    if len(votes) == 2:
        before, after = list(votes.items())
        change = change_counts(review, before, after)
        lines += [
            "",
            f"## {labels[before[0]]} vs {labels[after[0]]}",
            "",
            f"`fixed`: wrong only with {labels[before[0]]}; `new`: wrong only with "
            f"{labels[after[0]]}; `wrong in both`: wrong with both.",
            "",
            *markdown_table(change),
        ]
    table_path = out_dir / REVIEW_TABLE_FILE
    if table_path.exists() and not overwrite:
        raise FileExistsError(f"{table_path} exists; use --overwrite")
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", table_path)
    return [
        Written(
            figure_name,
            "Photo errors of the majority votes by the human's error category. The two "
            "panels have different x scales (false positives far outnumber false negatives).",
            tuple(sources),
        ),
        Written(
            REVIEW_TABLE_FILE,
            "The same counts as tables, with errors fixed, kept, and new.",
            tuple(sources),
        ),
    ]


FIGURE_KEYS: tuple[str, ...] = (
    "notation",
    "examples",
    "degradation",
    "gap",
    "confusion",
    "learning_curves",
    "gradcam",
    "gradcam_examples",
    "robustness",
    "relation",
    "error_review",
)
REVIEW_TABLE_FILE = "ERROR_REVIEW.md"


def run(
    config: BlogFiguresConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    only: Sequence[str] | None = None,
    overwrite: bool = False,
) -> list[Written]:
    """Draw the figures and write them, with the manifest, to the config's ``out_dir``.

    Args:
        config: The figure set.
        data_dir: The ``data/`` root (read only).
        output_dir: The ``output/`` root (read only).
        only: Figure keys (:data:`FIGURE_KEYS`) to draw; default all. The manifest is
            written only when all figures are drawn.
        overwrite: Replace existing figure files.

    Raises:
        FileExistsError: If a figure exists and ``overwrite`` is False.
        FileNotFoundError: If an output the figures need is missing.
        ValueError: On unknown figure keys or tables that do not match the config.
    """
    keys = list(FIGURE_KEYS if only is None else only)
    unknown = sorted(set(keys) - set(FIGURE_KEYS))
    if unknown:
        raise ValueError(f"unknown figures {unknown}; choose from {list(FIGURE_KEYS)}")
    out_dir = out_dir_path(config)
    out_dir.mkdir(parents=True, exist_ok=True)

    def out(path: Path) -> str:
        return _relative(path, output_dir, "output")

    def data(path: Path) -> str:
        return _relative(path, data_dir, "data")

    written: list[Written] = []
    evaluation = output_dir / EVALUATION_SUBDIR

    if "notation" in keys:
        data_config = load_data_config(resolve_config_path(config.data_config))
        render = data_config.render
        fonts = resolve_fonts(render, data_dir)
        tiles = notation_images(
            render, fonts[render.defaults.font_index].path, data_config.labeling.positive_smarts
        )
        name = "fig00_benzene_notation.png"
        _save(notation_figure(tiles), out_dir / name, config.dpi, overwrite)
        written.append(
            Written(
                name,
                "Benzene in Kekulé and aromatic-circle notation, drawn by the renderer with "
                "its default settings (no randomization).",
                (config.data_config.as_posix(),),
            )
        )

    if "examples" in keys or "degradation" in keys:
        data_config = load_data_config(resolve_config_path(config.data_config))
        folder = data_dir / "processed" / data_config.name
        metadata = load_image_metadata(folder)
        examples = select_examples(metadata, config.examples_per_cell, config.seed)
        source = data(folder / "image_metadata.csv")
        if "examples" in keys:
            name = "fig01_synthetic_examples.png"
            _save(examples_figure(examples, folder), out_dir / name, config.dpi, overwrite)
            written.append(
                Written(
                    name,
                    "Synthetic training renders per class and depiction style "
                    f"(random, seed {config.seed}).",
                    (source, f"{data(folder / 'images')}/"),
                )
            )
        if "degradation" in keys:
            first = examples.groupby(["label", STYLE_COLUMN], sort=False).head(1)
            preprocessor = Preprocessor(
                load_preprocess_config(resolve_config_path(config.preprocess_config))
            )
            clean = np.stack(
                [
                    np.asarray(preprocessor.prepare(folder / str(p))[0], dtype=np.uint8)
                    for p in first["file_path"]
                ]
            )
            seed_everything(config.seed)
            degrader = Degrader(
                load_degradation_config(resolve_config_path(config.degradation_config)),
                torch.device("cpu"),
                fonts=[data_dir / font.path for font in data_config.render.fonts],
                image_size=preprocessor.config.image_size,
                seed=config.seed,
            )
            degraded = degrade_examples(clean, degrader, config.degraded_draws)
            titles = [example_title(row) for _, row in first.iterrows()]
            name = "fig02_degradation_examples.png"
            figure = degradation_figure(clean, degraded, titles)
            _save(figure, out_dir / name, config.dpi, overwrite)
            written.append(
                Written(
                    name,
                    "Photo-like training degradation (stage F1): clean input and "
                    f"{config.degraded_draws} random draws (seed {config.seed}, CPU).",
                    (source, config.degradation_config.as_posix()),
                )
            )

    if "gap" in keys:
        baseline_path = evaluation / config.baseline_evaluation / "metrics.csv"
        bars = baseline_bars(read_csv(baseline_path), config.baselines)
        sources = [out(baseline_path)]
        for experiment, label in config.cnn_experiments.items():
            path = evaluation / experiment / "seed_summary.csv"
            bars += seed_bars(read_csv(path), label)
            sources.append(out(path))
        name = "fig03_photo_gap.png"
        _save(gap_figure(bars), out_dir / name, config.dpi, overwrite)
        written.append(
            Written(
                name,
                "Balanced accuracy on the synthetic test split and the photos (full data).",
                tuple(sources),
            )
        )

    if "confusion" in keys:
        matrices: dict[str, npt.NDArray[np.int64]] = {}
        sources = []
        for experiment, label in config.vote_experiments.items():
            path = evaluation / experiment / VOTE_SUBDIR / "metrics.csv"
            matrices[label] = confusion_counts(read_csv(path), f"vote {experiment}")
            sources.append(out(path))
        name = "fig04_photo_confusion.png"
        _save(confusion_figure(matrices), out_dir / name, config.dpi, overwrite)
        written.append(
            Written(
                name,
                "Photo confusion matrices of the 5-seed majority votes.",
                tuple(sources),
            )
        )

    if "learning_curves" in keys:
        path = output_dir / CURVES_SUBDIR / config.learning_curve / "points.csv"
        name = "fig05_learning_curves.png"
        figure = learning_curve_figure(read_csv(path), config.learning_curve_regimes)
        _save(figure, out_dir / name, config.dpi, overwrite)
        written.append(
            Written(
                name,
                "Learning curves (stage F4): balanced accuracy against training-set size.",
                (out(path),),
            )
        )

    attribution = output_dir / ATTRIBUTION_SUBDIR / config.attribution
    if "gradcam" in keys:
        synthetic_path = attribution / "summary.csv"
        photos_path = attribution / "summary_photos.csv"
        figure = gradcam_figure(
            read_csv(synthetic_path), read_csv(photos_path), config.attribution_experiments
        )
        name = "fig06_gradcam_scores.png"
        _save(figure, out_dir / name, config.dpi, overwrite)
        written.append(
            Written(
                name,
                "Grad-CAM scores (stage F3): synthetic localization, photo edge mass by outcome.",
                (out(synthetic_path), out(photos_path)),
            )
        )

    if "gradcam_examples" in keys:
        for experiment, label in config.attribution_experiments.items():
            sheet = attribution / SHEETS_SUBDIR / experiment / "test_positives_01.png"
            if not sheet.is_file():
                raise FileNotFoundError(f"{sheet} not found; run the attribution stage first")
            name = f"fig07_gradcam_examples_{slug(experiment)}.png"
            target = out_dir / name
            if target.exists() and not overwrite:
                raise FileExistsError(f"{target} exists; use --overwrite")
            shutil.copyfile(sheet, target)
            logger.info("Copied %s to %s", sheet, target)
            written.append(
                Written(
                    name,
                    f"Grad-CAM overlays on synthetic test positives, {label} (copy).",
                    (out(sheet),),
                )
            )

    robustness = output_dir / ROBUSTNESS_SUBDIR / config.robustness
    if "robustness" in keys:
        path = robustness / "curves.csv"
        name = "fig08_robustness_curves.png"
        figure = robustness_figure(read_csv(path), config.robustness_experiments)
        _save(figure, out_dir / name, config.dpi, overwrite)
        written.append(
            Written(
                name,
                "Balanced accuracy against corruption severity (stage F2).",
                (out(path),),
            )
        )

    if "relation" in keys:
        relation_path = robustness / "photo_relation.csv"
        correlation_path = robustness / "photo_correlation.csv"
        correlation = read_csv(correlation_path) if correlation_path.is_file() else None
        # Figure 3's labels win, so each experiment is named the same in both figures.
        labels = {**config.robustness_experiments, **config.cnn_experiments}
        name = "fig09_robustness_vs_photos.png"
        figure = relation_figure(read_csv(relation_path), correlation, labels)
        _save(figure, out_dir / name, config.dpi, overwrite)
        sources = [out(relation_path)]
        if correlation is not None:
            sources.append(out(correlation_path))
        written.append(
            Written(
                name,
                "Robustness to unseen corruptions against photo accuracy (exploratory).",
                tuple(sources),
            )
        )

    if "error_review" in keys:
        if config.review_file is None or not config.review_experiments:
            if only is not None:
                raise ValueError("error_review needs review_file and review_experiments")
            logger.info("No review file configured: error review skipped")
        else:
            written += error_review_outputs(config, output_dir, out_dir, overwrite)

    if only is None:
        write_manifest(out_dir, config, written)
    else:
        logger.info("Drew a subset of the figures; %s was not rewritten", MANIFEST_FILE)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Figures for the blog post.")
    parser.add_argument("--config", required=True, type=Path, help="Blog-figures config YAML.")
    parser.add_argument(
        "--only", nargs="+", choices=FIGURE_KEYS, help="Draw only these figures (default: all)."
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing figures.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_blog_figures_config(args.config)
    written = run(
        config,
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        only=args.only,
        overwrite=args.overwrite,
    )
    logger.info("%d figure(s) in %s", len(written), out_dir_path(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
