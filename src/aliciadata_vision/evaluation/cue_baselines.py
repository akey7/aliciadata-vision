"""Shortcut-cue baselines: how well do drawing properties alone predict the label?

Before any CNN is trained, this measures how much of the label could be predicted from
properties a model can see **without** recognizing a benzene ring: the number of atom
labels (heteroatoms), circles, aromatic rings of any kind, ink, and drawing scale. Each is a
potential shortcut (docs/SYSTEM_ARCHITECTURE.md, section 15). The results decide whether a
cue must be removed at sampling time (e.g. heteroatom matching) or only reported.

Reads ``data/processed/<config name>/image_metadata.csv`` (stage 4). Baselines are fitted on
the **train** split and scored on the **validation** split; the test split is never read.
For each image subset (all images, Kekule-style only, circle-style only) it reports:

- every cue feature alone, as the best single threshold (fitted on train);
- logistic regression and gradient boosting on sets of cues (:data:`FEATURE_SETS`): the
  cues that do not concern rings, two parts of them (heteroatoms with size; scale and ink),
  heteroatoms inside vs outside rings (each with size), and all shortcut cues together. No
  set combines two ring counts whose difference is the number of benzene rings
  (:data:`LEAKY_PAIRS`).

The heteroatom counts inside and outside rings are derived from the ``smiles`` column
(:func:`add_heteroatom_split`) and must add up to stage 1's ``n_heteroatoms``.

Scores are balanced accuracy (with a bootstrap 95% CI that resamples molecules, since the
renders of one molecule are not independent) and ROC-AUC. Columns that encode the label
itself (``n_benzene_rings``) are never used.

Writes ``output/cue_baselines/<config name>/cue_baselines.csv`` and ``cue_baselines.json``
(results, pre-declared primary result, provenance).

Usage::

    uv run python -m aliciadata_vision.evaluation.cue_baselines --config configs/data/default.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from rdkit import Chem
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import DataConfig, load_data_config
from aliciadata_vision.data.molecules import split_heteroatoms
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit
from aliciadata_vision.utils.seed import make_rng

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

METADATA_FILE = "image_metadata.csv"
RENDER_SUMMARY_FILE = "render_summary.json"
OUTPUT_SUBDIR = "cue_baselines"
OUTPUT_FILES: tuple[str, ...] = ("cue_baselines.csv", "cue_baselines.json")
FIT_SPLIT = "train"
EVAL_SPLIT = "val"

# Properties visible in a drawing without recognizing a benzene ring.
CUE_FEATURES: dict[str, str] = {
    "n_heteroatoms": "atom labels other than C (text density)",
    "n_ring_heteroatoms": "heteroatoms inside a ring (drawn on the ring, e.g. pyridine N)",
    "n_nonring_heteroatoms": "heteroatoms outside every ring (labels elsewhere)",
    "n_circles_drawn": "circles drawn (circle style only; 0 in Kekule style)",
    "has_aromatic_ring": "any aromatic ring (circle or alternating bonds)",
    "n_aromatic_rings": "aromatic rings of any kind",
    "n_heteroaromatic_rings": "aromatic rings containing a heteroatom",
    "ink_fraction": "fraction of dark pixels",
    "bond_length_px": "drawing scale",
    "line_width_px": "line width",
    "heavy_atoms": "molecule size (matched by sampling)",
    "num_rings": "ring count (matched by sampling)",
    "n_stereo_bonds_drawn": "wedge and hash bonds (0 in render version 2)",
}
# Cue features not written by stage 4: derived here from the SMILES column
# (:func:`add_heteroatom_split`).
DERIVED_FEATURES: tuple[str, ...] = ("n_ring_heteroatoms", "n_nonring_heteroatoms")
# Cues that say nothing about rings: what heteroatom matching would address.
NON_RING_CUES: tuple[str, ...] = (
    "n_heteroatoms",
    "ink_fraction",
    "bond_length_px",
    "line_width_px",
    "heavy_atoms",
    "num_rings",
    "n_stereo_bonds_drawn",
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    # Every cue that is not ring-specific (what heteroatom matching would address).
    "non_ring_cues": NON_RING_CUES,
    # Which part of non_ring_cues carries the signal: label density given size, or scale.
    "heteroatoms_and_size": ("n_heteroatoms", "heavy_atoms", "num_rings"),
    "scale_and_ink": ("ink_fraction", "bond_length_px", "line_width_px"),
    # Which heteroatoms carry the heteroatoms_and_size signal. Those in a ring are part of
    # what tells a heteroaromatic ring from benzene (a fair cue); those outside every ring
    # are label density elsewhere (a shortcut). Added after run 2 (2026-12-04).
    "ring_heteroatoms_and_size": ("n_ring_heteroatoms", "heavy_atoms", "num_rings"),
    "nonring_heteroatoms_and_size": ("n_nonring_heteroatoms", "heavy_atoms", "num_rings"),
    # All shortcut cues together, without a combination that reconstructs the label.
    "shortcut_cues": (*NON_RING_CUES, "has_aromatic_ring", "n_circles_drawn"),
}
# Columns derived from the label itself; never used as features.
LEAKY_COLUMNS: tuple[str, ...] = ("label", "n_benzene_rings")
# Pairs that reconstruct the label when combined: aromatic rings (or circles, one per
# aromatic ring in circle style) minus heteroaromatic rings = all-carbon aromatic rings,
# i.e. benzene rings. Each is a fair single cue; no model may see both. (Run 1 on chebi_v2,
# 2026-12-04, had an "all_cues" set with both and scored 1.0 for that reason.)
LEAKY_PAIRS: tuple[tuple[str, str], ...] = (
    ("n_aromatic_rings", "n_heteroaromatic_rings"),
    ("n_circles_drawn", "n_heteroaromatic_rings"),
)


def check_feature_sets(feature_sets: dict[str, tuple[str, ...]]) -> None:
    """Raise ``ValueError`` if a feature set uses a leaky column or a leaky pair."""
    for name, features in feature_sets.items():
        unknown = sorted(set(features) - set(CUE_FEATURES))
        if unknown:
            raise ValueError(f"feature set {name!r} uses non-cue columns {unknown}")
        for first, second in LEAKY_PAIRS:
            if first in features and second in features:
                raise ValueError(
                    f"feature set {name!r} combines {first} and {second}, which together "
                    "reconstruct the label"
                )


def add_heteroatom_split(metadata: pd.DataFrame) -> pd.DataFrame:
    """Add :data:`DERIVED_FEATURES` (heteroatoms in / outside rings) from ``smiles``.

    Columns already present are kept. Each unique SMILES is parsed once (unsanitized, as
    ring membership is topological). The two counts must add up to the ``n_heteroatoms``
    column written by stage 1, which checks that ``smiles`` is the molecule that was drawn.

    Returns:
        A copy of ``metadata`` with both columns.

    Raises:
        ValueError: If ``smiles`` or ``n_heteroatoms`` is missing, a SMILES cannot be
            parsed, or the counts disagree with ``n_heteroatoms``.
    """
    if all(name in metadata.columns for name in DERIVED_FEATURES):
        return metadata
    missing = sorted({"smiles", "n_heteroatoms"} - set(metadata.columns))
    if missing:
        raise ValueError(f"image metadata lacks columns {missing}; re-run stage 4")
    counts: dict[str, tuple[int, int]] = {}
    for smiles in metadata["smiles"].unique():
        mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
        if mol is None:
            raise ValueError(f"cannot parse SMILES {smiles!r}")
        counts[str(smiles)] = split_heteroatoms(mol)
    out = metadata.copy()
    keys = out["smiles"].astype(str)
    out["n_ring_heteroatoms"] = keys.map(lambda s: counts[s][0]).astype(np.int64)
    out["n_nonring_heteroatoms"] = keys.map(lambda s: counts[s][1]).astype(np.int64)
    total = out["n_ring_heteroatoms"] + out["n_nonring_heteroatoms"]
    mismatch = out.loc[total != out["n_heteroatoms"], "source_id"].unique()
    if len(mismatch):
        raise ValueError(
            f"{len(mismatch)} molecules' SMILES do not give their n_heteroatoms "
            f"(e.g. {list(mismatch[:5])})"
        )
    return out


REQUIRED_COLUMNS: tuple[str, ...] = (
    "source_id",
    "label",
    "split",
    "aromatic_style",
    *CUE_FEATURES,
)
# Pre-declared (2026-12-03) before any result was seen: the heteroatom-count threshold on
# all validation images decides whether heteroatom matching is adopted.
PRIMARY = {"subset": "all", "kind": "single_feature", "name": "n_heteroatoms"}

RESULT_COLUMNS: list[str] = [
    "subset",
    "kind",
    "name",
    "threshold",
    "positive_above",
    "n_fit",
    "n_eval",
    "balanced_accuracy",
    "ci_low",
    "ci_high",
    "roc_auc",
]


@dataclass(frozen=True)
class Threshold:
    """A one-feature classifier: predict positive when ``x > value`` (or ``x <= value``)."""

    value: float
    positive_above: bool

    def predict(self, x: FloatArray) -> IntArray:
        """Predicted labels (0/1) for feature values ``x``."""
        above = x > self.value
        return (above if self.positive_above else ~above).astype(np.int64)


def balanced_accuracy(
    y_true: IntArray, y_pred: IntArray, weights: FloatArray | None = None
) -> float:
    """Mean of per-class recall, optionally with row weights; NaN if a class is absent."""
    w = np.ones(len(y_true)) if weights is None else weights
    recalls = []
    for cls in (0, 1):
        total = w[y_true == cls].sum()
        if total == 0:
            return float("nan")
        recalls.append(w[(y_true == cls) & (y_pred == cls)].sum() / total)
    return float(np.mean(recalls))


def fit_threshold(x: FloatArray, y: IntArray) -> tuple[Threshold, float]:
    """Best single threshold on ``x`` for labels ``y`` by balanced accuracy.

    Every unique value is tried as a cut point, in both directions, in O(n log n). Ties go
    to the smallest cut point, then to ``positive_above``, so the result is deterministic.
    A constant feature gives balanced accuracy 0.5.

    Returns:
        The threshold and its balanced accuracy on ``(x, y)``.
    """
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("fit_threshold needs both classes")
    values, inverse = np.unique(x, return_inverse=True)
    pos_le = np.cumsum(np.bincount(inverse, weights=(y == 1), minlength=len(values)))
    neg_le = np.cumsum(np.bincount(inverse, weights=(y == 0), minlength=len(values)))
    # Positive when x > value: recall(1) = share of positives above, recall(0) = below.
    ba_above = ((n_pos - pos_le) / n_pos + neg_le / n_neg) / 2
    ba_below = 1.0 - ba_above
    best_above, best_below = int(np.argmax(ba_above)), int(np.argmax(ba_below))
    if ba_above[best_above] >= ba_below[best_below]:
        return Threshold(float(values[best_above]), True), float(ba_above[best_above])
    return Threshold(float(values[best_below]), False), float(ba_below[best_below])


def _auc(y: IntArray, score: FloatArray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def bootstrap_ci(
    groups: IntArray,
    metric: Callable[[FloatArray], float],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile 95% CI of ``metric`` over resampled groups (molecules).

    ``groups`` gives each row's group as an integer code ``0..n_groups-1``.

    Each replicate draws groups with replacement; a row's weight is how often its group was
    drawn, so all renders of one molecule move together. ``metric`` takes the row weights.
    Replicates that miss a class (metric NaN) are dropped.
    """
    if n_bootstrap == 0:
        return float("nan"), float("nan")
    rng = make_rng(seed)
    n_groups = int(groups.max()) + 1 if len(groups) else 0
    values = []
    for _ in range(n_bootstrap):
        counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        value = metric(counts[groups].astype(np.float64))
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _floats(values: pd.Series[Any] | pd.DataFrame) -> FloatArray:
    # np.asarray with an explicit dtype gives a precisely typed array (pandas' to_numpy
    # is typed with a generic dtype).
    return np.asarray(values, dtype=np.float64)


def _ints(values: pd.Series[Any]) -> IntArray:
    return np.asarray(values, dtype=np.int64)


def _features(frame: pd.DataFrame, names: Sequence[str]) -> FloatArray:
    return _floats(frame[list(names)])


@dataclass(frozen=True)
class _Scorer:
    """Scores predictions on one evaluation subset and formats a result row."""

    subset: str
    y: IntArray
    groups: IntArray
    n_fit: int
    n_bootstrap: int
    seed: int

    def row(
        self,
        kind: str,
        name: str,
        pred: IntArray,
        score: FloatArray,
        threshold: Threshold | None = None,
    ) -> dict[str, Any]:
        low, high = bootstrap_ci(
            self.groups,
            lambda w: balanced_accuracy(self.y, pred, w),
            n_bootstrap=self.n_bootstrap,
            seed=self.seed,
        )
        return {
            "subset": self.subset,
            "kind": kind,
            "name": name,
            "threshold": threshold.value if threshold else float("nan"),
            "positive_above": threshold.positive_above if threshold else None,
            "n_fit": self.n_fit,
            "n_eval": len(self.y),
            "balanced_accuracy": balanced_accuracy(self.y, pred),
            "ci_low": low,
            "ci_high": high,
            "roc_auc": _auc(self.y, score),
        }


def _models(seed: int) -> dict[str, Callable[[], Any]]:
    return {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=seed),
    }


def evaluate_cues(metadata: pd.DataFrame, *, seed: int, n_bootstrap: int) -> pd.DataFrame:
    """Fit every cue baseline on the train split and score it on the validation split.

    Args:
        metadata: Stage-4 image metadata (one row per image) with ``source_id``,
            ``label``, ``split``, ``aromatic_style``, and every cue feature.
        seed: Seed for the bootstrap and the gradient-boosting model.
        n_bootstrap: Bootstrap replicates for the confidence intervals (0 to skip).

    Returns:
        One row per (subset, baseline), columns :data:`RESULT_COLUMNS`.

    Raises:
        ValueError: If columns are missing or a split lacks one of the classes.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(metadata.columns))
    if missing:
        raise ValueError(
            f"image metadata lacks columns {missing}; re-run stage 4 (derived columns "
            f"{list(DERIVED_FEATURES)} come from add_heteroatom_split)"
        )
    check_feature_sets(FEATURE_SETS)

    fit_all = metadata[metadata["split"] == FIT_SPLIT]
    eval_all = metadata[metadata["split"] == EVAL_SPLIT]  # the test split is never used
    styles = sorted(str(style) for style in metadata["aromatic_style"].unique())
    subsets: dict[str, str | None] = {"all": None, **{style: style for style in styles}}
    rows: list[dict[str, Any]] = []
    for subset, style in subsets.items():
        fit = fit_all if style is None else fit_all[fit_all["aromatic_style"] == style]
        ev = eval_all if style is None else eval_all[eval_all["aromatic_style"] == style]
        y_fit = _ints(fit["label"])
        y_ev = _ints(ev["label"])
        if len(np.unique(y_fit)) < 2 or len(np.unique(y_ev)) < 2:
            raise ValueError(f"subset {subset!r} lacks a class in {FIT_SPLIT} or {EVAL_SPLIT}")
        scorer = _Scorer(
            subset=subset,
            y=y_ev,
            groups=pd.factorize(ev["source_id"])[0].astype(np.int64),
            n_fit=len(fit),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

        for feature in CUE_FEATURES:
            x_ev = _floats(ev[feature])
            threshold, _ = fit_threshold(_floats(fit[feature]), y_fit)
            score = x_ev if threshold.positive_above else -x_ev
            rows.append(
                scorer.row("single_feature", feature, threshold.predict(x_ev), score, threshold)
            )

        for set_name, names in FEATURE_SETS.items():
            for model_name, make_model in _models(seed).items():
                model = make_model().fit(_features(fit, names), y_fit)
                proba = np.asarray(model.predict_proba(_features(ev, names))[:, 1], np.float64)
                pred = (proba >= 0.5).astype(np.int64)
                rows.append(scorer.row("model", f"{model_name}:{set_name}", pred, proba))
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def primary_result(results: pd.DataFrame) -> dict[str, Any]:
    """The pre-declared primary result (:data:`PRIMARY`) as a JSON-ready dict."""
    match = results
    for column, value in PRIMARY.items():
        match = match[match[column] == value]
    if len(match) != 1:
        raise ValueError(f"expected one primary result row, found {len(match)}")
    row = match.iloc[0]
    return {
        **PRIMARY,
        "balanced_accuracy": float(row["balanced_accuracy"]),
        "ci95": [float(row["ci_low"]), float(row["ci_high"])],
        "roc_auc": float(row["roc_auc"]),
    }


def _read_render_version(folder: Path) -> str | None:
    path = folder / RENDER_SUMMARY_FILE
    if not path.is_file():
        return None
    version = json.loads(path.read_text(encoding="utf-8")).get("render_version")
    return str(version) if version is not None else None


def run(
    config: DataConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    n_bootstrap: int = 1000,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Evaluate cue baselines for ``config``'s rendered dataset and write the results."""
    folder = data_dir / "processed" / config.name
    source = folder / METADATA_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} not found. Render the dataset first (stage 4): uv run python -m "
            "aliciadata_vision.data.render_molecules --config <same config>"
        )
    out_dir = output_dir / OUTPUT_SUBDIR / config.name
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already contains {existing}; use --overwrite")

    metadata = add_heteroatom_split(pd.read_csv(source))
    results = evaluate_cues(metadata, seed=config.seed, n_bootstrap=n_bootstrap)
    summary: dict[str, Any] = {
        "dataset": config.name,
        "data_version": config.data_version,
        "render_version": _read_render_version(folder),
        "fit_split": FIT_SPLIT,
        "eval_split": EVAL_SPLIT,
        "test_split_used": False,
        "seed": config.seed,
        "n_bootstrap": n_bootstrap,
        "metadata_sha256": file_sha256(source),
        "images": {split: int(n) for split, n in metadata["split"].value_counts().items()},
        "primary": primary_result(results),
        "git_commit": git_commit(),
        "environment": environment_summary(),
        "config": config.model_dump(mode="json"),
        "results": json.loads(results.to_json(orient="records")),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "cue_baselines.csv", index=False)
    (out_dir / "cue_baselines.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    primary = summary["primary"]
    logger.info(
        "Primary (n_heteroatoms threshold, all val images): balanced accuracy %.3f "
        "(95%% CI %.3f-%.3f). Wrote %s",
        primary["balanced_accuracy"],
        primary["ci95"][0],
        primary["ci95"][1],
        out_dir,
    )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--config", required=True, type=Path, help="Data config YAML file.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap replicates.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_data_config(args.config),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        n_bootstrap=args.n_bootstrap,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
