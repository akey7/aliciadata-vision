"""Stage 3 of synthetic-data generation: molecule-level train/validation/test split.

Reads ``data/interim/<config name>/sampled.csv`` (stage 2) and assigns every molecule to
``train``, ``val``, or ``test``. All renderings of a molecule later inherit its split, so
splitting here, at the molecule level, is what prevents image-level leakage.

Strategies (``split.strategy``):

- ``scaffold``: molecules are grouped by Bemis-Murcko scaffold and whole groups are assigned
  to one split, so test molecules have ring systems never seen in training. Acyclic
  molecules have no scaffold and are each their own group; by default
  (``single_ring_scaffolds: per_molecule``) so are molecules with exactly one ring, so simple
  benzene derivatives appear in every split. Groups are assigned greedily,
  largest first, to keep each split close to its target size **per class**.
- ``random``: molecules are shuffled and cut to the target fractions separately per class.

Each training molecule also gets a ``subset_rank`` (0, 1, 2, ... in a seeded random order,
per class). A learning-curve subset of ``n`` molecules per class is the training molecules
with ``subset_rank < n``, so subsets are nested: every smaller subset is inside every larger
one. Validation and test molecules have ``subset_rank`` -1.

Writes to ``data/processed/<config name>/``:

- ``split_manifest.csv``: one row per molecule with its split, group, and subset rank;
- ``split_summary.json``: counts per split and class, and the leakage checks.

Usage::

    uv run python -m aliciadata_vision.data.split_molecules --config configs/data/dev.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aliciadata_vision.data.config import DataConfig, SplitConfig, load_data_config
from aliciadata_vision.utils.paths import get_data_dir

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")
LABELS: tuple[int, ...] = (0, 1)
INPUT_FILE = "sampled.csv"
OUTPUT_FILES: tuple[str, ...] = ("split_manifest.csv", "split_summary.json")
MANIFEST_COLUMNS: list[str] = [
    "source_id",
    "name",
    "smiles",
    "inchikey",
    "label",
    "scaffold_smiles",
    "num_rings",
    "stratum",
    "split_group",
    "split",
    "subset_rank",
]
# Distinguishes this stage's random stream from other stages that use the same seed.
_STAGE_SEED_KEY = 3


@dataclass(frozen=True)
class SplitResult:
    """Result of stage 3.

    Attributes:
        manifest: One row per molecule, columns :data:`MANIFEST_COLUMNS`, in input order.
        summary: JSON-serializable counts and leakage checks.
    """

    manifest: pd.DataFrame
    summary: dict[str, Any]


def split_groups(molecules: pd.DataFrame, split: SplitConfig) -> pd.Series[str]:
    """Return the group each molecule is split with.

    ``random``: every molecule is its own group. ``scaffold``: molecules with the same
    Bemis-Murcko scaffold share a group, except that acyclic molecules (empty scaffold) are
    each their own group, since they have no ring system that could leak. With
    ``single_ring_scaffolds: per_molecule``, molecules with exactly one ring are also each
    their own group: a one-ring scaffold is just the ring itself, which for benzene is the
    label, so grouping them would put every simple benzene derivative in a single split.
    """
    ids = molecules["source_id"].astype(str)
    if split.strategy == "random":
        return ("molecule:" + ids).rename("split_group")
    if split.strategy != "scaffold":
        raise ValueError(f"Unknown split strategy: {split.strategy!r}")
    # CSV round-trips turn empty scaffolds into NaN.
    scaffold = molecules["scaffold_smiles"].fillna("").astype(str)
    groups = ("scaffold:" + scaffold).where(scaffold != "", "acyclic:" + ids)
    if split.single_ring_scaffolds == "per_molecule":
        single_ring = molecules["num_rings"].astype(int) == 1
        groups = groups.where(~single_ring, "single_ring:" + ids)
    return groups.rename("split_group")


def _targets(class_counts: dict[int, int], split: SplitConfig) -> dict[str, dict[int, float]]:
    fractions = {
        "train": split.train_fraction,
        "val": split.val_fraction,
        "test": split.test_fraction,
    }
    return {
        name: {label: fractions[name] * class_counts[label] for label in LABELS} for name in SPLITS
    }


def assign_random(
    molecules: pd.DataFrame, split: SplitConfig, rng: np.random.Generator
) -> pd.Series[str]:
    """Shuffle each class and cut it at the target fractions."""
    assignment = pd.Series("", index=molecules.index, name="split")
    for label in LABELS:
        index = molecules.index[(molecules["label"] == label).to_numpy()].to_numpy()
        shuffled = rng.permutation(index)
        n_train = round(split.train_fraction * len(shuffled))
        n_val = round(split.val_fraction * len(shuffled))
        assignment[shuffled[:n_train]] = "train"
        assignment[shuffled[n_train : n_train + n_val]] = "val"
        assignment[shuffled[n_train + n_val :]] = "test"
    return assignment


def assign_groups_greedy(
    molecules: pd.DataFrame,
    groups: pd.Series[str],
    split: SplitConfig,
    rng: np.random.Generator,
) -> pd.Series[str]:
    """Assign whole groups to splits, largest first, keeping per-class sizes near target.

    Groups are visited in decreasing size (ties in a seeded random order). Each goes to the
    split where it overshoots the per-class targets least (relative to target size); among
    equally good splits, the one with the most remaining need for the group's classes wins,
    then the order train, val, test.
    """
    counts = pd.crosstab(groups, molecules["label"]).reindex(columns=list(LABELS), fill_value=0)
    keys = counts.index.to_numpy()
    sizes = counts.sum(axis=1).to_numpy()
    shuffled = rng.permutation(len(keys))
    order = shuffled[np.argsort(-sizes[shuffled], kind="stable")]

    class_counts = {label: int(counts[label].sum()) for label in LABELS}
    targets = _targets(class_counts, split)
    assigned = {name: dict.fromkeys(LABELS, 0) for name in SPLITS}
    group_split: dict[str, str] = {}
    values = counts.to_numpy()

    for position in order:
        group_counts = {label: int(values[position][i]) for i, label in enumerate(LABELS)}

        def score(name: str, group_counts: dict[int, int] = group_counts) -> tuple[float, ...]:
            overflow = 0.0
            need = 0.0
            for label, count in group_counts.items():
                if count == 0:
                    continue
                target = max(targets[name][label], 1.0)
                after = assigned[name][label] + count
                overflow += max(0.0, after - targets[name][label]) / target
                need += (targets[name][label] - assigned[name][label]) / target
            return (overflow, -need, float(SPLITS.index(name)))

        best = min(SPLITS, key=score)
        group_split[str(keys[position])] = best
        for label, count in group_counts.items():
            assigned[best][label] += count

    return groups.map(group_split).rename("split")


def subset_ranks(
    molecules: pd.DataFrame, assignment: pd.Series[str], rng: np.random.Generator
) -> pd.Series[int]:
    """Give training molecules a seeded random rank per class; others get -1."""
    ranks = pd.Series(-1, index=molecules.index, name="subset_rank")
    for label in LABELS:
        mask = ((assignment == "train") & (molecules["label"] == label)).to_numpy()
        index = molecules.index[mask].to_numpy()
        ranks[rng.permutation(index)] = np.arange(len(index))
    return ranks


def verify_split(manifest: pd.DataFrame) -> dict[str, int]:
    """Check the manifest for leakage and return the check counts (all must be 0).

    Raises:
        ValueError: If a molecule appears twice, an InChIKey appears in more than one row,
            a group spans more than one split, or a split value is invalid.
    """
    checks = {
        "duplicate_source_ids": int(manifest["source_id"].duplicated().sum()),
        "duplicate_inchikeys": int(manifest["inchikey"].duplicated().sum()),
        "groups_in_multiple_splits": int(
            (manifest.groupby("split_group")["split"].nunique() > 1).sum()
        ),
        "invalid_split_values": int((~manifest["split"].isin(SPLITS)).sum()),
    }
    failed = {name: count for name, count in checks.items() if count}
    if failed:
        raise ValueError(f"Split failed leakage checks: {failed}")
    return checks


def split_molecules(molecules: pd.DataFrame, split: SplitConfig, seed: int) -> SplitResult:
    """Split stage-2 molecules into train/val/test (no file I/O).

    Args:
        molecules: Stage-2 table with ``source_id``, ``name``, ``smiles``, ``inchikey``,
            ``label``, ``scaffold_smiles``, and ``stratum``.
        split: Split settings from the data config.
        seed: Master seed from the data config.
    """
    rng = np.random.default_rng([seed, _STAGE_SEED_KEY])
    groups = split_groups(molecules, split)
    if split.strategy == "random":
        assignment = assign_random(molecules, split, rng)
    else:
        assignment = assign_groups_greedy(molecules, groups, split, rng)

    manifest = molecules.assign(
        split_group=groups,
        split=assignment,
        subset_rank=subset_ranks(molecules, assignment, rng),
    )[MANIFEST_COLUMNS].reset_index(drop=True)
    checks = verify_split(manifest)
    return SplitResult(manifest=manifest, summary=_summarize(manifest, split, checks))


def _summarize(
    manifest: pd.DataFrame, split: SplitConfig, checks: dict[str, int]
) -> dict[str, Any]:
    total = len(manifest)
    per_split: dict[str, Any] = {}
    for name in SPLITS:
        part = manifest[manifest["split"] == name]
        per_split[name] = {
            "molecules": len(part),
            "fraction": round(len(part) / total, 4) if total else 0.0,
            "label_counts": {str(label): int((part["label"] == label).sum()) for label in LABELS},
            "positive_fraction": round(float(part["label"].mean()), 4) if len(part) else 0.0,
            "groups": int(part["split_group"].nunique()),
            "single_ring_label_counts": {
                str(label): int(((part["label"] == label) & (part["num_rings"] == 1)).sum())
                for label in LABELS
            },
        }
    group_sizes = manifest.groupby("split_group").size()
    return {
        "strategy": split.strategy,
        "single_ring_scaffolds": split.single_ring_scaffolds,
        "target_fractions": {
            "train": split.train_fraction,
            "val": split.val_fraction,
            "test": split.test_fraction,
        },
        "molecules": total,
        "groups": len(group_sizes),
        "largest_group": int(group_sizes.max()) if len(group_sizes) else 0,
        "splits": per_split,
        "leakage_checks": checks,
    }


def write_outputs(result: SplitResult, out_dir: Path, *, overwrite: bool) -> None:
    """Write the stage-3 files to ``out_dir``.

    Raises:
        FileExistsError: If any output file already exists and ``overwrite`` is False.
    """
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{out_dir} already contains {existing}. Re-run with --overwrite to replace them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    result.manifest.to_csv(out_dir / "split_manifest.csv", index=False)
    (out_dir / "split_summary.json").write_text(
        json.dumps(result.summary, indent=2) + "\n", encoding="utf-8"
    )


def run(config: DataConfig, *, data_dir: Path, overwrite: bool = False) -> SplitResult:
    """Read stage-2 output for ``config``, split, and write the manifest."""
    source = data_dir / "interim" / config.name / INPUT_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} not found. Run stage 2 first: uv run python -m "
            "aliciadata_vision.data.sample_molecules --config <same config>"
        )
    molecules = pd.read_csv(source)
    result = split_molecules(molecules, config.split, config.seed)
    out_dir = data_dir / "processed" / config.name
    write_outputs(result, out_dir, overwrite=overwrite)
    splits = result.summary["splits"]
    logger.info(
        "Split %d molecules (%s): train %s, val %s, test %s (label counts). Wrote %s",
        result.summary["molecules"],
        config.split.strategy,
        splits["train"]["label_counts"],
        splits["val"]["label_counts"],
        splits["test"]["label_counts"],
        out_dir,
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--config", required=True, type=Path, help="Data config YAML file.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_data_config(args.config), data_dir=get_data_dir(), overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
