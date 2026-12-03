"""Stage 2 of synthetic-data generation: class-balanced, confound-matched sampling.

Reads ``data/interim/<config name>/molecules.csv`` (written by stage 1) and selects equal
numbers of positive and negative molecules **within each matching group** ("stratum"): a
heavy-atom-count bin, optionally combined with a ring count. Matching keeps molecule size
and ring count from differing between classes, so a model cannot separate the classes by
those alone. Within each stratum, hard negatives (negatives with a six-membered ring) are
taken first up to the configured minimum fraction.

Writes, to the same folder:

- ``sampled.csv``: the selected molecules (stage-1 columns plus ``stratum``);
- ``sampling_strata.csv``: per stratum, molecules available per class and sampled;
- ``sampling_summary.json``: counts, the achieved hard-negative fraction, and per-class
  size and ring statistics showing whether matching worked.

Usage::

    uv run python -m aliciadata_vision.data.sample_molecules --config configs/data/dev.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from aliciadata_vision.data.config import DataConfig, SamplingConfig, load_data_config
from aliciadata_vision.utils.paths import get_data_dir
from aliciadata_vision.utils.seed import make_rng

logger = logging.getLogger(__name__)

IndexArray = npt.NDArray[Any]

INPUT_FILE = "molecules.csv"
OUTPUT_FILES: tuple[str, ...] = ("sampled.csv", "sampling_strata.csv", "sampling_summary.json")


@dataclass(frozen=True)
class SampledMolecules:
    """Result of stage 2.

    Attributes:
        molecules: Selected molecules in source order, with a ``stratum`` column.
        strata: Per-stratum table (index: stratum) with columns ``available_negative``,
            ``available_positive``, ``capacity``, and ``sampled_per_class``.
        summary: JSON-serializable counts and statistics.
    """

    molecules: pd.DataFrame
    strata: pd.DataFrame
    summary: dict[str, Any]


def assign_strata(molecules: pd.DataFrame, sampling: SamplingConfig) -> pd.Series[str]:
    """Return each molecule's matching group as a sortable string key.

    Keys look like ``heavy_010-014`` or, with ring matching, ``heavy_010-014|rings_2``.
    Ring counts at or above ``ring_count_cap`` share one group (``rings_4+``).
    """
    width = sampling.heavy_atom_bin_width
    lows = (molecules["heavy_atoms"].astype(int) // width) * width
    keys = [f"heavy_{low:03d}-{low + width - 1:03d}" for low in lows]
    if sampling.match_ring_count:
        cap = sampling.ring_count_cap
        keys = [
            f"{key}|rings_{cap}+" if rings >= cap else f"{key}|rings_{rings}"
            for key, rings in zip(keys, molecules["num_rings"].astype(int), strict=True)
        ]
    return pd.Series(keys, index=molecules.index, name="stratum")


def strata_table(molecules: pd.DataFrame, strata: pd.Series[str]) -> pd.DataFrame:
    """Count available molecules per stratum and class; ``capacity`` is the smaller count."""
    negative = strata[molecules["label"] == 0].value_counts()
    positive = strata[molecules["label"] == 1].value_counts()
    table = pd.DataFrame({"available_negative": negative, "available_positive": positive})
    table = table.fillna(0).astype(int).sort_index()
    table.index.name = "stratum"
    table["capacity"] = table[["available_negative", "available_positive"]].min(axis=1)
    return table


def allocate(capacity: dict[str, int], target: int) -> dict[str, int]:
    """Split ``target`` molecules per class across strata in proportion to their capacity.

    Uses largest-remainder rounding, with ties broken by stratum key, so the result is
    deterministic, sums exactly to ``target``, and never exceeds a stratum's capacity.

    Raises:
        ValueError: If ``target`` exceeds the total capacity or is negative.
    """
    total = sum(capacity.values())
    if target < 0:
        raise ValueError(f"target must be non-negative, got {target}")
    if target > total:
        raise ValueError(
            f"Requested {target} molecules per class, but matching allows at most {total}. "
            "Lower sampling.molecules_per_class or set it to 'max'."
        )
    if target == 0:
        return dict.fromkeys(capacity, 0)
    exact = {key: target * count / total for key, count in capacity.items()}
    quotas = {key: math.floor(value) for key, value in exact.items()}
    remainder = target - sum(quotas.values())
    by_fraction = sorted(capacity, key=lambda key: (-(exact[key] - quotas[key]), key))
    for key in by_fraction[:remainder]:
        quotas[key] += 1
    return quotas


def _choose(rng: np.random.Generator, pool: IndexArray, size: int) -> IndexArray:
    if size == 0:
        return pool[:0]
    return np.asarray(rng.choice(pool, size=size, replace=False))


def sample_balanced(
    molecules: pd.DataFrame, sampling: SamplingConfig, seed: int
) -> SampledMolecules:
    """Select a class-balanced, stratum-matched subset (no file I/O).

    Args:
        molecules: Stage-1 table, in source order, with ``label``, ``heavy_atoms``,
            ``num_rings``, and ``has_six_membered_ring``.
        sampling: Sampling settings from the data config.
        seed: Seed for the selection.

    Raises:
        ValueError: If the requested count exceeds what matching allows, or if the
            hard-negative minimum cannot be met.
    """
    strata = assign_strata(molecules, sampling)
    table = strata_table(molecules, strata)
    capacity = {str(key): int(value) for key, value in table["capacity"].items()}
    max_per_class = sum(capacity.values())
    requested = sampling.molecules_per_class
    target = requested if isinstance(requested, int) else max_per_class
    quotas = allocate(capacity, target)
    table["sampled_per_class"] = pd.Series(quotas).reindex(table.index).fillna(0).astype(int)

    rng = make_rng(seed)
    hard = molecules["has_six_membered_ring"].astype(bool)
    selected: list[IndexArray] = []
    for key in sorted(quotas):
        quota = quotas[key]
        if quota == 0:
            continue
        in_stratum = strata == key
        positives = molecules.index[(in_stratum & (molecules["label"] == 1)).to_numpy()].to_numpy()
        selected.append(_choose(rng, positives, quota))

        negatives = in_stratum & (molecules["label"] == 0)
        hard_pool = molecules.index[(negatives & hard).to_numpy()].to_numpy()
        n_hard = min(len(hard_pool), math.ceil(sampling.min_hard_negative_fraction * quota))
        hard_pick = _choose(rng, hard_pool, n_hard)
        rest_pool = np.setdiff1d(molecules.index[negatives.to_numpy()].to_numpy(), hard_pick)
        selected.extend([hard_pick, _choose(rng, rest_pool, quota - n_hard)])

    chosen = np.sort(np.concatenate(selected)) if selected else np.array([], dtype=int)
    sampled = molecules.loc[chosen].copy()
    sampled["stratum"] = strata.loc[chosen]
    sampled = sampled.reset_index(drop=True)

    summary = _summarize(sampled, table, requested, max_per_class, len(molecules))
    if summary["hard_negative_fraction"] < sampling.min_hard_negative_fraction:
        raise ValueError(
            f"Only {summary['hard_negative_fraction']:.3f} of sampled negatives have a "
            f"six-membered ring; the minimum is {sampling.min_hard_negative_fraction}."
        )
    return SampledMolecules(molecules=sampled, strata=table, summary=summary)


def _class_stats(frame: pd.DataFrame) -> dict[str, float]:
    return {
        "heavy_atoms_mean": round(float(frame["heavy_atoms"].mean()), 3),
        "heavy_atoms_median": float(frame["heavy_atoms"].median()),
        "num_rings_mean": round(float(frame["num_rings"].mean()), 3),
    }


def _summarize(
    sampled: pd.DataFrame,
    table: pd.DataFrame,
    requested: int | str,
    max_per_class: int,
    available: int,
) -> dict[str, Any]:
    negatives = sampled[sampled["label"] == 0]
    positives = sampled[sampled["label"] == 1]
    hard_fraction = (
        float(negatives["has_six_membered_ring"].astype(bool).mean()) if len(negatives) else 0.0
    )
    return {
        "molecules_available": available,
        "molecules_per_class_requested": requested,
        "molecules_per_class_max": max_per_class,
        "molecules_per_class": len(positives),
        "label_counts": {"0": len(negatives), "1": len(positives)},
        "strata_total": len(table),
        "strata_used": int((table["sampled_per_class"] > 0).sum()),
        "hard_negative_fraction": round(hard_fraction, 4),
        "quinone_like_negatives": int(negatives["quinone_like"].astype(bool).sum()),
        "aromaticity_model_disagreements": int(
            sampled["aromaticity_models_disagree"].astype(bool).sum()
        ),
        "class_stats": {"0": _class_stats(negatives), "1": _class_stats(positives)},
    }


def write_outputs(result: SampledMolecules, out_dir: Path, *, overwrite: bool) -> None:
    """Write the three stage-2 files to ``out_dir``.

    Raises:
        FileExistsError: If any output file already exists and ``overwrite`` is False.
    """
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{out_dir} already contains {existing}. Re-run with --overwrite to replace them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    result.molecules.to_csv(out_dir / "sampled.csv", index=False)
    result.strata.to_csv(out_dir / "sampling_strata.csv")
    (out_dir / "sampling_summary.json").write_text(
        json.dumps(result.summary, indent=2) + "\n", encoding="utf-8"
    )


def run(config: DataConfig, *, data_dir: Path, overwrite: bool = False) -> SampledMolecules:
    """Read stage-1 output for ``config``, sample, and write stage-2 outputs."""
    folder = data_dir / "interim" / config.name
    source = folder / INPUT_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} not found. Run stage 1 first: uv run python -m "
            "aliciadata_vision.data.prepare_molecules --config <same config>"
        )
    molecules = pd.read_csv(source)
    result = sample_balanced(molecules, config.sampling, config.seed)
    write_outputs(result, folder, overwrite=overwrite)
    summary = result.summary
    logger.info(
        "Sampled %d molecules per class (max allowed by matching: %d) from %d strata; "
        "hard-negative fraction %.3f. Wrote %s",
        summary["molecules_per_class"],
        summary["molecules_per_class_max"],
        summary["strata_used"],
        summary["hard_negative_fraction"],
        folder,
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
