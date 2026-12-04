"""Stage 2 of synthetic-data generation: class-balanced, confound-matched sampling.

Reads ``data/interim/<config name>/molecules.csv`` (written by stage 1) and selects equal
numbers of positive and negative molecules **within each matching group** ("stratum"): a
heavy-atom-count bin, optionally combined with a ring count. Matching keeps molecule size
and ring count from differing between classes, so a model cannot separate the classes by
those alone. Negatives with an aromatic ring (pyridine, thiophene, ...) make up exactly
``aromatic_negative_fraction`` of all negatives, spread as evenly as possible across
strata (:func:`fill_evenly`); then, within each stratum, hard negatives (with a six-membered
ring) are added up to ``min_hard_negative_fraction``, then any negatives. Every positive has
an aromatic ring, so the aromatic minimum keeps "has an aromatic ring" from separating the
classes.

Writes, to the same folder:

- ``sampled.csv``: the selected molecules (stage-1 columns plus ``stratum``);
- ``sampling_strata.csv``: per stratum, molecules available per class and sampled;
- ``sampling_summary.json``: counts, the achieved hard- and aromatic-negative fractions
  (and the most aromatic negatives the strata allow), and per-class size, ring, and
  aromatic-ring statistics showing whether matching worked.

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
REQUIRED_COLUMNS: tuple[str, ...] = (
    "label",
    "heavy_atoms",
    "num_rings",
    "has_six_membered_ring",
    "has_aromatic_ring",
    "quinone_like",
    "aromaticity_models_disagree",
)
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

    Keys look like ``heavy_010-014`` or, with ring matching, ``heavy_010-014|rings_2``, and
    with heteroatom matching ``heavy_010-014|rings_2|het_02-03``. Ring counts at or above
    ``ring_count_cap`` share one group (``rings_4+``); heteroatom counts at or above
    ``heteroatom_cap`` share one bin (``het_10+``).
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
    if sampling.match_heteroatoms:
        keys = [
            f"{key}|{heteroatom_bin(count, sampling)}"
            for key, count in zip(keys, molecules["n_heteroatoms"].astype(int), strict=True)
        ]
    return pd.Series(keys, index=molecules.index, name="stratum")


def heteroatom_bin(count: int, sampling: SamplingConfig) -> str:
    """Heteroatom-count bin label, e.g. ``het_02-03`` or ``het_10+`` (sortable)."""
    cap = sampling.heteroatom_cap
    if count >= cap:
        return f"het_{cap:02d}+"
    width = sampling.heteroatom_bin_width
    low = (count // width) * width
    return f"het_{low:02d}-{min(low + width - 1, cap - 1):02d}"


def strata_table(molecules: pd.DataFrame, strata: pd.Series[str]) -> pd.DataFrame:
    """Count available molecules per stratum and class; ``capacity`` is the smaller count."""
    negative = strata[molecules["label"] == 0].value_counts()
    positive = strata[molecules["label"] == 1].value_counts()
    aromatic_negative = strata[
        (molecules["label"] == 0) & molecules["has_aromatic_ring"].astype(bool)
    ].value_counts()
    table = pd.DataFrame(
        {
            "available_negative": negative,
            "available_positive": positive,
            "available_aromatic_negative": aromatic_negative,
        }
    )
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


def fill_evenly(
    quotas: dict[str, int],
    available: dict[str, int],
    target: int,
    minimum: dict[str, int] | None = None,
) -> dict[str, int]:
    """Spread ``target`` picks across strata as evenly as possible relative to their quotas.

    Water-filling: every stratum gets the same share ``t`` of its quota, clamped to its
    bounds. Strata with fewer than ``t * quota`` available give all they have; strata with
    a ``minimum`` above ``t * quota`` give that minimum. ``t`` is chosen so the picks sum to
    ``target``. Rounding is largest-remainder with ties broken by stratum key, so the
    result is deterministic, sums exactly to ``target``, and stays within
    ``[minimum, min(available, quota)]`` in every stratum.

    Args:
        quotas: Picks per class in each stratum.
        available: Candidates available in each stratum (upper bound, with the quota).
        target: Total picks.
        minimum: Lower bound per stratum (default 0).

    Raises:
        ValueError: If ``target`` is outside the total of the bounds, or a minimum exceeds
            its upper bound.
    """
    lows = {key: (minimum or {}).get(key, 0) for key in quotas}
    caps = {key: min(available.get(key, 0), quota) for key, quota in quotas.items()}
    if target < 0:
        raise ValueError(f"target must be non-negative, got {target}")
    if any(lows[key] > caps[key] for key in quotas):
        raise ValueError("a stratum's minimum exceeds what it can supply")
    if target > sum(caps.values()):
        raise ValueError(f"target {target} exceeds the {sum(caps.values())} available")
    if target < sum(lows.values()):
        raise ValueError(f"target {target} is below the required minimum {sum(lows.values())}")

    def exact_at(level: float) -> dict[str, float]:
        return {key: float(min(caps[key], max(lows[key], level * quotas[key]))) for key in quotas}

    # total(level) is continuous, non-decreasing and piecewise linear; its kinks are where a
    # stratum leaves its minimum or reaches its cap. Find the segment containing target.
    kinks = sorted(
        {0.0}
        | {
            bound / quotas[key]
            for key in quotas
            if quotas[key] > 0
            for bound in (lows[key], caps[key])
        }
    )
    lo_level = kinks[0]
    exact = exact_at(lo_level)
    for kink in kinks:
        at_kink = exact_at(kink)
        if sum(at_kink.values()) >= target:
            before, after = sum(exact.values()), sum(at_kink.values())
            share = 0.0 if after == before else (target - before) / (after - before)
            exact = exact_at(lo_level + share * (kink - lo_level))
            break
        lo_level, exact = kink, at_kink
    counts = {key: math.floor(value + 1e-9) for key, value in exact.items()}
    shortfall = target - sum(counts.values())
    by_fraction = sorted(exact, key=lambda key: (-(exact[key] - counts[key]), key))
    for key in by_fraction[:shortfall]:
        counts[key] += 1
    return counts


def _choose(rng: np.random.Generator, pool: IndexArray, size: int) -> IndexArray:
    if size == 0:
        return pool[:0]
    return np.asarray(rng.choice(pool, size=size, replace=False))


def aromatic_bounds(
    table: pd.DataFrame, quotas: dict[str, int]
) -> tuple[dict[str, int], dict[str, int]]:
    """Per-stratum bounds on aromatic negatives for an exact aromatic fraction.

    Args:
        table: Strata table from :func:`strata_table`.
        quotas: Negatives sampled per stratum.

    Returns:
        ``(minimum, maximum)``: at least ``quota - negatives without an aromatic ring``
        (otherwise the quota cannot be filled), at most ``min(aromatic negatives, quota)``.
    """
    aromatic = table["available_aromatic_negative"]
    other = table["available_negative"] - aromatic
    minimum = {key: max(0, quota - int(other.get(key, 0))) for key, quota in quotas.items()}
    maximum = {key: min(int(aromatic.get(key, 0)), quota) for key, quota in quotas.items()}
    return minimum, maximum


def capacity_report(
    table: pd.DataFrame, sizes: Sequence[int], max_per_class: int
) -> dict[str, dict[str, float]]:
    """Feasible range of ``aromatic_negative_fraction`` for several dataset sizes.

    For each ``molecules_per_class`` in ``sizes`` (up to ``max_per_class``, which is always
    included), the per-stratum quotas are allocated as in sampling and the bounds from
    :func:`aromatic_bounds` are summed. Any exact fraction between ``min`` and ``max`` can
    be sampled (up to rounding).
    """
    capacity = {str(key): int(value) for key, value in table["capacity"].items()}
    report: dict[str, dict[str, float]] = {}
    for size in sorted({size for size in sizes if size <= max_per_class} | {max_per_class}):
        if size < 1:
            continue
        lows, highs = aromatic_bounds(table, allocate(capacity, size))
        report[str(size)] = {
            "aromatic_negative_fraction_min": round(sum(lows.values()) / size, 4),
            "aromatic_negative_fraction_max": round(sum(highs.values()) / size, 4),
        }
    return report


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
    required = set(REQUIRED_COLUMNS)
    if sampling.match_heteroatoms:
        required.add("n_heteroatoms")
    missing = sorted(required - set(molecules.columns))
    if missing:
        raise ValueError(
            f"Stage-1 table lacks columns {missing}. Re-run stage 1 (prepare_molecules); "
            "data version 2 added has_aromatic_ring, and heteroatom matching needs "
            "n_heteroatoms."
        )
    strata = assign_strata(molecules, sampling)
    table = strata_table(molecules, strata)
    capacity = {str(key): int(value) for key, value in table["capacity"].items()}
    max_per_class = sum(capacity.values())
    requested = sampling.molecules_per_class
    target = requested if isinstance(requested, int) else max_per_class
    quotas = allocate(capacity, target)
    table["sampled_per_class"] = pd.Series(quotas).reindex(table.index).fillna(0).astype(int)

    lows, highs = aromatic_bounds(table, quotas)
    for column, values in (
        ("aromatic_negative_minimum", lows),
        ("aromatic_negative_capacity", highs),
    ):
        table[column] = pd.Series(values).reindex(table.index).fillna(0).astype(int)
    # Aromatic negatives: an exact global count, spread evenly across strata (relative to
    # their quotas); strata short of aromatic negatives are made up by the others, and
    # strata short of negatives *without* one take more. With the fraction unset (None),
    # aromatic flags are ignored, as in data version 1.
    fraction = sampling.aromatic_negative_fraction
    exact_aromatic = fraction is not None
    aromatic_target = math.ceil(fraction * target - 1e-9) if fraction is not None else 0
    aromatic_max = sum(highs.values())
    aromatic_min = sum(lows.values())
    if aromatic_target > aromatic_max:
        raise ValueError(
            f"aromatic_negative_fraction {fraction} needs {aromatic_target} negatives with "
            f"an aromatic ring, but the strata allow at most {aromatic_max} "
            f"({aromatic_max / target:.3f} of {target}). Lower the fraction or "
            "sampling.molecules_per_class."
        )
    if exact_aromatic and aromatic_target < aromatic_min:
        raise ValueError(
            f"aromatic_negative_fraction {fraction} allows {aromatic_target} negatives with "
            f"an aromatic ring, but some strata have too few without one, so at least "
            f"{aromatic_min} ({aromatic_min / target:.3f} of {target}) are needed. Raise "
            "the fraction or lower sampling.molecules_per_class."
        )
    aromatic_counts = fill_evenly(
        quotas,
        highs,
        aromatic_target,
        minimum=lows if exact_aromatic else None,
    )
    table["aromatic_negative_sampled"] = (
        pd.Series(aromatic_counts).reindex(table.index).fillna(0).astype(int)
    )

    rng = make_rng(seed)
    hard = molecules["has_six_membered_ring"].astype(bool)
    aromatic = molecules["has_aromatic_ring"].astype(bool)
    selected: list[IndexArray] = []
    for key in sorted(quotas):
        quota = quotas[key]
        if quota == 0:
            continue
        in_stratum = strata == key
        positives = molecules.index[(in_stratum & (molecules["label"] == 1)).to_numpy()].to_numpy()
        selected.append(_choose(rng, positives, quota))

        # Negatives: aromatic ones first, then hard ones (six-membered ring), then any.
        # With an exact aromatic fraction, the later picks exclude aromatic negatives, so
        # the fraction is the same at any molecules_per_class. With the fraction unset,
        # this draws exactly as data version 1.
        negatives = in_stratum & (molecules["label"] == 0)
        aromatic_pool = molecules.index[(negatives & aromatic).to_numpy()].to_numpy()
        n_aromatic = aromatic_counts[key]
        aromatic_pick = _choose(rng, aromatic_pool, n_aromatic)
        if exact_aromatic:
            negatives = negatives & ~aromatic
            n_other = int(negatives.sum())
            if n_other < quota - n_aromatic:
                raise ValueError(
                    f"Stratum {key} needs {quota - n_aromatic} negatives without an aromatic "
                    f"ring but has {n_other}. Raise aromatic_negative_fraction or lower "
                    "sampling.molecules_per_class."
                )

        hard_pool = np.setdiff1d(
            molecules.index[(negatives & hard).to_numpy()].to_numpy(), aromatic_pick
        )
        hard_needed = math.ceil(sampling.min_hard_negative_fraction * quota) - int(
            hard.loc[aromatic_pick].sum()
        )
        n_hard = min(len(hard_pool), max(0, hard_needed), quota - n_aromatic)
        hard_pick = _choose(rng, hard_pool, n_hard)

        taken = np.concatenate([aromatic_pick, hard_pick])  # rest pool excludes these
        rest_pool = np.setdiff1d(molecules.index[negatives.to_numpy()].to_numpy(), taken)
        selected.extend(
            [aromatic_pick, hard_pick, _choose(rng, rest_pool, quota - n_aromatic - n_hard)]
        )

    chosen = np.sort(np.concatenate(selected)) if selected else np.array([], dtype=int)
    sampled = molecules.loc[chosen].copy()
    sampled["stratum"] = strata.loc[chosen]
    sampled = sampled.reset_index(drop=True)

    summary = _summarize(sampled, table, requested, max_per_class, len(molecules))
    summary["match_heteroatoms"] = sampling.match_heteroatoms
    summary["capacity_by_molecules_per_class"] = capacity_report(
        table, sampling.capacity_report_sizes, max_per_class
    )
    if summary["hard_negative_fraction"] < sampling.min_hard_negative_fraction:
        raise ValueError(
            f"Only {summary['hard_negative_fraction']:.3f} of sampled negatives have a "
            f"six-membered ring; the minimum is {sampling.min_hard_negative_fraction}."
        )
    return SampledMolecules(molecules=sampled, strata=table, summary=summary)


def _class_stats(frame: pd.DataFrame) -> dict[str, float]:
    stats = {
        "heavy_atoms_mean": round(float(frame["heavy_atoms"].mean()), 3),
        "heavy_atoms_median": float(frame["heavy_atoms"].median()),
        "num_rings_mean": round(float(frame["num_rings"].mean()), 3),
        "fraction_with_aromatic_ring": round(
            float(frame["has_aromatic_ring"].astype(bool).mean()) if len(frame) else 0.0, 4
        ),
    }
    if "n_heteroatoms" in frame.columns:  # stage-1 tables from before data version 3 lack it
        stats["n_heteroatoms_mean"] = round(float(frame["n_heteroatoms"].mean()), 3)
        stats["n_heteroatoms_median"] = float(frame["n_heteroatoms"].median())
    return stats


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
    aromatic_fraction = (
        float(negatives["has_aromatic_ring"].astype(bool).mean()) if len(negatives) else 0.0
    )
    quota_total = int(table["sampled_per_class"].sum())
    aromatic_max = (
        float(table["aromatic_negative_capacity"].sum()) / quota_total if quota_total else 0.0
    )
    aromatic_min = (
        float(table["aromatic_negative_minimum"].sum()) / quota_total if quota_total else 0.0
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
        "aromatic_negative_fraction": round(aromatic_fraction, 4),
        # Range of exact aromatic fractions these quotas allow: at most all aromatic
        # negatives, at least what strata short of non-aromatic negatives need.
        "aromatic_negative_fraction_max": round(aromatic_max, 4),
        "aromatic_negative_fraction_min": round(aromatic_min, 4),
        "aromatic_negatives_available": int(table["available_aromatic_negative"].sum()),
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
        "hard-negative fraction %.3f; aromatic-negative fraction %.3f (at most %.3f "
        "possible). Wrote %s",
        summary["molecules_per_class"],
        summary["molecules_per_class_max"],
        summary["strata_used"],
        summary["hard_negative_fraction"],
        summary["aromatic_negative_fraction"],
        summary["aromatic_negative_fraction_max"],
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
