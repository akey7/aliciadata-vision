"""Tests for stage 2 (balanced, matched sampling). Uses tmp_path only."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aliciadata_vision.data.config import DataConfig, SamplingConfig
from aliciadata_vision.data.sample_molecules import (
    allocate,
    assign_strata,
    capacity_report,
    fill_evenly,
    heteroatom_bin,
    run,
    sample_balanced,
)


def _frame(groups: list[tuple[int, ...]]) -> pd.DataFrame:
    """Build a stage-1-like table.

    Each group is (heavy_atoms, num_rings, label, count, hard_count[, aromatic_count]):
    ``count`` molecules of that size, ring count and label, of which the first
    ``hard_count`` have a six-membered ring. Positives always have an aromatic ring; for
    negatives, the *last* ``aromatic_count`` (default 0) do, so aromatic and hard flags can
    overlap or not.
    """
    rows: list[dict[str, Any]] = []
    for heavy, rings, label, count, hard_count, *rest in groups:
        aromatic_count = rest[0] if rest else 0
        for i in range(count):
            rows.append(
                {
                    "source_id": f"CHEBI:{len(rows)}",
                    "label": label,
                    "heavy_atoms": heavy,
                    "num_rings": rings,
                    "has_six_membered_ring": i < hard_count,
                    "has_aromatic_ring": label == 1 or i >= count - aromatic_count,
                    "quinone_like": False,
                    "aromaticity_models_disagree": False,
                }
            )
    return pd.DataFrame(rows)


# Stratum A (heavy 5-9, 1 ring): 10 positives, 4 negatives -> capacity 4.
# Stratum B (heavy 10-14, 2 rings): 3 positives, 8 negatives (2 hard) -> capacity 3.
FRAME = _frame([(7, 1, 1, 10, 10), (7, 1, 0, 4, 4), (12, 2, 1, 3, 3), (12, 2, 0, 8, 2)])


def _sampling(**overrides: Any) -> SamplingConfig:
    settings: dict[str, Any] = {"molecules_per_class": "max", "min_hard_negative_fraction": 0.0}
    settings.update(overrides)
    return SamplingConfig(**settings)


# --- allocate ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", [0, 1, 5, 7, 10, 13])
def test_allocate_sums_and_respects_capacity(target: int) -> None:
    capacity = {"a": 6, "b": 4, "c": 3}
    quotas = allocate(capacity, target)
    assert sum(quotas.values()) == target
    assert all(quotas[key] <= capacity[key] for key in capacity)


def test_allocate_full_capacity_is_identity() -> None:
    capacity = {"a": 6, "b": 4, "c": 3}
    assert allocate(capacity, 13) == capacity


def test_allocate_is_proportional_and_deterministic() -> None:
    capacity = {"a": 50, "b": 30, "c": 20}
    assert allocate(capacity, 10) == {"a": 5, "b": 3, "c": 2}
    assert allocate(capacity, 7) == allocate(capacity, 7)


def test_allocate_rejects_too_many() -> None:
    with pytest.raises(ValueError, match="at most 13"):
        allocate({"a": 6, "b": 4, "c": 3}, 14)


# --- strata -----------------------------------------------------------------------------


def test_strata_keys() -> None:
    frame = _frame([(7, 1, 1, 1, 0), (12, 5, 0, 1, 0), (3, 0, 0, 1, 0)])
    keys = list(assign_strata(frame, _sampling()))
    assert keys == ["heavy_005-009|rings_1", "heavy_010-014|rings_4+", "heavy_000-004|rings_0"]


def test_strata_without_ring_matching() -> None:
    frame = _frame([(7, 1, 1, 1, 0), (8, 3, 0, 1, 0)])
    keys = set(assign_strata(frame, _sampling(match_ring_count=False)))
    assert keys == {"heavy_005-009"}


# --- sample_balanced --------------------------------------------------------------------


def test_max_sampling_is_balanced_within_strata() -> None:
    result = sample_balanced(FRAME, _sampling(), seed=1)
    assert result.summary["molecules_per_class_max"] == 7
    assert result.summary["molecules_per_class"] == 7
    counts = result.molecules.groupby(["stratum", "label"]).size().unstack()
    assert (counts[0] == counts[1]).all()
    assert result.strata.loc["heavy_005-009|rings_1", "sampled_per_class"] == 4
    assert result.strata.loc["heavy_010-014|rings_2", "sampled_per_class"] == 3


def test_requested_count() -> None:
    result = sample_balanced(FRAME, _sampling(molecules_per_class=5), seed=1)
    assert result.summary["label_counts"] == {"0": 5, "1": 5}


def test_requested_count_too_large() -> None:
    with pytest.raises(ValueError, match="at most 7"):
        sample_balanced(FRAME, _sampling(molecules_per_class=8), seed=1)


def _ids(seed: int) -> tuple[str, ...]:
    result = sample_balanced(FRAME, _sampling(molecules_per_class=3), seed=seed)
    return tuple(result.molecules["source_id"])


def test_reproducible_and_seed_dependent() -> None:
    assert _ids(1) == _ids(1)
    assert len({_ids(seed) for seed in range(10)}) > 1


def test_no_molecule_sampled_twice() -> None:
    result = sample_balanced(FRAME, _sampling(), seed=3)
    assert result.molecules["source_id"].is_unique


def test_hard_negatives_taken_first() -> None:
    # Stratum B needs 3 negatives; with a 0.5 minimum, ceil(1.5) = 2 must be hard, and
    # stratum B has exactly 2 hard negatives.
    sampled = sample_balanced(FRAME, _sampling(min_hard_negative_fraction=0.5), seed=0).molecules
    in_b = sampled["stratum"] == "heavy_010-014|rings_2"
    b_negatives = sampled[in_b & (sampled["label"] == 0)]
    assert int(b_negatives["has_six_membered_ring"].sum()) == 2


def test_hard_negative_minimum_unreachable() -> None:
    with pytest.raises(ValueError, match="six-membered ring"):
        sample_balanced(FRAME, _sampling(min_hard_negative_fraction=1.0), seed=0)


# Stratum A: 4 negatives, the last 1 aromatic. Stratum B: 8 negatives (first 2 hard), the
# last 2 aromatic (not hard). Quotas: A 4, B 3 -> at most (1 + 2) / 7 aromatic negatives.
AROMATIC_FRAME = _frame(
    [(7, 1, 1, 10, 10), (7, 1, 0, 4, 4, 1), (12, 2, 1, 3, 3), (12, 2, 0, 8, 2, 2)]
)
STRATUM_A = "heavy_005-009|rings_1"
STRATUM_B = "heavy_010-014|rings_2"


def test_aromatic_negatives_taken_first() -> None:
    # A: ceil(0.4 * 4) = 2 wanted, 1 available. B: ceil(0.4 * 3) = 2 wanted and available.
    result = sample_balanced(AROMATIC_FRAME, _sampling(aromatic_negative_fraction=0.4), seed=0)
    negatives = result.molecules[result.molecules["label"] == 0]
    by_stratum = negatives.groupby("stratum")["has_aromatic_ring"].sum()
    assert by_stratum[STRATUM_A] == 1
    assert by_stratum[STRATUM_B] == 2
    assert result.summary["aromatic_negative_fraction"] == pytest.approx(3 / 7, abs=1e-4)
    assert result.summary["aromatic_negative_fraction_max"] == pytest.approx(3 / 7, abs=1e-4)
    assert result.summary["aromatic_negatives_available"] == 3
    assert result.strata.loc[STRATUM_A, "available_aromatic_negative"] == 1
    assert result.strata.loc[STRATUM_B, "aromatic_negative_capacity"] == 2


def test_aromatic_and_hard_minimums_combine() -> None:
    # Stratum B: 2 aromatic (not hard) first, then ceil(0.5 * 3) = 2 hard would exceed the
    # quota of 3, so only 1 hard negative fits there.
    result = sample_balanced(
        AROMATIC_FRAME,
        _sampling(aromatic_negative_fraction=0.4, min_hard_negative_fraction=0.5),
        seed=0,
    )
    negatives = result.molecules[result.molecules["label"] == 0]
    in_b = negatives[negatives["stratum"] == "heavy_010-014|rings_2"]
    assert len(in_b) == 3
    assert int(in_b["has_aromatic_ring"].sum()) == 2
    assert int(in_b["has_six_membered_ring"].sum()) == 1


def test_aromatic_minimum_unreachable_reports_maximum() -> None:
    # 7 negatives at 0.9 need ceil(6.3) = 7 aromatic ones; the strata allow 3.
    with pytest.raises(ValueError, match=r"aromatic ring.*at most 3 \(0\.429"):
        sample_balanced(AROMATIC_FRAME, _sampling(aromatic_negative_fraction=0.9), seed=0)


def test_aromatic_shortfall_made_up_by_other_strata() -> None:
    # A: quota 4, no aromatic negatives. B: quota 4, 4 aromatic + 2 hard negatives. At 0.5,
    # all 4 aromatic negatives come from B, so the overall fraction is still 4/8.
    frame = _frame([(7, 1, 1, 4, 4), (7, 1, 0, 4, 4), (12, 2, 1, 4, 4), (12, 2, 0, 6, 2, 4)])
    settings = _sampling(aromatic_negative_fraction=0.5, min_hard_negative_fraction=0.5)
    result = sample_balanced(frame, settings, seed=0)
    assert result.summary["aromatic_negative_fraction"] == 0.5
    assert result.summary["hard_negative_fraction"] == 0.5
    assert result.strata["aromatic_negative_sampled"].to_dict() == {
        STRATUM_A: 0,
        STRATUM_B: 4,
    }


# --- fill_evenly ------------------------------------------------------------------------


def test_fill_evenly_levels_then_caps() -> None:
    quotas = {"a": 10, "b": 10, "c": 10}
    # "a" has only 1, so it gives all it has; "b" and "c" share the rest equally.
    assert fill_evenly(quotas, {"a": 1, "b": 10, "c": 10}, 11) == {"a": 1, "b": 5, "c": 5}
    # Plenty everywhere: the same share of every quota.
    assert fill_evenly(quotas, {"a": 9, "b": 9, "c": 9}, 15) == {"a": 5, "b": 5, "c": 5}


@pytest.mark.parametrize("target", [0, 1, 4, 7, 13, 16])  # 16 = 2 + 5 + 9, the maximum
def test_fill_evenly_sums_and_respects_caps(target: int) -> None:
    quotas = {"a": 7, "b": 5, "c": 9, "d": 0}
    available = {"a": 2, "b": 8, "c": 10, "d": 3}
    counts = fill_evenly(quotas, available, target)
    assert sum(counts.values()) == target
    assert all(counts[key] <= min(quotas[key], available[key]) for key in quotas)
    assert counts == fill_evenly(quotas, available, target)


def test_fill_evenly_rejects_too_many() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        fill_evenly({"a": 4, "b": 4}, {"a": 1, "b": 9}, 6)


def test_fill_evenly_respects_minimum() -> None:
    quotas, available = {"a": 10, "b": 10}, {"a": 10, "b": 10}
    # "a" must give at least 6; the remaining 2 go to "b" (both at the same level 0.2
    # would give a only 2, below its minimum).
    assert fill_evenly(quotas, available, 8, minimum={"a": 6}) == {"a": 6, "b": 2}
    assert fill_evenly(quotas, available, 16, minimum={"a": 6}) == {"a": 8, "b": 8}
    with pytest.raises(ValueError, match="below the required minimum"):
        fill_evenly(quotas, available, 5, minimum={"a": 6})


# --- capacity report --------------------------------------------------------------------


def test_capacity_report_matches_hand_computation() -> None:
    result = sample_balanced(AROMATIC_FRAME, _sampling(), seed=0)
    report = capacity_report(result.strata, [3, 100], max_per_class=7)
    # Size 7: quotas A 4, B 3. At most 1 + 2 aromatic negatives; at least 1, because A
    # has only 3 negatives without an aromatic ring. Size 3: quotas A 2, B 1 (100 > max is
    # skipped).
    assert report == {
        "3": {"aromatic_negative_fraction_min": 0.0, "aromatic_negative_fraction_max": 0.6667},
        "7": {"aromatic_negative_fraction_min": 0.1429, "aromatic_negative_fraction_max": 0.4286},
    }
    assert result.summary["capacity_by_molecules_per_class"]["7"] == report["7"]
    assert result.summary["aromatic_negative_fraction_min"] == pytest.approx(1 / 7, abs=1e-4)


# --- heteroatom matching ----------------------------------------------------------------


def _heteroatom_frame() -> pd.DataFrame:
    # 8 positives (4 with 0 heteroatoms, 4 with 4); 8 negatives (2 with 0, 6 with 4).
    frame = _frame([(7, 1, 1, 8, 8), (7, 1, 0, 8, 8)])
    frame["n_heteroatoms"] = [0] * 4 + [4] * 4 + [0] * 2 + [4] * 6
    return frame


def test_strata_with_heteroatoms() -> None:
    frame = _frame([(7, 1, 1, 1, 0), (7, 1, 0, 2, 0)])
    frame["n_heteroatoms"] = [0, 3, 12]
    keys = list(assign_strata(frame, _sampling(match_heteroatoms=True)))
    assert keys == [
        "heavy_005-009|rings_1|het_00-01",
        "heavy_005-009|rings_1|het_02-03",
        "heavy_005-009|rings_1|het_10+",
    ]


@pytest.mark.parametrize(
    ("count", "expected"), [(0, "het_00-02"), (8, "het_06-08"), (9, "het_09-09"), (10, "het_10+")]
)
def test_heteroatom_bin_clamps_at_cap(count: int, expected: str) -> None:
    sampling = _sampling(match_heteroatoms=True, heteroatom_bin_width=3, heteroatom_cap=10)
    assert heteroatom_bin(count, sampling) == expected


def test_heteroatom_matching_balances_counts() -> None:
    frame = _heteroatom_frame()
    unmatched = sample_balanced(frame, _sampling(), seed=0).summary
    assert unmatched["molecules_per_class_max"] == 8
    assert unmatched["class_stats"]["0"]["n_heteroatoms_mean"] == 3.0
    assert unmatched["class_stats"]["1"]["n_heteroatoms_mean"] == 2.0

    matched = sample_balanced(frame, _sampling(match_heteroatoms=True), seed=0).summary
    assert matched["molecules_per_class_max"] == 6  # het_00-01: 2 pairs; het_04-05: 4
    stats = matched["class_stats"]
    assert stats["0"]["n_heteroatoms_mean"] == stats["1"]["n_heteroatoms_mean"]
    assert matched["match_heteroatoms"] is True


def test_heteroatom_matching_requires_column() -> None:
    with pytest.raises(ValueError, match="n_heteroatoms"):
        sample_balanced(FRAME, _sampling(match_heteroatoms=True), seed=0)


def test_aromatic_fraction_is_exact() -> None:
    # 20 negatives, 10 aromatic, quota 10. At 0.3, exactly 3 aromatic negatives for every
    # seed: the hard and remaining picks never add more.
    frame = _frame([(7, 1, 1, 10, 10), (7, 1, 0, 20, 0, 10)])
    for seed in range(5):
        result = sample_balanced(frame, _sampling(aromatic_negative_fraction=0.3), seed=seed)
        assert result.summary["aromatic_negative_fraction"] == 0.3


def test_too_few_non_aromatic_negatives_raises() -> None:
    # At 0.0, stratum A (4 negatives, 1 aromatic, quota 4) has only 3 non-aromatic ones.
    with pytest.raises(ValueError, match=r"too few without one, so at least 1 \(0\.143"):
        sample_balanced(AROMATIC_FRAME, _sampling(aromatic_negative_fraction=0.0), seed=0)


def test_unset_aromatic_fraction_ignores_aromatic_flags() -> None:
    # With the fraction unset, sampling must not depend on has_aromatic_ring (data version 1
    # behavior): flipping every negative's flag gives the same selection.
    flipped = AROMATIC_FRAME.copy()
    negatives = flipped["label"] == 0
    flipped.loc[negatives, "has_aromatic_ring"] = ~flipped.loc[negatives, "has_aromatic_ring"]
    settings = _sampling(min_hard_negative_fraction=0.5)
    first = sample_balanced(AROMATIC_FRAME, settings, seed=4).molecules["source_id"].tolist()
    second = sample_balanced(flipped, settings, seed=4).molecules["source_id"].tolist()
    assert first == second


def test_missing_aromatic_column_asks_for_stage_one() -> None:
    with pytest.raises(ValueError, match="Re-run stage 1"):
        sample_balanced(FRAME.drop(columns=["has_aromatic_ring"]), _sampling(), seed=0)


def test_output_in_source_order() -> None:
    result = sample_balanced(FRAME, _sampling(), seed=2)
    ids = [int(s.split(":")[1]) for s in result.molecules["source_id"]]
    assert ids == sorted(ids)


# --- run --------------------------------------------------------------------------------


def _config(**sampling: Any) -> DataConfig:
    return DataConfig.model_validate(
        {
            "name": "unit_test",
            "data_version": "1",
            "seed": 0,
            "source": {"path": "raw/x.sdf.gz", "release": "t", "id_property": "ChEBI ID"},
            "sampling": {"min_hard_negative_fraction": 0.0, **sampling},
        }
    )


def test_run_writes_outputs(tmp_path: Path) -> None:
    folder = tmp_path / "interim" / "unit_test"
    folder.mkdir(parents=True)
    FRAME.to_csv(folder / "molecules.csv", index=False)

    run(_config(), data_dir=tmp_path)
    sampled = pd.read_csv(folder / "sampled.csv")
    strata = pd.read_csv(folder / "sampling_strata.csv")
    summary = json.loads((folder / "sampling_summary.json").read_text(encoding="utf-8"))
    assert len(sampled) == 14
    assert set(strata.columns) >= {"stratum", "capacity", "sampled_per_class"}
    assert summary["molecules_per_class"] == 7

    with pytest.raises(FileExistsError):
        run(_config(), data_dir=tmp_path)
    run(_config(), data_dir=tmp_path, overwrite=True)


def test_run_requires_stage_one(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="stage 1"):
        run(_config(), data_dir=tmp_path)
