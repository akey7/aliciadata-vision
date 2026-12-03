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
    run,
    sample_balanced,
)


def _frame(groups: list[tuple[int, int, int, int, int]]) -> pd.DataFrame:
    """Build a stage-1-like table.

    Each group is (heavy_atoms, num_rings, label, count, hard_count): ``count`` molecules of
    that size, ring count and label, of which the first ``hard_count`` have a six-membered
    ring.
    """
    rows: list[dict[str, Any]] = []
    for heavy, rings, label, count, hard_count in groups:
        for i in range(count):
            rows.append(
                {
                    "source_id": f"CHEBI:{len(rows)}",
                    "label": label,
                    "heavy_atoms": heavy,
                    "num_rings": rings,
                    "has_six_membered_ring": i < hard_count,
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
