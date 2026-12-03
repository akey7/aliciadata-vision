"""Tests for stage 3 (molecule-level splitting). Uses tmp_path only."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aliciadata_vision.data.config import DataConfig, SplitConfig
from aliciadata_vision.data.split_molecules import (
    MANIFEST_COLUMNS,
    run,
    split_groups,
    split_molecules,
    verify_split,
)

NAPHTHALENE = "c1ccc2ccccc2c1"
STRICT = SplitConfig(strategy="scaffold", single_ring_scaffolds="group")


def _frame(
    scaffold_groups: list[tuple[str, int, int, int]], acyclic_negatives: int = 0
) -> pd.DataFrame:
    """Build a stage-2-like table.

    Each scaffold group is (scaffold, label, count, num_rings). ``acyclic_negatives`` adds
    that many negatives with no scaffold (written as NaN, as after a CSV round trip).
    """
    rows: list[dict[str, Any]] = []

    def add(scaffold: object, label: int, rings: int) -> None:
        i = len(rows)
        rows.append(
            {
                "source_id": f"CHEBI:{i}",
                "name": f"m{i}",
                "smiles": f"S{i}",
                "inchikey": f"KEY{i:06d}-X-N",
                "label": label,
                "scaffold_smiles": scaffold,
                "num_rings": rings,
                "stratum": "heavy_005-009|rings_1",
            }
        )

    for scaffold, label, count, rings in scaffold_groups:
        for _ in range(count):
            add(scaffold, label, rings)
    for _ in range(acyclic_negatives):
        add(np.nan, 0, 0)
    return pd.DataFrame(rows)


def _many_groups() -> pd.DataFrame:
    # One big multi-ring positive scaffold, many small two-ring scaffolds of both classes,
    # plus acyclic negatives.
    groups = [(NAPHTHALENE, 1, 60, 2)]
    groups += [(f"pos_scaffold_{i}", 1, 1 + i % 4, 2) for i in range(60)]
    groups += [(f"neg_scaffold_{i}", 0, 1 + i % 5, 2) for i in range(50)]
    return _frame(groups, acyclic_negatives=60)


# --- groups -----------------------------------------------------------------------------


def test_scaffold_groups_and_acyclic_singletons() -> None:
    frame = _frame([(NAPHTHALENE, 1, 2, 2), ("C1CCC2CCCCC2C1", 0, 1, 2)], acyclic_negatives=2)
    groups = split_groups(frame, SplitConfig()).tolist()
    assert groups[0] == groups[1] == f"scaffold:{NAPHTHALENE}"
    assert groups[2] == "scaffold:C1CCC2CCCCC2C1"
    assert groups[3] != groups[4]
    assert all(g.startswith("acyclic:") for g in groups[3:])


def test_single_ring_molecules_are_own_groups_by_default() -> None:
    frame = _frame([("c1ccccc1", 1, 3, 1), ("C1CCCCC1", 0, 2, 1)])
    groups = split_groups(frame, SplitConfig()).tolist()
    assert len(set(groups)) == 5
    assert all(g.startswith("single_ring:") for g in groups)


def test_single_ring_molecules_grouped_in_strict_mode() -> None:
    frame = _frame([("c1ccccc1", 1, 3, 1), ("C1CCCCC1", 0, 2, 1)])
    groups = split_groups(frame, STRICT).tolist()
    assert groups == ["scaffold:c1ccccc1"] * 3 + ["scaffold:C1CCCCC1"] * 2


def test_random_groups_are_singletons() -> None:
    frame = _frame([(NAPHTHALENE, 1, 3, 2)])
    assert split_groups(frame, SplitConfig(strategy="random")).nunique() == 3


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(ValueError):
        split_groups(_frame([("x", 1, 1, 2)]), SplitConfig.model_construct(strategy="bogus"))


def test_benzene_derivatives_reach_every_split() -> None:
    # 100 single-ring benzene derivatives plus the usual groups: by default they spread
    # across all splits; in strict mode they stay together in one split.
    frame = pd.concat([_many_groups(), _frame([("c1ccccc1", 1, 100, 1)])], ignore_index=True)
    frame["source_id"] = [f"CHEBI:{i}" for i in range(len(frame))]
    frame["inchikey"] = [f"KEY{i:06d}-X-N" for i in range(len(frame))]
    benzene = frame["scaffold_smiles"] == "c1ccccc1"

    default = split_molecules(frame, SplitConfig(), seed=0).manifest
    assert set(default.loc[benzene, "split"]) == {"train", "val", "test"}

    strict = split_molecules(frame, STRICT, seed=0).manifest
    assert strict.loc[benzene, "split"].nunique() == 1
    assert strict.loc[benzene, "split_group"].nunique() == 1


# --- scaffold split ---------------------------------------------------------------------


def test_scaffold_split_has_no_leakage() -> None:
    result = split_molecules(_many_groups(), SplitConfig(strategy="scaffold"), seed=0)
    manifest = result.manifest
    assert (manifest.groupby("split_group")["split"].nunique() == 1).all()
    assert result.summary["leakage_checks"] == {
        "duplicate_source_ids": 0,
        "duplicate_inchikeys": 0,
        "groups_in_multiple_splits": 0,
        "invalid_split_values": 0,
    }


def test_scaffold_split_close_to_targets_per_class() -> None:
    frame = _many_groups()
    result = split_molecules(frame, SplitConfig(strategy="scaffold"), seed=0)
    for label in (0, 1):
        n = int((frame["label"] == label).sum())
        per_split = result.manifest[result.manifest["label"] == label]["split"].value_counts()
        assert abs(per_split["train"] / n - 0.70) < 0.05
        assert abs(per_split["val"] / n - 0.15) < 0.05
        assert abs(per_split["test"] / n - 0.15) < 0.05


def test_largest_group_goes_to_train() -> None:
    result = split_molecules(_many_groups(), SplitConfig(strategy="scaffold"), seed=5)
    largest = result.manifest[result.manifest["split_group"] == f"scaffold:{NAPHTHALENE}"]
    assert set(largest["split"]) == {"train"}


def test_split_is_reproducible() -> None:
    frame = _many_groups()
    first = split_molecules(frame, SplitConfig(), seed=1).manifest
    again = split_molecules(frame, SplitConfig(), seed=1).manifest
    pd.testing.assert_frame_equal(first, again)


# --- random split -----------------------------------------------------------------------


def test_random_split_exact_per_class() -> None:
    frame = _frame([("a", 1, 100, 2), ("b", 0, 100, 2)])
    result = split_molecules(frame, SplitConfig(strategy="random"), seed=0)
    counts = result.manifest.groupby(["split", "label"]).size()
    for label in (0, 1):
        assert counts[("train", label)] == 70
        assert counts[("val", label)] == 15
        assert counts[("test", label)] == 15


# --- subset ranks -----------------------------------------------------------------------


def test_subset_ranks_are_permutations_in_train_only() -> None:
    result = split_molecules(_many_groups(), SplitConfig(), seed=2)
    manifest = result.manifest
    assert (manifest.loc[manifest["split"] != "train", "subset_rank"] == -1).all()
    for label in (0, 1):
        ranks = manifest[(manifest["split"] == "train") & (manifest["label"] == label)]
        assert sorted(ranks["subset_rank"]) == list(range(len(ranks)))


def test_subsets_are_nested() -> None:
    manifest = split_molecules(_many_groups(), SplitConfig(), seed=2).manifest
    train = manifest[manifest["split"] == "train"]
    small = set(train.loc[train["subset_rank"] < 5, "source_id"])
    large = set(train.loc[train["subset_rank"] < 20, "source_id"])
    assert small < large


# --- verification -----------------------------------------------------------------------


def test_verify_split_detects_group_leak() -> None:
    manifest = pd.DataFrame(
        {
            "source_id": ["a", "b"],
            "inchikey": ["K1", "K2"],
            "split_group": ["scaffold:x", "scaffold:x"],
            "split": ["train", "test"],
        }
    )
    with pytest.raises(ValueError, match="groups_in_multiple_splits"):
        verify_split(manifest)


def test_verify_split_detects_duplicates() -> None:
    manifest = pd.DataFrame(
        {
            "source_id": ["a", "a"],
            "inchikey": ["K1", "K1"],
            "split_group": ["g1", "g2"],
            "split": ["train", "val"],
        }
    )
    with pytest.raises(ValueError, match="duplicate_source_ids"):
        verify_split(manifest)


# --- run --------------------------------------------------------------------------------


def _config() -> DataConfig:
    return DataConfig.model_validate(
        {
            "name": "unit_test",
            "data_version": "1",
            "seed": 0,
            "source": {"path": "raw/x.sdf.gz", "release": "t", "id_property": "ChEBI ID"},
        }
    )


def test_run_writes_manifest(tmp_path: Path) -> None:
    interim = tmp_path / "interim" / "unit_test"
    interim.mkdir(parents=True)
    _many_groups().to_csv(interim / "sampled.csv", index=False)

    run(_config(), data_dir=tmp_path)
    out_dir = tmp_path / "processed" / "unit_test"
    manifest = pd.read_csv(out_dir / "split_manifest.csv")
    summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert summary["strategy"] == "scaffold"
    assert sum(s["molecules"] for s in summary["splits"].values()) == len(manifest)

    with pytest.raises(FileExistsError):
        run(_config(), data_dir=tmp_path)
    run(_config(), data_dir=tmp_path, overwrite=True)


def test_run_requires_stage_two(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="stage 2"):
        run(_config(), data_dir=tmp_path)
