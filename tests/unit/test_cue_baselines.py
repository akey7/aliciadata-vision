"""Tests for the shortcut-cue baselines. Synthetic metadata in memory or tmp_path only."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aliciadata_vision.data.config import DataConfig
from aliciadata_vision.evaluation.cue_baselines import (
    CUE_FEATURES,
    DERIVED_FEATURES,
    FEATURE_SETS,
    LEAKY_COLUMNS,
    LEAKY_PAIRS,
    RESULT_COLUMNS,
    Threshold,
    add_heteroatom_split,
    balanced_accuracy,
    bootstrap_ci,
    check_feature_sets,
    evaluate_cues,
    fit_threshold,
    primary_result,
    run,
)


def _ints(values: list[int]) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _floats(values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


# --- balanced accuracy and thresholds ---------------------------------------------------


def test_balanced_accuracy_hand_computed() -> None:
    y = _ints([0, 0, 0, 1])
    pred = _ints([0, 0, 1, 1])
    assert balanced_accuracy(y, pred) == pytest.approx((2 / 3 + 1) / 2)
    # Weight 2 on the misclassified negative: recall(0) = 2 / 4.
    weights = _floats([1, 1, 2, 1])
    assert balanced_accuracy(y, pred, weights) == pytest.approx((2 / 4 + 1) / 2)
    assert np.isnan(balanced_accuracy(_ints([1, 1]), _ints([1, 0])))


def test_fit_threshold_both_directions() -> None:
    x = _floats([1, 2, 3, 4])
    assert fit_threshold(x, _ints([0, 0, 1, 1])) == (Threshold(2.0, True), 1.0)
    assert fit_threshold(x, _ints([1, 1, 0, 0])) == (Threshold(2.0, False), 1.0)


def test_fit_threshold_partial_separation() -> None:
    # Best cut: x > 1 gives recall(1) = 1, recall(0) = 1/2 -> 0.75.
    threshold, score = fit_threshold(_floats([1, 2, 2, 3]), _ints([0, 0, 1, 1]))
    assert score == pytest.approx(0.75)
    assert threshold == Threshold(1.0, True)
    assert threshold.predict(_floats([0.5, 1.0, 1.5])).tolist() == [0, 0, 1]


def test_fit_threshold_constant_feature_is_chance() -> None:
    _, score = fit_threshold(_floats([0, 0, 0, 0]), _ints([0, 1, 0, 1]))
    assert score == pytest.approx(0.5)


def test_fit_threshold_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="both classes"):
        fit_threshold(_floats([1, 2]), _ints([1, 1]))


# --- bootstrap --------------------------------------------------------------------------


def test_bootstrap_ci_is_seeded_and_brackets_estimate() -> None:
    rng = np.random.default_rng(0)
    y = _ints([0, 1] * 50)
    pred = np.where(rng.random(100) < 0.8, y, 1 - y).astype(np.int64)
    groups = _ints(list(range(50)) * 2)  # two renders per molecule

    def metric(w: np.ndarray) -> float:
        return balanced_accuracy(y, pred, w)

    first = bootstrap_ci(groups, metric, n_bootstrap=200, seed=1)
    assert first == bootstrap_ci(groups, metric, n_bootstrap=200, seed=1)
    assert first[0] <= balanced_accuracy(y, pred) <= first[1]
    assert np.isnan(bootstrap_ci(groups, metric, n_bootstrap=0, seed=1)[0])


# --- evaluate_cues ----------------------------------------------------------------------


def _metadata(n_per_class: int = 40, seed: int = 0) -> pd.DataFrame:
    """Two renders (kekule, circle) per molecule; n_heteroatoms separates the classes."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    splits = ["train", "train", "val", "test"]
    for label in (0, 1):
        for i in range(n_per_class):
            split = splits[i % len(splits)]
            for style in ("kekule", "circle"):
                row: dict[str, Any] = {name: float(rng.random()) for name in CUE_FEATURES}
                row.update(
                    source_id=f"CHEBI:{label}{i:03d}",
                    label=label,
                    split=split,
                    aromatic_style=style,
                    has_aromatic_ring=True,
                    n_stereo_bonds_drawn=0,
                    # Negatives have more atom labels; in the test split this is reversed,
                    # which must not affect anything (the test split is never read).
                    n_heteroatoms=(5 + label * 3) if split != "test" else (8 - label * 3),
                    n_benzene_rings=label,
                )
                rows.append(row)
    return pd.DataFrame(rows)


def _row(results: pd.DataFrame, subset: str, name: str) -> pd.Series:
    match = results[(results["subset"] == subset) & (results["name"] == name)]
    assert len(match) == 1
    return match.iloc[0]


def test_evaluate_cues_finds_separating_cue() -> None:
    results = evaluate_cues(_metadata(), seed=0, n_bootstrap=50)
    assert list(results.columns) == RESULT_COLUMNS
    assert set(results["subset"]) == {"all", "circle", "kekule"}
    row = _row(results, "all", "n_heteroatoms")
    assert row["balanced_accuracy"] == 1.0
    assert row["roc_auc"] == 1.0
    assert row["positive_above"]  # train: positives have more heteroatoms here
    constant = _row(results, "all", "has_aromatic_ring")
    assert constant["balanced_accuracy"] == 0.5
    assert _row(results, "all", "logistic_regression:non_ring_cues")["balanced_accuracy"] == 1.0


def test_evaluate_cues_uses_train_and_val_only() -> None:
    metadata = _metadata()
    results = evaluate_cues(metadata, seed=0, n_bootstrap=0)
    row = _row(results, "all", "n_heteroatoms")
    assert row["n_fit"] == int((metadata["split"] == "train").sum())
    assert row["n_eval"] == int((metadata["split"] == "val").sum())
    # Changing the test split changes nothing.
    changed = metadata.copy()
    changed.loc[changed["split"] == "test", "label"] = 1
    pd.testing.assert_frame_equal(results, evaluate_cues(changed, seed=0, n_bootstrap=0))


def test_leaky_columns_are_never_features() -> None:
    assert not set(LEAKY_COLUMNS) & set(CUE_FEATURES)
    results = evaluate_cues(_metadata(), seed=0, n_bootstrap=0)
    assert not set(results["name"]) & set(LEAKY_COLUMNS)


def test_repository_feature_sets_have_no_leaky_pair() -> None:
    check_feature_sets(FEATURE_SETS)  # raises on a leak
    for features in FEATURE_SETS.values():
        for first, second in LEAKY_PAIRS:
            assert not (first in features and second in features)


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (("n_aromatic_rings", "n_heteroaromatic_rings"), "reconstruct the label"),
        (("n_circles_drawn", "n_heteroatoms", "n_heteroaromatic_rings"), "reconstruct"),
        (("n_heteroatoms", "n_benzene_rings"), "non-cue columns"),
    ],
)
def test_check_feature_sets_rejects_leaks(features: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_feature_sets({"bad": features})


def test_every_feature_set_is_evaluated() -> None:
    results = evaluate_cues(_metadata(), seed=0, n_bootstrap=0)
    models = set(results.loc[results["kind"] == "model", "name"])
    expected = {
        f"{model}:{name}"
        for name in FEATURE_SETS
        for model in ("logistic_regression", "gradient_boosting")
    }
    assert models == expected


def _smiles_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_id": ["A", "A", "B", "C"],
            "smiles": ["c1ccncc1", "c1ccncc1", "CC(=O)Oc1ccccc1C(=O)O", "O=C1CCCN1"],
            "n_heteroatoms": [1, 1, 4, 2],
        }
    )


def test_add_heteroatom_split_from_smiles() -> None:
    frame = _smiles_frame()
    out = add_heteroatom_split(frame)
    assert out["n_ring_heteroatoms"].tolist() == [1, 1, 0, 1]
    assert out["n_nonring_heteroatoms"].tolist() == [0, 0, 4, 1]
    assert "n_ring_heteroatoms" not in frame.columns  # input not modified


def test_add_heteroatom_split_keeps_existing_columns() -> None:
    frame = _smiles_frame().assign(n_ring_heteroatoms=9, n_nonring_heteroatoms=9)
    assert add_heteroatom_split(frame) is frame


def test_add_heteroatom_split_checks_total() -> None:
    frame = _smiles_frame()
    frame.loc[frame["source_id"] == "B", "n_heteroatoms"] = 3
    with pytest.raises(ValueError, match=r"1 molecules.*'B'"):
        add_heteroatom_split(frame)


def test_add_heteroatom_split_rejects_bad_input() -> None:
    frame = _smiles_frame()
    frame.loc[0, "smiles"] = "C1CC"  # unclosed ring
    with pytest.raises(ValueError, match="cannot parse"):
        add_heteroatom_split(frame)
    with pytest.raises(ValueError, match="smiles"):
        add_heteroatom_split(_smiles_frame().drop(columns=["smiles"]))


def test_derived_features_are_cues() -> None:
    assert set(DERIVED_FEATURES) <= set(CUE_FEATURES)


def test_evaluate_cues_requires_columns() -> None:
    with pytest.raises(ValueError, match="n_heteroatoms"):
        evaluate_cues(_metadata().drop(columns=["n_heteroatoms"]), seed=0, n_bootstrap=0)


def test_evaluate_cues_requires_both_classes() -> None:
    metadata = _metadata()
    metadata = metadata[~((metadata["split"] == "val") & (metadata["label"] == 0))]
    with pytest.raises(ValueError, match="lacks a class"):
        evaluate_cues(metadata, seed=0, n_bootstrap=0)


def test_primary_result() -> None:
    primary = primary_result(evaluate_cues(_metadata(), seed=0, n_bootstrap=20))
    assert primary["name"] == "n_heteroatoms"
    assert primary["balanced_accuracy"] == 1.0
    assert len(primary["ci95"]) == 2


# --- run --------------------------------------------------------------------------------


def _config() -> DataConfig:
    return DataConfig.model_validate(
        {
            "name": "unit_test",
            "data_version": "2",
            "seed": 0,
            "source": {"path": "raw/x.sdf.gz", "release": "t", "id_property": "ChEBI ID"},
        }
    )


def test_run_writes_outputs(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "processed" / "unit_test"
    folder.mkdir(parents=True)
    _metadata().to_csv(folder / "image_metadata.csv", index=False)
    (folder / "render_summary.json").write_text('{"render_version": "2"}', encoding="utf-8")
    out = tmp_path / "output"

    run(_config(), data_dir=tmp_path / "data", output_dir=out, n_bootstrap=10)
    result_dir = out / "cue_baselines" / "unit_test"
    table = pd.read_csv(result_dir / "cue_baselines.csv")
    summary = json.loads((result_dir / "cue_baselines.json").read_text(encoding="utf-8"))
    assert len(table) == len(summary["results"])
    assert summary["test_split_used"] is False
    assert summary["render_version"] == "2"
    assert summary["primary"]["name"] == "n_heteroatoms"
    assert "python" in summary["environment"]

    with pytest.raises(FileExistsError):
        run(_config(), data_dir=tmp_path / "data", output_dir=out, n_bootstrap=10)
    run(_config(), data_dir=tmp_path / "data", output_dir=out, n_bootstrap=10, overwrite=True)


def test_run_requires_stage_four(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="stage 4"):
        run(_config(), data_dir=tmp_path, output_dir=tmp_path / "output")
