"""Tests for stage 4 (rendering images with metadata). Uses tmp_path only."""

import hashlib
import json
import shutil
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from aliciadata_vision.data.config import DataConfig, FilterConfig, RenderConfig
from aliciadata_vision.data.depiction import RenderParams
from aliciadata_vision.data.molecules import compile_query, process_smiles
from aliciadata_vision.data.render_molecules import (
    BUNDLED_FONT,
    METADATA_COLUMNS,
    balanced_styles,
    check_images,
    check_molecules,
    image_id,
    image_seed,
    merge_inputs,
    params_from_row,
    render_from_metadata,
    resolve_fonts,
    run,
    sample_params,
    source_key,
)
from aliciadata_vision.data.split_molecules import MANIFEST_COLUMNS
from aliciadata_vision.utils.regions import regions_from_json

QUERY = compile_query("c1ccccc1")
NAME = "unit_test"

# (source ID, SMILES, split); labels come from the structure. 4 positives, 4 negatives.
MOLECULES: list[tuple[str, str, str]] = [
    ("CHEBI:1", "c1ccccc1", "train"),
    ("CHEBI:3", "Cc1ccccc1", "train"),
    ("CHEBI:5", "c1ccc2ccccc2c1", "val"),
    ("CHEBI:7", "Oc1ccccc1", "test"),
    ("CHEBI:2", "c1ccncc1", "train"),
    ("CHEBI:4", "C1CCCCC1", "train"),
    ("CHEBI:6", "c1ccsc1", "val"),
    ("CHEBI:8", "O=C1C=CC(=O)C=C1", "test"),
]


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a stage-2 table and a stage-3 manifest for :data:`MOLECULES`."""
    sampled_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    ranks = {0: 0, 1: 0}
    for source_id, smiles, split in MOLECULES:
        result = process_smiles(smiles, FilterConfig(), QUERY)
        assert isinstance(result, tuple)
        features, fragments_removed = result
        common = {
            "source_id": source_id,
            "name": source_id.lower(),
            "smiles": features.smiles,
            "inchikey": features.inchikey,
            "label": features.label,
            "scaffold_smiles": features.scaffold_smiles,
            "num_rings": features.num_rings,
            "stratum": "heavy_005-009|rings_1",
        }
        sampled_rows.append(
            {
                **common,
                "heavy_atoms": features.heavy_atoms,
                "formal_charge": features.formal_charge,
                "has_six_membered_ring": features.has_six_membered_ring,
                "has_aromatic_ring": features.has_aromatic_ring,
                "quinone_like": features.quinone_like,
                "fragments_removed": fragments_removed,
            }
        )
        rank = -1
        if split == "train":
            rank = ranks[features.label]
            ranks[features.label] += 1
        manifest_rows.append(
            {
                **common,
                "split_group": f"molecule:{source_id}",
                "split": split,
                "subset_rank": rank,
            }
        )
    return pd.DataFrame(sampled_rows), pd.DataFrame(manifest_rows)[MANIFEST_COLUMNS]


def _config(render: dict[str, Any] | None = None) -> DataConfig:
    return DataConfig.model_validate(
        {
            "name": NAME,
            "data_version": "1",
            "seed": 7,
            "source": {"path": "raw/x.sdf", "release": "test", "id_property": "ChEBI ID"},
            "render": {"image_size": 128, **(render or {})},
        }
    )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    sampled, manifest = _tables()
    (tmp_path / "interim" / NAME).mkdir(parents=True)
    (tmp_path / "processed" / NAME).mkdir(parents=True)
    sampled.to_csv(tmp_path / "interim" / NAME / "sampled.csv", index=False)
    manifest.to_csv(tmp_path / "processed" / NAME / "split_manifest.csv", index=False)
    return tmp_path


# --- identifiers and seeds --------------------------------------------------------------


def test_source_key_and_image_id() -> None:
    assert source_key("CHEBI:15377") == 15377
    assert source_key("other:abc") == source_key("other:abc") != source_key("other:abd")
    assert image_id("CHEBI:15377", 1) == "CHEBI_15377_r1"


def test_image_seeds_are_stable_and_distinct() -> None:
    seeds = {image_seed(7, f"CHEBI:{i}", r) for i in range(50) for r in range(2)}
    assert len(seeds) == 100
    assert all(0 <= s < 2**63 for s in seeds)  # survives a CSV round trip as int64
    assert image_seed(7, "CHEBI:1", 0) == image_seed(7, "CHEBI:1", 0)
    assert image_seed(7, "CHEBI:1", 0) != image_seed(8, "CHEBI:1", 0)


# --- parameters -------------------------------------------------------------------------


def test_sample_params_deterministic_and_in_range() -> None:
    render = RenderConfig()
    first = sample_params(np.random.default_rng(1), render, 4)
    assert first == sample_params(np.random.default_rng(1), render, 4)
    assert first != sample_params(np.random.default_rng(2), render, 4)
    fam = render.randomization
    for seed in range(200):
        p = sample_params(np.random.default_rng(seed), render, 4)
        assert fam.lines.width_fraction[0] <= p.line_width_fraction <= fam.lines.width_fraction[1]
        assert fam.canvas.padding[0] <= p.padding <= fam.canvas.padding[1]
        assert 0 <= p.font_index < 4
        assert 0.0 <= p.rotation_deg <= 360.0


def test_disabled_families_use_defaults() -> None:
    off = {"enabled": False}
    render = RenderConfig.model_validate(
        {
            "randomization": {
                name: off
                for name in (
                    "layout",
                    "lines",
                    "bond_spacing",
                    "font",
                    "atom_labels",
                    "comic",
                    "canvas",
                    "circle",
                )
            }
        }
    )
    params = sample_params(np.random.default_rng(3), render, 1)
    defaults = render.defaults
    for field in fields(RenderParams):
        if field.name != "aromatic_style":
            assert getattr(params, field.name) == getattr(defaults, field.name), field.name


def test_disabling_one_family_leaves_others_unchanged() -> None:
    full = RenderConfig()
    ablated = RenderConfig.model_validate({"randomization": {"lines": {"enabled": False}}})
    for seed in range(20):
        a = sample_params(np.random.default_rng(seed), full, 3)
        b = sample_params(np.random.default_rng(seed), ablated, 3)
        assert b.line_width_fraction == ablated.defaults.line_width_fraction
        for field in fields(RenderParams):
            if field.name != "line_width_fraction":
                assert getattr(a, field.name) == getattr(b, field.name)


# --- style assignment -------------------------------------------------------------------


def _many(n_per_group: int = 9) -> pd.DataFrame:
    rows = []
    for split in ("train", "val", "test"):
        for label in (0, 1):
            for k in range(n_per_group):
                rows.append(
                    {
                        "source_id": f"CHEBI:{len(rows) + 1}",
                        "split": split,
                        "label": label,
                        "subset_rank": k if split == "train" else -1,
                    }
                )
    return pd.DataFrame(rows)


def test_two_renders_give_one_of_each_style() -> None:
    frame = _many()
    styles = balanced_styles(frame, RenderConfig(renders_per_molecule=2), seed=1)
    for source_id in frame["source_id"]:
        assert {styles[(source_id, 0)], styles[(source_id, 1)]} == {"kekule", "circle"}


def test_one_render_balanced_in_groups_and_learning_curve_prefixes() -> None:
    frame = _many()
    styles = balanced_styles(frame, RenderConfig(renders_per_molecule=1), seed=1)
    for (_, _), group in frame.groupby(["split", "label"]):
        counts = pd.Series([styles[(s, 0)] for s in group["source_id"]]).value_counts()
        assert counts.max() - counts.min() <= 1
    train = frame[(frame["split"] == "train") & (frame["label"] == 1)].sort_values("subset_rank")
    for n in range(1, len(train) + 1):
        prefix = [styles[(s, 0)] for s in train["source_id"].iloc[:n]]
        assert abs(prefix.count("kekule") - prefix.count("circle")) <= 1


def test_style_assignment_ignores_row_order() -> None:
    frame = _many()
    shuffled = frame.sample(frac=1.0, random_state=0)
    render = RenderConfig(renders_per_molecule=1)
    assert balanced_styles(frame, render, seed=1) == balanced_styles(shuffled, render, seed=1)


# --- input checks -----------------------------------------------------------------------


def test_merge_inputs_checks_agreement() -> None:
    sampled, manifest = _tables()
    merged = merge_inputs(manifest, sampled)
    assert {"heavy_atoms", "quinone_like"} <= set(merged.columns)
    bad = sampled.copy()
    bad.loc[0, "label"] = 1 - int(bad.loc[0, "label"])
    with pytest.raises(ValueError, match="differ"):
        merge_inputs(manifest, bad)
    with pytest.raises(ValueError, match="missing"):
        merge_inputs(manifest, sampled.iloc[1:])


def test_check_molecules_detects_drift() -> None:
    _, manifest = _tables()
    checked = check_molecules(manifest, QUERY)
    assert checked.n_heteroatoms.tolist()[4] == 1  # pyridine
    assert checked.stereo_layer_differences == []
    drifted = manifest.copy()
    drifted.loc[0, "label"] = 0
    with pytest.raises(ValueError, match="label changed"):
        check_molecules(drifted, QUERY)
    drifted = manifest.copy()
    drifted.loc[1, "inchikey"] = "XXXXXXXXXXXXXX-XXXXXXXXXX-N"
    with pytest.raises(ValueError, match="connectivity changed"):
        check_molecules(drifted, QUERY)


def test_stereo_layer_difference_is_reported_not_raised() -> None:
    # Stage 1 can read stereo from SDF coordinates that SMILES does not keep (e.g. ring
    # double bonds in macrocycles); only the connectivity block has to match.
    _, manifest = _tables()
    changed = manifest.copy()
    first_block = str(changed.loc[1, "inchikey"]).split("-", 1)[0]
    changed.loc[1, "inchikey"] = f"{first_block}-DZSIWSQBSA-N"
    checked = check_molecules(changed, QUERY)
    assert checked.stereo_layer_differences == [str(changed.loc[1, "source_id"])]


def test_check_images_detects_wrong_split() -> None:
    _, manifest = _tables()
    metadata = pd.DataFrame(
        {
            "image_id": [image_id(s, 0) for s in manifest["source_id"]],
            "source_id": manifest["source_id"],
            "split": manifest["split"],
            "split_group": manifest["split_group"],
        }
    )
    assert set(check_images(metadata, manifest, 1).values()) == {0}
    metadata.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="split-inheritance"):
        check_images(metadata, manifest, 1)
    with pytest.raises(ValueError, match="split-inheritance"):
        check_images(metadata.iloc[1:], manifest, 1)


# --- fonts ------------------------------------------------------------------------------


def test_bundled_font_when_none_configured(tmp_path: Path) -> None:
    (font,) = resolve_fonts(RenderConfig(), tmp_path)
    assert font.name == BUNDLED_FONT
    assert font.path.is_file()


def test_configured_fonts_checked(tmp_path: Path) -> None:
    bundled = resolve_fonts(RenderConfig(), tmp_path)[0].path
    target = tmp_path / "raw" / "fonts" / "Test.ttf"
    target.parent.mkdir(parents=True)
    shutil.copyfile(bundled, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()

    def fonts(path: str, sha256: str | None = None) -> RenderConfig:
        return RenderConfig.model_validate({"fonts": [{"path": path, "sha256": sha256}]})

    assert resolve_fonts(fonts("raw/fonts/Test.ttf", digest), tmp_path)[0].sha256 == digest
    assert resolve_fonts(fonts("raw/fonts/Test.ttf"), tmp_path)[0].sha256 == digest
    with pytest.raises(ValueError, match="mismatch"):
        resolve_fonts(fonts("raw/fonts/Test.ttf", "0" * 64), tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_fonts(fonts("raw/fonts/None.ttf"), tmp_path)


# --- full stage -------------------------------------------------------------------------


def test_run_writes_images_and_metadata(data_dir: Path) -> None:
    result = run(_config(), data_dir=data_dir)
    out = data_dir / "processed" / NAME
    metadata = pd.read_csv(out / "image_metadata.csv")
    summary = json.loads((out / "render_summary.json").read_text(encoding="utf-8"))

    assert list(metadata.columns) == METADATA_COLUMNS
    assert len(metadata) == 2 * len(MOLECULES)
    assert sorted(p.name for p in (out / "images").glob("*.png")) == sorted(
        f"{i}.png" for i in metadata["image_id"]
    )
    required = [c for c in METADATA_COLUMNS if c not in ("scaffold_smiles", "name")]
    assert not metadata[required].isna().any().any()
    for ident in metadata["image_id"]:
        assert "train" not in ident and "benzene" not in ident and "label" not in ident
    for path in metadata["file_path"]:
        with Image.open(out / path) as image:
            assert image.mode == "L" and image.size == (128, 128)

    # Every molecule has one image per style, in its manifest split.
    assert (metadata.groupby("source_id")["aromatic_style"].nunique() == 2).all()
    manifest = pd.read_csv(out / "split_manifest.csv").set_index("source_id")["split"]
    assert (metadata["source_id"].map(manifest) == metadata["split"]).all()
    assert summary["style_max_difference_within_split_and_label"] == 0
    assert set(summary["split_inheritance_checks"].values()) == {0}
    assert summary["fonts"][0]["file"] == BUNDLED_FONT
    assert summary["images"] == len(result.metadata)

    # Circles in circle style: positives always; pyridine and thiophene too.
    circle = metadata[metadata["aromatic_style"] == "circle"].set_index("source_id")
    assert (circle.loc[["CHEBI:1", "CHEBI:3", "CHEBI:5", "CHEBI:7"], "n_circles_drawn"] > 0).all()
    assert (circle.loc[["CHEBI:2", "CHEBI:6"], "n_circles_drawn"] == 1).all()
    assert (circle.loc[["CHEBI:4", "CHEBI:8"], "n_circles_drawn"] == 0).all()
    assert (metadata.loc[metadata["aromatic_style"] == "kekule", "n_circles_drawn"] == 0).all()

    # Regions: benzene regions only for positives, matching n_benzene_rings.
    for _, row in metadata.iterrows():
        size, regions = regions_from_json(row["regions_json"])
        assert size == (128, 128)
        n_benzene = sum(1 for r in regions if r.kind == "benzene")
        assert n_benzene == row["n_benzene_rings"]
        assert (n_benzene > 0) == (row["label"] == 1)


def test_any_image_can_be_regenerated_alone(data_dir: Path) -> None:
    config = _config()
    run(config, data_dir=data_dir)
    out = data_dir / "processed" / NAME
    metadata = pd.read_csv(out / "image_metadata.csv")
    fonts = resolve_fonts(config.render, data_dir)
    for _, row in metadata.sample(n=4, random_state=0).iterrows():
        regenerated = render_from_metadata(row.to_dict(), config.render, fonts, QUERY)
        assert regenerated.png == (out / str(row["file_path"])).read_bytes()
        assert params_from_row(row.to_dict()).aromatic_style == row["aromatic_style"]


def test_rendering_is_reproducible_across_runs(data_dir: Path) -> None:
    run(_config(), data_dir=data_dir)
    out = data_dir / "processed" / NAME
    first = {p.name: p.read_bytes() for p in (out / "images").glob("*.png")}
    run(_config(), data_dir=data_dir, overwrite=True)
    second = {p.name: p.read_bytes() for p in (out / "images").glob("*.png")}
    assert first == second


def test_one_render_per_molecule_alternates_styles(data_dir: Path) -> None:
    result = run(_config({"renders_per_molecule": 1}), data_dir=data_dir)
    assert len(result.metadata) == len(MOLECULES)
    assert result.summary["style_max_difference_within_split_and_label"] <= 1


def test_run_refuses_to_overwrite_and_clears_old_images(data_dir: Path) -> None:
    run(_config(), data_dir=data_dir)
    with pytest.raises(FileExistsError):
        run(_config(), data_dir=data_dir)
    run(_config({"renders_per_molecule": 1}), data_dir=data_dir, overwrite=True)
    images = list((data_dir / "processed" / NAME / "images").glob("*.png"))
    assert len(images) == len(MOLECULES)  # stale _r1 images removed
    assert all(p.stem.endswith("_r0") for p in images)


def test_run_needs_earlier_stages(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="split_molecules"):
        run(_config(), data_dir=tmp_path)
