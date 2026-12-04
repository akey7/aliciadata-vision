"""End-to-end smoke test of synthetic-data stages 1-4 on a tiny SDF, entirely in tmp_path.

Marked slow: CI runs the fast suite (``-m "not slow"``); run with ``uv run pytest``.
"""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from rdkit import Chem

from aliciadata_vision.data import (
    prepare_molecules,
    render_molecules,
    sample_molecules,
    split_molecules,
)
from aliciadata_vision.data.config import DataConfig

# Positive/negative pairs with the same heavy-atom bin and ring count, so stage 2 can match.
SMILES: list[tuple[str, str]] = [
    ("c1ccccc1", "benzene"),
    ("Cc1ccccc1", "toluene"),
    ("Oc1ccccc1", "phenol"),
    ("Nc1ccccc1", "aniline"),
    ("OC(=O)c1ccccc1", "benzoic acid"),
    ("c1ccc2[nH]ccc2c1", "indole"),
    ("c1ccc2ccccc2c1", "naphthalene"),
    ("c1ccc(cc1)-c1ccccc1", "biphenyl"),
    ("C1CCCCC1", "cyclohexane"),
    ("CC1CCCCC1", "methylcyclohexane"),
    ("OC1CCCCC1", "cyclohexanol"),
    ("c1ccncc1", "pyridine"),
    ("OC(=O)C1CCCCC1", "cyclohexanecarboxylic acid"),
    ("C1CC2CCC1C2", "norbornane"),
    ("C1CCC2CCCCC2C1", "decalin"),
    ("C1CCC(CC1)C1CCCCC1", "bicyclohexyl"),
]
NAME = "integration"


def _write_sdf(path: Path) -> None:
    records = []
    for i, (smiles, name) in enumerate(SMILES, start=1):
        block = Chem.MolToMolBlock(Chem.MolFromSmiles(smiles))
        records.append(f"{block}> <ChEBI ID>\nCHEBI:{i}\n\n> <ChEBI NAME>\n{name}\n\n$$$$\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("".join(records))


@pytest.mark.slow
def test_stages_1_to_4(tmp_path: Path) -> None:
    _write_sdf(tmp_path / "raw" / "chebi" / "tiny.sdf.gz")
    config = DataConfig.model_validate(
        {
            "name": NAME,
            "data_version": "1",
            "seed": 11,
            "source": {
                "path": "raw/chebi/tiny.sdf.gz",
                "release": "test",
                "id_property": "ChEBI ID",
                "name_property": "ChEBI NAME",
            },
            "render": {"image_size": 128, "renders_per_molecule": 2},
        }
    )

    prepare_molecules.run(config, data_dir=tmp_path)
    sampled = sample_molecules.run(config, data_dir=tmp_path)
    split = split_molecules.run(config, data_dir=tmp_path)
    rendered = render_molecules.run(config, data_dir=tmp_path)

    n_molecules = len(split.manifest)
    assert n_molecules == len(sampled.molecules) > 0
    out = tmp_path / "processed" / NAME
    metadata = pd.read_csv(out / "image_metadata.csv")
    summary = json.loads((out / "render_summary.json").read_text(encoding="utf-8"))
    assert len(metadata) == 2 * n_molecules == summary["images"]
    assert len(pd.read_csv(out / "render_failures.csv")) == 0
    assert set(summary["split_inheritance_checks"].values()) == {0}
    assert summary["style_max_difference_within_split_and_label"] == 0
    assert rendered.summary["rdkit_version"]

    for path in metadata["file_path"]:
        with Image.open(out / path) as image:
            assert image.mode == "L" and image.size == (128, 128)
    by_molecule = metadata.groupby("source_id")
    assert (by_molecule["aromatic_style"].nunique() == 2).all()
    assert (by_molecule["split"].nunique() == 1).all()
