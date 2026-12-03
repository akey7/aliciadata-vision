"""Shared fixtures for unit tests: small SDF files built from SMILES in tmp_path."""

import gzip
from collections.abc import Callable
from pathlib import Path

import pytest
from rdkit import Chem

SdfRecordFn = Callable[[str, dict[str, str]], str]
WriteSdfFn = Callable[[Path, list[str]], Path]


def _sdf_record(smiles: str, props: dict[str, str]) -> str:
    """Return one SDF record (molblock + properties + terminator) for ``smiles``."""
    block = Chem.MolToMolBlock(Chem.MolFromSmiles(smiles))
    prop_text = "".join(f"> <{key}>\n{value}\n\n" for key, value in props.items())
    return f"{block}{prop_text}$$$$\n"


def _write_sdf(path: Path, records: list[str]) -> Path:
    """Write records to ``path``, gzipped if it ends in ``.gz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(records)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def sdf_record() -> SdfRecordFn:
    return _sdf_record


@pytest.fixture
def write_sdf() -> WriteSdfFn:
    return _write_sdf
