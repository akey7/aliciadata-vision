"""Tests for the ChEBI SDF reader and checksum check, on small SDF files built in tmp_path."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest
from rdkit import Chem

from aliciadata_vision.data.chebi import file_sha256, iter_sdf_records, verify_sha256

SdfRecordFn = Callable[[str, dict[str, str]], str]
WriteSdfFn = Callable[[Path, list[str]], Path]


@pytest.fixture
def good(sdf_record: SdfRecordFn) -> list[str]:
    return [
        sdf_record("c1ccccc1", {"ChEBI ID": "CHEBI:16716", "ChEBI NAME": "benzene", "STAR": "3"}),
        sdf_record("c1ccncc1", {"ChEBI ID": "CHEBI:16227", "ChEBI NAME": "pyridine", "STAR": "3"}),
    ]


@pytest.mark.parametrize("filename", ["test.sdf", "test.sdf.gz"])
def test_reads_ids_names_and_molecules(
    tmp_path: Path, write_sdf: WriteSdfFn, good: list[str], filename: str
) -> None:
    path = write_sdf(tmp_path / filename, good)
    records = list(iter_sdf_records(path, "ChEBI ID", "ChEBI NAME"))
    assert [r.source_id for r in records] == ["CHEBI:16716", "CHEBI:16227"]
    assert [r.name for r in records] == ["benzene", "pyridine"]
    assert [r.index for r in records] == [0, 1]
    assert all(r.mol is not None for r in records)


def test_name_property_optional(tmp_path: Path, write_sdf: WriteSdfFn, good: list[str]) -> None:
    path = write_sdf(tmp_path / "test.sdf", good)
    records = list(iter_sdf_records(path, "ChEBI ID"))
    assert all(r.name is None for r in records)


def test_missing_id_property_lists_available(
    tmp_path: Path, write_sdf: WriteSdfFn, good: list[str]
) -> None:
    path = write_sdf(tmp_path / "test.sdf", good)
    with pytest.raises(KeyError, match="ChEBI NAME"):
        list(iter_sdf_records(path, "chebi_id"))


def test_later_record_without_id_yields_none(
    tmp_path: Path, write_sdf: WriteSdfFn, sdf_record: SdfRecordFn, good: list[str]
) -> None:
    path = write_sdf(tmp_path / "test.sdf", [*good, sdf_record("CCO", {"ChEBI NAME": "ethanol"})])
    records = list(iter_sdf_records(path, "ChEBI ID", "ChEBI NAME"))
    assert records[2].source_id is None
    assert records[2].name == "ethanol"


def test_unparseable_record_yields_none_mol(
    tmp_path: Path, write_sdf: WriteSdfFn, good: list[str]
) -> None:
    garbage = "garbage\n  not a molfile\n\nM  END\n$$$$\n"
    path = write_sdf(tmp_path / "test.sdf", [good[0], garbage, good[1]])
    records = list(iter_sdf_records(path, "ChEBI ID"))
    assert len(records) == 3
    assert records[1].mol is None
    assert records[2].source_id == "CHEBI:16227"


def test_molecules_are_not_sanitized(
    tmp_path: Path, write_sdf: WriteSdfFn, good: list[str]
) -> None:
    path = write_sdf(tmp_path / "test.sdf", good)
    mol = next(iter_sdf_records(path, "ChEBI ID")).mol
    assert mol is not None
    # Molblocks store Kekule bonds; aromaticity is only perceived on sanitization.
    assert not any(atom.GetIsAromatic() for atom in mol.GetAtoms())
    assert Chem.SanitizeMol(mol, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE
    assert all(atom.GetIsAromatic() for atom in mol.GetAtoms())


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"benzene" * 1000)
    assert file_sha256(path) == hashlib.sha256(b"benzene" * 1000).hexdigest()


def test_verify_sha256(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    assert verify_sha256(path, digest) == digest
    assert verify_sha256(path, None) == digest
    with pytest.raises(ValueError, match="mismatch"):
        verify_sha256(path, "0" * 64)


def test_verify_sha256_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_sha256(tmp_path / "nope.sdf.gz", None)
