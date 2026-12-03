"""Tests for stage 1 (source SDF -> labeled molecule table), using tmp_path only."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aliciadata_vision.data.chebi import iter_sdf_records
from aliciadata_vision.data.config import DataConfig
from aliciadata_vision.data.prepare_molecules import (
    EXCLUDED_COLUMNS,
    MOLECULE_COLUMNS,
    deduplicate,
    prepare_records,
    run,
)

SOURCE_REL = Path("raw/chebi/test.sdf.gz")
SdfRecordFn = Callable[[str, dict[str, str]], str]
WriteSdfFn = Callable[[Path, list[str]], Path]


def _config(sha256: str | None = None, dedupe: str = "inchikey_connectivity") -> DataConfig:
    raw: dict[str, Any] = {
        "name": "unit_test",
        "data_version": "1",
        "seed": 0,
        "source": {
            "path": SOURCE_REL.as_posix(),
            "release": "test",
            "sha256": sha256,
            "id_property": "ChEBI ID",
            "name_property": "ChEBI NAME",
        },
        "filters": {"dedupe_key": dedupe},
    }
    return DataConfig.model_validate(raw)


# (ChEBI ID or None, SMILES, name), in file order.
RECORDS: list[tuple[str | None, str, str]] = [
    ("CHEBI:1", "c1ccccc1", "benzene"),
    ("CHEBI:2", "c1ccncc1", "pyridine"),
    ("CHEBI:3", "[Na+].[O-]C(=O)c1ccccc1", "sodium benzoate"),
    ("CHEBI:4", "C[C@@H](N)c1ccccc1", "(R)-1-phenylethylamine"),
    ("CHEBI:5", "C[C@H](N)c1ccccc1", "(S)-1-phenylethylamine"),
    ("CHEBI:6", "C1=CC=CC=C1", "benzene (Kekule duplicate)"),
    ("CHEBI:7", "C[Si](C)(C)c1ccccc1", "trimethylphenylsilane"),
    ("CHEBI:8", "[CH2]c1ccccc1", "benzyl radical"),
    ("CHEBI:9", "CO", "methanol"),
    ("CHEBI:10", "O=C1C=CC(=O)C=C1", "1,4-benzoquinone"),
    (None, "CCO", "no id"),
]


@pytest.fixture
def source_file(tmp_path: Path, sdf_record: SdfRecordFn, write_sdf: WriteSdfFn) -> Path:
    texts = []
    for chebi_id, smiles, name in RECORDS:
        props = {"ChEBI NAME": name}
        if chebi_id is not None:
            props = {"ChEBI ID": chebi_id, **props}
        texts.append(sdf_record(smiles, props))
    return write_sdf(tmp_path / SOURCE_REL, texts)


def _prepare(source_file: Path, **config_kwargs: Any) -> Any:
    config = _config(**config_kwargs)
    return prepare_records(iter_sdf_records(source_file, "ChEBI ID", "ChEBI NAME"), config)


def test_kept_and_excluded(source_file: Path) -> None:
    prepared = _prepare(source_file)
    kept = set(prepared.molecules["source_id"])
    assert kept == {"CHEBI:1", "CHEBI:2", "CHEBI:3", "CHEBI:4", "CHEBI:10"}

    ids = prepared.excluded["source_id"].fillna("<none>")
    reasons = dict(zip(ids, prepared.excluded["reason"], strict=True))
    assert reasons["CHEBI:5"] == "duplicate"  # stereoisomer of CHEBI:4
    assert reasons["CHEBI:6"] == "duplicate"  # Kekule benzene
    assert reasons["CHEBI:7"] == "element_not_allowed"
    assert reasons["CHEBI:8"] == "radical"
    assert reasons["CHEBI:9"] == "too_few_heavy_atoms"
    assert reasons["<none>"] == "missing_id"


def test_full_inchikey_keeps_stereoisomers(source_file: Path) -> None:
    prepared = _prepare(source_file, dedupe="inchikey")
    assert {"CHEBI:4", "CHEBI:5"} <= set(prepared.molecules["source_id"])


def test_columns_and_values(source_file: Path) -> None:
    prepared = _prepare(source_file)
    assert list(prepared.molecules.columns) == MOLECULE_COLUMNS
    assert list(prepared.excluded.columns) == EXCLUDED_COLUMNS
    by_id = prepared.molecules.set_index("source_id")
    assert by_id.loc["CHEBI:1", "label"] == 1
    assert by_id.loc["CHEBI:2", "label"] == 0
    assert bool(by_id.loc["CHEBI:3", "fragments_removed"])
    assert by_id.loc["CHEBI:3", "label"] == 1
    assert bool(by_id.loc["CHEBI:10", "quinone_like"])
    assert by_id.loc["CHEBI:10", "label"] == 0


def test_summary_counts(source_file: Path) -> None:
    summary = _prepare(source_file).summary
    assert summary["records_read"] == len(RECORDS)
    assert summary["molecules_kept"] == 5
    assert summary["label_counts"] == {"0": 2, "1": 3}
    assert summary["excluded_by_reason"]["duplicate"] == 2
    assert summary["quinone_like"] == 1
    assert summary["fragments_removed"] == 1
    assert summary["aromaticity_model_disagreements"] == 0
    json.dumps(summary)  # must be JSON-serializable


def test_dedupe_label_conflict_drops_all() -> None:
    frame = pd.DataFrame(
        {
            "record_index": [0, 1, 2],
            "source_id": ["A", "B", "C"],
            "name": ["a", "b", "c"],
            "inchikey": ["AAAA-BBBB-N", "AAAA-CCCC-N", "DDDD-EEEE-N"],
            "label": [1, 0, 1],
        }
    )
    kept, excluded = deduplicate(frame, "inchikey_connectivity")
    assert list(kept["source_id"]) == ["C"]
    assert set(excluded["reason"]) == {"duplicate_label_conflict"}
    assert set(excluded["source_id"]) == {"A", "B"}


def test_dedupe_keeps_first_in_source_order() -> None:
    frame = pd.DataFrame(
        {
            "record_index": [0, 1],
            "source_id": ["first", "second"],
            "name": ["x", "y"],
            "inchikey": ["AAAA-BBBB-N", "AAAA-BBBB-N"],
            "label": [0, 0],
        }
    )
    kept, excluded = deduplicate(frame, "inchikey")
    assert list(kept["source_id"]) == ["first"]
    assert excluded.loc[0, "detail"] == "kept first"


def test_dedupe_prefers_neutral_form() -> None:
    frame = pd.DataFrame(
        {
            "record_index": [0, 1, 2],
            "source_id": ["anion", "neutral", "cation"],
            "name": ["a", "n", "c"],
            "inchikey": ["AAAA-BBBB-M", "AAAA-BBBB-N", "AAAA-BBBB-O"],
            "label": [1, 1, 1],
            "formal_charge": [-1, 0, 1],
        }
    )
    kept, excluded = deduplicate(frame, "inchikey_connectivity")
    assert list(kept["source_id"]) == ["neutral"]
    assert set(excluded["detail"]) == {"kept neutral"}


def test_benzoic_acid_kept_over_earlier_benzoate(
    tmp_path: Path, sdf_record: SdfRecordFn, write_sdf: WriteSdfFn
) -> None:
    texts = [
        sdf_record("[O-]C(=O)c1ccccc1", {"ChEBI ID": "CHEBI:A", "ChEBI NAME": "benzoate"}),
        sdf_record("OC(=O)c1ccccc1", {"ChEBI ID": "CHEBI:B", "ChEBI NAME": "benzoic acid"}),
    ]
    path = write_sdf(tmp_path / "acid.sdf", texts)
    prepared = prepare_records(iter_sdf_records(path, "ChEBI ID", "ChEBI NAME"), _config())
    assert list(prepared.molecules["source_id"]) == ["CHEBI:B"]
    assert int(prepared.molecules["formal_charge"].iloc[0]) == 0


def test_run_writes_outputs(source_file: Path, tmp_path: Path) -> None:
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    run(_config(sha256=digest), data_dir=tmp_path)
    out_dir = tmp_path / "interim" / "unit_test"
    molecules = pd.read_csv(out_dir / "molecules.csv")
    excluded = pd.read_csv(out_dir / "excluded.csv")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(molecules) == 5
    assert len(excluded) == len(RECORDS) - 5
    assert summary["source"]["sha256"] == digest


def test_run_refuses_to_overwrite(source_file: Path, tmp_path: Path) -> None:
    run(_config(), data_dir=tmp_path)
    with pytest.raises(FileExistsError):
        run(_config(), data_dir=tmp_path)
    run(_config(), data_dir=tmp_path, overwrite=True)


def test_run_records_actual_sha_when_unset(source_file: Path, tmp_path: Path) -> None:
    prepared = run(_config(sha256=None), data_dir=tmp_path)
    expected = hashlib.sha256(source_file.read_bytes()).hexdigest()
    assert prepared.summary["source"]["sha256"] == expected


def test_run_rejects_wrong_sha(source_file: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mismatch"):
        run(_config(sha256="0" * 64), data_dir=tmp_path)
