"""Read ChEBI SDF files (optionally gzipped) and verify them against a recorded checksum."""

from __future__ import annotations

import gzip
import hashlib
import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem

from aliciadata_vision.data.molecules import Mol

_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class SdfRecord:
    """One record from an SDF file.

    Attributes:
        index: 0-based position of the record in the file.
        source_id: Value of the ID property (e.g. ``CHEBI:15377``), or None if absent.
        name: Value of the name property, or None if absent or not configured.
        mol: Unsanitized RDKit molecule, or None if RDKit could not parse the record.
    """

    index: int
    source_id: str | None
    name: str | None
    mol: Mol | None


def file_sha256(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 of a file's bytes (as stored on disk)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str | None) -> str:
    """Compute a file's SHA-256 and, if ``expected`` is given, require that it matches.

    Args:
        path: File to check.
        expected: Lowercase hex digest recorded in the config, or None to skip the check.

    Returns:
        The actual digest, so it can be recorded with the generated data.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the digest differs from ``expected``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")
    actual = file_sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}. The file is not "
            "the one recorded in the config. If you intentionally downloaded a new release, "
            "update source.sha256 and source.release in the config (and bump data_version if "
            "this changes the dataset)."
        )
    return actual


def _open_binary(path: Path) -> io.BufferedIOBase:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _get_prop(mol: Mol, name: str | None) -> str | None:
    if name is None or not mol.HasProp(name):
        return None
    value = str(mol.GetProp(name)).strip()
    return value or None


def iter_sdf_records(
    path: Path, id_property: str, name_property: str | None = None
) -> Iterator[SdfRecord]:
    """Yield every record in an SDF file, without sanitizing.

    Molecules are returned unsanitized and with explicit hydrogens kept, so the caller can
    sanitize them itself and log the reason for any failure.

    Args:
        path: ``.sdf`` or ``.sdf.gz`` file.
        id_property: SDF property holding the record ID.
        name_property: Optional SDF property holding the record name.

    Raises:
        KeyError: If the first parseable record lacks ``id_property``. The message lists
            the properties that record does have, so the config can be corrected.
    """
    checked_properties = False
    with _open_binary(path) as handle:
        supplier = Chem.ForwardSDMolSupplier(handle, sanitize=False, removeHs=False)
        for index, mol in enumerate(supplier):
            if mol is None:
                yield SdfRecord(index=index, source_id=None, name=None, mol=None)
                continue
            if not checked_properties:
                if not mol.HasProp(id_property):
                    available = sorted(str(name) for name in mol.GetPropNames())
                    raise KeyError(
                        f"SDF property {id_property!r} not found in {path} (record {index}). "
                        f"Properties present: {available}. Set source.id_property in the "
                        "data config to the right name."
                    )
                checked_properties = True
            yield SdfRecord(
                index=index,
                source_id=_get_prop(mol, id_property),
                name=_get_prop(mol, name_property),
                mol=mol,
            )
