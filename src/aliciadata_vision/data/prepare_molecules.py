"""Stage 1 of synthetic-data generation: source SDF -> labeled, deduplicated molecule table.

Reads the source file named in a data config, verifies its SHA-256, then sanitizes,
standardizes, filters, labels, and deduplicates every record. Writes, under
``data/interim/<config name>/``:

- ``molecules.csv``: one row per kept molecule (label, audit label, metadata);
- ``excluded.csv``: every dropped record with its reason;
- ``summary.json``: counts, the source checksum, and the RDKit version.

Sampling, splitting, and rendering are later stages.

Usage::

    uv run python -m aliciadata_vision.data.prepare_molecules --config configs/data/dev.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import pandas as pd
import rdkit
from rdkit import RDLogger

from aliciadata_vision.data.chebi import SdfRecord, iter_sdf_records, verify_sha256
from aliciadata_vision.data.config import DataConfig, load_data_config
from aliciadata_vision.data.molecules import (
    Exclusion,
    ExclusionReason,
    MoleculeFeatures,
    compile_query,
    dedupe_key,
    process_mol,
)
from aliciadata_vision.utils.paths import get_data_dir

logger = logging.getLogger(__name__)

MOLECULE_COLUMNS: list[str] = [
    "record_index",
    "source_id",
    "name",
    *(field.name for field in fields(MoleculeFeatures)),
    "aromaticity_models_disagree",
    "fragments_removed",
]
EXCLUDED_COLUMNS: list[str] = ["record_index", "source_id", "name", "reason", "detail"]
OUTPUT_FILES: tuple[str, ...] = ("molecules.csv", "excluded.csv", "summary.json")


@dataclass(frozen=True)
class PreparedMolecules:
    """Result of stage 1.

    Attributes:
        molecules: Kept molecules, one row each, columns :data:`MOLECULE_COLUMNS`.
        excluded: Dropped records, columns :data:`EXCLUDED_COLUMNS`.
        summary: JSON-serializable counts and provenance.
    """

    molecules: pd.DataFrame
    excluded: pd.DataFrame
    summary: dict[str, Any]


def _exclusion_row(record: SdfRecord, exclusion: Exclusion) -> dict[str, Any]:
    return {
        "record_index": record.index,
        "source_id": record.source_id,
        "name": record.name,
        "reason": exclusion.reason.value,
        "detail": exclusion.detail,
    }


def deduplicate(molecules: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one molecule per dedupe key.

    If all molecules sharing a key have the same label, one is kept and the rest are excluded
    as duplicates. The kept one is the first in source order among those with the smallest
    absolute net charge, so a neutral form (e.g. benzoic acid) is preferred over a charged
    one (benzoate), giving more typical textbook depictions. If the labels differ, all of
    them are excluded, because the key cannot tell which structure an image would show.

    Args:
        molecules: Table with at least ``record_index``, ``source_id``, ``name``,
            ``inchikey``, and ``label``, in source order. If ``formal_charge`` is present,
            it is used to prefer neutral forms; otherwise source order alone decides.
        mode: ``inchikey`` or ``inchikey_connectivity`` (see :func:`dedupe_key`).

    Returns:
        ``(kept, excluded)``; ``excluded`` has columns :data:`EXCLUDED_COLUMNS`.
    """
    keys = molecules["inchikey"].map(lambda key: dedupe_key(str(key), mode))
    keep_mask = pd.Series(True, index=molecules.index)
    excluded_rows: list[dict[str, Any]] = []

    for key, group in molecules.groupby(keys, sort=False):
        if len(group) == 1:
            continue
        if group["label"].nunique() > 1:
            dropped = group
            reason = ExclusionReason.DUPLICATE_LABEL_CONFLICT
            detail = f"labels differ for key {key}"
        else:
            if "formal_charge" in group.columns:
                charge_rank = group["formal_charge"].abs()
                order = group.assign(_charge_rank=charge_rank).sort_values(
                    ["_charge_rank", "record_index"], kind="stable"
                )
            else:
                order = group.sort_values("record_index", kind="stable")
            dropped = group.loc[order.index[1:]]
            reason = ExclusionReason.DUPLICATE
            detail = f"kept {order['source_id'].iloc[0]}"
        for _, row in dropped.iterrows():
            excluded_rows.append(
                {
                    "record_index": row["record_index"],
                    "source_id": row["source_id"],
                    "name": row["name"],
                    "reason": reason.value,
                    "detail": detail,
                }
            )
        keep_mask[dropped.index] = False

    kept = molecules[keep_mask].reset_index(drop=True)
    return kept, pd.DataFrame(excluded_rows, columns=EXCLUDED_COLUMNS)


def prepare_records(records: Iterable[SdfRecord], config: DataConfig) -> PreparedMolecules:
    """Process source records into kept and excluded tables (no file I/O).

    Args:
        records: Source records in file order.
        config: Data config; ``filters`` and ``labeling`` are used here.
    """
    query = compile_query(config.labeling.positive_smarts)
    rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    records_read = 0

    for record in records:
        records_read += 1
        if record.mol is None:
            excluded_rows.append(_exclusion_row(record, Exclusion(ExclusionReason.PARSE_FAILED)))
            continue
        if record.source_id is None:
            excluded_rows.append(_exclusion_row(record, Exclusion(ExclusionReason.MISSING_ID)))
            continue
        try:
            result = process_mol(record.mol, config.filters, query)
        except Exception as error:  # RDKit raises several undocumented exception types
            result = Exclusion(ExclusionReason.RDKIT_ERROR, f"{type(error).__name__}: {error}")
        if isinstance(result, Exclusion):
            excluded_rows.append(_exclusion_row(record, result))
            continue
        features, fragments_removed = result
        rows.append(
            {
                "record_index": record.index,
                "source_id": record.source_id,
                "name": record.name,
                **asdict(features),
                "aromaticity_models_disagree": features.aromaticity_models_disagree,
                "fragments_removed": fragments_removed,
            }
        )

    labeled = pd.DataFrame(rows, columns=MOLECULE_COLUMNS)
    molecules, duplicate_rows = deduplicate(labeled, config.filters.dedupe_key)
    excluded = pd.concat(
        [pd.DataFrame(excluded_rows, columns=EXCLUDED_COLUMNS), duplicate_rows],
        ignore_index=True,
    )
    return PreparedMolecules(
        molecules=molecules,
        excluded=excluded,
        summary=_summarize(molecules, excluded, records_read, config),
    )


def _summarize(
    molecules: pd.DataFrame, excluded: pd.DataFrame, records_read: int, config: DataConfig
) -> dict[str, Any]:
    negatives = molecules[molecules["label"] == 0]
    return {
        "dataset_name": config.name,
        "data_version": config.data_version,
        "rdkit_version": rdkit.__version__,
        "positive_smarts": config.labeling.positive_smarts,
        "dedupe_key": config.filters.dedupe_key,
        "source": {
            "name": config.source.name,
            "path": config.source.path.as_posix(),
            "release": config.source.release,
            "sha256": config.source.sha256,
        },
        "records_read": records_read,
        "molecules_kept": len(molecules),
        "label_counts": {
            str(label): int(count)
            for label, count in molecules["label"].value_counts().sort_index().items()
        },
        "excluded_by_reason": {
            str(reason): int(count)
            for reason, count in excluded["reason"].value_counts().sort_index().items()
        },
        "aromaticity_model_disagreements": int(molecules["aromaticity_models_disagree"].sum()),
        "quinone_like": int(molecules["quinone_like"].sum()),
        "fragments_removed": int(molecules["fragments_removed"].sum()),
        "negatives_with_six_membered_ring": int(negatives["has_six_membered_ring"].sum()),
        "negatives_with_aromatic_ring": int(negatives["has_aromatic_ring"].sum()),
    }


def write_outputs(prepared: PreparedMolecules, out_dir: Path, *, overwrite: bool) -> None:
    """Write the three stage-1 files to ``out_dir``.

    Raises:
        FileExistsError: If any output file already exists and ``overwrite`` is False.
    """
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{out_dir} already contains {existing}. Re-run with --overwrite to replace them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared.molecules.to_csv(out_dir / "molecules.csv", index=False)
    prepared.excluded.to_csv(out_dir / "excluded.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(prepared.summary, indent=2) + "\n", encoding="utf-8"
    )


def run(config: DataConfig, *, data_dir: Path, overwrite: bool = False) -> PreparedMolecules:
    """Verify the source file, process it, and write outputs under ``data_dir``."""
    source_path = data_dir / config.source.path
    logger.info("Verifying %s", source_path)
    actual_sha256 = verify_sha256(source_path, config.source.sha256)
    if config.source.sha256 is None:
        logger.warning(
            "source.sha256 is not set; this file's SHA-256 is %s. Record it in the config.",
            actual_sha256,
        )

    records = iter_sdf_records(source_path, config.source.id_property, config.source.name_property)
    prepared = prepare_records(records, config)
    prepared.summary["source"]["sha256"] = actual_sha256

    out_dir = data_dir / "interim" / config.name
    write_outputs(prepared, out_dir, overwrite=overwrite)
    summary = prepared.summary
    logger.info(
        "Read %d records; kept %d molecules (labels %s); excluded %s; "
        "aromaticity-model disagreements: %d. Wrote %s",
        summary["records_read"],
        summary["molecules_kept"],
        summary["label_counts"],
        summary["excluded_by_reason"],
        summary["aromaticity_model_disagreements"],
        out_dir,
    )
    return prepared


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--config", required=True, type=Path, help="Data config YAML file.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Failures are recorded in excluded.csv, so RDKit's own per-molecule warnings are noise.
    RDLogger.DisableLog("rdApp.*")

    config = load_data_config(args.config)
    run(config, data_dir=get_data_dir(), overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
