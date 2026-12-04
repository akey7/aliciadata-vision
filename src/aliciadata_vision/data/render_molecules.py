"""Stage 4 of synthetic-data generation: render every split molecule as images.

Reads ``data/processed/<config name>/split_manifest.csv`` (stage 3) and
``data/interim/<config name>/sampled.csv`` (stage 2, for per-molecule metadata), checks that
RDKit on this machine still gives each molecule the same label and InChIKey, and renders
each molecule ``render.renders_per_molecule`` times.

Every image has its own seed, derived from the config seed, the molecule's source ID, and
the render index, so it does not depend on row order, and any image can be regenerated
from its metadata row (:func:`render_from_metadata`). Images inherit their molecule's split.

Writes to ``data/processed/<config name>/``:

- ``images/<image_id>.png``: 8-bit grayscale images; ``image_id`` (e.g.
  ``CHEBI_15377_r0``) contains neither the label nor the split;
- ``image_metadata.csv``: one row per image (molecule metadata, split, every rendering
  parameter and seed, ring counts, and ring regions as JSON);
- ``render_summary.json``: versions, hashes of the fonts and split manifest, style balance,
  and per-class depiction statistics for confound checks;
- ``render_failures.csv``: molecules that could not be drawn (the run fails if any).

Usage::

    uv run python -m aliciadata_vision.data.render_molecules --config configs/data/dev.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import PIL
import rdkit
import rdkit.Chem.Draw as rdkit_draw
from rdkit import Chem, RDLogger

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.data.config import (
    AromaticStyle,
    DataConfig,
    RenderConfig,
    load_data_config,
)
from aliciadata_vision.data.depiction import (
    RenderedImage,
    RenderParams,
    render_molecule,
)
from aliciadata_vision.data.molecules import (
    Mol,
    compile_query,
    count_heteroatoms,
    dedupe_key,
    matches,
)
from aliciadata_vision.data.split_molecules import LABELS, SPLITS, verify_split
from aliciadata_vision.utils.paths import get_data_dir
from aliciadata_vision.utils.regions import regions_to_json

logger = logging.getLogger(__name__)

MANIFEST_FILE = "split_manifest.csv"
SAMPLED_FILE = "sampled.csv"
IMAGES_DIR = "images"
METADATA_FILE = "image_metadata.csv"
SUMMARY_FILE = "render_summary.json"
FAILURES_FILE = "render_failures.csv"
OUTPUT_FILES: tuple[str, ...] = (METADATA_FILE, SUMMARY_FILE, FAILURES_FILE)
BUNDLED_FONT = "rdkit:FreeSans.ttf"

# Stage-2 columns carried into the image metadata (the split manifest lacks them).
SAMPLED_COLUMNS: list[str] = [
    "heavy_atoms",
    "formal_charge",
    "has_six_membered_ring",
    # Data version 2: evaluation reports negatives with and without an aromatic ring apart.
    "has_aromatic_ring",
    "quinone_like",
    "fragments_removed",
]
PARAM_COLUMNS: list[str] = [
    "aromatic_style",
    "depictor",
    "rotation_deg",
    "mirror",
    "line_width_fraction",
    "bond_offset_fraction",
    "font_index",
    "font_size_fraction",
    "explicit_methyl",
    "explicit_carbons",
    "comic",
    "padding",
    "circle_radius_fraction",
]
METADATA_COLUMNS: list[str] = [
    "image_id",
    "file_path",
    "source_id",
    "name",
    "smiles",
    "inchikey",
    "label",
    "split",
    "split_group",
    "subset_rank",
    "stratum",
    "scaffold_smiles",
    "num_rings",
    *SAMPLED_COLUMNS,
    "n_heteroatoms",
    "render_index",
    "image_seed",
    *PARAM_COLUMNS,
    "font_file",
    "line_width_px",
    "bond_length_px",
    "n_stereo_bonds_drawn",
    "ink_fraction",
    "n_aromatic_rings",
    "n_benzene_rings",
    "n_heteroaromatic_rings",
    "n_circles_drawn",
    "n_uncircled_aromatic_bonds",
    "regions_json",
]
FAILURE_COLUMNS: list[str] = ["source_id", "render_index", "image_id", "error"]
# Distinguishes this stage's random streams from other stages that use the same seed.
_STAGE_SEED_KEY = 4
_CHEBI_ID = re.compile(r"^CHEBI:(\d+)$")
_LOG_EVERY = 1000


@dataclass(frozen=True)
class ResolvedFont:
    """A font file ready for drawing.

    Attributes:
        name: Path relative to ``data/`` as written in the config, or
            :data:`BUNDLED_FONT` for RDKit's own font.
        path: Absolute path of the file.
        sha256: SHA-256 of the file.
    """

    name: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class RenderResult:
    """Result of stage 4 (the images themselves are written as they are rendered).

    Attributes:
        metadata: One row per image, columns :data:`METADATA_COLUMNS`.
        summary: JSON-serializable versions, hashes, balance, and confound statistics.
    """

    metadata: pd.DataFrame
    summary: dict[str, Any]


# --- identifiers and seeds --------------------------------------------------------------


def source_key(source_id: str) -> int:
    """Stable integer for a source ID: the ChEBI number, else a hash of the ID."""
    match = _CHEBI_ID.fullmatch(source_id)
    if match:
        return int(match.group(1))
    return int.from_bytes(hashlib.sha256(source_id.encode("utf-8")).digest()[:8], "big")


def image_seed(seed: int, source_id: str, render_index: int) -> int:
    """Seed for one image; independent of row order and of every other image.

    Kept below 2**63 so it survives a CSV round trip as a signed 64-bit integer.
    """
    sequence = np.random.SeedSequence([seed, _STAGE_SEED_KEY, source_key(source_id), render_index])
    return int(sequence.generate_state(1, dtype=np.uint64)[0]) >> 1


def image_id(source_id: str, render_index: int) -> str:
    """File-safe image ID, e.g. ``CHEBI:15377`` render 0 -> ``CHEBI_15377_r0``."""
    return f"{re.sub(r'[^A-Za-z0-9]+', '_', source_id).strip('_')}_r{render_index}"


# --- parameters and style assignment ----------------------------------------------------


def sample_params(rng: np.random.Generator, render: RenderConfig, n_fonts: int) -> RenderParams:
    """Draw one image's rendering parameters.

    All values are drawn, in a fixed order, whether or not their family is enabled; a
    disabled family then uses ``render.defaults``. Switching one family off therefore
    leaves the other families' values for every image unchanged. The style drawn here is
    used only with ``style_assignment: random``.
    """
    fam = render.randomization
    d = render.defaults
    styles = render.aromatic_styles
    style = styles[int(rng.integers(len(styles)))]
    rotation = round(float(rng.uniform(*fam.layout.rotation_deg)), 2)
    mirror = bool(rng.random() < fam.layout.mirror_probability)
    depictor = fam.layout.depictors[int(rng.integers(len(fam.layout.depictors)))]
    line = round(float(rng.uniform(*fam.lines.width_fraction)), 4)
    offset = round(float(rng.uniform(*fam.bond_spacing.offset_fraction)), 4)
    font_index = int(rng.integers(n_fonts))
    font_size = round(float(rng.uniform(*fam.font.size_fraction)), 4)
    methyl = bool(rng.random() < fam.atom_labels.explicit_methyl_probability)
    carbons = bool(rng.random() < fam.atom_labels.explicit_carbon_probability)
    comic = bool(rng.random() < fam.comic.probability)
    padding = round(float(rng.uniform(*fam.canvas.padding)), 4)
    radius = round(float(rng.uniform(*fam.circle.radius_fraction)), 4)

    layout = fam.layout.enabled
    labels = fam.atom_labels.enabled
    return RenderParams(
        aromatic_style=style,
        depictor=depictor if layout else d.depictor,
        rotation_deg=rotation if layout else d.rotation_deg,
        mirror=mirror if layout else d.mirror,
        line_width_fraction=line if fam.lines.enabled else d.line_width_fraction,
        bond_offset_fraction=offset if fam.bond_spacing.enabled else d.bond_offset_fraction,
        font_index=font_index if fam.font.enabled else d.font_index,
        font_size_fraction=font_size if fam.font.enabled else d.font_size_fraction,
        explicit_methyl=methyl if labels else d.explicit_methyl,
        explicit_carbons=carbons if labels else d.explicit_carbons,
        comic=comic if fam.comic.enabled else d.comic,
        padding=padding if fam.canvas.enabled else d.padding,
        circle_radius_fraction=radius if fam.circle.enabled else d.circle_radius_fraction,
    )


def balanced_styles(
    molecules: pd.DataFrame, render: RenderConfig, seed: int
) -> dict[tuple[str, int], AromaticStyle]:
    """Assign depiction styles in rotation within each (split, label) group.

    Molecules are ordered within their group (training molecules by ``subset_rank``, so
    every nested learning-curve subset is balanced too; validation and test molecules in a
    seeded random order). The molecule at position ``p`` gets style
    ``styles[(p + r) % len(styles)]`` for render ``r``. With two styles and two renders,
    each molecule has one image of each style; with one render, styles alternate. Either
    way, style counts in a group differ by at most one.

    Returns:
        Mapping ``(source_id, render_index) -> style``.
    """
    rng = np.random.default_rng([seed, _STAGE_SEED_KEY, 0])
    styles = render.aromatic_styles
    assigned: dict[tuple[str, int], AromaticStyle] = {}
    for split in SPLITS:
        for label in LABELS:
            mask = (molecules["split"] == split) & (molecules["label"] == label)
            group = molecules.loc[mask].sort_values("source_id", kind="stable")
            if split == "train":
                group = group.sort_values("subset_rank", kind="stable")
            else:
                group = group.iloc[rng.permutation(len(group))]
            for position, source_id in enumerate(group["source_id"].astype(str)):
                for r in range(render.renders_per_molecule):
                    assigned[(source_id, r)] = styles[(position + r) % len(styles)]
    return assigned


# --- inputs -----------------------------------------------------------------------------


def resolve_fonts(render: RenderConfig, data_dir: Path) -> list[ResolvedFont]:
    """Locate the configured fonts and check their SHA-256 when pinned.

    With no fonts configured, RDKit's bundled FreeSans is used.

    Raises:
        FileNotFoundError: If a configured font file is missing.
        ValueError: If a pinned SHA-256 does not match.
    """
    if not render.fonts:
        path = Path(rdkit_draw.__file__).resolve().parent / "FreeSans.ttf"
        return [ResolvedFont(BUNDLED_FONT, path, file_sha256(path))]
    resolved = []
    for font in render.fonts:
        path = data_dir / font.path
        if not path.is_file():
            raise FileNotFoundError(
                f"Font file {path} not found. See docs/INSTALLATION_AND_EXECUTION.md, "
                "section 3.2 (fonts)."
            )
        actual = file_sha256(path)
        if font.sha256 is None:
            logger.warning(
                "Font %s has no pinned SHA-256; actual %s. Pin it in render.fonts.",
                font.path.as_posix(),
                actual,
            )
        elif actual != font.sha256:
            raise ValueError(
                f"SHA-256 mismatch for font {path}: expected {font.sha256}, got {actual}."
            )
        resolved.append(ResolvedFont(font.path.as_posix(), path, actual))
    return resolved


def merge_inputs(manifest: pd.DataFrame, sampled: pd.DataFrame) -> pd.DataFrame:
    """Join stage-2 metadata onto the split manifest, checking that both agree.

    Raises:
        ValueError: If a manifest molecule is missing from stage 2, or its SMILES or label
            differ between the two files.
    """
    extra = sampled[["source_id", "smiles", "label", *SAMPLED_COLUMNS]].rename(
        columns={"smiles": "_smiles_sampled", "label": "_label_sampled"}
    )
    merged = manifest.merge(extra, on="source_id", how="left", validate="one_to_one")
    missing = merged["_smiles_sampled"].isna()
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} manifest molecules are missing from {SAMPLED_FILE}, e.g. "
            f"{merged.loc[missing, 'source_id'].head(5).tolist()}"
        )
    differs = (merged["smiles"] != merged["_smiles_sampled"]) | (
        merged["label"].astype(int) != merged["_label_sampled"].astype(int)
    )
    if differs.any():
        raise ValueError(
            f"{int(differs.sum())} molecules differ between {MANIFEST_FILE} and "
            f"{SAMPLED_FILE}, e.g. {merged.loc[differs, 'source_id'].head(5).tolist()}. "
            "Re-run stages 2 and 3."
        )
    return merged.drop(columns=["_smiles_sampled", "_label_sampled"])


@dataclass(frozen=True)
class MoleculeCheck:
    """Result of :func:`check_molecules`.

    Attributes:
        n_heteroatoms: Heteroatom count per molecule (same index as the input).
        stereo_layer_differences: Source IDs whose full InChIKey from the SMILES differs
            from stage 1's only after the connectivity block (see :func:`check_molecules`).
    """

    n_heteroatoms: pd.Series[int]
    stereo_layer_differences: list[str]


def check_molecules(molecules: pd.DataFrame, query: Mol) -> MoleculeCheck:
    """Re-derive each molecule's label and InChIKey connectivity with this machine's RDKit.

    Guards against RDKit drift between the machine that ran stages 1-3 and this one. Only
    the InChIKey's first block (atom connectivity, the default dedupe key) must match:
    stage 1 computed the key from the SDF structure, including 2D coordinates, and
    stereo read from those coordinates (for example cis/trans double bonds in large rings)
    is not always kept in SMILES. Such stereo-layer differences are returned, not raised.

    Raises:
        ValueError: If any SMILES fails to parse, or its label or InChIKey connectivity
            block changed.
    """
    problems: list[str] = []
    counts: list[int] = []
    stereo_only: list[str] = []
    for source_id, smiles, label, inchikey in zip(
        molecules["source_id"],
        molecules["smiles"],
        molecules["label"].astype(int),
        molecules["inchikey"],
        strict=True,
    ):
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            problems.append(f"{source_id}: SMILES does not parse")
            counts.append(-1)
            continue
        if matches(mol, query) != label:
            problems.append(f"{source_id}: label changed")
        recomputed = str(Chem.MolToInchiKey(mol))
        if dedupe_key(recomputed, "inchikey_connectivity") != dedupe_key(
            str(inchikey), "inchikey_connectivity"
        ):
            problems.append(f"{source_id}: InChIKey connectivity changed")
        elif recomputed != str(inchikey):
            stereo_only.append(str(source_id))
        counts.append(count_heteroatoms(mol))
    if problems:
        raise ValueError(
            f"{len(problems)} molecules no longer match stages 1-3 with RDKit "
            f"{rdkit.__version__}: {problems[:10]}"
        )
    if stereo_only:
        logger.warning(
            "%d molecules have a different InChIKey stereo layer when rebuilt from SMILES "
            "(connectivity and label unchanged): %s",
            len(stereo_only),
            stereo_only[:10],
        )
    return MoleculeCheck(
        n_heteroatoms=pd.Series(counts, index=molecules.index, name="n_heteroatoms"),
        stereo_layer_differences=stereo_only,
    )


# --- rendering --------------------------------------------------------------------------


def params_from_row(row: Mapping[str, Any]) -> RenderParams:
    """Rebuild an image's :class:`RenderParams` from its metadata row."""
    style = str(row["aromatic_style"])
    if style not in ("kekule", "circle"):
        raise ValueError(f"Unknown aromatic_style in metadata: {style!r}")
    return RenderParams(
        aromatic_style=cast(AromaticStyle, style),
        depictor=str(row["depictor"]),
        rotation_deg=float(row["rotation_deg"]),
        mirror=bool(row["mirror"]),
        line_width_fraction=float(row["line_width_fraction"]),
        bond_offset_fraction=float(row["bond_offset_fraction"]),
        font_index=int(row["font_index"]),
        font_size_fraction=float(row["font_size_fraction"]),
        explicit_methyl=bool(row["explicit_methyl"]),
        explicit_carbons=bool(row["explicit_carbons"]),
        comic=bool(row["comic"]),
        padding=float(row["padding"]),
        circle_radius_fraction=float(row["circle_radius_fraction"]),
    )


def render_from_metadata(
    row: Mapping[str, Any], render: RenderConfig, fonts: Sequence[ResolvedFont], query: Mol
) -> RenderedImage:
    """Regenerate one image from its metadata row (same config and fonts)."""
    params = params_from_row(row)
    return render_molecule(
        str(row["smiles"]),
        params,
        render=render,
        font_path=fonts[params.font_index].path,
        query=query,
        draw_seed=int(row["image_seed"]),
    )


def _metadata_row(
    molecule: Mapping[str, Any],
    render_index: int,
    seed: int,
    params: RenderParams,
    font: ResolvedFont,
    image: RenderedImage,
    image_size: int,
) -> dict[str, Any]:
    ident = image_id(str(molecule["source_id"]), render_index)
    row = {column: molecule[column] for column in METADATA_COLUMNS if column in molecule}
    row.update(
        {
            "image_id": ident,
            "file_path": f"{IMAGES_DIR}/{ident}.png",
            "render_index": render_index,
            "image_seed": seed,
            **{column: getattr(params, column) for column in PARAM_COLUMNS},
            "font_file": font.name,
            "line_width_px": round(image.line_width_px, 3),
            "bond_length_px": round(image.bond_length_px, 3),
            "n_stereo_bonds_drawn": image.n_stereo_bonds_drawn,
            "ink_fraction": round(image.ink_fraction, 5),
            "n_aromatic_rings": len(image.rings.aromatic_rings),
            "n_benzene_rings": len(image.rings.benzene_rings),
            "n_heteroaromatic_rings": image.rings.n_heteroaromatic_rings,
            "n_circles_drawn": len(image.circles),
            "n_uncircled_aromatic_bonds": image.rings.n_uncircled_aromatic_bonds,
            "regions_json": regions_to_json(image.regions, (image_size, image_size)),
        }
    )
    return row


def render_images(
    molecules: pd.DataFrame,
    config: DataConfig,
    fonts: Sequence[ResolvedFont],
    images_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Render every molecule and write the PNGs to ``images_dir``.

    Args:
        molecules: Merged manifest with ``n_heteroatoms`` (see :func:`merge_inputs`).
        config: Data config (seed and render settings).
        fonts: Resolved fonts, indexed by ``RenderParams.font_index``.
        images_dir: Existing folder for the PNG files.

    Returns:
        ``(metadata, failures)``.
    """
    render = config.render
    query = compile_query(config.labeling.positive_smarts)
    styles = (
        balanced_styles(molecules, render, config.seed)
        if render.style_assignment == "balanced"
        else None
    )
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total = len(molecules) * render.renders_per_molecule
    started = time.perf_counter()
    for record in molecules.to_dict("records"):
        molecule = {str(key): value for key, value in record.items()}
        source_id = str(molecule["source_id"])
        for r in range(render.renders_per_molecule):
            seed = image_seed(config.seed, source_id, r)
            params = sample_params(np.random.default_rng(seed), render, len(fonts))
            if styles is not None:
                params = replace(params, aromatic_style=styles[(source_id, r)])
            font = fonts[params.font_index]
            try:
                image = render_molecule(
                    str(molecule["smiles"]),
                    params,
                    render=render,
                    font_path=font.path,
                    query=query,
                    draw_seed=seed,
                )
            except Exception as exc:  # RDKit raises several exception types
                failures.append(
                    {
                        "source_id": source_id,
                        "render_index": r,
                        "image_id": image_id(source_id, r),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            row = _metadata_row(molecule, r, seed, params, font, image, render.image_size)
            (images_dir / f"{row['image_id']}.png").write_bytes(image.png)
            rows.append(row)
            done = len(rows) + len(failures)
            if done % _LOG_EVERY == 0:
                logger.info("Rendered %d / %d images", done, total)
    elapsed = time.perf_counter() - started
    logger.info(
        "Rendered %d images in %.1f s (%.1f ms per image); %d failures",
        len(rows),
        elapsed,
        1000 * elapsed / max(total, 1),
        len(failures),
    )
    metadata = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    return metadata, pd.DataFrame(failures, columns=FAILURE_COLUMNS)


# --- checks and summary -----------------------------------------------------------------


def check_images(metadata: pd.DataFrame, molecules: pd.DataFrame, renders: int) -> dict[str, int]:
    """Check that images inherit their molecule's split; return the counts (all 0).

    Raises:
        ValueError: If any check fails.
    """
    expected = molecules.set_index("source_id")["split"]
    per_molecule = metadata.groupby("source_id").size().reindex(expected.index, fill_value=0)
    image_split = metadata["source_id"].map(expected)
    checks = {
        "duplicate_image_ids": int(metadata["image_id"].duplicated().sum()),
        "molecules_with_wrong_image_count": int((per_molecule != renders).sum()),
        "images_with_wrong_split": int((image_split != metadata["split"]).sum()),
        "molecules_in_multiple_splits": int(
            (metadata.groupby("source_id")["split"].nunique() > 1).sum()
        ),
        "groups_in_multiple_splits": int(
            (metadata.groupby("split_group")["split"].nunique() > 1).sum()
        ),
    }
    failed = {name: count for name, count in checks.items() if count}
    if failed:
        raise ValueError(f"Rendered images failed split-inheritance checks: {failed}")
    return checks


def style_counts(metadata: pd.DataFrame, styles: Sequence[str]) -> dict[str, Any]:
    """Image counts per split, label, and style."""
    counts: dict[str, Any] = {}
    for split in SPLITS:
        counts[split] = {}
        for label in LABELS:
            part = metadata[(metadata["split"] == split) & (metadata["label"] == label)]
            counts[split][str(label)] = {
                style: int((part["aromatic_style"] == style).sum()) for style in styles
            }
    return counts


def _max_style_difference(counts: dict[str, Any]) -> int:
    worst = 0
    for by_label in counts.values():
        for by_style in by_label.values():
            values = list(by_style.values())
            worst = max(worst, max(values) - min(values))
    return worst


def _mean(series: pd.Series[Any]) -> float:
    return round(float(series.mean()), 4) if len(series) else 0.0


def _label_stats(part: pd.DataFrame) -> dict[str, Any]:
    first = part[part["render_index"] == 0]  # one row per molecule
    circle = part[part["aromatic_style"] == "circle"]
    return {
        "images": len(part),
        "molecules": len(first),
        "mean_ink_fraction": _mean(part["ink_fraction"]),
        "mean_bond_length_px": _mean(part["bond_length_px"]),
        "mean_line_width_px": _mean(part["line_width_px"]),
        "mean_n_heteroatoms": _mean(first["n_heteroatoms"]),
        "mean_n_stereo_bonds_drawn": _mean(part["n_stereo_bonds_drawn"]),
        "fraction_images_with_stereo_bonds": _mean(part["n_stereo_bonds_drawn"] > 0),
        "fraction_molecules_with_aromatic_ring": _mean(first["n_aromatic_rings"] > 0),
        "fraction_molecules_with_heteroaromatic_ring": _mean(first["n_heteroaromatic_rings"] > 0),
        "circle_style_images": len(circle),
        "fraction_circle_images_with_a_circle": _mean(circle["n_circles_drawn"] > 0),
        "mean_circles_per_circle_image": _mean(circle["n_circles_drawn"]),
    }


def summarize(
    metadata: pd.DataFrame,
    config: DataConfig,
    fonts: Sequence[ResolvedFont],
    manifest_sha256: str,
    checks: dict[str, int],
) -> dict[str, Any]:
    """Build the JSON summary (versions, hashes, balance, confound statistics)."""
    render = config.render
    render_json = render.model_dump(mode="json")
    counts = style_counts(metadata, render.aromatic_styles)
    return {
        "dataset": config.name,
        "data_version": config.data_version,
        "render_version": render.version,
        "seed": config.seed,
        "rdkit_version": rdkit.__version__,
        "pillow_version": PIL.__version__,
        "render_config": render_json,
        "render_config_sha256": hashlib.sha256(
            json.dumps(render_json, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "split_manifest_sha256": manifest_sha256,
        "fonts": [
            {"index": i, "file": font.name, "sha256": font.sha256} for i, font in enumerate(fonts)
        ],
        "images": len(metadata),
        "molecules": int(metadata["source_id"].nunique()),
        "renders_per_molecule": render.renders_per_molecule,
        "style_assignment": render.style_assignment,
        "style_counts": counts,
        "style_max_difference_within_split_and_label": _max_style_difference(counts),
        "by_label": {
            str(label): _label_stats(metadata[metadata["label"] == label]) for label in LABELS
        },
        "uncircled_aromatic_bonds_total": int(
            metadata.loc[metadata["render_index"] == 0, "n_uncircled_aromatic_bonds"].sum()
        ),
        "split_inheritance_checks": checks,
    }


# --- files ------------------------------------------------------------------------------


def prepare_output(out_dir: Path, *, overwrite: bool) -> Path:
    """Create ``out_dir/images``; refuse (or, with ``overwrite``, clear) earlier output.

    Only this stage's files are touched: ``images/*.png`` and :data:`OUTPUT_FILES`.

    Raises:
        FileExistsError: If earlier stage-4 output exists and ``overwrite`` is False.
    """
    images_dir = out_dir / IMAGES_DIR
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    old_images = sorted(images_dir.glob("*.png")) if images_dir.is_dir() else []
    if (existing or old_images) and not overwrite:
        raise FileExistsError(
            f"{out_dir} already contains stage-4 output ({existing}, {len(old_images)} "
            "images). Re-run with --overwrite to replace it."
        )
    for path in old_images:
        path.unlink()
    for name in existing:
        (out_dir / name).unlink()
    images_dir.mkdir(parents=True, exist_ok=True)
    return images_dir


def run(config: DataConfig, *, data_dir: Path, overwrite: bool = False) -> RenderResult:
    """Render the dataset for ``config`` and write images, metadata, and summary.

    Raises:
        FileNotFoundError: If stage 2 or 3 output (or a font) is missing.
        RuntimeError: If any molecule fails to render (details in ``render_failures.csv``).
    """
    out_dir = data_dir / "processed" / config.name
    manifest_path = out_dir / MANIFEST_FILE
    sampled_path = data_dir / "interim" / config.name / SAMPLED_FILE
    for path, stage in ((manifest_path, "split_molecules"), (sampled_path, "sample_molecules")):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Run uv run python -m aliciadata_vision.data.{stage} "
                "--config <same config> first."
            )
    fonts = resolve_fonts(config.render, data_dir)
    manifest = pd.read_csv(manifest_path)
    verify_split(manifest)
    molecules = merge_inputs(manifest, pd.read_csv(sampled_path))
    query = compile_query(config.labeling.positive_smarts)
    molecule_check = check_molecules(molecules, query)
    molecules["n_heteroatoms"] = molecule_check.n_heteroatoms

    images_dir = prepare_output(out_dir, overwrite=overwrite)
    RDLogger.DisableLog("rdApp.*")
    try:
        metadata, failures = render_images(molecules, config, fonts, images_dir)
    finally:
        RDLogger.EnableLog("rdApp.*")
    failures.to_csv(out_dir / FAILURES_FILE, index=False)
    if len(failures):
        raise RuntimeError(
            f"{len(failures)} images failed to render; see {out_dir / FAILURES_FILE}. "
            f"First: {failures.iloc[0].to_dict()}"
        )

    checks = check_images(metadata, molecules, config.render.renders_per_molecule)
    summary = summarize(metadata, config, fonts, file_sha256(manifest_path), checks)
    summary["inchikey_stereo_layer_differences"] = {
        "count": len(molecule_check.stereo_layer_differences),
        "source_ids": molecule_check.stereo_layer_differences,
    }
    if (
        config.render.style_assignment == "balanced"
        and summary["style_max_difference_within_split_and_label"] > 1
    ):
        raise ValueError(f"Style assignment is unbalanced: {summary['style_counts']}")
    metadata.to_csv(out_dir / METADATA_FILE, index=False)
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Wrote %d images for %d molecules to %s",
        summary["images"],
        summary["molecules"],
        images_dir,
    )
    return RenderResult(metadata=metadata, summary=summary)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--config", required=True, type=Path, help="Data config YAML file.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing stage-4 output.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_data_config(args.config), data_dir=get_data_dir(), overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
