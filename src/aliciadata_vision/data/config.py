"""Validated schema for synthetic-dataset configs (``configs/data/*.yaml``).

A data config fully determines a generated dataset: the molecule source and its exact file,
the filters, the label definition, class balancing, splitting, rendering, and the seed.
Changing the labeling or splitting logic requires bumping ``data_version``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aliciadata_vision.utils.config import load_yaml_config

# Elements that may appear in a kept molecule unless a config narrows the list.
DEFAULT_ALLOWED_ELEMENTS: tuple[str, ...] = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
# Starts with a letter or digit, so names like ".." cannot escape the data directory.
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class _StrictModel(BaseModel):
    """Base for config sections: unknown keys are errors and values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_StrictModel):
    """Where the source molecules come from.

    Attributes:
        name: Source database. Only ChEBI is supported so far.
        path: SDF file (optionally gzipped), relative to the ``data/`` root.
        release: Human-readable release identifier, e.g. the ChEBI release date or number.
        sha256: Expected SHA-256 of the file. ChEBI publishes no checksums, so this is
            recorded after the first download; when set, the loader refuses a different file.
        id_property: SDF property holding the molecule's source ID (e.g. ``CHEBI:15377``).
        name_property: Optional SDF property holding the molecule's name.
    """

    name: Literal["chebi"] = "chebi"
    path: Path
    release: str = Field(min_length=1)
    sha256: str | None = None
    id_property: str = Field(min_length=1)
    name_property: str | None = None

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not _SHA256_PATTERN.fullmatch(normalized):
            raise ValueError("sha256 must be 64 hexadecimal characters")
        return normalized

    @field_validator("path")
    @classmethod
    def _check_relative(cls, value: Path) -> Path:
        if value.is_absolute():
            raise ValueError("path must be relative to the data/ root, not absolute")
        return value


class FilterConfig(_StrictModel):
    """Which source molecules are eligible.

    Attributes:
        allowed_elements: Element symbols a molecule may contain (after keeping its largest
            fragment). Anything else (metals, boron, silicon, ...) excludes it.
        min_heavy_atoms: Smallest allowed heavy-atom count (inclusive).
        max_heavy_atoms: Largest allowed heavy-atom count (inclusive).
        keep_largest_fragment: Reduce salts and mixtures to their largest fragment.
        exclude_radicals: Exclude molecules with unpaired electrons.
        dedupe_key: What counts as a duplicate. ``inchikey`` uses the full InChIKey, so
            stereoisomers stay separate. ``inchikey_connectivity`` uses only its first block
            (atom connectivity), so stereoisomers, which render as near-identical diagrams,
            collapse to one molecule and cannot leak across splits.
    """

    allowed_elements: tuple[str, ...] = DEFAULT_ALLOWED_ELEMENTS
    min_heavy_atoms: int = Field(default=3, ge=1)
    max_heavy_atoms: int = Field(default=40, ge=1)
    keep_largest_fragment: bool = True
    exclude_radicals: bool = True
    dedupe_key: Literal["inchikey", "inchikey_connectivity"] = "inchikey_connectivity"

    @field_validator("allowed_elements")
    @classmethod
    def _check_elements(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("allowed_elements must not be empty")
        if "C" not in value:
            raise ValueError("allowed_elements must include carbon ('C')")
        if len(set(value)) != len(value):
            raise ValueError("allowed_elements contains duplicates")
        for symbol in value:
            if not re.fullmatch(r"[A-Z][a-z]?", symbol):
                raise ValueError(f"not an element symbol: {symbol!r}")
        return value

    @model_validator(mode="after")
    def _check_range(self) -> FilterConfig:
        if self.min_heavy_atoms > self.max_heavy_atoms:
            raise ValueError("min_heavy_atoms must not exceed max_heavy_atoms")
        return self


class LabelConfig(_StrictModel):
    """The label definition (see docs/SYSTEM_ARCHITECTURE.md, section 3).

    Attributes:
        positive_smarts: SMARTS query; a molecule matching it is positive (label 1).
        aromaticity_model: Aromaticity model used for labeling.
        audit_aromaticity_model: Second model compared against the first; disagreements are
            logged and counted.
    """

    positive_smarts: str = Field(default="c1ccccc1", min_length=1)
    aromaticity_model: Literal["rdkit_default"] = "rdkit_default"
    audit_aromaticity_model: Literal["simple"] = "simple"


class SamplingConfig(_StrictModel):
    """Class-balanced, confound-matched sampling of labeled molecules.

    Attributes:
        molecules_per_class: Unique molecules sampled per class (before splitting), or
            ``"max"`` for the largest count the matching allows.
        heavy_atom_bin_width: Width of the heavy-atom-count bins used for matching.
        match_ring_count: Also match on the number of rings within each bin.
        ring_count_cap: Ring counts at or above this value share one matching group, so
            rare many-ring molecules are not split into tiny groups.
        min_hard_negative_fraction: Minimum fraction of negatives that contain at least one
            six-membered ring (non-benzene), so the negative class is not dominated by
            molecules a model can reject just for lacking a hexagon.
    """

    molecules_per_class: int | Literal["max"] = "max"
    heavy_atom_bin_width: int = Field(default=5, ge=1)
    match_ring_count: bool = True
    ring_count_cap: int = Field(default=4, ge=1)
    min_hard_negative_fraction: float = Field(default=0.3, ge=0.0, le=1.0)

    @field_validator("molecules_per_class")
    @classmethod
    def _check_count(cls, value: int | Literal["max"]) -> int | Literal["max"]:
        if isinstance(value, int) and value < 1:
            raise ValueError("molecules_per_class must be a positive integer or 'max'")
        return value


class SplitConfig(_StrictModel):
    """Molecule-level train/validation/test split.

    Attributes:
        strategy: ``scaffold`` (whole Bemis-Murcko scaffolds go to one split; acyclic
            molecules are each their own group) or ``random`` (by molecule, stratified by
            class). Scaffold is the default because it tests generalization to unseen ring
            systems.
        single_ring_scaffolds: For the scaffold split, how to treat molecules with exactly
            one ring (scaffold = that ring, e.g. benzene, cyclohexane, pyridine).
            ``per_molecule`` (default) makes each its own group, like acyclic molecules, so
            simple single-ring compounds appear in every split; ``group`` keeps them grouped
            by scaffold (the strict scaffold split, kept as an ablation).
        train_fraction: Fraction of molecules in the training split.
        val_fraction: Fraction in the validation split.
        test_fraction: Fraction in the test split.
    """

    strategy: Literal["random", "scaffold"] = "scaffold"
    single_ring_scaffolds: Literal["per_molecule", "group"] = "per_molecule"
    train_fraction: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_fraction: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_fraction: float = Field(default=0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check_sum(self) -> SplitConfig:
        total = self.train_fraction + self.val_fraction + self.test_fraction
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"split fractions must sum to 1.0, got {total}")
        return self


class RenderConfig(_StrictModel):
    """Image rendering. Style randomization settings will be added with the renderer.

    Attributes:
        image_size: Width and height of each rendered PNG, in pixels.
        renders_per_molecule: Images rendered per molecule (all in the molecule's split).
        aromatic_styles: Depiction styles to cycle through: alternating double bonds
            (``kekule``) and/or a circle inside the ring (``circle``).
    """

    image_size: int = Field(default=256, ge=32)
    renders_per_molecule: int = Field(default=2, ge=1)
    aromatic_styles: tuple[Literal["kekule", "circle"], ...] = ("kekule", "circle")

    @field_validator("aromatic_styles")
    @classmethod
    def _check_styles(
        cls, value: tuple[Literal["kekule", "circle"], ...]
    ) -> tuple[Literal["kekule", "circle"], ...]:
        if not value:
            raise ValueError("aromatic_styles must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("aromatic_styles contains duplicates")
        return value


class DataConfig(_StrictModel):
    """Top-level synthetic-dataset config.

    Attributes:
        name: Dataset name; generated files go under ``data/<stage>/<name>/``.
        data_version: Version of the labeling and splitting logic. Bump when either changes.
        seed: Master seed for sampling, splitting, layout, and rendering.
    """

    name: str = Field(min_length=1)
    data_version: str = Field(min_length=1)
    seed: int = Field(ge=0)
    source: SourceConfig
    filters: FilterConfig = FilterConfig()
    labeling: LabelConfig = LabelConfig()
    sampling: SamplingConfig = SamplingConfig()
    split: SplitConfig = SplitConfig()
    render: RenderConfig = RenderConfig()

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_PATTERN.fullmatch(value):
            raise ValueError(
                "name must start with a letter or digit and contain only letters, digits, "
                "'_', '-', and '.'"
            )
        return value


def load_data_config(path: Path | str) -> DataConfig:
    """Load and validate a data config YAML file."""
    return load_yaml_config(path, DataConfig)
