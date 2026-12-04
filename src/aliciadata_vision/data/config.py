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

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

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
        aromatic_negative_fraction: Exact fraction of negatives that contain an
            aromatic ring (necessarily not benzene: pyridine, thiophene, ...). Every positive
            has an aromatic ring, so without this a model could separate most of the classes
            by "has any aromatic ring" (drawn as a circle, or as alternating double bonds).
            The fraction applies to all negatives together; the aromatic picks are spread
            as evenly as possible across strata (relative to their quotas), and strata
            short of aromatic negatives are made up by the others. They are taken before
            hard negatives, and later picks exclude aromatic negatives, so the fraction is
            the same in dev and full configs. The run fails if the strata cannot supply
            enough (``aromatic_negative_fraction_max`` in the sampling summary). Added in
            data version 2; ``None`` ignores aromatic rings, as data version 1 did.
        match_heteroatoms: Also match on the number of heteroatoms (non-carbon heavy
            atoms, each drawn as a text label), so label density cannot separate the
            classes. Off by default. Evaluated and not adopted (2026-12-04; see
            docs/SYSTEM_ARCHITECTURE.md, section 4, step 6); kept for reference.
        heteroatom_bin_width: Width of the heteroatom-count bins (with matching on).
        heteroatom_cap: Heteroatom counts at or above this value share one bin.
        capacity_report_sizes: ``molecules_per_class`` values for which the sampling
            summary reports the feasible range of ``aromatic_negative_fraction`` (sizes
            above the maximum are skipped; the maximum is always included).
    """

    molecules_per_class: int | Literal["max"] = "max"
    heavy_atom_bin_width: int = Field(default=5, ge=1)
    match_ring_count: bool = True
    ring_count_cap: int = Field(default=4, ge=1)
    min_hard_negative_fraction: float = Field(default=0.3, ge=0.0, le=1.0)
    aromatic_negative_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    match_heteroatoms: bool = False
    heteroatom_bin_width: int = Field(default=2, ge=1)
    heteroatom_cap: int = Field(default=10, ge=1)
    capacity_report_sizes: tuple[int, ...] = (500, 1000, 1500, 2000, 2500, 2800, 3000)

    @field_validator("capacity_report_sizes")
    @classmethod
    def _check_sizes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(size < 1 for size in value):
            raise ValueError("capacity_report_sizes must be positive integers")
        return tuple(sorted(set(value)))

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


AromaticStyle = Literal["kekule", "circle"]
Depictor = Literal["rdkit", "coordgen"]
FloatRange = tuple[float, float]


def _validate_range(value: FloatRange, *, low: float, high: float, name: str) -> FloatRange:
    """Require ``low <= value[0] <= value[1] <= high``."""
    if not (low <= value[0] <= value[1] <= high):
        raise ValueError(f"{name} must satisfy {low} <= min <= max <= {high}, got {value}")
    return value


class FontFile(_StrictModel):
    """A font file used for atom labels.

    Attributes:
        path: TrueType file, relative to the ``data/`` root (e.g. ``raw/fonts/X.ttf``).
        sha256: Expected SHA-256. When set, rendering refuses a different file; when
            ``None``, the actual hash is logged and recorded so it can be pinned.
    """

    path: Path
    sha256: str | None = None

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

    @field_serializer("path")
    def _serialize_path(self, value: Path) -> str:
        # Forward slashes on every OS, so the recorded render config (and its hash) does not
        # depend on the machine.
        return value.as_posix()


class RenderDefaults(_StrictModel):
    """Rendering values used when a randomization family is switched off.

    Close to the ACS Document 1996 drawing style (bond line about 4% of the bond length,
    double-bond spacing 18% of the bond length), so that switching a family off gives a
    conventional, textbook-like depiction. See docs/SYSTEM_ARCHITECTURE.md, section 6.

    Attributes:
        rotation_deg: Rotation of the 2D layout, in degrees (counter-clockwise).
        mirror: Mirror the 2D layout left-right.
        depictor: 2D coordinate generator.
        line_width_fraction: Bond line width as a fraction of the mean bond length.
        bond_offset_fraction: Double-bond spacing (RDKit ``multipleBondOffset``), as a
            fraction of the bond length.
        font_index: Which entry of ``render.fonts`` to use.
        font_size_fraction: RDKit ``baseFontSize`` (atom-label size relative to the bond
            length; RDKit's own default is 0.6).
        explicit_methyl: Draw terminal methyl groups as ``CH3`` labels.
        explicit_carbons: Label every carbon (``C``, ``CH``, ``CH2``, ...).
        comic: RDKit ``comicMode`` (hand-drawn look).
        padding: Blank margin around the molecule, as a fraction of the canvas.
        circle_radius_fraction: Aromatic circle radius as a fraction of the ring's inscribed
            radius (circle style only).
    """

    rotation_deg: float = Field(default=0.0, ge=0.0, le=360.0)
    mirror: bool = False
    depictor: Depictor = "rdkit"
    line_width_fraction: float = Field(default=0.042, gt=0.0, le=0.5)
    bond_offset_fraction: float = Field(default=0.18, gt=0.0, le=0.5)
    font_index: int = Field(default=0, ge=0)
    font_size_fraction: float = Field(default=0.6, gt=0.0, le=2.0)
    explicit_methyl: bool = False
    explicit_carbons: bool = False
    comic: bool = False
    padding: float = Field(default=0.05, ge=0.0, lt=0.5)
    circle_radius_fraction: float = Field(default=0.62, gt=0.0, le=1.0)


class LayoutFamily(_StrictModel):
    """Randomized 2D layout: rotation, mirror image, and coordinate generator."""

    enabled: bool = True
    rotation_deg: FloatRange = (0.0, 360.0)
    mirror_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    depictors: tuple[Depictor, ...] = ("rdkit",)

    @field_validator("rotation_deg")
    @classmethod
    def _check_rotation(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, low=0.0, high=360.0, name="rotation_deg")

    @field_validator("depictors")
    @classmethod
    def _check_depictors(cls, value: tuple[Depictor, ...]) -> tuple[Depictor, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("depictors must be non-empty and without duplicates")
        return value


class LinesFamily(_StrictModel):
    """Randomized bond line width (fraction of the mean bond length)."""

    enabled: bool = True
    width_fraction: FloatRange = (0.03, 0.08)

    @field_validator("width_fraction")
    @classmethod
    def _check(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, low=1e-3, high=0.5, name="width_fraction")


class BondSpacingFamily(_StrictModel):
    """Randomized double-bond spacing (fraction of the bond length)."""

    enabled: bool = True
    offset_fraction: FloatRange = (0.12, 0.25)

    @field_validator("offset_fraction")
    @classmethod
    def _check(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, low=1e-3, high=0.5, name="offset_fraction")


class FontFamily(_StrictModel):
    """Randomized font file (uniform over ``render.fonts``) and label size."""

    enabled: bool = True
    size_fraction: FloatRange = (0.5, 0.8)

    @field_validator("size_fraction")
    @classmethod
    def _check(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, low=0.05, high=2.0, name="size_fraction")


class AtomLabelFamily(_StrictModel):
    """Randomized atom-label conventions."""

    enabled: bool = True
    explicit_methyl_probability: float = Field(default=0.2, ge=0.0, le=1.0)
    explicit_carbon_probability: float = Field(default=0.1, ge=0.0, le=1.0)


class ComicFamily(_StrictModel):
    """Randomized hand-drawn look (RDKit ``comicMode``)."""

    enabled: bool = True
    probability: float = Field(default=0.1, ge=0.0, le=1.0)


class CanvasFamily(_StrictModel):
    """Randomized margin around the molecule (fraction of the canvas)."""

    enabled: bool = True
    padding: FloatRange = (0.03, 0.20)

    @field_validator("padding")
    @classmethod
    def _check(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, low=0.0, high=0.45, name="padding")


class CircleFamily(_StrictModel):
    """Randomized aromatic-circle radius (fraction of the ring's inscribed radius)."""

    enabled: bool = True
    radius_fraction: FloatRange = (0.55, 0.70)

    @field_validator("radius_fraction")
    @classmethod
    def _check(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, low=0.05, high=1.0, name="radius_fraction")


class RandomizationConfig(_StrictModel):
    """Render-time domain randomization, one switchable family per factor.

    A family that is off uses the matching value from ``render.defaults``. Random values are
    drawn for every family in a fixed order even when it is off, so switching one family off
    (an ablation) leaves every other family's values for each image unchanged.
    """

    layout: LayoutFamily = LayoutFamily()
    lines: LinesFamily = LinesFamily()
    bond_spacing: BondSpacingFamily = BondSpacingFamily()
    font: FontFamily = FontFamily()
    atom_labels: AtomLabelFamily = AtomLabelFamily()
    comic: ComicFamily = ComicFamily()
    canvas: CanvasFamily = CanvasFamily()
    circle: CircleFamily = CircleFamily()


class RenderConfig(_StrictModel):
    """Image rendering (stage 4). See docs/SYSTEM_ARCHITECTURE.md, section 4, step 8.

    Attributes:
        version: Version of the rendering logic and settings. Bump when rendering changes;
            independent of ``data_version``, which covers labeling and splitting.
        image_size: Width and height of each rendered PNG, in pixels.
        renders_per_molecule: Images rendered per molecule (all in the molecule's split).
        aromatic_styles: Depiction styles for aromatic rings: alternating double bonds
            (``kekule``) and/or a circle inside **every** aromatic ring (``circle``).
        style_assignment: ``balanced`` assigns styles in rotation within each split and
            class (training molecules in ``subset_rank`` order, so every learning-curve
            subset is balanced too); ``random`` draws each image's style independently.
        atom_palette: ``bw`` draws every atom label in black; ``color`` uses RDKit's
            element colors (which become different gray levels after grayscale conversion).
        stereo: ``draw`` shows wedge and hash bonds where stereochemistry is defined;
            ``strip`` removes stereochemistry before drawing.
        fonts: Font files for atom labels. Empty means RDKit's bundled FreeSans.
        min_line_width_px: Lower limit on the bond line width in pixels. Large molecules
            are drawn small, so a width set as a fraction of the bond length could otherwise
            fall below one pixel and nearly vanish (real print has a minimum line weight).
        font_px_limits: RDKit ``minFontSize`` and ``maxFontSize`` in pixels. Wide enough
            that the label-size randomization is not undone by clamping.
        defaults: Values used when a randomization family is off.
        randomization: Domain-randomization families.
    """

    version: str = Field(default="1", min_length=1)
    image_size: int = Field(default=256, ge=32)
    renders_per_molecule: int = Field(default=2, ge=1)
    aromatic_styles: tuple[AromaticStyle, ...] = ("kekule", "circle")
    style_assignment: Literal["balanced", "random"] = "balanced"
    atom_palette: Literal["bw", "color"] = "bw"
    stereo: Literal["draw", "strip"] = "draw"
    fonts: tuple[FontFile, ...] = ()
    min_line_width_px: float = Field(default=1.0, gt=0.0)
    font_px_limits: tuple[int, int] = (4, 64)
    defaults: RenderDefaults = RenderDefaults()
    randomization: RandomizationConfig = RandomizationConfig()

    @field_validator("aromatic_styles")
    @classmethod
    def _check_styles(cls, value: tuple[AromaticStyle, ...]) -> tuple[AromaticStyle, ...]:
        if not value:
            raise ValueError("aromatic_styles must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("aromatic_styles contains duplicates")
        return value

    @model_validator(mode="after")
    def _check_fonts(self) -> RenderConfig:
        n_fonts = max(len(self.fonts), 1)  # empty = one bundled font
        if self.defaults.font_index >= n_fonts:
            raise ValueError(
                f"defaults.font_index {self.defaults.font_index} is out of range for "
                f"{n_fonts} font(s)"
            )
        paths = [font.path for font in self.fonts]
        if len(set(paths)) != len(paths):
            raise ValueError("fonts contains duplicate paths")
        low, high = self.font_px_limits
        if not (1 <= low <= high):
            raise ValueError(f"font_px_limits must satisfy 1 <= min <= max, got {(low, high)}")
        return self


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
