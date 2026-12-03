"""Draw one molecule as a 2D diagram with RDKit, and locate its rings in the image.

Pure functions (no file I/O apart from reading the font file through RDKit): given a SMILES
string and a :class:`RenderParams`, :func:`render_molecule` returns a grayscale PNG plus the
pixel positions of the molecule's rings. Stage 4 (``render_molecules``) samples the
parameters and writes the files.

Aromatic depiction (see docs/SYSTEM_ARCHITECTURE.md, section 4, step 8):

- ``kekule``: RDKit's normal drawing; every aromatic ring gets alternating double bonds.
- ``circle``: **every** ring whose bonds are all aromatic (benzene, but also pyridine,
  thiophene, pyrrole, ... and each ring of a fused system) is drawn with single bonds and a
  circle inside. RDKit 2026.09 has no built-in option for this, so the circles are drawn
  here. Circling every aromatic ring, not just benzene rings, keeps "has a circle" from
  being a positive-only cue.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rdkit import Chem, rdBase
from rdkit.Chem import rdCoordGen, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D, Point3D

from aliciadata_vision.data.config import AromaticStyle, RenderConfig
from aliciadata_vision.data.molecules import Mol, is_quinone_like_ring
from aliciadata_vision.utils.regions import Point, Region, clip_box, polygon_box

# Grayscale value below which a pixel counts as ink (for the ink_fraction statistic).
INK_THRESHOLD = 128

# Region kinds written to the metadata.
BENZENE = "benzene"
HETEROAROMATIC = "heteroaromatic"
AROMATIC_OTHER = "aromatic_other"  # all-carbon aromatic ring that is not benzene (e.g. 7-ring)
QUINONE_LIKE = "quinone_like"
NONAROMATIC_6 = "nonaromatic_6"
OTHER_RING = "other_ring"

# C's srand takes an unsigned int; staying below 2**31 also fits a signed int.
_C_SEED_MODULUS = 2**31

_STEREO_BOND_DIRS = (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH, Chem.BondDir.UNKNOWN)


@dataclass(frozen=True)
class RenderParams:
    """Every per-image rendering choice. Recorded in the metadata, one column each.

    Attributes:
        aromatic_style: ``kekule`` or ``circle``.
        depictor: 2D coordinate generator (``rdkit`` or ``coordgen``).
        rotation_deg: Counter-clockwise rotation of the layout, in degrees.
        mirror: Whether the layout is mirrored left-right (before rotating).
        line_width_fraction: Bond line width as a fraction of the mean bond length.
        bond_offset_fraction: Double-bond spacing as a fraction of the bond length.
        font_index: Index into the configured font list.
        font_size_fraction: RDKit ``baseFontSize``.
        explicit_methyl: Draw terminal methyls as ``CH3``.
        explicit_carbons: Label every uncharged carbon (``C``, ``CH``, ``CH2``, ...).
        comic: RDKit ``comicMode``.
        padding: Margin around the molecule, as a fraction of the canvas.
        circle_radius_fraction: Circle radius as a fraction of the ring's inscribed radius.
    """

    aromatic_style: AromaticStyle
    depictor: str
    rotation_deg: float
    mirror: bool
    line_width_fraction: float
    bond_offset_fraction: float
    font_index: int
    font_size_fraction: float
    explicit_methyl: bool
    explicit_carbons: bool
    comic: bool
    padding: float
    circle_radius_fraction: float


@dataclass(frozen=True)
class RingAnalysis:
    """The rings of a molecule, classified for drawing and for region annotations.

    Attributes:
        benzene_rings: Atom indices (in ring order) of each match of the positive SMARTS.
        other_rings: ``(atoms, kind)`` for every other ring in RDKit's SSSR.
        aromatic_rings: ``(atoms, bonds)`` for every SSSR ring whose bonds are all
            aromatic; these get a circle in circle style.
        n_uncircled_aromatic_bonds: Aromatic bonds in no fully aromatic SSSR ring. They are
            drawn in Kekule form even in circle style (expected to be rare or zero).
    """

    benzene_rings: tuple[tuple[int, ...], ...]
    other_rings: tuple[tuple[tuple[int, ...], str], ...]
    aromatic_rings: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    n_uncircled_aromatic_bonds: int

    @property
    def n_heteroaromatic_rings(self) -> int:
        """Number of aromatic rings containing at least one non-carbon atom."""
        return sum(1 for _, kind in self.other_rings if kind == HETEROAROMATIC)


@dataclass(frozen=True)
class Circle:
    """An aromatic circle as drawn, in image pixels.

    Attributes:
        center: Circle centre ``(x, y)``.
        radius: Circle radius.
        ring_atoms: Atom indices of the ring it sits in.
    """

    center: Point
    radius: float
    ring_atoms: tuple[int, ...]


@dataclass(frozen=True)
class RenderedImage:
    """Result of :func:`render_molecule`.

    Attributes:
        png: 8-bit grayscale PNG bytes, ``image_size`` x ``image_size``.
        regions: One region per ring (benzene rings first), in image pixels.
        circles: Aromatic circles drawn (empty in Kekule style).
        rings: The molecule's ring analysis.
        bond_length_px: Mean drawn bond length between heavy atoms, in pixels.
        line_width_px: Bond line width used, in pixels.
        n_stereo_bonds_drawn: Wedge, hash, and wavy bonds in the drawing.
        ink_fraction: Fraction of pixels darker than :data:`INK_THRESHOLD`.
    """

    png: bytes
    regions: tuple[Region, ...]
    circles: tuple[Circle, ...]
    rings: RingAnalysis
    bond_length_px: float
    line_width_px: float
    n_stereo_bonds_drawn: int
    ink_fraction: float


# --- molecule-level analysis ------------------------------------------------------------


def analyze_rings(mol: Mol, query: Mol) -> RingAnalysis:
    """Classify the rings of a sanitized molecule (RDKit default aromaticity).

    Args:
        mol: Sanitized molecule with aromaticity perceived.
        query: Compiled positive SMARTS (the label definition).
    """
    matches = tuple(tuple(int(i) for i in m) for m in mol.GetSubstructMatches(query))
    benzene_sets = {frozenset(m) for m in matches}

    ring_info = mol.GetRingInfo()
    atom_rings = [tuple(int(i) for i in r) for r in ring_info.AtomRings()]
    bond_rings = [tuple(int(i) for i in r) for r in ring_info.BondRings()]

    aromatic: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    others: list[tuple[tuple[int, ...], str]] = []
    covered_bonds: set[int] = set()
    for atoms, bonds in zip(atom_rings, bond_rings, strict=True):
        is_aromatic = all(mol.GetBondWithIdx(b).GetIsAromatic() for b in bonds)
        if is_aromatic:
            aromatic.append((atoms, bonds))
            covered_bonds.update(bonds)
        if frozenset(atoms) in benzene_sets:
            continue
        others.append((atoms, _ring_kind(mol, atoms, is_aromatic)))

    uncircled = sum(
        1
        for bond in mol.GetBonds()
        if bond.GetIsAromatic() and int(bond.GetIdx()) not in covered_bonds
    )
    return RingAnalysis(
        benzene_rings=matches,
        other_rings=tuple(others),
        aromatic_rings=tuple(aromatic),
        n_uncircled_aromatic_bonds=uncircled,
    )


def _ring_kind(mol: Mol, atoms: tuple[int, ...], is_aromatic: bool) -> str:
    if is_aromatic:
        if any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in atoms):
            return HETEROAROMATIC
        return AROMATIC_OTHER
    if is_quinone_like_ring(mol, atoms):
        return QUINONE_LIKE
    if len(atoms) == 6:
        return NONAROMATIC_6
    return OTHER_RING


def count_heteroatoms(mol: Mol) -> int:
    """Number of heavy atoms that are not carbon (each is drawn with a text label)."""
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))


# --- coordinates ------------------------------------------------------------------------


def compute_coords(mol: Mol, depictor: str) -> None:
    """Compute 2D coordinates in place with the chosen generator (deterministic)."""
    if depictor == "coordgen":
        rdCoordGen.AddCoords(mol)
    elif depictor == "rdkit":
        rdDepictor.SetPreferCoordGen(False)
        rdDepictor.Compute2DCoords(mol)
    else:
        raise ValueError(f"Unknown depictor: {depictor!r}")


def transform_coords(mol: Mol, rotation_deg: float, mirror: bool) -> None:
    """Mirror (optionally) and rotate the 2D layout about its centroid, in place.

    A mirror image is a valid depiction: RDKit recomputes wedge bonds from the coordinates
    and the atoms' chiral tags when drawing, so stereochemistry stays correct.
    """
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()
    points = [conf.GetAtomPosition(i) for i in range(n_atoms)]
    cx = sum(p.x for p in points) / n_atoms
    cy = sum(p.y for p in points) / n_atoms
    theta = math.radians(rotation_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    for i, p in enumerate(points):
        x, y = p.x - cx, p.y - cy
        if mirror:
            x = -x
        conf.SetAtomPosition(i, Point3D(x * cos_t - y * sin_t, x * sin_t + y * cos_t, 0.0))


# --- drawing ----------------------------------------------------------------------------


def _carbon_label(n_hydrogens: int) -> str:
    if n_hydrogens == 0:
        return "C"
    if n_hydrogens == 1:
        return "CH"
    return f"CH<sub>{n_hydrogens}</sub>"


def drawing_mol(
    mol: Mol,
    rings: RingAnalysis,
    *,
    style: AromaticStyle,
    explicit_carbons: bool,
    strip_stereo: bool,
) -> Mol:
    """Return a copy of ``mol`` prepared for the chosen depiction (coordinates kept).

    In circle style, every bond of a fully aromatic ring becomes a single bond (the circle
    stands for the delocalized electrons), and the hydrogen counts of heteroatoms in those
    rings are pinned so that, for example, pyrrole's N is still drawn as NH and pyridine's N
    as N. The copy is not a valid chemical structure and is used only for drawing.
    """
    draw = Chem.RWMol(mol)
    h_counts = [int(atom.GetTotalNumHs()) for atom in mol.GetAtoms()]
    if strip_stereo:
        Chem.RemoveStereochemistry(draw)

    if style == "circle":
        Chem.Kekulize(draw, clearAromaticFlags=True)
        ring_atoms: set[int] = set()
        for _, bonds in rings.aromatic_rings:
            for b in bonds:
                bond = draw.GetBondWithIdx(b)
                bond.SetBondType(Chem.BondType.SINGLE)
                bond.SetIsAromatic(False)
                ring_atoms.update((int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())))
        for idx in ring_atoms:
            atom = draw.GetAtomWithIdx(idx)
            if atom.GetAtomicNum() != 6:
                atom.SetNumExplicitHs(h_counts[idx])
                atom.SetNoImplicit(True)
        draw.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            draw,
            Chem.SanitizeFlags.SANITIZE_SYMMRINGS
            | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
            | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION,
        )
    elif style != "kekule":
        raise ValueError(f"Unknown aromatic style: {style!r}")

    if explicit_carbons:
        for atom in draw.GetAtoms():
            if atom.GetAtomicNum() == 6 and atom.GetFormalCharge() == 0:
                atom.SetProp("atomLabel", _carbon_label(h_counts[int(atom.GetIdx())]))
    return draw.GetMol()


def _set_line_width(options: Any, width_px: float) -> None:
    # bondLineWidth is a float in current RDKit; older builds exposed an int.
    try:
        options.bondLineWidth = float(width_px)
    except TypeError:  # Boost.Python.ArgumentError subclasses TypeError
        options.bondLineWidth = max(1, round(width_px))


def _make_drawer(
    params: RenderParams, render: RenderConfig, font_path: Path, line_width_px: float
) -> Any:
    size = render.image_size
    drawer = rdMolDraw2D.MolDraw2DCairo(size, size)
    options = drawer.drawOptions()
    if render.atom_palette == "bw":
        options.useBWAtomPalette()
    options.clearBackground = True
    options.padding = params.padding
    options.multipleBondOffset = params.bond_offset_fraction
    options.baseFontSize = params.font_size_fraction
    options.minFontSize = render.font_px_limits[0]
    options.maxFontSize = render.font_px_limits[1]
    options.fontFile = str(font_path)
    options.explicitMethyl = params.explicit_methyl
    options.comicMode = params.comic
    options.addStereoAnnotation = False
    options.addAtomIndices = False
    options.prepareMolsBeforeDrawing = False
    options.scaleBondWidth = False
    _set_line_width(options, line_width_px)
    return drawer


def _seed_rdkit(seed: int) -> None:
    """Seed the C random generator RDKit uses (e.g. for comic-mode line jitter)."""
    rdBase.SeedRandomNumberGenerator(seed % _C_SEED_MODULUS)


def _draw_coords(drawer: Any, n_atoms: int) -> list[Point]:
    points = [drawer.GetDrawCoords(i) for i in range(n_atoms)]
    return [(float(p.x), float(p.y)) for p in points]


def _mean_bond_length(mol: Mol, coords: list[Point]) -> float:
    lengths = [
        math.dist(coords[int(b.GetBeginAtomIdx())], coords[int(b.GetEndAtomIdx())])
        for b in mol.GetBonds()
    ]
    if not lengths:
        raise ValueError("molecule has no bonds")
    return sum(lengths) / len(lengths)


def _inscribed_radius(points: list[Point], center: Point) -> float:
    """Smallest distance from ``center`` to an edge of the closed polygon ``points``."""
    best = math.inf
    for k, a in enumerate(points):
        b = points[(k + 1) % len(points)]
        ax, ay = a[0] - center[0], a[1] - center[1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        t = 0.0 if length2 == 0 else min(1.0, max(0.0, -(ax * dx + ay * dy) / length2))
        best = min(best, math.hypot(ax + t * dx, ay + t * dy))
    return best


def _draw_circles(
    drawer: Any,
    prepared: Mol,
    rings: RingAnalysis,
    radius_fraction: float,
    line_width_px: float,
) -> list[Circle]:
    """Draw one circle per fully aromatic ring, in molecule coordinates."""
    conf = prepared.GetConformer()
    drawer.SetFillPolys(False)
    drawer.SetColour((0.0, 0.0, 0.0))
    drawer.SetLineWidth(line_width_px)
    circles = []
    for atoms, _ in rings.aromatic_rings:
        points = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in atoms]
        center = (
            sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points),
        )
        radius = radius_fraction * _inscribed_radius(points, center)
        cx, cy = center
        drawer.DrawEllipse(Point2D(cx - radius, cy - radius), Point2D(cx + radius, cy + radius))
        center_px = drawer.GetDrawCoords(Point2D(cx, cy))
        edge_px = drawer.GetDrawCoords(Point2D(cx + radius, cy))
        circles.append(
            Circle(
                center=(float(center_px.x), float(center_px.y)),
                radius=math.dist(
                    (float(center_px.x), float(center_px.y)),
                    (float(edge_px.x), float(edge_px.y)),
                ),
                ring_atoms=atoms,
            )
        )
    return circles


def _regions(
    rings: RingAnalysis, coords: list[Point], line_width_px: float, image_size: int
) -> list[Region]:
    margin = line_width_px / 2.0
    size = (image_size, image_size)
    regions = []
    for atoms in rings.benzene_rings:
        polygon = tuple(coords[i] for i in atoms)
        regions.append(Region(BENZENE, clip_box(polygon_box(polygon, margin), size), polygon))
    for atoms, kind in rings.other_rings:
        polygon = tuple(coords[i] for i in atoms)
        regions.append(Region(kind, clip_box(polygon_box(polygon, margin), size), polygon))
    return regions


def _to_grayscale_png(png: bytes) -> tuple[bytes, float]:
    with Image.open(io.BytesIO(png)) as image:
        gray = image.convert("L")
    buffer = io.BytesIO()
    gray.save(buffer, format="PNG")
    ink = float((np.asarray(gray) < INK_THRESHOLD).mean())
    return buffer.getvalue(), ink


def render_molecule(
    smiles: str,
    params: RenderParams,
    *,
    render: RenderConfig,
    font_path: Path,
    query: Mol,
    draw_seed: int = 0,
) -> RenderedImage:
    """Render one molecule deterministically.

    The drawing is made twice: the first pass measures the drawn bond length in pixels, so
    the line width can be set as a fraction of it (line width does not change the layout).

    RDKit's comic mode jitters lines with the C library's random generator, whose state
    would otherwise carry over from earlier drawings in the same process. It is reseeded
    with ``draw_seed`` before each pass, so an image depends only on its own inputs.

    Args:
        smiles: Canonical SMILES of the standardized molecule.
        params: Every rendering choice for this image.
        render: Render settings (image size, palette, stereo, limits).
        font_path: TrueType file for atom labels.
        query: Compiled positive SMARTS, used to locate benzene rings.
        draw_seed: Seed for RDKit's C random generator (the image's own seed).

    Raises:
        ValueError: If the SMILES cannot be parsed.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES: {smiles!r}")
    rings = analyze_rings(mol, query)
    n_atoms = int(mol.GetNumAtoms())

    compute_coords(mol, params.depictor)
    transform_coords(mol, params.rotation_deg, params.mirror)
    draw = drawing_mol(
        mol,
        rings,
        style=params.aromatic_style,
        explicit_carbons=params.explicit_carbons,
        strip_stereo=render.stereo == "strip",
    )
    prepared = rdMolDraw2D.PrepareMolForDrawing(
        draw,
        kekulize=params.aromatic_style == "kekule",
        addChiralHs=render.stereo == "draw" and not params.explicit_carbons,
        wedgeBonds=render.stereo == "draw",
    )
    n_stereo = sum(1 for b in prepared.GetBonds() if b.GetBondDir() in _STEREO_BOND_DIRS)

    probe = _make_drawer(params, render, font_path, render.min_line_width_px)
    _seed_rdkit(draw_seed)
    probe.DrawMolecule(prepared)
    probe_length = _mean_bond_length(mol, _draw_coords(probe, n_atoms))
    line_width_px = max(params.line_width_fraction * probe_length, render.min_line_width_px)

    drawer = _make_drawer(params, render, font_path, line_width_px)
    _seed_rdkit(draw_seed)
    drawer.DrawMolecule(prepared)
    coords = _draw_coords(drawer, n_atoms)
    circles: list[Circle] = []
    if params.aromatic_style == "circle":
        circles = _draw_circles(
            drawer, prepared, rings, params.circle_radius_fraction, line_width_px
        )
    drawer.FinishDrawing()
    png, ink = _to_grayscale_png(drawer.GetDrawingText())

    return RenderedImage(
        png=png,
        regions=tuple(_regions(rings, coords, line_width_px, render.image_size)),
        circles=tuple(circles),
        rings=rings,
        bond_length_px=_mean_bond_length(mol, coords),
        line_width_px=line_width_px,
        n_stereo_bonds_drawn=n_stereo,
        ink_fraction=ink,
    )
