"""Tests for drawing single molecules (depiction styles, circles, regions). tmp_path only."""

import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from rdkit import Chem

from aliciadata_vision.data.config import RenderConfig
from aliciadata_vision.data.depiction import (
    BENZENE,
    HETEROAROMATIC,
    NONAROMATIC_6,
    QUINONE_LIKE,
    RenderedImage,
    RenderParams,
    analyze_rings,
    compute_coords,
    count_heteroatoms,
    drawing_mol,
    render_molecule,
    transform_coords,
)
from aliciadata_vision.data.molecules import compile_query
from aliciadata_vision.data.render_molecules import resolve_fonts
from aliciadata_vision.utils.regions import Point, rasterize

QUERY = compile_query("c1ccccc1")
RENDER = RenderConfig(image_size=192)
FONT = resolve_fonts(RENDER, Path())[0].path  # RDKit's bundled font
PARAMS = RenderParams(
    aromatic_style="kekule",
    depictor="rdkit",
    rotation_deg=0.0,
    mirror=False,
    line_width_fraction=0.05,
    bond_offset_fraction=0.18,
    font_index=0,
    font_size_fraction=0.6,
    explicit_methyl=False,
    explicit_carbons=False,
    comic=False,
    padding=0.05,
    circle_radius_fraction=0.62,
)

# (SMILES, benzene rings, fully aromatic rings) - circle style draws one circle per
# aromatic ring, including heteroaromatic rings of negatives.
AROMATIC_CASES = [
    ("c1ccccc1", 1, 1),
    ("Cc1ccccc1", 1, 1),
    ("c1ccncc1", 0, 1),  # pyridine (negative)
    ("c1ccsc1", 0, 1),  # thiophene (negative)
    ("c1cc[nH]c1", 0, 1),  # pyrrole (negative)
    ("c1ccc2ccccc2c1", 2, 2),  # naphthalene
    ("c1ccc2[nH]ccc2c1", 1, 2),  # indole
    ("c1ccc(-c2ccccn2)cc1", 1, 2),  # 2-phenylpyridine
    ("C1CCCCC1", 0, 0),  # cyclohexane
]


def _render(smiles: str, **changes: object) -> RenderedImage:
    params = replace(PARAMS, **changes)  # type: ignore[arg-type]
    return render_molecule(smiles, params, render=RENDER, font_path=FONT, query=QUERY)


def _image(rendered: RenderedImage) -> Image.Image:
    return Image.open(io.BytesIO(rendered.png))


def _inside(point: Point, polygon: tuple[Point, ...]) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = point
    inside = False
    for k, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(k + 1) % len(polygon)]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


# --- ring analysis ----------------------------------------------------------------------


@pytest.mark.parametrize(("smiles", "n_benzene", "n_aromatic"), AROMATIC_CASES)
def test_ring_counts(smiles: str, n_benzene: int, n_aromatic: int) -> None:
    rings = analyze_rings(Chem.MolFromSmiles(smiles), QUERY)
    assert len(rings.benzene_rings) == n_benzene
    assert len(rings.aromatic_rings) == n_aromatic
    assert rings.n_uncircled_aromatic_bonds == 0


@pytest.mark.parametrize(
    ("smiles", "kind"),
    [
        ("c1ccncc1", HETEROAROMATIC),
        ("c1ccoc1", HETEROAROMATIC),
        ("C1CCCCC1", NONAROMATIC_6),
        ("O=C1C=CC(=O)C=C1", QUINONE_LIKE),
    ],
)
def test_other_ring_kinds(smiles: str, kind: str) -> None:
    rings = analyze_rings(Chem.MolFromSmiles(smiles), QUERY)
    assert [k for _, k in rings.other_rings] == [kind]


def test_anthraquinone_rings() -> None:
    rings = analyze_rings(Chem.MolFromSmiles("O=C1c2ccccc2C(=O)c2ccccc12"), QUERY)
    assert len(rings.benzene_rings) == 2
    assert [k for _, k in rings.other_rings] == [QUINONE_LIKE]


def test_count_heteroatoms() -> None:
    assert count_heteroatoms(Chem.MolFromSmiles("OC(=O)c1ccncc1")) == 3


# --- coordinates and drawing molecule ---------------------------------------------------


def _coords(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    return np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(3)])


def test_full_rotation_and_double_mirror_are_identity() -> None:
    mol = Chem.MolFromSmiles("CC(=O)Nc1ccccc1")
    compute_coords(mol, "rdkit")
    transform_coords(mol, 0.0, False)  # centre only
    before = _coords(mol)
    transform_coords(mol, 360.0, True)
    transform_coords(mol, 0.0, True)
    assert np.allclose(_coords(mol), before, atol=1e-6)


def test_coordinates_are_deterministic() -> None:
    first, second = Chem.MolFromSmiles("CCOc1ccccc1"), Chem.MolFromSmiles("CCOc1ccccc1")
    compute_coords(first, "rdkit")
    compute_coords(second, "rdkit")
    assert np.allclose(_coords(first), _coords(second))


def test_unknown_depictor_rejected() -> None:
    with pytest.raises(ValueError, match="depictor"):
        compute_coords(Chem.MolFromSmiles("CCO"), "chemdraw")


def _draw_copy(smiles: str, style: str = "circle", **kwargs: bool) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    rings = analyze_rings(mol, QUERY)
    options = {"explicit_carbons": False, "strip_stereo": False, **kwargs}
    return drawing_mol(mol, rings, style=style, **options)  # type: ignore[arg-type]


def test_circle_copy_has_single_ring_bonds() -> None:
    draw = _draw_copy("c1ccc2[nH]ccc2c1")
    for bond in draw.GetBonds():
        assert bond.GetBondType() == Chem.BondType.SINGLE
        assert not bond.GetIsAromatic()


def test_circle_copy_keeps_heteroatom_hydrogens() -> None:
    pyrrole = _draw_copy("c1cc[nH]c1")
    nitrogen = next(a for a in pyrrole.GetAtoms() if a.GetSymbol() == "N")
    assert nitrogen.GetTotalNumHs() == 1  # still drawn as NH
    pyridine = _draw_copy("c1ccncc1")
    nitrogen = next(a for a in pyridine.GetAtoms() if a.GetSymbol() == "N")
    assert nitrogen.GetTotalNumHs() == 0  # still drawn as N


def test_kekule_copy_unchanged_bond_orders() -> None:
    draw = _draw_copy("Cc1ccccc1", style="kekule")
    assert sum(1 for b in draw.GetBonds() if b.GetIsAromatic()) == 6


def test_explicit_carbon_labels() -> None:
    draw = _draw_copy("CC(C)=O", style="kekule", explicit_carbons=True)
    labels = [a.GetProp("atomLabel") for a in draw.GetAtoms() if a.GetSymbol() == "C"]
    assert labels == ["CH<sub>3</sub>", "C", "CH<sub>3</sub>"]


# --- rendered images --------------------------------------------------------------------


def test_png_is_grayscale_and_sized() -> None:
    image = _image(_render("Cc1ccccc1"))
    assert image.mode == "L"
    assert image.size == (192, 192)


def test_rendering_is_deterministic() -> None:
    assert _render("CC(=O)Oc1ccccc1C(=O)O").png == _render("CC(=O)Oc1ccccc1C(=O)O").png


def _comic(smiles: str, draw_seed: int) -> bytes:
    params = replace(PARAMS, comic=True)
    return render_molecule(
        smiles, params, render=RENDER, font_path=FONT, query=QUERY, draw_seed=draw_seed
    ).png


def test_comic_mode_does_not_depend_on_earlier_drawings() -> None:
    # Comic mode jitters lines with RDKit's C random generator; without reseeding, an image
    # would depend on how many comic drawings came before it in the process.
    first = _comic("O=C1C=CC(=O)C=C1", draw_seed=5)
    for other in ("CCCCCCO", "c1ccccc1CCN", "OC1CCCCC1"):
        _comic(other, draw_seed=99)
    assert _comic("O=C1C=CC(=O)C=C1", draw_seed=5) == first


def test_parameters_change_the_image() -> None:
    assert _render("Cc1ccccc1").png != _render("Cc1ccccc1", rotation_deg=40.0).png


@pytest.mark.parametrize(("smiles", "n_benzene", "n_aromatic"), AROMATIC_CASES)
def test_circle_per_aromatic_ring(smiles: str, n_benzene: int, n_aromatic: int) -> None:
    circle = _render(smiles, aromatic_style="circle")
    assert len(circle.circles) == n_aromatic
    assert _render(smiles).circles == ()  # Kekule style draws none
    assert len([r for r in circle.regions if r.kind == BENZENE]) == n_benzene
    aromatic = {frozenset(atoms) for atoms, _ in circle.rings.aromatic_rings}
    for drawn in circle.circles:
        assert frozenset(drawn.ring_atoms) in aromatic
        assert drawn.radius > 0
        # The circle's centre lies inside its ring, and the circle stays inside it.
        containing = [
            r.polygon
            for r in circle.regions
            if r.polygon is not None
            and len(r.polygon) == len(drawn.ring_atoms)
            and _inside(drawn.center, r.polygon)
        ]
        assert containing
        cx, cy = drawn.center
        assert all(np.hypot(x - cx, y - cy) > drawn.radius for x, y in containing[0])


def test_circles_follow_rotation_and_mirror() -> None:
    rendered = _render("c1ccc2ccccc2c1", aromatic_style="circle", rotation_deg=73.0, mirror=True)
    benzene = [r for r in rendered.regions if r.kind == BENZENE]
    for drawn in rendered.circles:
        assert any(r.polygon is not None and _inside(drawn.center, r.polygon) for r in benzene)


@pytest.mark.parametrize("style", ["kekule", "circle"])
def test_regions_inside_image(style: str) -> None:
    rendered = _render("CC1CCC(CC1)c1ccc(cc1)-c1ccncc1", aromatic_style=style, padding=0.03)
    assert rendered.regions
    for region in rendered.regions:
        x0, y0, x1, y1 = region.box
        assert 0 <= x0 <= x1 <= 192 and 0 <= y0 <= y1 <= 192
        assert region.polygon is not None
        for x, y in region.polygon:
            assert 0 <= x <= 192 and 0 <= y <= 192


def test_benzene_region_sits_over_the_benzene_ring() -> None:
    # Phenylcyclohexane: the benzene polygon contains the circle's ink; the cyclohexane
    # polygon's interior is empty.
    rendered = _render("C1CCC(CC1)c1ccccc1", aromatic_style="circle", line_width_fraction=0.06)
    ink = np.asarray(_image(rendered)) < 128
    benzene = rasterize(rendered.regions, (192, 192), kinds=[BENZENE])
    cyclohexane = rasterize(rendered.regions, (192, 192), kinds=[NONAROMATIC_6])
    assert benzene.any() and cyclohexane.any()
    assert not (benzene & cyclohexane).any()
    assert (ink & benzene).mean() > (ink & cyclohexane).mean()


def test_negative_has_no_benzene_region() -> None:
    rendered = _render("c1ccncc1")
    assert [r.kind for r in rendered.regions] == [HETEROAROMATIC]


def test_line_width_and_bond_length() -> None:
    rendered = _render("Cc1ccccc1", line_width_fraction=0.05)
    assert rendered.bond_length_px > 0
    assert rendered.line_width_px == pytest.approx(
        max(0.05 * rendered.bond_length_px, RENDER.min_line_width_px), rel=0.05
    )
    assert 0 < rendered.ink_fraction < 0.5


def test_stereo_drawn_or_stripped() -> None:
    smiles = "C[C@H](N)c1ccccc1"
    assert _render(smiles).n_stereo_bonds_drawn >= 1
    stripped = render_molecule(
        smiles,
        PARAMS,
        render=RenderConfig(image_size=192, stereo="strip"),
        font_path=FONT,
        query=QUERY,
    )
    assert stripped.n_stereo_bonds_drawn == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"depictor": "coordgen"},
        {"comic": True},
        {"explicit_methyl": True},
        {"explicit_carbons": True, "aromatic_style": "circle"},
        {"padding": 0.2, "font_size_fraction": 0.8, "bond_offset_fraction": 0.25},
    ],
)
def test_randomized_options_render(changes: dict[str, object]) -> None:
    rendered = _render("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", **changes)
    assert _image(rendered).size == (192, 192)
    assert rendered.ink_fraction > 0


def test_bad_smiles_rejected() -> None:
    with pytest.raises(ValueError, match="parse"):
        _render("not a smiles")
