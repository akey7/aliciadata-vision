"""Label-definition and standardization tests (data version 1).

Each decided edge case in docs/SYSTEM_ARCHITECTURE.md, section 3, has a case here.
"""

import pytest
from rdkit import Chem

from aliciadata_vision.data.config import FilterConfig
from aliciadata_vision.data.molecules import (
    Exclusion,
    ExclusionReason,
    MoleculeFeatures,
    compile_query,
    count_heteroatoms,
    dedupe_key,
    is_quinone_like_ring,
    label_with_simple_aromaticity,
    process_mol,
    process_smiles,
    split_heteroatoms,
)

QUERY = compile_query("c1ccccc1")
FILTERS = FilterConfig()


def _features(smiles: str) -> MoleculeFeatures:
    result = process_smiles(smiles, FILTERS, QUERY)
    assert not isinstance(result, Exclusion), f"{smiles} was excluded: {result}"
    return result[0]


def _exclusion(smiles: str) -> Exclusion:
    result = process_smiles(smiles, FILTERS, QUERY)
    assert isinstance(result, Exclusion), f"{smiles} was not excluded"
    return result


@pytest.mark.parametrize(
    ("smiles", "label"),
    [
        # Positive: benzene and substituted benzenes
        ("c1ccccc1", 1),
        ("Cc1ccccc1", 1),
        ("Oc1ccccc1", 1),
        ("CC(=O)Oc1ccccc1C(=O)O", 1),  # aspirin
        # Positive: fused benzenoid systems
        ("c1ccc2ccccc2c1", 1),  # naphthalene
        ("c1ccc2cc3ccccc3cc2c1", 1),  # anthracene
        ("c1ccc2[nH]ccc2c1", 1),  # indole
        ("c1ccc2ncccc2c1", 1),  # quinoline
        # Negative: six-membered heteroaromatics
        ("c1ccncc1", 0),  # pyridine
        ("c1cncnc1", 0),  # pyrimidine
        # Negative: five-membered aromatics
        ("c1ccsc1", 0),  # thiophene
        ("c1ccoc1", 0),  # furan
        ("c1cc[nH]c1", 0),  # pyrrole
        # Negative: saturated / partially saturated six-carbon rings
        ("C1CCCCC1", 0),  # cyclohexane
        ("C1=CCCCC1", 0),  # cyclohexene
        ("C1=CC=CCC1", 0),  # 1,3-cyclohexadiene
        # Charges: on a substituent (positive) vs breaking ring aromaticity (negative)
        ("[O-]c1ccccc1", 1),  # phenoxide
        ("[O-]C(=O)c1ccccc1", 1),  # benzoate
        ("[NH3+]c1ccccc1", 1),  # anilinium
        ("C1C=CC=C[CH+]1", 0),  # arenium (benzenium) cation
        # Quinones: negative unless another ring is a benzene ring
        ("O=C1C=CC(=O)C=C1", 0),  # 1,4-benzoquinone
        ("O=C1C=CCC=C1", 0),  # cyclohexa-2,5-dienone
        ("O=C1c2ccccc2C(=O)c2ccccc21", 1),  # anthraquinone
        ("O=C1C=CC(=O)c2ccccc21", 1),  # 1,4-naphthoquinone (benzo ring)
        # Acyclic
        ("CCCCO", 0),
    ],
)
def test_labels(smiles: str, label: int) -> None:
    assert _features(smiles).label == label


def test_kekule_and_aromatic_input_agree() -> None:
    kekule = _features("C1=CC=CC=C1")
    aromatic = _features("c1ccccc1")
    assert kekule.label == aromatic.label == 1
    assert kekule.smiles == aromatic.smiles
    assert kekule.inchikey == aromatic.inchikey


@pytest.mark.parametrize(
    ("smiles", "quinone_like"),
    [
        ("O=C1C=CC(=O)C=C1", True),  # 1,4-benzoquinone
        ("O=C1C=CC=CC1=O", True),  # 1,2-benzoquinone
        ("O=C1C=CCC=C1", True),  # cyclohexa-2,5-dienone
        ("O=C1c2ccccc2C(=O)c2ccccc21", True),  # anthraquinone (middle ring)
        ("O=C1C=CC(=O)c2ccccc21", True),  # 1,4-naphthoquinone
        ("O=C1CCCC=C1", False),  # cyclohexenone: only one ring double bond
        ("O=C1CCCCC1", False),  # cyclohexanone
        ("c1ccccc1", False),
        ("Oc1ccccc1", False),
        ("C1CCCCC1", False),
        ("O=C1C=CC(=O)N1", False),  # maleimide: five-membered
    ],
)
def test_quinone_like(smiles: str, quinone_like: bool) -> None:
    assert _features(smiles).quinone_like is quinone_like


def test_quinone_like_ring_requires_carbon_ring() -> None:
    mol = Chem.MolFromSmiles("O=C1C=CC(=O)N=C1")  # ring contains nitrogen
    ring = mol.GetRingInfo().AtomRings()[0]
    assert not is_quinone_like_ring(mol, ring)


# --- Standardization and filters -------------------------------------------------------


def test_salt_keeps_largest_fragment() -> None:
    result = process_smiles("[Na+].[O-]C(=O)c1ccccc1", FILTERS, QUERY)
    assert not isinstance(result, Exclusion)
    features, fragments_removed = result
    assert fragments_removed
    assert features.label == 1
    assert "Na" not in features.smiles


def test_largest_fragment_is_by_size_not_by_class() -> None:
    # Documented behavior: the larger fragment (decane) is kept, so the label is 0.
    result = process_smiles("c1ccccc1.CCCCCCCCCC", FILTERS, QUERY)
    assert not isinstance(result, Exclusion)
    assert result[0].label == 0


def test_single_fragment_not_flagged() -> None:
    result = process_smiles("c1ccccc1", FILTERS, QUERY)
    assert not isinstance(result, Exclusion)
    assert result[1] is False


def test_radical_excluded() -> None:
    assert _exclusion("[CH2]c1ccccc1").reason is ExclusionReason.RADICAL  # benzyl radical


def test_radical_kept_when_not_excluded() -> None:
    filters = FilterConfig(exclude_radicals=False)
    result = process_smiles("[CH2]c1ccccc1", filters, QUERY)
    assert not isinstance(result, Exclusion)
    assert result[0].label == 1


@pytest.mark.parametrize(
    ("smiles", "element"),
    [("C[Si](C)(C)c1ccccc1", "Si"), ("*c1ccccc1", "*"), ("OB(O)c1ccccc1", "B")],
)
def test_disallowed_elements_excluded(smiles: str, element: str) -> None:
    exclusion = _exclusion(smiles)
    assert exclusion.reason is ExclusionReason.ELEMENT_NOT_ALLOWED
    assert element in exclusion.detail.split(",")


def test_heavy_atom_bounds() -> None:
    assert _exclusion("CO").reason is ExclusionReason.TOO_FEW_HEAVY_ATOMS
    assert _exclusion("C" * 41).reason is ExclusionReason.TOO_MANY_HEAVY_ATOMS
    assert _features("CCC").heavy_atoms == 3
    assert _features("C" * 40).heavy_atoms == 40


def test_explicit_hydrogens_not_counted() -> None:
    assert _features("[H]c1ccccc1[H]").heavy_atoms == 6


def test_sanitize_failure_excluded() -> None:
    mol = Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False)  # pentavalent carbon
    result = process_mol(mol, FILTERS, QUERY)
    assert isinstance(result, Exclusion)
    assert result.reason is ExclusionReason.SANITIZE_FAILED


def test_unparseable_smiles_excluded() -> None:
    assert _exclusion("not a smiles((").reason is ExclusionReason.PARSE_FAILED


# --- Metadata --------------------------------------------------------------------------


def test_metadata_for_toluene() -> None:
    features = _features("Cc1ccccc1")
    assert features.heavy_atoms == 7
    assert features.num_rings == 1
    assert features.has_six_membered_ring
    assert features.scaffold_smiles == "c1ccccc1"
    assert features.inchikey.count("-") == 2


def test_metadata_for_acyclic_and_five_ring() -> None:
    acyclic = _features("CCCCO")
    assert acyclic.num_rings == 0
    assert acyclic.scaffold_smiles == ""
    assert not acyclic.has_six_membered_ring
    assert not _features("C1CCCC1").has_six_membered_ring


def test_six_membered_ring_any_elements() -> None:
    assert _features("C1CCNCC1").has_six_membered_ring  # piperidine


@pytest.mark.parametrize(
    ("smiles", "aromatic"),
    [
        ("Cc1ccccc1", True),  # toluene
        ("c1ccncc1", True),  # pyridine (negative with an aromatic ring)
        ("c1ccsc1", True),  # thiophene
        ("c1ccc2[nH]ccc2c1", True),  # indole
        ("C1CCCCC1", False),  # cyclohexane
        ("O=C1C=CC(=O)C=C1", False),  # 1,4-benzoquinone
        ("CCCCO", False),  # acyclic
    ],
)
def test_has_aromatic_ring(smiles: str, aromatic: bool) -> None:
    assert _features(smiles).has_aromatic_ring is aromatic


@pytest.mark.parametrize(
    ("smiles", "count"),
    [
        ("c1ccccc1", 0),
        ("c1ccncc1", 1),  # pyridine
        ("Clc1ccccc1", 1),
        ("CC(=O)Oc1ccccc1C(=O)O", 4),  # aspirin
        ("[NH3+]c1ccccc1", 1),  # explicit-charge N still counts once
    ],
)
def test_n_heteroatoms(smiles: str, count: int) -> None:
    assert _features(smiles).n_heteroatoms == count


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("c1ccccc1", (0, 0)),
        ("c1ccncc1", (1, 0)),  # pyridine: N drawn on the ring
        ("Clc1ccccc1", (0, 1)),  # substituent label
        ("CC(=O)Oc1ccccc1C(=O)O", (0, 4)),  # aspirin: all off the ring
        ("O=C1CCCN1", (1, 1)),  # pyrrolidinone: ring N, exocyclic O
        ("C1COCCN1", (2, 0)),  # morpholine: non-aromatic ring heteroatoms count as in-ring
        ("CCO", (0, 1)),
    ],
)
def test_split_heteroatoms(smiles: str, expected: tuple[int, int]) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert split_heteroatoms(mol) == expected
    assert sum(expected) == count_heteroatoms(mol)
    # Unsanitized input gives the same counts.
    assert split_heteroatoms(Chem.MolFromSmiles(smiles, sanitize=False)) == expected


def test_every_positive_has_an_aromatic_ring() -> None:
    for smiles in ("c1ccccc1", "Oc1ccccc1", "c1ccc2ccccc2c1", "O=C1c2ccccc2C(=O)c2ccccc12"):
        features = _features(smiles)
        assert features.label == 1 and features.has_aromatic_ring


@pytest.mark.parametrize(
    ("smiles", "label"),
    [("c1ccccc1", 1), ("c1ccc2ccccc2c1", 1), ("c1ccncc1", 0), ("C1CCCCC1", 0)],
)
def test_simple_model_agrees_on_common_cases(smiles: str, label: int) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert label_with_simple_aromaticity(mol, QUERY) == label
    assert not _features(smiles).aromaticity_models_disagree


def test_simple_model_does_not_modify_input() -> None:
    mol = Chem.MolFromSmiles("c1ccccc1")
    label_with_simple_aromaticity(mol, QUERY)
    assert mol.GetAtomWithIdx(0).GetIsAromatic()


def test_invalid_smarts_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid SMARTS"):
        compile_query("c1cc(")


# --- Deduplication keys ----------------------------------------------------------------


def test_dedupe_key_modes() -> None:
    r_isomer = _features("C[C@@H](N)c1ccccc1").inchikey
    s_isomer = _features("C[C@H](N)c1ccccc1").inchikey
    assert r_isomer != s_isomer
    assert dedupe_key(r_isomer, "inchikey") != dedupe_key(s_isomer, "inchikey")
    assert dedupe_key(r_isomer, "inchikey_connectivity") == dedupe_key(
        s_isomer, "inchikey_connectivity"
    )
    with pytest.raises(ValueError):
        dedupe_key(r_isomer, "bogus")
