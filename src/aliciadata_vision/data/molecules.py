"""Standardize, filter, label, and describe single molecules with RDKit.

Everything here is pure: functions take an RDKit ``Mol`` (or SMILES in tests) and return
values, with no file I/O. The label definition is documented in
``docs/SYSTEM_ARCHITECTURE.md`` (section 3); every rule here has a unit test.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from aliciadata_vision.data.config import FilterConfig

# RDKit has no type stubs, so its objects are typed as Any.
Mol = Any


class ExclusionReason(enum.StrEnum):
    """Why a source record was dropped. Values are written to the exclusion log."""

    PARSE_FAILED = "parse_failed"
    MISSING_ID = "missing_id"
    SANITIZE_FAILED = "sanitize_failed"
    RADICAL = "radical"
    ELEMENT_NOT_ALLOWED = "element_not_allowed"
    TOO_FEW_HEAVY_ATOMS = "too_few_heavy_atoms"
    TOO_MANY_HEAVY_ATOMS = "too_many_heavy_atoms"
    INCHIKEY_FAILED = "inchikey_failed"
    DUPLICATE = "duplicate"
    DUPLICATE_LABEL_CONFLICT = "duplicate_label_conflict"
    RDKIT_ERROR = "rdkit_error"


@dataclass(frozen=True)
class Exclusion:
    """A dropped molecule and the reason, for the exclusion log."""

    reason: ExclusionReason
    detail: str = ""


@dataclass(frozen=True)
class MoleculeFeatures:
    """Label and descriptive metadata for one standardized molecule.

    Attributes:
        smiles: Canonical isomeric SMILES of the standardized molecule.
        inchikey: Standard InChIKey.
        label: 1 if the molecule matches the positive SMARTS under RDKit's default
            aromaticity model, else 0.
        label_simple_aromaticity: The same query under RDKit's simple aromaticity model
            (audit only; never used as the label).
        quinone_like: True if any ring is quinone-like (see :func:`is_quinone_like_ring`).
        heavy_atoms: Number of non-hydrogen atoms.
        formal_charge: Net formal charge of the molecule (0 for neutral and zwitterions).
        num_rings: Number of rings in RDKit's smallest set of smallest rings.
        has_six_membered_ring: True if any ring has six atoms (any elements, any bonds).
        has_aromatic_ring: True if any ring has only aromatic bonds (see
            :func:`has_aromatic_ring`). Every positive has one; for negatives it marks
            heteroaromatic rings such as pyridine or thiophene.
        n_heteroatoms: Number of heavy atoms that are not carbon (drawn as text labels;
            see :func:`count_heteroatoms`). Used by the optional heteroatom matching and
            by the shortcut-cue baselines.
        scaffold_smiles: Bemis-Murcko scaffold SMILES ("" for acyclic molecules).
    """

    smiles: str
    inchikey: str
    label: int
    label_simple_aromaticity: int
    quinone_like: bool
    heavy_atoms: int
    formal_charge: int
    num_rings: int
    has_six_membered_ring: bool
    has_aromatic_ring: bool
    n_heteroatoms: int
    scaffold_smiles: str

    @property
    def aromaticity_models_disagree(self) -> bool:
        """True if the default and simple aromaticity models give different labels."""
        return self.label != self.label_simple_aromaticity


def compile_query(smarts: str) -> Mol:
    """Compile a SMARTS string, failing loudly if it is invalid."""
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        raise ValueError(f"Invalid SMARTS: {smarts!r}")
    return query


def sanitize(mol: Mol) -> Exclusion | None:
    """Sanitize ``mol`` in place (valence checks, aromaticity perception, ...).

    Returns:
        None on success, or an :class:`Exclusion` describing which step failed.
    """
    failed = Chem.SanitizeMol(mol, catchErrors=True)
    if failed != Chem.SanitizeFlags.SANITIZE_NONE:
        return Exclusion(ExclusionReason.SANITIZE_FAILED, str(failed))
    return None


def standardize(mol: Mol, filters: FilterConfig) -> tuple[Mol, bool] | Exclusion:
    """Apply the data-version-1 standardization and filters to a sanitized molecule.

    Steps, in order: remove explicit hydrogens; keep the largest fragment (if configured);
    exclude radicals (if configured); check elements; check the heavy-atom range.

    Args:
        mol: A sanitized RDKit molecule. Not modified.
        filters: Filter settings from the data config.

    Returns:
        ``(standardized_mol, fragments_removed)`` if the molecule is kept, else an
        :class:`Exclusion`.
    """
    result = Chem.RemoveHs(mol)
    fragments_removed = False
    if filters.keep_largest_fragment and len(Chem.GetMolFrags(result)) > 1:
        result = rdMolStandardize.LargestFragmentChooser().choose(result)
        fragments_removed = True

    if filters.exclude_radicals:
        radical_atoms = [
            atom.GetIdx() for atom in result.GetAtoms() if atom.GetNumRadicalElectrons() > 0
        ]
        if radical_atoms:
            return Exclusion(ExclusionReason.RADICAL, f"atoms {radical_atoms}")

    allowed = set(filters.allowed_elements)
    disallowed = sorted({str(atom.GetSymbol()) for atom in result.GetAtoms()} - allowed)
    if disallowed:
        return Exclusion(ExclusionReason.ELEMENT_NOT_ALLOWED, ",".join(disallowed))

    heavy = int(result.GetNumHeavyAtoms())
    if heavy < filters.min_heavy_atoms:
        return Exclusion(ExclusionReason.TOO_FEW_HEAVY_ATOMS, str(heavy))
    if heavy > filters.max_heavy_atoms:
        return Exclusion(ExclusionReason.TOO_MANY_HEAVY_ATOMS, str(heavy))
    return result, fragments_removed


def matches(mol: Mol, query: Mol) -> int:
    """Return 1 if ``mol`` contains ``query`` (using the molecule's current aromaticity)."""
    return int(bool(mol.HasSubstructMatch(query)))


def label_with_simple_aromaticity(mol: Mol, query: Mol) -> int:
    """Label a copy of ``mol`` after re-perceiving aromaticity with RDKit's simple model.

    The simple model judges each five- or six-membered ring on its own, rather than whole
    fused ring systems. Used only for the aromaticity audit.
    """
    copy = Chem.Mol(mol)
    Chem.Kekulize(copy, clearAromaticFlags=True)
    Chem.SetAromaticity(copy, Chem.AromaticityModel.AROMATICITY_SIMPLE)
    return matches(copy, query)


def is_quinone_like_ring(mol: Mol, ring: tuple[int, ...]) -> bool:
    """Decide whether one ring is quinone-like.

    A ring is quinone-like if it has six carbon atoms, is not itself aromatic (not all of
    its bonds are aromatic), has at least two unsaturated ring bonds (double, or aromatic
    bonds it shares with a fused aromatic ring), and has at least one exocyclic double bond.
    This covers quinones (1,4-benzoquinone), cyclohexadienones, quinone methides, and the
    middle ring of anthraquinone; it excludes benzene, cyclohexane, cyclohexene, and
    cyclohexenone.

    Args:
        mol: RDKit molecule with aromaticity perceived.
        ring: Atom indices of the ring, in ring order.
    """
    if len(ring) != 6:
        return False
    if any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in ring):
        return False

    ring_bonds = [mol.GetBondBetweenAtoms(ring[k], ring[(k + 1) % 6]) for k in range(6)]
    if all(bond.GetIsAromatic() for bond in ring_bonds):
        return False
    unsaturated = sum(
        1
        for bond in ring_bonds
        if bond.GetIsAromatic() or bond.GetBondType() == Chem.BondType.DOUBLE
    )
    if unsaturated < 2:
        return False

    ring_atoms = set(ring)
    for idx in ring:
        for bond in mol.GetAtomWithIdx(idx).GetBonds():
            other = bond.GetOtherAtomIdx(idx)
            if other not in ring_atoms and bond.GetBondType() == Chem.BondType.DOUBLE:
                return True
    return False


def has_aromatic_ring(mol: Mol) -> bool:
    """True if any ring in RDKit's SSSR has only aromatic bonds.

    Same rule the renderer uses to draw aromatic circles, so this flag says whether a
    molecule shows an aromatic ring (circle or alternating double bonds) in its images.

    Args:
        mol: RDKit molecule with aromaticity perceived.
    """
    return any(
        all(mol.GetBondWithIdx(b).GetIsAromatic() for b in ring)
        for ring in mol.GetRingInfo().BondRings()
    )


def count_heteroatoms(mol: Mol) -> int:
    """Number of heavy atoms that are not carbon (each is drawn with a text label).

    Shared by stage 1 (heteroatom matching) and stage 4 (image metadata).
    """
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))


def split_heteroatoms(mol: Mol) -> tuple[int, int]:
    """Heteroatoms (as in :func:`count_heteroatoms`) inside any ring, and outside all rings.

    The two counts add up to :func:`count_heteroatoms`. A heteroatom in a ring is drawn on
    the ring itself, which is what tells e.g. pyridine from benzene; one outside every ring
    is a label elsewhere in the drawing. Ring membership is topological, so ``mol`` need not
    be sanitized. Ring membership is found on a copy, so ``mol`` is not changed.

    Returns:
        ``(in_ring, not_in_ring)``.
    """
    mol = Chem.Mol(mol)
    Chem.FastFindRings(mol)
    in_ring = not_in_ring = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in (1, 6):
            continue
        if atom.IsInRing():
            in_ring += 1
        else:
            not_in_ring += 1
    return in_ring, not_in_ring


def describe(mol: Mol, query: Mol) -> MoleculeFeatures | Exclusion:
    """Compute the label and metadata for a standardized molecule.

    Args:
        mol: Standardized, sanitized molecule (output of :func:`standardize`).
        query: Compiled positive SMARTS (see :func:`compile_query`).

    Returns:
        The molecule's features, or an :class:`Exclusion` if no InChIKey can be made.
    """
    inchikey = str(Chem.MolToInchiKey(mol))
    if not inchikey:
        return Exclusion(ExclusionReason.INCHIKEY_FAILED)

    rings: tuple[tuple[int, ...], ...] = tuple(mol.GetRingInfo().AtomRings())
    scaffold = str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol)) if rings else ""
    return MoleculeFeatures(
        smiles=str(Chem.MolToSmiles(mol)),
        inchikey=inchikey,
        label=matches(mol, query),
        label_simple_aromaticity=label_with_simple_aromaticity(mol, query),
        quinone_like=any(is_quinone_like_ring(mol, ring) for ring in rings),
        heavy_atoms=int(mol.GetNumHeavyAtoms()),
        formal_charge=int(Chem.GetFormalCharge(mol)),
        num_rings=len(rings),
        has_six_membered_ring=any(len(ring) == 6 for ring in rings),
        has_aromatic_ring=has_aromatic_ring(mol),
        n_heteroatoms=count_heteroatoms(mol),
        scaffold_smiles=scaffold,
    )


def dedupe_key(inchikey: str, mode: str) -> str:
    """Return the deduplication key for an InChIKey.

    Args:
        inchikey: Standard InChIKey (``XXXXXXXXXXXXXX-YYYYYYYYYY-Z``).
        mode: ``inchikey`` (whole key) or ``inchikey_connectivity`` (first block only).
    """
    if mode == "inchikey":
        return inchikey
    if mode == "inchikey_connectivity":
        return inchikey.split("-", 1)[0]
    raise ValueError(f"Unknown dedupe mode: {mode!r}")


def process_smiles(
    smiles: str, filters: FilterConfig, query: Mol
) -> tuple[MoleculeFeatures, bool] | Exclusion:
    """Run the full single-molecule pipeline on a SMILES string (used by tests and notebooks).

    Returns:
        ``(features, fragments_removed)`` or an :class:`Exclusion`.
    """
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return Exclusion(ExclusionReason.PARSE_FAILED, smiles)
    return process_mol(mol, filters, query)


def process_mol(
    mol: Mol, filters: FilterConfig, query: Mol
) -> tuple[MoleculeFeatures, bool] | Exclusion:
    """Sanitize, standardize, filter, and describe an unsanitized molecule.

    Returns:
        ``(features, fragments_removed)`` or an :class:`Exclusion`.
    """
    failure = sanitize(mol)
    if failure is not None:
        return failure
    standardized = standardize(mol, filters)
    if isinstance(standardized, Exclusion):
        return standardized
    std_mol, fragments_removed = standardized
    features = describe(std_mol, query)
    if isinstance(features, Exclusion):
        return features
    return features, fragments_removed
