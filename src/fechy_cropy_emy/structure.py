"""Reading PDBe mmCIF files with gemmi.

Polymer residues are identified by (auth chain id, ``label_seq_id``), the
1-based position in the full deposited sequence of the entity
(``_entity_poly_seq``). Unresolved residues have a position but no
coordinates, which is also how OpenFold3 numbers them.

Ligands (small molecules, ions, glycan sugars) are identified by
("ligand", label_asym_id, auth seq id); a branched glycan shares one
label_asym_id across its sugars.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

ResidueKey = tuple[str, int]
LigandKey = tuple[str, str, str]

# Crystallization aids removed from X-ray structures by OpenFold3 / AlphaFold3
# (AF3 SI Table 9; openfold3/core/data/resources/lists.py, Apache-2.0)
CRYSTALLIZATION_AIDS = frozenset(
    {"SO4", "GOL", "EDO", "PO4", "ACT", "PEG", "DMS", "TRS", "PGE", "PG4", "FMT", "EPE",
     "MPD", "MES", "CD", "IOD"}
)  # fmt: skip
WATERS = frozenset({"HOH", "DOD", "WAT"})
# geometric bond detection where mmCIF connection records are missing (Angstrom)
DISULFIDE_CUTOFF = 2.5
COVALENT_CUTOFF = 2.0

# Residues that are a single token in OpenFold3; everything else (modified
# residues, ligands, glycans) is tokenised per heavy atom. MSE is converted to MET.
STANDARD_RESIDUES = frozenset(
    {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
     "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "MSE",
     "A", "G", "C", "U", "N", "DA", "DG", "DC", "DT", "DN"}
)  # fmt: skip
NUCLEIC_ACID_TYPES = frozenset(
    {gemmi.PolymerType.Dna, gemmi.PolymerType.Rna, gemmi.PolymerType.DnaRnaHybrid}
)


def heavy_atom_coords(residue: gemmi.Residue) -> list[tuple[float, float, float]]:
    return [(a.pos.x, a.pos.y, a.pos.z) for a in residue if not a.is_hydrogen()]


@dataclass
class PolymerChain:
    auth_chain: str
    label_asym: str
    entity_id: str
    polymer_type: gemmi.PolymerType
    # one-letter full deposited sequence; modified residues map to their parent
    sequence: str
    # residue names of the full sequence (first conformer for microheterogeneity)
    residue_names: list[str] = field(default_factory=list)
    # label_seq_id -> resolved residue
    residues: dict[int, gemmi.Residue] = field(default_factory=dict)

    @property
    def is_protein(self) -> bool:
        return self.polymer_type == gemmi.PolymerType.PeptideL

    @property
    def is_nucleic_acid(self) -> bool:
        return self.polymer_type in NUCLEIC_ACID_TYPES

    def heavy_atoms(self, start: int = 1, end: int | None = None) -> tuple[np.ndarray, list[int]]:
        """Coordinates of heavy atoms of resolved residues in [start, end], with owners."""
        end = len(self.sequence) if end is None else end
        coords: list[tuple[float, float, float]] = []
        owners: list[int] = []
        for seq_id, residue in self.residues.items():
            if start <= seq_id <= end:
                xyz = heavy_atom_coords(residue)
                coords.extend(xyz)
                owners.extend([seq_id] * len(xyz))
        return np.array(coords, dtype=float).reshape(-1, 3), owners


@dataclass
class LigandResidue:
    key: LigandKey
    auth_chain: str
    name: str
    residue: gemmi.Residue

    @property
    def n_heavy(self) -> int:
        return len(heavy_atom_coords(self.residue))

    @property
    def is_ion(self) -> bool:
        return self.n_heavy == 1


@dataclass
class LigandGroup:
    """Ligand residues connected by covalent bonds (one molecule or glycan tree)."""

    residues: list[LigandKey]
    # polymer residues the group is covalently attached to
    attached_to: list[ResidueKey] = field(default_factory=list)
    # ligand residue -> the residue it hangs on (towards the polymer); free groups
    # have no parents and are kept whole
    parents: dict[LigandKey, ResidueKey | LigandKey] = field(default_factory=dict)


def one_letter(residue_names: list[str]) -> str:
    """One-letter sequence; modified residues map to their parent (MSE -> M)."""
    out = []
    for name in residue_names:
        info = gemmi.find_tabulated_residue(name.split(",")[0])
        code = info.one_letter_code.upper() if info is not None else " "
        out.append(code if code.strip() else "X")
    return "".join(out)


def read_structure(path: str | Path) -> gemmi.Structure:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    return st


def polymer_chains(st: gemmi.Structure) -> dict[str, PolymerChain]:
    """Polymer chains of the first model, keyed by author chain id."""
    chains: dict[str, PolymerChain] = {}
    for chain in st[0]:
        polymer = chain.get_polymer()
        if len(polymer) == 0:
            continue  # gemmi splits waters/ligands into separate chains of the same name
        entity = st.get_entity_of(polymer)
        names = [name.split(",")[0] for name in entity.full_sequence]
        pc = PolymerChain(
            auth_chain=chain.name,
            label_asym=polymer.subchain_id(),
            entity_id=entity.name,
            polymer_type=entity.polymer_type,
            sequence=one_letter(names),
            residue_names=names,
        )
        for residue in polymer:
            if residue.label_seq is not None and residue.label_seq not in pc.residues:
                pc.residues[residue.label_seq] = residue
        chains[chain.name] = pc
    return chains


def nonpolymer_asym_ids(st: gemmi.Structure) -> set[str]:
    return {
        residue.subchain
        for chain in st[0]
        for residue in chain
        if residue.entity_type != gemmi.EntityType.Polymer
    }


def ligand_residues(
    st: gemmi.Structure, exclude: frozenset[str] = frozenset()
) -> dict[LigandKey, LigandResidue]:
    """Non-polymer and branched (glycan) residues, without waters and `exclude` names."""
    out = {}
    for chain in st[0]:
        for residue in chain:
            if residue.entity_type not in (gemmi.EntityType.NonPolymer, gemmi.EntityType.Branched):
                continue
            if residue.name in WATERS or residue.name in exclude:
                continue
            if not heavy_atom_coords(residue):
                continue
            key = ("ligand", residue.subchain, str(residue.seqid))
            out.setdefault(key, LigandResidue(key, chain.name, residue.name, residue))
    return out


def _residue_key(cra: gemmi.CRA) -> ResidueKey | LigandKey | None:
    residue = cra.residue
    if residue is None:
        return None
    if residue.entity_type == gemmi.EntityType.Polymer:
        return (cra.chain.name, residue.label_seq) if residue.label_seq is not None else None
    return ("ligand", residue.subchain, str(residue.seqid))


def _connections(st: gemmi.Structure, kind: gemmi.ConnectionType) -> list[tuple]:
    pairs = []
    for conn in st.connections:
        if conn.type != kind:
            continue
        a, b = (_residue_key(st[0].find_cra(p)) for p in (conn.partner1, conn.partner2))
        if a is not None and b is not None and a != b:
            pairs.append((a, b))
    return pairs


def bond_records(st: gemmi.Structure) -> list[tuple]:
    """Residue pairs of the bonds recorded in the mmCIF: covalent links, disulfides
    and metal coordination (struct_conn covale, disulf, metalc)."""
    kinds = (gemmi.ConnectionType.Covale, gemmi.ConnectionType.Disulf, gemmi.ConnectionType.MetalC)
    return [pair for kind in kinds for pair in _connections(st, kind)]


def _first_conformer_atoms(st: gemmi.Structure):
    """(residue key, atom) of heavy atoms, first conformer only."""
    for chain in st[0]:
        for residue in chain:
            if residue.entity_type == gemmi.EntityType.Polymer:
                if residue.label_seq is None:
                    continue
                key = (chain.name, residue.label_seq)
            else:
                key = ("ligand", residue.subchain, str(residue.seqid))
            for atom in residue:
                if not atom.is_hydrogen() and atom.altloc in ("\0", "A"):
                    yield key, atom


def _close_pairs(st: gemmi.Structure, select, cutoff: float) -> set[tuple]:
    """Residue pairs with selected heavy atoms closer than `cutoff` (geometric bonds)."""
    keys, xyz = [], []
    for key, atom in _first_conformer_atoms(st):
        if select(key, atom):
            keys.append(key)
            xyz.append((atom.pos.x, atom.pos.y, atom.pos.z))
    if len(xyz) < 2:
        return set()
    return {
        (keys[i], keys[j])
        for i, j in cKDTree(np.array(xyz)).query_pairs(cutoff)
        if keys[i] != keys[j]
    }


def disulfide_bonds(st: gemmi.Structure) -> list[tuple[ResidueKey, ResidueKey]]:
    """Disulfides between polymer residues as ((auth chain, label_seq_id), ...) pairs.

    Recorded links plus SG-SG pairs closer than 2.5 A, since older entries often
    lack the records.
    """
    pairs = {
        frozenset((a, b))
        for a, b in _connections(st, gemmi.ConnectionType.Disulf)
        if a[0] != "ligand" and b[0] != "ligand"
    }
    pairs |= {
        frozenset(pair)
        for pair in _close_pairs(
            st, lambda key, atom: key[0] != "ligand" and atom.name == "SG", DISULFIDE_CUTOFF
        )
    }
    return sorted(tuple(sorted(p)) for p in pairs if len(p) == 2)


def ligand_groups(
    st: gemmi.Structure, ligands: dict[LigandKey, LigandResidue]
) -> list[LigandGroup]:
    """Group ligand residues by covalent bonds and orient attached groups to the polymer."""
    neighbours: dict = {key: set() for key in ligands}
    attachments: dict[LigandKey, set[ResidueKey]] = {key: set() for key in ligands}
    # recorded links plus non-ion ligand atoms within bonding distance of another
    # residue (some entries lack the records, e.g. for N-glycans)
    ions = {key for key, lig in ligands.items() if lig.is_ion}
    geometric = _close_pairs(
        st,
        lambda key, atom: key not in ions and (key[0] != "ligand" or key in ligands),
        COVALENT_CUTOFF,
    )
    geometric = {(a, b) for a, b in geometric if a in ligands or b in ligands}
    for a, b in set(_connections(st, gemmi.ConnectionType.Covale)) | geometric:
        for x, y in ((a, b), (b, a)):
            if x in ligands:
                if y in ligands:
                    neighbours[x].add(y)
                elif y[0] != "ligand":
                    attachments[x].add(y)

    groups = []
    seen: set[LigandKey] = set()
    for start in ligands:
        if start in seen:
            continue
        component, queue = [], deque([start])
        seen.add(start)
        while queue:
            key = queue.popleft()
            component.append(key)
            for nb in neighbours[key] - seen:
                seen.add(nb)
                queue.append(nb)
        group = LigandGroup(residues=sorted(component))
        # breadth-first from the attachment points: each residue hangs on the
        # neighbour it was reached from
        roots = [key for key in component if attachments[key]]
        queue = deque()
        for key in roots:
            group.parents[key] = min(attachments[key])
            queue.append(key)
        group.attached_to = sorted({p for key in roots for p in attachments[key]})
        while queue:
            key = queue.popleft()
            for nb in sorted(neighbours[key]):
                if nb not in group.parents:
                    group.parents[nb] = key
                    queue.append(nb)
        groups.append(group)
    return groups
