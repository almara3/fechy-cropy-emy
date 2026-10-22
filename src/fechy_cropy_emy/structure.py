"""Reading PDBe mmCIF files with gemmi.

Residues are identified by ``label_seq_id``: the 1-based position in the full
deposited sequence of the entity (``_entity_poly_seq``). Unresolved residues
have a position but no coordinates, which is also how OpenFold3 numbers them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np


@dataclass
class PolymerChain:
    auth_chain: str
    label_asym: str
    entity_id: str
    polymer_type: gemmi.PolymerType
    # one-letter full deposited sequence; modified residues map to their parent
    sequence: str
    # label_seq_id -> resolved residue (first conformer for microheterogeneity)
    residues: dict[int, gemmi.Residue] = field(default_factory=dict)

    @property
    def is_protein(self) -> bool:
        return self.polymer_type == gemmi.PolymerType.PeptideL

    def heavy_atoms(self, start: int = 1, end: int | None = None) -> tuple[np.ndarray, list[int]]:
        """Coordinates of heavy atoms of resolved residues in [start, end], with owners."""
        end = len(self.sequence) if end is None else end
        coords: list[tuple[float, float, float]] = []
        owners: list[int] = []
        for seq_id, residue in self.residues.items():
            if start <= seq_id <= end:
                for atom in residue:
                    if not atom.is_hydrogen():
                        coords.append((atom.pos.x, atom.pos.y, atom.pos.z))
                        owners.append(seq_id)
        return np.array(coords, dtype=float).reshape(-1, 3), owners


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
        pc = PolymerChain(
            auth_chain=chain.name,
            label_asym=polymer.subchain_id(),
            entity_id=entity.name,
            polymer_type=entity.polymer_type,
            sequence=one_letter(list(entity.full_sequence)),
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


def disulfide_bonds(st: gemmi.Structure) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Disulfides between polymer residues as ((auth chain, label_seq_id), ...) pairs."""
    bonds = []
    for conn in st.connections:
        if conn.type != gemmi.ConnectionType.Disulf:
            continue
        ends = [st[0].find_cra(partner) for partner in (conn.partner1, conn.partner2)]
        if any(cra.residue is None or cra.residue.label_seq is None for cra in ends):
            continue
        a, b = ((cra.chain.name, cra.residue.label_seq) for cra in ends)
        bonds.append((a, b))
    return bonds
