"""Token counts as in OpenFold3 (AlphaFold3 tokenisation).

Standard amino acids and nucleotides are one token; everything else is one
token per heavy atom. Which atoms OpenFold3 sees decides the count:

* a standard residue becomes per-atom when it has a covalent bond that is not
  a peptide or phosphodiester bond and that OpenFold3 keeps: a bond to a
  ligand (e.g. an N-glycosylated Asn) or to the *next* residue of the chain
  (bonds between chains or non-consecutive residues, such as disulfides, are
  dropped by its bond filter). OpenFold3 tokenises the cropped structure, so
  this only applies when the bonded partner is in the crop too;
* modified residues and per-atom standard residues count the heavy atoms of
  their CCD definition, since OpenFold3 adds unresolved atoms, without OXT
  (protein) or the leaving phosphate oxygen OP3 (nucleic acids);
* free single-residue ligands count all CCD heavy atoms (OpenFold3 adds the
  unresolved ones); covalently attached or multi-residue ligands (glycans)
  count their observed heavy atoms, OpenFold3 adds none to them;
* MSE counts as MET, which OpenFold3 converts it to.

Units not in the returned table cost one token (standard residues) or their
observed heavy atoms.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import gemmi

from fechy_cropy_emy.ccd import component_path
from fechy_cropy_emy.structure import (
    STANDARD_RESIDUES,
    LigandGroup,
    LigandKey,
    LigandResidue,
    PolymerChain,
    ResidueKey,
)

log = logging.getLogger(__name__)

PEPTIDE_ATOMS = {"C", "N"}
PHOSPHODIESTER_ATOMS = {"O3'", "P"}
TERMINAL_ATOMS = {"protein": {"OXT"}, "nucleic_acid": {"OP3"}}


@lru_cache(maxsize=4096)
def ccd_heavy_atoms(path: Path) -> frozenset[str] | None:
    """Heavy atom names of a CCD component file (None if it is missing)."""
    if not path.exists():
        return None
    block = gemmi.cif.read(str(path)).sole_block()
    atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol"])
    return frozenset(
        gemmi.cif.as_string(row[0])
        for row in atoms
        if gemmi.cif.as_string(row[1]).upper() not in ("H", "D")
    )


@dataclass
class TokenTable:
    # unit -> tokens, independent of the rest of the crop
    fixed: dict = field(default_factory=dict)
    # standard residue -> (tokens, partners): per-atom only if a partner is in the crop
    conditional: dict = field(default_factory=dict)

    def cost(self, key, present: set) -> int | None:
        """Token cost of `key` given the units `present`; None: use the default."""
        if key in self.conditional:
            tokens, partners = self.conditional[key]
            return tokens if partners & present else 1
        return self.fixed.get(key)


def atomizing_links(
    st: gemmi.Structure, groups: list[LigandGroup]
) -> dict[ResidueKey, set]:
    """Standard residues with extra covalent bonds OpenFold3 keeps, and their partners."""
    links: dict[ResidueKey, set] = {}
    for group in groups:
        for key, parent in group.parents.items():
            if parent[0] != "ligand":
                links.setdefault(parent, set()).add(key)
    for conn in st.connections:
        if conn.type != gemmi.ConnectionType.Covale:
            continue
        ends = [st[0].find_cra(p) for p in (conn.partner1, conn.partner2)]
        if any(c.residue is None or c.residue.label_seq is None for c in ends):
            continue
        a, b = ends
        same_chain_neighbours = (
            a.chain.name == b.chain.name and abs(a.residue.label_seq - b.residue.label_seq) == 1
        )
        names = {conn.partner1.atom_name, conn.partner2.atom_name}
        if same_chain_neighbours and names not in (PEPTIDE_ATOMS, PHOSPHODIESTER_ATOMS):
            key_a = (a.chain.name, a.residue.label_seq)
            key_b = (b.chain.name, b.residue.label_seq)
            links.setdefault(key_a, set()).add(key_b)
            links.setdefault(key_b, set()).add(key_a)
    return links


def required_components(
    chains: dict[str, PolymerChain],
    ligands: dict[LigandKey, LigandResidue],
    links: dict[ResidueKey, set],
) -> set[str]:
    """CCD components whose definitions :func:`unit_tokens` looks up."""
    names = {lig.name for lig in ligands.values() if not lig.is_ion}
    for chain in chains.values():
        for position, name in enumerate(chain.residue_names, start=1):
            if name not in STANDARD_RESIDUES or (chain.auth_chain, position) in links:
                names.add("MET" if name == "MSE" else name)
    return names


def unit_tokens(
    chains: dict[str, PolymerChain],
    ligands: dict[LigandKey, LigandResidue],
    groups: list[LigandGroup],
    links: dict[ResidueKey, set],
    ccd_dir: Path,
) -> TokenTable:
    """Token costs of all units that are not single-token standard residues."""
    table = TokenTable()
    for chain in chains.values():
        kind = "protein" if chain.is_protein else "nucleic_acid"
        for position, name in enumerate(chain.residue_names, start=1):
            key = (chain.auth_chain, position)
            name = "MET" if name == "MSE" else name
            standard = name in STANDARD_RESIDUES
            if standard and key not in links:
                continue
            heavy = ccd_heavy_atoms(component_path(ccd_dir, name))
            if heavy is not None:
                tokens = len(heavy - TERMINAL_ATOMS[kind])
            elif position in chain.residues:
                tokens = sum(not a.is_hydrogen() for a in chain.residues[position])
                log.debug("no CCD definition for %s, using observed atoms", name)
            else:
                continue
            if standard:
                table.conditional[key] = (tokens, frozenset(links[key]))
            else:
                table.fixed[key] = tokens
    covalent = {
        key for group in groups if group.attached_to or len(group.residues) > 1
        for key in group.residues
    }  # fmt: skip
    for key, ligand in ligands.items():
        if ligand.is_ion or key in covalent:
            table.fixed[key] = ligand.n_heavy
            continue
        heavy = ccd_heavy_atoms(component_path(ccd_dir, ligand.name))
        table.fixed[key] = len(heavy) if heavy is not None else ligand.n_heavy
    return table
