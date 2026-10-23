"""Chemical Component Dictionary (CCD) definitions from PDBe.

Ligands, glycan sugars and modified residues are kept frozen during the
minimisation but interact with the protein through their full non-bonded
terms. Their chemistry (elements, bond orders, formal charges) comes from the
CCD; the observed heavy atoms give the coordinates and RDKit adds hydrogens.
Atoms that are absent from the structure (leaving atoms such as O1 of a
sugar in a glycosidic bond, or unresolved atoms) are dropped and their bonding
partner gets a hydrogen instead, so every residue is parametrised as its own
closed-shell molecule.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import gemmi
import httpx

from fechy_cropy_emy.config import HttpConfig
from fechy_cropy_emy.http import get

log = logging.getLogger(__name__)

PDBE_CCD_URL = "https://www.ebi.ac.uk/pdbe/static/files/pdbechem_v2/{name}.cif"
BOND_ORDERS = {"SING": 1, "DOUB": 2, "TRIP": 3, "QUAD": 4, "AROM": 1.5}


def component_path(ccd_dir: Path, name: str) -> Path:
    return ccd_dir / f"{name}.cif"


def fetch_components(
    client: httpx.Client, http_cfg: HttpConfig, names: set[str], ccd_dir: Path
) -> dict[str, str]:
    """Download missing components; returns {name: error} for failed downloads."""
    ccd_dir.mkdir(parents=True, exist_ok=True)
    errors = {}
    for name in sorted(names):
        path = component_path(ccd_dir, name)
        if path.exists():
            continue
        try:
            response = get(client, PDBE_CCD_URL.format(name=name), http_cfg)
            if "_chem_comp_atom." not in response.text:
                raise ValueError("not a CCD component file")
        except (httpx.HTTPError, ValueError) as exc:
            errors[name] = str(exc)
            log.warning("CCD %s: %s", name, exc)
            continue
        # unique temporary name: several worker processes may fetch the same file
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_text(response.text)
        tmp.replace(path)
    return errors


class Component:
    """Atoms and bonds of one CCD component (heavy atoms only)."""

    def __init__(self, path: Path):
        block = gemmi.cif.read(str(path)).sole_block()
        atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge"])
        self.elements: dict[str, str] = {}
        self.charges: dict[str, int] = {}
        for row in atoms:
            atom_id = gemmi.cif.as_string(row[0])
            element = gemmi.cif.as_string(row[1]).capitalize()
            if element in ("H", "D"):
                continue
            self.elements[atom_id] = element
            charge = gemmi.cif.as_string(row[2])
            self.charges[atom_id] = int(charge) if charge not in ("", "?", ".") else 0
        self.bonds: list[tuple[str, str, float]] = []
        for row in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"]):
            a, b = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1])
            if a in self.elements and b in self.elements:
                self.bonds.append((a, b, BOND_ORDERS.get(gemmi.cif.as_string(row[2]).upper(), 1)))


def rdkit_molecule(component: Component, residue: gemmi.Residue):
    """RDKit molecule of the observed heavy atoms with hydrogens and 3D coordinates.

    Returns (molecule, heavy atom names in molecule order); hydrogens follow the
    heavy atoms.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    observed = {}
    for atom in residue:
        if not atom.is_hydrogen() and atom.name in component.elements:
            observed.setdefault(atom.name, atom.pos)
    if not observed:
        raise ValueError(f"no atoms of {residue.name} match the CCD definition")

    rw = Chem.RWMol()
    index = {}
    for name in observed:
        atom = Chem.Atom(component.elements[name])
        atom.SetFormalCharge(component.charges[name])
        index[name] = rw.AddAtom(atom)
    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.QUADRUPLE,
        1.5: Chem.BondType.AROMATIC,
    }
    for a, b, order in component.bonds:
        if a in index and b in index:
            rw.AddBond(index[a], index[b], bond_types[order])
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for name, i in index.items():
        pos = observed[name]
        conf.SetAtomPosition(i, Point3D(pos.x, pos.y, pos.z))
    mol.AddConformer(conf, assignId=True)
    # open valences (removed leaving atoms, links to the polymer) become hydrogens
    mol = Chem.AddHs(mol, addCoords=True)
    return mol, list(index)
