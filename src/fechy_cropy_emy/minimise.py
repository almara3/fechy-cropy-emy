"""Stage 5: restrained energy minimisation of the crop and its shell.

* Region: the polymer residues and ligands of crop + shell (first conformer,
  no hydrogens). Ligands, glycan sugars, ions and modified residues are
  *frozen units*: they keep their positions (stiff restraints) but interact
  with the protein through their full non-bonded terms.
* Polymer: every contiguous fragment becomes its own chain. Protein ends at
  cuts and at unresolved stretches get neutral caps (ACE before the first
  residue, NME after the last); the cap atoms take the coordinates of the
  neighbouring residue (C, O, CA / N, CA) where it is resolved and ideal
  geometry otherwise. True chain termini stay charged. Resolved gaps of up to
  ``max_filled_gap`` residues between fragments are added to the region. Nucleic-acid fragments
  lose the 5' phosphate at their start (5'-terminal templates). MSE becomes
  MET, as in OpenFold3. PDBFixer adds missing side-chain atoms and hydrogens.
* Force field: Amber14 (ff14SB, OL15/OL3, ion parameters) for the polymer and
  ions, OpenFF (Sage) Lennard-Jones with NAGL partial charges for the other
  frozen units, generated from their CCD definition; if that fails, element
  Lennard-Jones only (flagged). GB/OBC2 implicit solvent with mbondi2 radii
  over all atoms. Non-bonded interactions are excluded between covalently
  linked units (glycan - Asn) and between a cap and the frozen residue whose
  positions it copies.
* Restraints on heavy atoms follow the B-factors: an atom with isotropic
  displacement U = B / 8 pi^2 per axis gets k = kT / U (times
  ``bfactor_scale``, clamped to [``restraint_min``, ``restraint_max``]), so
  well-ordered atoms are held tightly and mobile ones loosely. Cryo-EM entries
  and X-ray entries without informative B-factors (all equal or not positive)
  use the fixed ``restraint_crop`` instead. Towards the outer edge of the shell
  restraints rise linearly to ``restraint_edge``; copied caps get
  ``restraint_edge``, ideal caps none.

The result is the region with minimised coordinates (caps, hydrogens and
atoms added by PDBFixer removed) as mmCIF, plus metrics.
"""

from __future__ import annotations

import gzip
import io
import logging
import math
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from fechy_cropy_emy.ccd import Component, component_path, fetch_components, rdkit_molecule
from fechy_cropy_emy.config import Config, CropConfig, MinimiseConfig
from fechy_cropy_emy.crop import STAGE as CROP
from fechy_cropy_emy.cropping import Crop
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, FAILED, Manifest
from fechy_cropy_emy.structure import (
    COVALENT_CUTOFF,
    CRYSTALLIZATION_AIDS,
    STANDARD_RESIDUES,
    PolymerChain,
    disulfide_bonds,
    ligand_groups,
    ligand_residues,
    polymer_chains,
    read_structure,
)

log = logging.getLogger(__name__)

STAGE = "minimise"
KCAL_A2_TO_KJ_NM2 = 418.4
PHOSPHATE_ATOMS = {"P", "OP1", "OP2", "OP3"}
# atoms of an unknown residue (UNK) that are minimised, as ALA
UNK_ATOMS = {"N", "CA", "C", "O", "OXT", "CB"}
# ions with Amber14 parameters (amber14/tip3p.xml)
ION_TEMPLATES = {"BA", "BR", "CA", "CD", "CL", "CO", "CU", "FE", "FE2", "HG", "IOD", "K", "LI",
                 "MG", "MN", "NA", "NI", "SR", "ZN"}  # fmt: skip
# van der Waals radii (Angstrom) for the clash count
CLASH_RADII = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "SE": 1.9, "P": 1.8}
# overlap (Angstrom) beyond which two heavy atoms clash (MolProbity uses 0.4)
CLASH_OVERLAP = 0.4
BOLTZMANN_KCAL = 0.0019872  # kcal/mol/K
# OBC2 / mbondi2: radius (Angstrom) and screening factor per element
GB_PARAMETERS = {"H": (1.2, 0.85), "C": (1.7, 0.72), "N": (1.55, 0.79), "O": (1.5, 0.85),
                 "S": (1.8, 0.96), "P": (1.85, 0.86), "F": (1.5, 0.88), "CL": (1.7, 0.80),
                 "BR": (1.85, 0.80), "I": (1.98, 0.80), "SE": (1.9, 0.80)}  # fmt: skip
# element Lennard-Jones (sigma nm, epsilon kJ/mol, GAFF-like) for units without parameters
FALLBACK_LJ = {"C": (0.340, 0.36), "N": (0.325, 0.71), "O": (0.296, 0.88), "S": (0.356, 1.05),
               "P": (0.374, 0.84), "F": (0.312, 0.26), "CL": (0.347, 1.10),
               "BR": (0.360, 1.32), "I": (0.384, 1.72)}  # fmt: skip
DEFAULT_LJ = (0.330, 0.50)
# shift (Angstrom) that separates the two caps copying the CA of one frozen residue
CAP_NUDGE = 0.1


@dataclass
class MinimiseResult:
    n_atoms: int
    n_caps: int
    energy_initial: float  # kJ/mol
    energy_final: float
    rmsd_crop: float  # Angstrom, heavy atoms of crop residues
    max_shift: float  # Angstrom, any heavy atom
    frozen_parametrised: list[str] = field(default_factory=list)
    frozen_steric_only: dict[str, str] = field(default_factory=dict)  # name -> reason
    platform: str = ""
    restraint_mode: str = ""  # bfactor or fixed (as used, after fallback)
    # clashing heavy-atom pairs involving the crop, before and after
    clashes_initial: int = 0
    clashes_final: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# geometry --------------------------------------------------------------------


def place(a, b, c, bond: float, angle: float, torsion: float) -> np.ndarray:
    """Position d with |cd| = bond, angle(b, c, d) and dihedral(a, b, c, d) in degrees."""
    a, b, c = (np.asarray(x, dtype=float) for x in (a, b, c))
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    angle, torsion = math.radians(angle), math.radians(torsion)
    d2 = np.array(
        [-bond * math.cos(angle), bond * math.sin(angle) * math.cos(torsion),
         bond * math.sin(angle) * math.sin(torsion)]
    )  # fmt: skip
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def dihedral(a, b, c, d) -> float:
    a, b, c, d = (np.asarray(x, dtype=float) for x in (a, b, c, d))
    b0, b1, b2 = a - b, c - b, d - c
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def _xyz(residue: gemmi.Residue, name: str):
    atom = residue.find_atom(name, "*")
    return None if atom is None else np.array([atom.pos.x, atom.pos.y, atom.pos.z])


def ace_cap(
    first: gemmi.Residue, previous: gemmi.Residue | None, avoid: cKDTree | None = None
) -> tuple[dict[str, np.ndarray], bool] | None:
    """ACE atoms before `first` and whether they are ideal (not copied).

    Copied from the previous residue (C, O, CA) if it is resolved; otherwise
    ideal geometry with the phi angle (30 degree steps) that keeps the cap
    farthest from the atoms in `avoid`. None if `first` lacks backbone atoms.
    """
    if previous is not None:
        atoms = {"C": _xyz(previous, "C"), "O": _xyz(previous, "O"), "CH3": _xyz(previous, "CA")}
        if all(v is not None for v in atoms.values()):
            return atoms, False
    n, ca, c = (_xyz(first, x) for x in ("N", "CA", "C"))
    if n is None or ca is None or c is None:
        return None
    best, best_clearance = None, -1.0
    for phi in range(-180, 180, 30):
        c_prev = place(c, ca, n, 1.33, 121.7, phi)
        atoms = {
            "C": c_prev,
            "O": place(ca, n, c_prev, 1.23, 122.7, 0.0),
            "CH3": place(ca, n, c_prev, 1.52, 116.2, 180.0),
        }
        if avoid is None:
            return atoms, True
        clearance = float(avoid.query(np.array(list(atoms.values())))[0].min())
        if clearance > best_clearance:
            best, best_clearance = atoms, clearance
    return best, True


def nme_cap(
    last: gemmi.Residue, following: gemmi.Residue | None
) -> tuple[dict[str, np.ndarray], bool] | None:
    """NME atoms after `last` and whether they are ideal (not copied).

    Copied from the following residue (N, CA) if it is resolved; otherwise
    ideal geometry in the peptide plane given by the carbonyl O. None if `last`
    lacks backbone atoms.
    """
    if following is not None:
        atoms = {"N": _xyz(following, "N"), "CH3": _xyz(following, "CA")}
        if all(v is not None for v in atoms.values()):
            return atoms, False
    n, ca, c, o = (_xyz(last, x) for x in ("N", "CA", "C", "O"))
    if n is None or ca is None or c is None or o is None:
        return None
    psi = dihedral(n, ca, c, o) + 180.0
    n_next = place(n, ca, c, 1.33, 116.2, psi)
    return {"N": n_next, "CH3": place(ca, c, n_next, 1.46, 121.7, 180.0)}, True


def count_clashes(st: gemmi.Structure, crop_keys: set, links: list[tuple]) -> int:
    """Heavy-atom pairs overlapping by more than CLASH_OVERLAP, involving the crop.

    Pairs within a residue, between sequence neighbours, between covalently
    linked residues (`links`, e.g. disulfides and glycan links), polar N/O pairs
    (hydrogen bonds), S-S pairs and ions (metal coordination) are ignored.
    """
    keys, xyz, elements = [], [], []
    for chain in st[0]:
        for residue in chain:
            if residue.entity_type == gemmi.EntityType.Polymer:
                key = (chain.name, residue.label_seq)
            else:
                key = ("ligand", residue.subchain, str(residue.seqid))
            heavy = [atom for atom in residue if not atom.is_hydrogen()]
            if residue.entity_type != gemmi.EntityType.Polymer and len(heavy) == 1:
                continue  # ion
            for atom in heavy:
                keys.append(key)
                xyz.append((atom.pos.x, atom.pos.y, atom.pos.z))
                elements.append(atom.element.name.upper())
    if not xyz:
        return 0
    linked = {frozenset(pair) for pair in links}
    polar = {"N", "O"}
    cutoff = 2 * max(CLASH_RADII.values()) - CLASH_OVERLAP
    count = 0
    for i, j in cKDTree(np.array(xyz)).query_pairs(cutoff):
        a, b = keys[i], keys[j]
        if a == b or (a not in crop_keys and b not in crop_keys):
            continue
        if a[0] == b[0] and a[0] != "ligand" and abs(a[1] - b[1]) <= 1:
            continue
        ea, eb = elements[i], elements[j]
        if frozenset((a, b)) in linked or {ea, eb} <= polar or ea == eb == "S":
            continue
        limit = CLASH_RADII.get(ea, 1.7) + CLASH_RADII.get(eb, 1.7) - CLASH_OVERLAP
        if np.linalg.norm(np.subtract(xyz[i], xyz[j])) < limit:
            count += 1
    return count


def bfactors_informative(b_values: list[float]) -> bool:
    return bool(b_values) and min(b_values) > 0 and float(np.std(b_values)) >= 1.0


def bfactor_restraint(b: float, cfg: MinimiseConfig) -> float:
    """Restraint (kcal/mol/A^2) whose thermal spread matches the B-factor."""
    k = cfg.bfactor_scale * BOLTZMANN_KCAL * cfg.temperature * 8 * math.pi**2 / b
    return min(cfg.restraint_max, max(cfg.restraint_min, k))


# region ----------------------------------------------------------------------


@dataclass
class _Fragment:
    chain: PolymerChain
    positions: list[int]
    ace: dict[str, np.ndarray] | None = None
    nme: dict[str, np.ndarray] | None = None
    # ideal caps are not restrained (they did not exist in the experiment)
    ace_ideal: bool = False
    nme_ideal: bool = False
    # frozen units whose positions the caps copy (excluded from cap interactions)
    ace_source: tuple | None = None
    nme_source: tuple | None = None


@dataclass
class _Region:
    fragments: list[_Fragment]
    crop_keys: set  # polymer (auth, label_seq) and ligand keys in the crop
    frozen: dict  # key -> (name, gemmi.Residue)
    links: list[tuple]  # covalently linked (frozen key, partner key) pairs


def _peptide_bonded(chain: PolymerChain, a: int, b: int) -> bool:
    """Whether resolved residue `a` is bonded to `b` across unresolved residues.

    Some models join the ends of a gap in the deposited sequence by a peptide
    bond; caps for both ends would sit on the atoms of the other end.
    """
    c, n = _xyz(chain.residues[a], "C"), _xyz(chain.residues[b], "N")
    return (
        chain.is_protein
        and c is not None
        and n is not None
        and float(np.linalg.norm(c - n)) < COVALENT_CUTOFF
    )


def _region(
    st: gemmi.Structure, crop: Crop, method: str, max_filled_gap: int = 30
) -> tuple[_Region, dict]:
    chains = polymer_chains(st)
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS if method == "XRAY" else frozenset())
    positions: dict[str, set[int]] = defaultdict(set)
    crop_keys: set = set()
    for cc in crop.chains:
        for start, end in cc.segments:
            positions[cc.auth_chain].update(range(start, end + 1))
            crop_keys.update((cc.auth_chain, p) for p in range(start, end + 1))
        for start, end in cc.shell_segments:
            positions[cc.auth_chain].update(range(start, end + 1))

    frozen: dict = {}
    for lig in crop.ligands:
        key = ("ligand", lig.label_asym, lig.seq_id)
        if key in ligands:
            frozen[key] = (ligands[key].name, ligands[key].residue)
            if not lig.shell:
                crop_keys.add(key)

    # resolved gaps of up to `max_filled_gap` residues join the region: no caps
    # (which would overlap for a single missing residue) and real surroundings
    for auth, pos in positions.items():
        chain = chains[auth]
        ordered = sorted(p for p in pos if p in chain.residues)
        for a, b in zip(ordered, ordered[1:]):
            gap = range(a + 1, b)
            if 0 < len(gap) <= max_filled_gap and all(p in chain.residues for p in gap):
                pos.update(gap)

    region_xyz = [
        (atom.pos.x, atom.pos.y, atom.pos.z)
        for auth, pos in positions.items()
        for p in pos
        if p in chains[auth].residues
        for atom in chains[auth].residues[p]
    ] + [(atom.pos.x, atom.pos.y, atom.pos.z) for _, res in frozen.values() for atom in res]
    avoid = cKDTree(np.array(region_xyz)) if region_xyz else None

    fragments = []
    for auth, pos in positions.items():
        chain = chains[auth]
        resolved = sorted(p for p in pos if p in chain.residues)
        runs: list[list[int]] = []
        for p in resolved:
            name = chain.residue_names[p - 1]
            if name not in STANDARD_RESIDUES:
                frozen[(auth, p)] = (name, chain.residues[p])  # modified residue
                continue
            if runs and (p == runs[-1][-1] + 1 or _peptide_bonded(chain, runs[-1][-1], p)):
                runs[-1].append(p)
            else:
                runs.append([p])
        for run in runs:
            frag = _Fragment(chain, run)
            first, last = run[0], run[-1]
            if chain.is_protein and first > 1:
                cap = ace_cap(chain.residues[first], chain.residues.get(first - 1), avoid)
                if cap is not None:
                    frag.ace, frag.ace_ideal = cap
                    if (auth, first - 1) in frozen:
                        frag.ace_source = (auth, first - 1)
            if chain.is_protein and last < len(chain.sequence):
                cap = nme_cap(chain.residues[last], chain.residues.get(last + 1))
                if cap is not None:
                    frag.nme, frag.nme_ideal = cap
                    if (auth, last + 1) in frozen:
                        frag.nme_source = (auth, last + 1)
            fragments.append(frag)

    # the NME and ACE on both sides of a single frozen residue (e.g. CIR, MLY) both
    # copy its CA; PDBFixer adds hydrogens with a minimisation that has no exclusion
    # for them, and coincident atoms make its energy NaN
    nme_sources = {f.nme_source for f in fragments if f.nme_source is not None}
    for frag in fragments:
        if frag.ace_source in nme_sources and not frag.ace_ideal:
            ch3, c = frag.ace["CH3"], frag.ace["C"]
            frag.ace["CH3"] = ch3 + CAP_NUDGE * (c - ch3) / np.linalg.norm(c - ch3)

    links = []
    for group in ligand_groups(st, ligands):
        for key, parent in group.parents.items():
            if key in frozen:
                links.append((key, parent))
        if not group.parents:
            # free groups (e.g. an oligosaccharide) are linked among themselves
            members = [k for k in group.residues if k in frozen]
            links.extend(
                (a, b) for i, a in enumerate(members) for b in members[i + 1 :]  # noqa: E203
            )
    for auth, p in [k for k in frozen if k[0] != "ligand"]:
        for neighbour in ((auth, p - 1), (auth, p + 1)):
            if neighbour[1] in positions[auth]:
                links.append(((auth, p), neighbour))
    return _Region(fragments, crop_keys, frozen, links), chains


def _polymer_cif(region: _Region) -> tuple[str, dict[str, str]]:
    """mmCIF of the capped fragments for PDBFixer; returns (text, fragment id -> auth chain)."""
    st = gemmi.Structure()
    model = gemmi.Model("1")
    frag_chain: dict[str, str] = {}
    for i, frag in enumerate(region.fragments):
        chain_id = f"F{i}"
        frag_chain[chain_id] = frag.chain.auth_chain
        chain = gemmi.Chain(chain_id)

        def add(name: str, number: int, atoms: list[tuple[str, str, np.ndarray]]):
            res = gemmi.Residue()
            res.name = name
            res.seqid = gemmi.SeqId(number, " ")
            res.entity_type = gemmi.EntityType.Polymer
            for atom_name, element, xyz in atoms:
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element(element)
                atom.pos = gemmi.Position(*xyz)
                res.add_atom(atom)
            chain.add_residue(res)

        if frag.ace is not None:
            add("ACE", frag.positions[0] - 1,
                [(n, "C" if n != "O" else "O", xyz) for n, xyz in frag.ace.items()])  # fmt: skip
        for k, p in enumerate(frag.positions):
            residue = frag.chain.residues[p]
            name = "MET" if residue.name == "MSE" else residue.name
            if residue.name == "UNK":
                # unknown residues are traced as poly-Ala (Gly without CB); other
                # side-chain atoms keep their coordinates
                name = "GLY" if residue.find_atom("CB", "*") is None else "ALA"
            atoms = []
            for atom in residue:
                atom_name, element = atom.name, atom.element.name
                if residue.name == "MSE" and atom_name == "SE":
                    atom_name, element = "SD", "S"
                if residue.name == "UNK" and atom_name not in UNK_ATOMS:
                    continue
                if frag.chain.is_nucleic_acid and k == 0 and atom_name in PHOSPHATE_ATOMS:
                    continue
                atoms.append((atom_name, element, (atom.pos.x, atom.pos.y, atom.pos.z)))
            add(name, p, atoms)
        if frag.nme is not None:
            add("NME", frag.positions[-1] + 1,
                [(n, "N" if n == "N" else "C", xyz) for n, xyz in frag.nme.items()])  # fmt: skip
        model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    return st.make_mmcif_document().as_string(), frag_chain


# system ----------------------------------------------------------------------


def _frozen_molecule(name: str, residue: gemmi.Residue, ccd_dir: Path, cfg: MinimiseConfig):
    """OpenFF molecule with NAGL charges and its heavy-atom names (raises on failure)."""
    from openff.toolkit import Molecule
    from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper

    path = component_path(ccd_dir, name)
    if not path.exists():
        raise ValueError("no CCD definition")
    rdmol, heavy_names = rdkit_molecule(Component(path), residue)
    mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    mol.assign_partial_charges(cfg.charge_model, toolkit_registry=NAGLToolkitWrapper())
    # fail here, not in createSystem, if the force field lacks terms (e.g. CO in CMO)
    _openff_forcefield(cfg.small_molecule_forcefield).create_interchange(
        mol.to_topology(), charge_from_molecules=[mol]
    )
    return mol, heavy_names


@lru_cache
def _openff_forcefield(name: str):
    from openff.toolkit import ForceField

    return ForceField(name if name.endswith(".offxml") else f"{name}.offxml")


def _gb_parameters(element: str, bonded_to: set[str]) -> tuple[float, float]:
    radius, scale = GB_PARAMETERS.get(element, (1.5, 0.8))
    if element == "H" and "N" in bonded_to:
        radius = 1.3
    return radius / 10.0, scale


def minimise_entry(
    path: Path, crop: Crop, method: str, crop_cfg: CropConfig, cfg: MinimiseConfig, ccd_dir: Path
) -> tuple[gemmi.Structure, MinimiseResult]:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from pdbfixer import PDBFixer

    st = read_structure(path)
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    region, chains = _region(st, crop, method, cfg.max_filled_gap)

    text, frag_chain = _polymer_cif(region)
    fixer = PDBFixer(pdbxfile=io.StringIO(text))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    modeller = app.Modeller(fixer.topology, fixer.positions)

    # frozen units: ions and OpenFF molecules into the topology, failures by hand
    molecules = []
    unit_atoms: dict = {}  # frozen key -> list of (atom index, heavy atom name or None)
    steric: dict = {}
    ions: dict[int, str] = {}  # atom index -> ion template (e.g. FE and FE2 both match Fe)
    result = MinimiseResult(0, 0, 0.0, 0.0, 0.0, 0.0)
    for key, (name, residue) in region.frozen.items():
        label = f"{name} {':'.join(str(k) for k in key[1:] if k is not None)}"
        heavy = [a for a in residue if not a.is_hydrogen()]
        start = modeller.topology.getNumAtoms()
        if name in ION_TEMPLATES and len(heavy) == 1:
            top = app.Topology()
            res = top.addResidue(name, top.addChain())
            top.addAtom(heavy[0].name, app.Element.getBySymbol(heavy[0].element.name), res)
            pos = heavy[0].pos
            modeller.add(top, [mm.Vec3(pos.x, pos.y, pos.z) * u.angstrom])
            unit_atoms[key] = [(start, heavy[0].name)]
            ions[start] = name
            result.frozen_parametrised.append(label)
            continue
        try:
            mol, heavy_names = _frozen_molecule(name, residue, ccd_dir, cfg)
        except Exception as exc:  # noqa: BLE001 - any failure falls back to sterics
            steric[key] = heavy
            result.frozen_steric_only[label] = f"{type(exc).__name__}: {exc}"[:200]
            continue
        molecules.append(mol)
        conf = mol.conformers[0].m_as("angstrom")
        modeller.add(mol.to_topology().to_openmm(), [mm.Vec3(*x) * u.angstrom for x in conf])
        names = heavy_names + [None] * (mol.n_atoms - len(heavy_names))
        unit_atoms[key] = [(start + i, n) for i, n in enumerate(names)]
        result.frozen_parametrised.append(label)

    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    if molecules:
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator

        generator = SMIRNOFFTemplateGenerator(
            molecules=molecules, forcefield=cfg.small_molecule_forcefield
        )
        forcefield.registerTemplateGenerator(generator.generator)
    cutoff = cfg.nonbonded_cutoff / 10.0 * u.nanometer
    topology_atoms = list(modeller.topology.atoms())
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=cutoff,
        residueTemplates={topology_atoms[i].residue: name for i, name in ions.items()},
    )
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    positions = [p.value_in_unit(u.nanometer) for p in modeller.positions]
    elements = [a.element.symbol.upper() if a.element else "C" for a in modeller.topology.atoms()]
    bonded: dict[int, set[str]] = defaultdict(set)
    for a, b in modeller.topology.bonds():
        bonded[a.index].add(elements[b.index])
        bonded[b.index].add(elements[a.index])
    for key, atoms in steric.items():
        indices = []
        for atom in atoms:
            element = atom.element.name.upper()
            index = system.addParticle(atom.element.weight)
            sigma, epsilon = FALLBACK_LJ.get(element, DEFAULT_LJ)
            nonbonded.addParticle(0.0, sigma, epsilon)
            positions.append(mm.Vec3(atom.pos.x, atom.pos.y, atom.pos.z) * 0.1)
            elements.append(element)
            indices.append((index, atom.name))
        # a frozen molecule does not interact with itself
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                nonbonded.addException(indices[a][0], indices[b][0], 0.0, 0.1, 0.0)
        unit_atoms[key] = indices

    # implicit solvent over all particles
    gb = mm.GBSAOBCForce()
    gb.setNonbondedMethod(mm.GBSAOBCForce.CutoffNonPeriodic)
    gb.setCutoffDistance(cutoff)
    for i in range(system.getNumParticles()):
        charge = nonbonded.getParticleParameters(i)[0]
        gb.addParticle(charge, *_gb_parameters(elements[i], bonded[i]))
    system.addForce(gb)

    # map topology atoms back to residues
    polymer_atoms: dict[int, tuple] = {}  # atom index -> ((auth, label_seq), atom name)
    cap_atoms: dict[int, tuple | None] = {}  # cap atom index -> frozen source key
    ideal_cap_atoms: set[int] = set()
    residue_atoms: dict[tuple, list[int]] = defaultdict(list)
    n_polymer_atoms = fixer.topology.getNumAtoms()
    frag_by_id = {f"F{i}": frag for i, frag in enumerate(region.fragments)}
    for atom in modeller.topology.atoms():
        if atom.index >= n_polymer_atoms:
            break
        res = atom.residue
        frag = frag_by_id[res.chain.id]
        if res.name in ("ACE", "NME"):
            cap_atoms[atom.index] = frag.ace_source if res.name == "ACE" else frag.nme_source
            if frag.ace_ideal if res.name == "ACE" else frag.nme_ideal:
                ideal_cap_atoms.add(atom.index)
            continue
        key = (frag_chain[res.chain.id], int(res.id))
        name = atom.name
        if name == "SD" and chains[key[0]].residue_names[key[1] - 1] == "MSE":
            name = "SE"
        polymer_atoms[atom.index] = (key, name)
        residue_atoms[key].append(atom.index)
    for key, atoms in unit_atoms.items():
        residue_atoms[key].extend(i for i, _ in atoms)

    # exclusions: covalent links to frozen units and caps copying frozen residues
    excluded: set[tuple[int, int]] = set()
    for a, b in region.links:
        for i in residue_atoms.get(a, ()):
            for j in residue_atoms.get(b, ()):
                excluded.add((min(i, j), max(i, j)))
    caps_by_source: dict[tuple, list[int]] = defaultdict(list)
    for i, source in cap_atoms.items():
        for j in residue_atoms.get(source, ()) if source else ():
            excluded.add((min(i, j), max(i, j)))
        if source:
            caps_by_source[source].append(i)
    # the NME and ACE on both sides of a frozen residue both copy its CA
    for atoms in caps_by_source.values():
        for a, i in enumerate(atoms):
            for j in atoms[a + 1 :]:  # noqa: E203
                excluded.add((min(i, j), max(i, j)))
    existing = {
        tuple(sorted(nonbonded.getExceptionParameters(k)[:2]))
        for k in range(nonbonded.getNumExceptions())
    }
    for i, j in excluded - existing:
        nonbonded.addException(i, j, 0.0, 0.1, 0.0)

    # restraints
    original = np.array(positions, dtype=float)
    frozen_indices = {i for atoms in unit_atoms.values() for i, _ in atoms}
    crop_heavy = [
        i for i, (key, _) in polymer_atoms.items()
        if key in region.crop_keys and elements[i] != "H"
    ] + [
        i for key, atoms in unit_atoms.items() if key in region.crop_keys for i, _ in atoms
        if elements[i] != "H"
    ]  # fmt: skip
    distance = cKDTree(original[crop_heavy] * 10.0).query(original * 10.0)[0]
    shell = max(crop_cfg.shell_cutoff, 1e-6)
    b_factor = {
        ((chain.name, residue.label_seq), atom.name): atom.b_iso
        for chain in st[0]
        for residue in chain
        if residue.entity_type == gemmi.EntityType.Polymer
        for atom in residue
    }
    region_b = [
        b_factor[k] for i, k in polymer_atoms.items() if elements[i] != "H" and k in b_factor
    ]
    use_b = (
        cfg.restraint_mode == "bfactor" and method == "XRAY" and bfactors_informative(region_b)
    )
    result.restraint_mode = "bfactor" if use_b else "fixed"
    restraint = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("k", "x0", "y0", "z0"):
        restraint.addPerParticleParameter(name)
    for i in range(system.getNumParticles()):
        if elements[i] == "H" or i in ideal_cap_atoms:
            continue
        if i in frozen_indices:
            k = cfg.restraint_frozen
        elif i in cap_atoms:
            k = cfg.restraint_edge
        else:
            k_atom = cfg.restraint_crop
            if use_b and polymer_atoms.get(i) in b_factor:
                k_atom = bfactor_restraint(b_factor[polymer_atoms[i]], cfg)
            frac = min(1.0, distance[i] / shell)
            k = k_atom + max(0.0, cfg.restraint_edge - k_atom) * frac
        restraint.addParticle(i, [k * KCAL_A2_TO_KJ_NM2, *original[i]])
    system.addForce(restraint)

    integrator = mm.VerletIntegrator(0.001)
    if cfg.platform:
        context = mm.Context(system, integrator, mm.Platform.getPlatformByName(cfg.platform))
    else:
        context = mm.Context(system, integrator)
    context.setPositions(original * u.nanometer)
    energy = lambda: context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(  # noqa: E731
        u.kilojoule_per_mole
    )
    result.energy_initial = energy()
    mm.LocalEnergyMinimizer.minimize(context, cfg.tolerance, cfg.max_iterations)
    result.energy_final = energy()
    final = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
        u.nanometer
    )

    # write the minimised coordinates back to the original atoms
    keep = {key for key in residue_atoms}
    region_st = st.clone()
    _keep_region(region_st, keep)
    bonded_pairs = region.links + disulfide_bonds(region_st)
    result.clashes_initial = count_clashes(region_st, region.crop_keys, bonded_pairs)
    new_xyz: dict[tuple, np.ndarray] = {}
    for i, (key, name) in polymer_atoms.items():
        new_xyz[(key, name)] = final[i] * 10.0
    shifts, crop_shifts = [], []
    for chain in st[0]:
        for residue in chain:
            if residue.entity_type == gemmi.EntityType.Polymer:
                key = (chain.name, residue.label_seq)
            else:
                key = ("ligand", residue.subchain, str(residue.seqid))
            if key not in keep:
                continue
            for atom in residue:
                xyz = new_xyz.get((key, atom.name))
                if xyz is None:
                    continue  # frozen units keep their coordinates
                old = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                shift = float(np.linalg.norm(xyz - old))
                shifts.append(shift)
                if key in region.crop_keys:
                    crop_shifts.append(shift)
                atom.pos = gemmi.Position(*xyz)
    _keep_region(st, keep)
    result.clashes_final = count_clashes(st, region.crop_keys, bonded_pairs)

    result.n_atoms = system.getNumParticles()
    result.n_caps = sum(f.ace is not None for f in region.fragments) + sum(
        f.nme is not None for f in region.fragments
    )
    result.rmsd_crop = float(np.sqrt(np.mean(np.square(crop_shifts)))) if crop_shifts else 0.0
    result.max_shift = max(shifts, default=0.0)
    result.platform = context.getPlatform().getName()
    return st, result


def _keep_region(st: gemmi.Structure, keep: set) -> None:
    """Remove all residues whose key is not in `keep`."""
    for chain in st[0]:
        for i in reversed(range(len(chain))):
            residue = chain[i]
            if residue.entity_type == gemmi.EntityType.Polymer:
                key = (chain.name, residue.label_seq)
            else:
                key = ("ligand", residue.subchain, str(residue.seqid))
            if key not in keep:
                del chain[i]
    st.remove_empty_chains()


# stage runner ----------------------------------------------------------------


def output_path(minimised_dir: Path, pdb_id: str) -> Path:
    return minimised_dir / f"{pdb_id}.cif.gz"


def _work(
    pdb_id: str, crop: dict, path: Path, method: str, cfg: Config
) -> tuple[str, dict | str]:
    try:
        st, result = minimise_entry(
            path, Crop.from_dict(crop), method, cfg.crop, cfg.minimise, cfg.ccd_dir
        )
        out = output_path(cfg.minimised_dir, pdb_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out, "wt") as fh:
            fh.write(st.make_mmcif_document().as_string())
        return DONE, result.to_dict()
    except Exception as exc:  # noqa: BLE001 - recorded per entry, the run continues
        return FAILED, f"{type(exc).__name__}: {exc}"


def _components(crop: dict, path: Path) -> set[str]:
    """CCD names of frozen units (ligands and modified residues) in the region."""
    names = {lig["name"] for lig in crop["ligands"]}
    chains = polymer_chains(read_structure(path))
    for cc in crop["chains"]:
        for start, end in cc["segments"] + cc["shell_segments"]:
            names.update(
                n for n in chains[cc["auth_chain"]].residue_names[start - 1 : end]  # noqa: E203
                if n not in STANDARD_RESIDUES
            )  # fmt: skip
    return names - ION_TEMPLATES


def run(
    cfg: Config, manifest: Manifest, client, retry_failed: bool = False, limit: int | None = None
) -> dict[str, int]:
    pdb_ids = manifest.pending(STAGE, requires=CROP, retry_failed=retry_failed)[:limit]
    crops = {pdb_id: manifest.get_result(pdb_id, CROP) for pdb_id in pdb_ids}
    names: set[str] = set()
    for pdb_id, crop in crops.items():
        names |= _components(crop, cif_path(cfg.cif_dir, pdb_id))
    fetch_components(client, cfg.http, names, cfg.ccd_dir)

    counts = {DONE: 0, FAILED: 0}
    log.info("minimising %d entries", len(pdb_ids))
    # fresh worker processes: forking a process with OpenMM/OpenFF threads can deadlock
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=cfg.minimise.workers, mp_context=context) as pool:
        futures = {
            pool.submit(
                _work,
                pdb_id,
                crops[pdb_id],
                cif_path(cfg.cif_dir, pdb_id),
                manifest.get_entry(pdb_id).method,
                cfg,
            ): pdb_id
            for pdb_id in pdb_ids
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            status, result = future.result()
            if status == DONE:
                manifest.put_result(pdb_id, STAGE, result)
                message = (
                    f"rmsd {result['rmsd_crop']:.2f} A, {result['restraint_mode']} restraints, "
                    f"clashes {result['clashes_initial']} -> {result['clashes_final']}"
                )
                if result["frozen_steric_only"]:
                    message += f", steric only: {', '.join(result['frozen_steric_only'])}"
                manifest.set_status(pdb_id, STAGE, DONE, message)
            else:
                log.info("%s %s: %s", pdb_id, status, result)
                manifest.set_status(pdb_id, STAGE, status, result)
            counts[status] += 1
    return counts
