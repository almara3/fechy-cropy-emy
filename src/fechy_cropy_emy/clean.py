"""Stage 3 of the `pdb` dataset: the chains and ligands OpenFold3 keeps.

There is no annotation; every chain OpenFold3 can model may be cropped. The
export runs OpenFold3's own cleanup (AF3 SI 2.5.4) on the full structure, so
this stage applies the same filters in the same order, and crops never hold
anything the export would drop:

1. waters, hydrogens and, in X-ray structures, crystallization aids
   (:func:`~fechy_cropy_emy.structure.ligand_residues`);
2. polymers with up to 3 resolved residues;
3. polymers whose resolved residues are all unknown (UNK);
4. clashing chains: of two chains (polymers or ligand chains) of which one has
   more than 30 % of its heavy atoms within 1.7 A of the other, the one with
   the higher fraction is removed; bonded residue pairs (covalent links,
   disulfides, metal coordination records, ligand attachments) do not count;
5. protein chains with consecutive resolved C-alpha atoms more than 10 A apart.

Removing a polymer also removes the ligands attached to it (glycans), as in
OpenFold3. Only protein, DNA and RNA polymers are kept. Chains are identified
by label_asym_id (polymers also carry their author chain id).
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from fechy_cropy_emy.config import CleanConfig, Config
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED, Entry, Manifest
from fechy_cropy_emy.structure import (
    CRYSTALLIZATION_AIDS,
    LigandGroup,
    LigandResidue,
    PolymerChain,
    bond_records,
    ligand_groups,
    ligand_residues,
    polymer_chains,
    read_structure,
)

log = logging.getLogger(__name__)

STAGE = "clean"
MOLECULE_TYPES = {
    gemmi.PolymerType.PeptideL: "protein",
    gemmi.PolymerType.Dna: "dna",
    gemmi.PolymerType.Rna: "rna",
    gemmi.PolymerType.DnaRnaHybrid: "dna_rna_hybrid",
}


class Rejected(Exception):
    """Nothing of the entry can be used."""


@dataclass
class CleanChain:
    auth_chain: str
    label_asym: str
    entity_id: str
    molecule_type: str  # protein, dna, rna, dna_rna_hybrid
    seq_length: int
    n_resolved: int


@dataclass
class CleanLigand:
    """A ligand group: one molecule, glycan tree or ion."""

    residues: list[list[str]]  # [label_asym, seq_id, name] per residue
    n_heavy: int
    is_ion: bool
    # polymer residues it is covalently attached to, [auth_chain, label_seq_id]
    attached_to: list[list] = field(default_factory=list)


@dataclass
class Cleaned:
    pdb_id: str
    release_date: str | None
    chains: list[CleanChain]
    ligands: list[CleanLigand] = field(default_factory=list)
    # removed chain (label_asym_id) -> reason
    removed: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Cleaned:
        data = dict(data)
        data["chains"] = [CleanChain(**c) for c in data["chains"]]
        data["ligands"] = [CleanLigand(**x) for x in data.get("ligands", [])]
        return cls(**data)


def main_conformer_atoms(residue: gemmi.Residue) -> list[tuple[float, float, float]]:
    """Heavy atoms without altloc plus those of the altloc with the highest mean
    occupancy, as OpenFold3 reads structures (biotite ``altloc="occupancy"``)."""
    occupancy: dict[str, list[float]] = {}
    for atom in residue:
        if atom.altloc != "\0":
            occupancy.setdefault(atom.altloc, []).append(atom.occ)
    best = max(occupancy, key=lambda a: np.mean(occupancy[a])) if occupancy else "\0"
    return [
        (a.pos.x, a.pos.y, a.pos.z)
        for a in residue
        if not a.is_hydrogen() and a.altloc in ("\0", best)
    ]


def _units(
    chains: dict[str, PolymerChain], ligands: dict[tuple, LigandResidue]
) -> dict[str, tuple[np.ndarray, list[tuple]]]:
    """label_asym_id -> heavy-atom coordinates and the residue key of each atom."""
    units: dict[str, tuple[list, list]] = {}
    for chain in chains.values():
        xyz, keys = units.setdefault(chain.label_asym, ([], []))
        for seq_id, residue in chain.residues.items():
            atoms = main_conformer_atoms(residue)
            xyz.extend(atoms)
            keys.extend([(chain.auth_chain, seq_id)] * len(atoms))
    for key, ligand in ligands.items():
        xyz, keys = units.setdefault(key[1], ([], []))
        atoms = main_conformer_atoms(ligand.residue)
        xyz.extend(atoms)
        keys.extend([key] * len(atoms))
    return {
        asym: (np.array(xyz, dtype=float).reshape(-1, 3), keys)
        for asym, (xyz, keys) in units.items()
        if xyz
    }


def clashing_chains(
    units: dict[str, tuple[np.ndarray, list[tuple]]],
    links: set[frozenset],
    distance: float,
    fraction: float,
) -> set[str]:
    """Chains to remove: per clashing pair the one with the higher clash fraction."""
    asyms = sorted(units)
    xyz = np.concatenate([units[a][0] for a in asyms])
    owner = np.concatenate([np.full(len(units[a][0]), i) for i, a in enumerate(asyms)])
    keys = [k for a in asyms for k in units[a][1]]
    pairs = cKDTree(xyz).query_pairs(distance, output_type="ndarray")
    clashing: dict[tuple[int, int], tuple[set, set]] = {}
    for i, j in pairs:
        a, b = owner[i], owner[j]
        if a == b or frozenset((keys[i], keys[j])) in links:
            continue
        if a > b:
            a, b, i, j = b, a, j, i
        atoms_a, atoms_b = clashing.setdefault((a, b), (set(), set()))
        atoms_a.add(i)
        atoms_b.add(j)
    remove = set()
    for (a, b), (atoms_a, atoms_b) in clashing.items():
        fa = len(atoms_a) / len(units[asyms[a]][0])
        fb = len(atoms_b) / len(units[asyms[b]][0])
        if fa > fraction or fb > fraction:
            # ties go to the larger chain id, as in OpenFold3
            remove.add(asyms[a] if fa > fb else asyms[b])
    return remove


def ca_gap(chain: PolymerChain, max_distance: float) -> float | None:
    """Largest distance between consecutive resolved C-alpha atoms above the limit."""
    worst = None
    for seq_id, residue in chain.residues.items():
        following = chain.residues.get(seq_id + 1)
        if following is None:
            continue
        ca, ca_next = residue.find_atom("CA", "*"), following.find_atom("CA", "*")
        if ca is None or ca_next is None:
            continue
        d = ca.pos.dist(ca_next.pos)
        if d > max_distance and (worst is None or d > worst):
            worst = d
    return worst


def _links(st: gemmi.Structure, groups: list[LigandGroup]) -> set[frozenset]:
    links = {frozenset(pair) for pair in bond_records(st)}
    for group in groups:
        links |= {frozenset((key, parent)) for key, parent in group.parents.items()}
    return links


def clean_entry(entry: Entry, path: Path, cfg: CleanConfig) -> Cleaned:
    st = read_structure(path)
    # OpenFold3 removes crystallization aids from X-ray structures only
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS if entry.method == "XRAY" else frozenset())
    groups = ligand_groups(st, ligands)
    chains = polymer_chains(st)
    removed: dict[str, str] = {}

    def remove(chain: PolymerChain, reason: str) -> None:
        removed[chain.label_asym] = reason
        del chains[chain.auth_chain]

    for chain in list(chains.values()):
        if chain.polymer_type not in MOLECULE_TYPES:
            remove(chain, f"polymer type {chain.polymer_type.name}")
        elif len(chain.residues) < cfg.min_polymer_residues:
            remove(chain, f"{len(chain.residues)} resolved residues")
        elif all(r.name == "UNK" for r in chain.residues.values()):
            remove(chain, "all residues unknown")

    def drop_orphans() -> None:
        """Ligand groups attached to a removed polymer go with it."""
        for group in groups:
            if any(chain not in chains for chain, _ in group.attached_to):
                for key in group.residues:
                    if ligands.pop(key, None) is not None:
                        removed.setdefault(key[1], "attached to a removed chain")

    drop_orphans()
    units = _units(chains, ligands)
    if units:
        clashes = clashing_chains(
            units, _links(st, groups), cfg.clash_distance, cfg.clash_fraction
        )
        for chain in list(chains.values()):
            if chain.label_asym in clashes:
                remove(chain, "clashes with another chain")
        for key in [k for k in ligands if k[1] in clashes]:
            del ligands[key]
            removed[key[1]] = "clashes with another chain"
    for chain in list(chains.values()):
        if chain.is_protein and (gap := ca_gap(chain, cfg.max_ca_distance)) is not None:
            remove(chain, f"consecutive C-alpha atoms {gap:.1f} A apart")
    drop_orphans()

    if not chains:
        reasons = ", ".join(f"{k}: {v}" for k, v in removed.items())
        raise Rejected(f"no usable polymer chain ({reasons})" if reasons else "no polymer chain")

    kept_ligands = []
    for group in groups:
        residues = [key for key in group.residues if key in ligands]
        if not residues:
            continue
        kept_ligands.append(
            CleanLigand(
                residues=[[k[1], k[2], ligands[k].name] for k in residues],
                n_heavy=sum(ligands[k].n_heavy for k in residues),
                is_ion=len(residues) == 1 and ligands[residues[0]].is_ion,
                attached_to=[list(r) for r in group.attached_to],
            )
        )
    return Cleaned(
        pdb_id=entry.pdb_id,
        release_date=entry.release_date,
        chains=[
            CleanChain(
                auth_chain=c.auth_chain,
                label_asym=c.label_asym,
                entity_id=c.entity_id,
                molecule_type=MOLECULE_TYPES[c.polymer_type],
                seq_length=len(c.sequence),
                n_resolved=len(c.residues),
            )
            for c in chains.values()
        ],
        ligands=kept_ligands,
        removed=removed,
    )


def _work(entry: Entry, path: Path, cfg: CleanConfig) -> tuple[str, dict | str]:
    try:
        return DONE, clean_entry(entry, path, cfg).to_dict()
    except Rejected as exc:
        return SKIPPED, str(exc)
    except Exception as exc:  # noqa: BLE001 - recorded per entry, the run continues
        return FAILED, f"{type(exc).__name__}: {exc}"


def run(
    cfg: Config, manifest: Manifest, retry_failed: bool = False, limit: int | None = None
) -> dict[str, int]:
    pdb_ids = manifest.pending(STAGE, requires="fetch", retry_failed=retry_failed)[:limit]
    counts = {DONE: 0, SKIPPED: 0, FAILED: 0}
    log.info("cleaning %d entries", len(pdb_ids))
    with ProcessPoolExecutor(max_workers=cfg.clean.workers) as pool:
        futures = {
            pool.submit(
                _work, manifest.get_entry(pdb_id), cif_path(cfg.cif_dir, pdb_id), cfg.clean
            ): pdb_id
            for pdb_id in pdb_ids
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            status, result = future.result()
            if status == DONE:
                manifest.put_result(pdb_id, STAGE, result)
                message = f"{len(result['chains'])} chains, {len(result['ligands'])} ligands"
                manifest.set_status(pdb_id, STAGE, DONE, message)
            else:
                log.info("%s %s: %s", pdb_id, status, result)
                manifest.set_status(pdb_id, STAGE, status, result)
            counts[status] += 1
    return counts
