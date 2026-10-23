"""Interface cropping, independent of what the molecules are.

Polymer chains (or residue ranges of them) and ligand residues (small
molecules, ions, glycan sugars) are sorted into groups, e.g. antibody vs
antigen; ligands may also be context (group None), which can be cropped but
does not define the interface. The interface is formed by units of different
groups with heavy atoms within ``interface_cutoff``. The crop

1. ranks units (resolved polymer residues and ligand residues) by distance to
   the nearest interface unit (representative atom: CA, C1' or centroid), ties
   broken by distance to the interface centre, so that an interface larger than
   the budget is cut down to its central part;
2. adds units in that order while the *expanded* crop fits ``crop_size``
   tokens. Expansion builds the transition zone: sequence gaps of at most
   ``max_gap_fill`` residues between selected residues of a chain are filled
   (including unresolved residues, which become masked tokens) and fragments
   shorter than ``min_fragment_length`` are extended. Units that do not fit are
   skipped; the crop stops after ``MAX_MISFITS`` of them in a row;
3. adds a shell of units within ``shell_cutoff`` of the crop. Crop plus shell
   is the region that is energy-minimised; only the crop is used for training.

Tokens follow OpenFold3: one per standard residue, one per heavy atom for
modified residues and ligands; the exact rules are in :mod:`tokenisation`.

The crop only cuts peptide/phosphodiester bonds between polymer residues.
Other bonds are kept whole: disulfide partners are
added together, a ligand residue only enters with the residue it hangs on (so
glycans are trimmed from their tips) and a free ligand group enters whole.
Disulfide partners outside the selected chains cannot be added; such bonds are
counted in ``n_cut_bonds``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from fechy_cropy_emy.config import CropConfig
from fechy_cropy_emy.structure import (
    STANDARD_RESIDUES,
    LigandKey,
    LigandResidue,
    PolymerChain,
    ResidueKey,
    heavy_atom_coords,
)
from fechy_cropy_emy.tokenisation import TokenTable

Key = ResidueKey | LigandKey
# consecutive units that do not fit the budget before the crop is finished
MAX_MISFITS = 25


@dataclass
class ChainSelection:
    """A polymer chain (or a residue range of it) that may be cropped."""

    auth_chain: str
    group: str  # the interface is computed between different groups
    seq_start: int = 1
    seq_end: int | None = None  # None: up to the end of the chain
    role: str = ""  # free label carried into the result (e.g. heavy, antigen)


@dataclass
class LigandSelection:
    """A ligand residue that may be cropped."""

    residue: LigandResidue
    group: str | None  # None: context, not part of the interface
    # units that must be in the crop with it: the residue it hangs on, or the
    # other members of a free ligand group
    requires: list[Key] = field(default_factory=list)
    role: str = ""


@dataclass
class CropChain:
    auth_chain: str
    label_asym: str
    entity_id: str
    group: str
    role: str
    seq_start: int
    seq_end: int
    # [start, end] label_seq_id runs (inclusive) of the crop and of the shell
    segments: list[list[int]] = field(default_factory=list)
    shell_segments: list[list[int]] = field(default_factory=list)


@dataclass
class CropLigand:
    label_asym: str
    seq_id: str
    auth_chain: str
    name: str
    group: str | None
    role: str
    n_heavy: int
    shell: bool = False  # only in the minimisation shell


@dataclass
class Crop:
    n_tokens: int
    n_resolved: int  # resolved polymer residues and ligand residues in the crop
    n_interface: int  # interface units of the whole structure
    n_interface_in_crop: int
    n_fragments: int
    chains: list[CropChain]
    ligands: list[CropLigand] = field(default_factory=list)
    # bonds with one partner in the crop and the other outside the selections
    n_cut_bonds: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Crop:
        data = dict(data)
        data["chains"] = [CropChain(**c) for c in data["chains"]]
        data["ligands"] = [CropLigand(**c) for c in data.get("ligands", [])]
        return cls(**data)


class NoInterface(Exception):
    pass


def runs(values: list[int] | set[int]) -> list[list[int]]:
    """[1, 2, 3, 7, 8] -> [[1, 3], [7, 8]]"""
    out: list[list[int]] = []
    for v in sorted(values):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def expand(
    positions: set[int], start: int, end: int, max_gap_fill: int, min_fragment_length: int
) -> set[int]:
    """Fill short sequence gaps and extend short fragments within [start, end]."""

    def fill(pos: set[int]) -> set[int]:
        out = set(pos)
        ordered = sorted(pos)
        for a, b in zip(ordered, ordered[1:]):
            if 1 < b - a <= max_gap_fill + 1:
                out.update(range(a + 1, b))
        return out

    out = fill(positions)
    for lo, hi in runs(out):
        missing = min_fragment_length - (hi - lo + 1)
        while missing > 0 and (lo > start or hi < end):
            if hi < end:
                hi += 1
                missing -= 1
            if missing > 0 and lo > start:
                lo -= 1
                missing -= 1
        out.update(range(lo, hi + 1))
    return fill(out)


def _representative(residue) -> np.ndarray:
    for name in ("CA", "C1'"):
        atom = residue.find_atom(name, "*")
        if atom is not None:
            return np.array([atom.pos.x, atom.pos.y, atom.pos.z])
    return np.mean(heavy_atom_coords(residue), axis=0)


class _Units:
    """Flat arrays over all croppable units with resolved atoms."""

    def __init__(self):
        self.keys: list[Key] = []
        self.groups: list[str | None] = []
        self.atoms: list[tuple[float, float, float]] = []
        self.owner: list[int] = []
        self.reps: list[np.ndarray] = []

    def add(self, key: Key, group: str | None, residue) -> None:
        xyz = heavy_atom_coords(residue)
        if not xyz:
            return
        self.atoms.extend(xyz)
        self.owner.extend([len(self.keys)] * len(xyz))
        self.reps.append(_representative(residue))
        self.keys.append(key)
        self.groups.append(group)


def crop_interface(
    chains: dict[str, PolymerChain],
    selections: list[ChainSelection],
    cfg: CropConfig,
    bonds: list[tuple[ResidueKey, ResidueKey]] = (),
    ligands: list[LigandSelection] = (),
    unit_tokens: TokenTable | None = None,
) -> Crop:
    """Crop the interface between the groups; `bonds` (e.g. disulfides) are kept whole.

    `unit_tokens` overrides the token cost of units (see :mod:`tokenisation`);
    otherwise standard residues cost one token, everything else its observed
    heavy atoms.
    """
    unit_tokens = unit_tokens or TokenTable()
    ranges: dict[int, tuple[int, int]] = {}
    for sel in selections:
        chain = chains[sel.auth_chain]
        end = len(chain.sequence) if sel.seq_end is None else sel.seq_end
        ranges[id(sel)] = (sel.seq_start, end)
    if len({s.group for s in selections} | {lg.group for lg in ligands} - {None}) < 2:
        raise ValueError("cropping an interface needs at least two groups")

    def selection_of(key: ResidueKey) -> int | None:
        for sel in selections:
            start, end = ranges[id(sel)]
            if sel.auth_chain == key[0] and start <= key[1] <= end:
                return id(sel)
        return None

    def is_polymer(key: Key) -> bool:
        return key[0] != "ligand"

    # requirements between units; a ligand is only eligible if what it needs is
    requires: dict[Key, set[Key]] = defaultdict(set)
    for a, b in bonds:
        requires[a].add(b)
        requires[b].add(a)
    candidates = {lg.residue.key: lg for lg in ligands}
    for lg in ligands:
        requires[lg.residue.key].update(lg.requires)

    eligible_ligands = set(candidates)
    changed = True
    while changed:
        changed = False
        for key in list(eligible_ligands):
            for req in requires[key]:
                ok = selection_of(req) is not None if is_polymer(req) else req in eligible_ligands
                if not ok:
                    eligible_ligands.discard(key)
                    changed = True
                    break

    def eligible(key: Key) -> bool:
        return selection_of(key) is not None if is_polymer(key) else key in eligible_ligands

    def cost(key: Key, present: set) -> int:
        override = unit_tokens.cost(key, present)
        if override is not None:
            return override
        if not is_polymer(key):
            return candidates[key].residue.n_heavy
        chain = chains[key[0]]
        if chain.residue_names[key[1] - 1] in STANDARD_RESIDUES:
            return 1
        residue = chain.residues.get(key[1])
        return len(heavy_atom_coords(residue)) if residue else cfg.unresolved_atomized_tokens

    # all units with resolved atoms
    units = _Units()
    for sel in selections:
        start, end = ranges[id(sel)]
        for seq_id, residue in sorted(chains[sel.auth_chain].residues.items()):
            if start <= seq_id <= end:
                units.add((sel.auth_chain, seq_id), sel.group, residue)
    for key in sorted(eligible_ligands):
        units.add(key, candidates[key].group, candidates[key].residue.residue)
    atoms = np.asarray(units.atoms, dtype=float)
    owner = np.asarray(units.owner)
    reps = np.asarray(units.reps, dtype=float)
    groups = np.asarray([g if g is not None else "" for g in units.groups])

    # interface: units with atoms within the cutoff of an atom of another group
    interface = np.zeros(len(units.keys), dtype=bool)
    atom_group = groups[owner]
    for group in set(groups) - {""}:
        inside = atom_group == group
        others = ~inside & (atom_group != "")
        hits = cKDTree(atoms[inside]).query_ball_point(atoms[others], r=cfg.interface_cutoff)
        interface[owner[others][[bool(h) for h in hits]]] = True
    if not interface.any():
        raise NoInterface("no units in contact between the groups")

    # rank units by distance to the interface, then to its centre
    d_interface, _ = cKDTree(reps[interface]).query(reps)
    d_centre = np.linalg.norm(reps - reps[interface].mean(axis=0), axis=1)
    order = np.lexsort((d_centre, d_interface))

    selection_by_id = {id(sel): sel for sel in selections}

    def keys_of(poly: dict[int, set[int]], ligs: set[LigandKey]) -> set[Key]:
        out: set[Key] = set(ligs)
        for sid, positions in poly.items():
            chain = selection_by_id[sid].auth_chain
            out.update((chain, p) for p in positions)
        return out

    def expanded(
        poly: dict[int, set[int]], ligs: set[LigandKey]
    ) -> tuple[dict[int, set[int]], set[LigandKey]]:
        """Transition zones and bond partners, repeated until nothing is missing."""
        poly = {sid: set(p) for sid, p in poly.items()}
        ligs = set(ligs)
        while True:
            region = {
                sid: expand(p, *ranges[sid], cfg.max_gap_fill, cfg.min_fragment_length)
                for sid, p in poly.items()
            }
            present = keys_of(region, ligs)
            missing = {
                req
                for key in present
                for req in requires.get(key, ())
                if req not in present and eligible(req)
            }
            if not missing:
                return region, ligs
            for req in missing:
                if is_polymer(req):
                    poly.setdefault(selection_of(req), set()).add(req[1])
                else:
                    ligs.add(req)

    def tokens(region: dict[int, set[int]], ligs: set[LigandKey]) -> int:
        present = keys_of(region, ligs)
        return sum(cost(k, present) for k in present)

    chosen_poly: dict[int, set[int]] = {}
    chosen_ligs: set[LigandKey] = set()
    crop_poly: dict[int, set[int]] = {}
    crop_ligs: set[LigandKey] = set()
    in_crop_keys: set[Key] = set()
    misfits = 0
    for idx in order:
        key = units.keys[idx]
        if key in in_crop_keys:
            continue
        trial_poly = {s: set(p) for s, p in chosen_poly.items()}
        trial_ligs = set(chosen_ligs)
        if is_polymer(key):
            trial_poly.setdefault(selection_of(key), set()).add(key[1])
        else:
            trial_ligs.add(key)
        region, ligs = expanded(trial_poly, trial_ligs)
        if tokens(region, ligs) > cfg.crop_size:
            misfits += 1
            if misfits >= MAX_MISFITS:
                break
            continue
        misfits = 0
        # the accepted crop is the starting point of the next step, so residues
        # added by expansion stay in even if the fragment later grows on its own
        chosen_poly, chosen_ligs = region, ligs
        crop_poly, crop_ligs = region, ligs
        in_crop_keys = keys_of(region, ligs)

    # shell for minimisation: units near the crop, with their bond partners
    in_crop = np.array([k in in_crop_keys for k in units.keys])
    near = np.zeros(len(units.keys), dtype=bool)
    crop_atoms = atoms[in_crop[owner]]
    if len(crop_atoms):
        hits = cKDTree(crop_atoms).query_ball_point(atoms, r=cfg.shell_cutoff)
        near[owner[[bool(h) for h in hits]]] = True
    shell_keys = {units.keys[i] for i in np.flatnonzero(near & ~in_crop)}
    resolved = set(units.keys)
    queue = list(shell_keys)
    while queue:
        for req in requires.get(queue.pop(), ()):
            if req in resolved and req not in in_crop_keys and req not in shell_keys:
                shell_keys.add(req)
                queue.append(req)

    out_chains = []
    for sel in selections:
        positions = crop_poly.get(id(sel), set())
        if not positions:
            continue
        chain = chains[sel.auth_chain]
        shell_positions = {
            k[1] for k in shell_keys if is_polymer(k) and selection_of(k) == id(sel)
        }
        out_chains.append(
            CropChain(
                auth_chain=sel.auth_chain,
                label_asym=chain.label_asym,
                entity_id=chain.entity_id,
                group=sel.group,
                role=sel.role,
                seq_start=ranges[id(sel)][0],
                seq_end=ranges[id(sel)][1],
                segments=runs(positions),
                shell_segments=runs(shell_positions),
            )
        )
    out_ligands = []
    for key in sorted(k for k in in_crop_keys | shell_keys if not is_polymer(k)):
        lg = candidates[key]
        out_ligands.append(
            CropLigand(
                label_asym=key[1],
                seq_id=key[2],
                auth_chain=lg.residue.auth_chain,
                name=lg.residue.name,
                group=lg.group,
                role=lg.role,
                n_heavy=lg.residue.n_heavy,
                shell=key in shell_keys,
            )
        )
    cut = {
        (key, req)
        for key in in_crop_keys
        for req in requires.get(key, ())
        if req not in in_crop_keys
    }
    return Crop(
        n_tokens=tokens(crop_poly, crop_ligs),
        n_resolved=int(in_crop.sum()),
        n_interface=int(interface.sum()),
        n_interface_in_crop=int((interface & in_crop).sum()),
        n_fragments=sum(len(c.segments) for c in out_chains),
        chains=out_chains,
        ligands=out_ligands,
        n_cut_bonds=len(cut),
    )
