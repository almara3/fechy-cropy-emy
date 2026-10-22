"""Interface cropping, independent of what the chains are.

Chains are sorted into groups (e.g. antibody vs antigen, receptor vs ligand);
the interface is formed by resolved residues of different groups with heavy
atoms within ``interface_cutoff``. The crop

1. ranks resolved residues by distance to the nearest interface residue
   (representative atom: CA), ties broken by distance to the interface centre,
   so that an interface larger than the budget is cut down to its central part;
2. adds residues in that order while the *expanded* crop fits ``crop_size``
   tokens. Expansion builds the transition zone: sequence gaps of at most
   ``max_gap_fill`` residues between selected residues of a chain are filled
   (including unresolved residues, which become masked tokens) and fragments
   shorter than ``min_fragment_length`` are extended;
3. adds a shell of resolved residues within ``shell_cutoff`` of the crop. Crop
   plus shell is the region that is energy-minimised; only the crop is used
   for training.

Bonds between residues that are not sequence neighbours (disulfides) are never
cut: when one partner enters the crop (or the shell) the other one is added
too, with its own transition zone, and a residue whose partner does not fit
the budget is not added. Partners outside the selected chains cannot be added;
such bonds are counted in ``n_cut_bonds``.

Residues are identified by (auth chain id, label_seq_id); one residue = one token.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from fechy_cropy_emy.config import CropConfig
from fechy_cropy_emy.structure import PolymerChain

ResidueKey = tuple[str, int]


@dataclass
class ChainSelection:
    """A chain (or a residue range of it) that may be cropped."""

    auth_chain: str
    group: str  # the interface is computed between different groups
    seq_start: int = 1
    seq_end: int | None = None  # None: up to the end of the chain
    role: str = ""  # free label carried into the result (e.g. heavy, antigen)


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
class Crop:
    n_tokens: int
    n_resolved: int
    n_interface: int  # interface residues of the whole structure
    n_interface_in_crop: int
    n_fragments: int
    chains: list[CropChain]
    # bonds with one partner in the crop and the other outside the selections
    n_cut_bonds: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Crop:
        data = dict(data)
        data["chains"] = [CropChain(**c) for c in data["chains"]]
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
    atom = residue.find_atom("CA", "*")
    if atom is not None:
        return np.array([atom.pos.x, atom.pos.y, atom.pos.z])
    heavy = [a.pos for a in residue if not a.is_hydrogen()]
    return np.mean([[p.x, p.y, p.z] for p in heavy], axis=0)


def crop_interface(
    chains: dict[str, PolymerChain],
    selections: list[ChainSelection],
    cfg: CropConfig,
    bonds: list[tuple[ResidueKey, ResidueKey]] = (),
) -> Crop:
    """Crop the interface between the groups; `bonds` (e.g. disulfides) are kept whole."""
    ranges = {}
    for sel in selections:
        chain = chains[sel.auth_chain]
        end = len(chain.sequence) if sel.seq_end is None else sel.seq_end
        ranges[id(sel)] = (sel.seq_start, end)
    if len({sel.group for sel in selections}) < 2:
        raise ValueError("cropping an interface needs at least two groups")

    def selection_of(key: ResidueKey) -> int | None:
        for sel in selections:
            start, end = ranges[id(sel)]
            if sel.auth_chain == key[0] and start <= key[1] <= end:
                return id(sel)
        return None

    # bonds as (selection, position) pairs; None where a partner is not selectable
    bond_ends = [
        ((selection_of(a), a[1]), (selection_of(b), b[1]))
        for a, b in bonds
        if selection_of(a) is not None or selection_of(b) is not None
    ]

    def contains(region: dict[int, set[int]], end: tuple[int | None, int]) -> bool:
        return end[0] is not None and end[1] in region.get(end[0], ())

    def unpaired(region: dict[int, set[int]]) -> list[tuple[int | None, int]]:
        """Bond partners missing from `region` although the other end is in it."""
        return [
            y
            for a, b in bond_ends
            for x, y in ((a, b), (b, a))
            if contains(region, x) and not contains(region, y)
        ]

    # resolved residues and their heavy atoms
    keys: list[ResidueKey] = []
    group_of: list[str] = []
    sel_of: dict[ResidueKey, ChainSelection] = {}
    atom_xyz: list[np.ndarray] = []
    atom_owner: list[int] = []
    rep_xyz = []
    for sel in selections:
        start, end = ranges[id(sel)]
        chain = chains[sel.auth_chain]
        for seq_id, residue in sorted(chain.residues.items()):
            if not start <= seq_id <= end:
                continue
            heavy = [a.pos for a in residue if not a.is_hydrogen()]
            if not heavy:
                continue
            key = (sel.auth_chain, seq_id)
            sel_of[key] = sel
            atom_xyz.extend([p.x, p.y, p.z] for p in heavy)
            atom_owner.extend([len(keys)] * len(heavy))
            rep_xyz.append(_representative(residue))
            keys.append(key)
            group_of.append(sel.group)
    atoms = np.asarray(atom_xyz, dtype=float)
    owner = np.asarray(atom_owner)
    reps = np.asarray(rep_xyz, dtype=float)
    groups = np.asarray(group_of)

    # interface: residues with atoms within the cutoff of an atom of another group
    interface = np.zeros(len(keys), dtype=bool)
    atom_group = groups[owner]
    for group in np.unique(groups):
        inside = atom_group == group
        hits = cKDTree(atoms[inside]).query_ball_point(atoms[~inside], r=cfg.interface_cutoff)
        interface[owner[~inside][[bool(h) for h in hits]]] = True
    if not interface.any():
        raise NoInterface("no residues in contact between the groups")

    # rank residues by distance to the interface, then to its centre
    d_interface, _ = cKDTree(reps[interface]).query(reps)
    d_centre = np.linalg.norm(reps - reps[interface].mean(axis=0), axis=1)
    order = np.lexsort((d_centre, d_interface))

    def expanded(chosen: dict[int, set[int]]) -> dict[int, set[int]]:
        """Transition zones, repeated until every selectable bond partner is in."""
        chosen = {sid: set(pos) for sid, pos in chosen.items()}
        while True:
            region = {
                sid: expand(pos, *ranges[sid], cfg.max_gap_fill, cfg.min_fragment_length)
                for sid, pos in chosen.items()
            }
            missing = [end for end in unpaired(region) if end[0] is not None]
            if not missing:
                return region
            for sid, position in missing:
                chosen.setdefault(sid, set()).add(position)

    chosen: dict[int, set[int]] = {}
    crop: dict[int, set[int]] = {}
    for idx in order:
        key = keys[idx]
        sid = id(sel_of[key])
        trial = {s: set(p) for s, p in chosen.items()}
        trial.setdefault(sid, set()).add(key[1])
        trial_crop = expanded(trial)
        if sum(len(p) for p in trial_crop.values()) > cfg.crop_size:
            break
        chosen, crop = trial, trial_crop

    # shell for minimisation: resolved residues near the crop
    in_crop = np.array([key[1] in crop.get(id(sel_of[key]), ()) for key in keys])
    near = np.zeros(len(keys), dtype=bool)
    crop_atoms = atoms[in_crop[owner]]
    if len(crop_atoms):
        hits = cKDTree(crop_atoms).query_ball_point(atoms, r=cfg.shell_cutoff)
        for atom_idx, h in enumerate(hits):
            if h:
                near[owner[atom_idx]] = True
    shell: dict[int, set[int]] = {}
    for idx in np.flatnonzero(near & ~in_crop):
        key = keys[idx]
        shell.setdefault(id(sel_of[key]), set()).add(key[1])
    # bond partners of shell residues join the shell
    region = {sid: crop.get(sid, set()) | shell.get(sid, set()) for sid in ranges}
    for sid, position in unpaired(region):
        if sid is not None:
            shell.setdefault(sid, set()).add(position)

    out_chains = []
    for sel in selections:
        positions = crop.get(id(sel), set())
        if not positions:
            continue
        chain = chains[sel.auth_chain]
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
                shell_segments=runs(shell.get(id(sel), set())),
            )
        )
    return Crop(
        n_tokens=sum(len(p) for p in crop.values()),
        n_resolved=int(in_crop.sum()),
        n_interface=int(interface.sum()),
        n_interface_in_crop=int((interface & in_crop).sum()),
        n_fragments=sum(len(c.segments) for c in out_chains),
        chains=out_chains,
        n_cut_bonds=len(unpaired(crop)),
    )
