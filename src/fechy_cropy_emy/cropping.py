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
    # what the crop is centred on (e.g. kind, ligand, chain pair); empty for
    # interface crops of the antibody dataset
    centre: dict = field(default_factory=dict)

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


class DoesNotFit(Exception):
    """The seeds of a crop do not fit the token budget."""


class Cropper:
    """Croppable units of a structure, prepared once and cropped around any seeds.

    `unit_tokens` overrides the token cost of units (see :mod:`tokenisation`);
    otherwise standard residues cost one token, everything else its observed
    heavy atoms. `bonds` (e.g. disulfides) are kept whole.
    """

    def __init__(
        self,
        chains: dict[str, PolymerChain],
        selections: list[ChainSelection],
        cfg: CropConfig,
        bonds: list[tuple[ResidueKey, ResidueKey]] = (),
        ligands: list[LigandSelection] = (),
        unit_tokens: TokenTable | None = None,
    ):
        self.chains = chains
        self.selections = list(selections)
        self.cfg = cfg
        self.unit_tokens = unit_tokens or TokenTable()
        self.ranges: dict[int, tuple[int, int]] = {}
        for sel in self.selections:
            chain = chains[sel.auth_chain]
            end = len(chain.sequence) if sel.seq_end is None else sel.seq_end
            self.ranges[id(sel)] = (sel.seq_start, end)
        self.selection_by_id = {id(sel): sel for sel in self.selections}

        # requirements between units; a ligand is only eligible if what it needs is
        self.requires: dict[Key, set[Key]] = defaultdict(set)
        for a, b in bonds:
            self.requires[a].add(b)
            self.requires[b].add(a)
        self.candidates = {lg.residue.key: lg for lg in ligands}
        for lg in ligands:
            self.requires[lg.residue.key].update(lg.requires)

        self.eligible_ligands = set(self.candidates)
        changed = True
        while changed:
            changed = False
            for key in list(self.eligible_ligands):
                for req in self.requires[key]:
                    ok = (
                        self.selection_of(req) is not None
                        if _is_polymer(req)
                        else req in self.eligible_ligands
                    )
                    if not ok:
                        self.eligible_ligands.discard(key)
                        changed = True
                        break

        # all units with resolved atoms
        units = _Units()
        for sel in self.selections:
            start, end = self.ranges[id(sel)]
            for seq_id, residue in sorted(chains[sel.auth_chain].residues.items()):
                if start <= seq_id <= end:
                    units.add((sel.auth_chain, seq_id), sel.group, residue)
        for key in sorted(self.eligible_ligands):
            units.add(key, self.candidates[key].group, self.candidates[key].residue.residue)
        self.keys = units.keys
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.atoms = np.asarray(units.atoms, dtype=float).reshape(-1, 3)
        self.owner = np.asarray(units.owner, dtype=int)
        self.reps = np.asarray(units.reps, dtype=float).reshape(-1, 3)
        self.groups = np.asarray([g if g is not None else "" for g in units.groups])

    def selection_of(self, key: ResidueKey) -> int | None:
        for sel in self.selections:
            start, end = self.ranges[id(sel)]
            if sel.auth_chain == key[0] and start <= key[1] <= end:
                return id(sel)
        return None

    def eligible(self, key: Key) -> bool:
        if _is_polymer(key):
            return self.selection_of(key) is not None
        return key in self.eligible_ligands

    def cost(self, key: Key, present: set) -> int:
        override = self.unit_tokens.cost(key, present)
        if override is not None:
            return override
        if not _is_polymer(key):
            return self.candidates[key].residue.n_heavy
        chain = self.chains[key[0]]
        if chain.residue_names[key[1] - 1] in STANDARD_RESIDUES:
            return 1
        residue = chain.residues.get(key[1])
        return len(heavy_atom_coords(residue)) if residue else self.cfg.unresolved_atomized_tokens

    def mask(self, keys) -> np.ndarray:
        """Boolean mask over the units for the given keys (unknown keys are ignored)."""
        out = np.zeros(len(self.keys), dtype=bool)
        out[[self.index[k] for k in keys if k in self.index]] = True
        return out

    def interface(self) -> np.ndarray:
        """Units with atoms within the cutoff of an atom of another group."""
        interface = np.zeros(len(self.keys), dtype=bool)
        atom_group = self.groups[self.owner]
        for group in set(self.groups) - {""}:
            inside = atom_group == group
            others = ~inside & (atom_group != "")
            if not inside.any() or not others.any():
                continue
            hits = cKDTree(self.atoms[inside]).query_ball_point(
                self.atoms[others], r=self.cfg.interface_cutoff
            )
            interface[self.owner[others][[bool(h) for h in hits]]] = True
        return interface

    def _keys_of(self, poly: dict[int, set[int]], ligs: set[LigandKey]) -> set[Key]:
        out: set[Key] = set(ligs)
        for sid, positions in poly.items():
            chain = self.selection_by_id[sid].auth_chain
            out.update((chain, p) for p in positions)
        return out

    def _expanded(
        self, poly: dict[int, set[int]], ligs: set[LigandKey]
    ) -> tuple[dict[int, set[int]], set[LigandKey]]:
        """Transition zones and bond partners, repeated until nothing is missing."""
        cfg = self.cfg
        poly = {sid: set(p) for sid, p in poly.items()}
        ligs = set(ligs)
        while True:
            region = {
                sid: expand(p, *self.ranges[sid], cfg.max_gap_fill, cfg.min_fragment_length)
                for sid, p in poly.items()
            }
            present = self._keys_of(region, ligs)
            missing = {
                req
                for key in present
                for req in self.requires.get(key, ())
                if req not in present and self.eligible(req)
            }
            if not missing:
                return region, ligs
            for req in missing:
                if _is_polymer(req):
                    poly.setdefault(self.selection_of(req), set()).add(req[1])
                else:
                    ligs.add(req)

    def _tokens(self, region: dict[int, set[int]], ligs: set[LigandKey]) -> int:
        present = self._keys_of(region, ligs)
        return sum(self.cost(k, present) for k in present)

    def crop(
        self,
        seeds: np.ndarray,
        seed_atoms: bool = False,
        required: bool = False,
        centre: dict | None = None,
    ) -> Crop:
        """Crop around the seed units (boolean mask over the units).

        Units are ranked by distance to the nearest seed (representative atoms,
        or with `seed_atoms` the seeds' heavy atoms, e.g. to rank a ligand's
        pocket), ties broken by distance to the seeds' centre. With `required`
        all seeds must end up in the crop, else :class:`DoesNotFit`.
        """
        cfg = self.cfg
        reps, atoms, owner = self.reps, self.atoms, self.owner
        if seed_atoms:
            d_seed, _ = cKDTree(atoms[seeds[owner]]).query(reps)
            d_seed[seeds] = 0.0
        else:
            d_seed, _ = cKDTree(reps[seeds]).query(reps)
        d_centre = np.linalg.norm(reps - reps[seeds].mean(axis=0), axis=1)
        order = np.lexsort((d_centre, d_seed))

        chosen_poly: dict[int, set[int]] = {}
        chosen_ligs: set[LigandKey] = set()
        crop_poly: dict[int, set[int]] = {}
        crop_ligs: set[LigandKey] = set()
        in_crop_keys: set[Key] = set()
        misfits = 0
        for idx in order:
            key = self.keys[idx]
            if key in in_crop_keys:
                continue
            trial_poly = {s: set(p) for s, p in chosen_poly.items()}
            trial_ligs = set(chosen_ligs)
            if _is_polymer(key):
                trial_poly.setdefault(self.selection_of(key), set()).add(key[1])
            else:
                trial_ligs.add(key)
            region, ligs = self._expanded(trial_poly, trial_ligs)
            if self._tokens(region, ligs) > cfg.crop_size:
                misfits += 1
                if misfits >= MAX_MISFITS:
                    break
                continue
            misfits = 0
            # the accepted crop is the starting point of the next step, so residues
            # added by expansion stay in even if the fragment later grows on its own
            chosen_poly, chosen_ligs = region, ligs
            crop_poly, crop_ligs = region, ligs
            in_crop_keys = self._keys_of(region, ligs)

        in_crop = np.array([k in in_crop_keys for k in self.keys])
        if required and not in_crop[seeds].all():
            raise DoesNotFit(
                f"{int((seeds & ~in_crop).sum())} of {int(seeds.sum())} seed units "
                f"do not fit {cfg.crop_size} tokens"
            )

        # shell for minimisation: units near the crop, with their bond partners
        near = np.zeros(len(self.keys), dtype=bool)
        crop_atoms = atoms[in_crop[owner]]
        if len(crop_atoms):
            hits = cKDTree(crop_atoms).query_ball_point(atoms, r=cfg.shell_cutoff)
            near[owner[[bool(h) for h in hits]]] = True
        shell_keys = {self.keys[i] for i in np.flatnonzero(near & ~in_crop)}
        resolved = set(self.keys)
        queue = list(shell_keys)
        while queue:
            for req in self.requires.get(queue.pop(), ()):
                if req in resolved and req not in in_crop_keys and req not in shell_keys:
                    shell_keys.add(req)
                    queue.append(req)

        out_chains = []
        for sel in self.selections:
            positions = crop_poly.get(id(sel), set())
            if not positions:
                continue
            chain = self.chains[sel.auth_chain]
            shell_positions = {
                k[1] for k in shell_keys if _is_polymer(k) and self.selection_of(k) == id(sel)
            }
            out_chains.append(
                CropChain(
                    auth_chain=sel.auth_chain,
                    label_asym=chain.label_asym,
                    entity_id=chain.entity_id,
                    group=sel.group,
                    role=sel.role,
                    seq_start=self.ranges[id(sel)][0],
                    seq_end=self.ranges[id(sel)][1],
                    segments=runs(positions),
                    shell_segments=runs(shell_positions),
                )
            )
        out_ligands = []
        for key in sorted(k for k in in_crop_keys | shell_keys if not _is_polymer(k)):
            lg = self.candidates[key]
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
            for req in self.requires.get(key, ())
            if req not in in_crop_keys
        }
        return Crop(
            n_tokens=self._tokens(crop_poly, crop_ligs),
            n_resolved=int(in_crop.sum()),
            n_interface=int(seeds.sum()),
            n_interface_in_crop=int((seeds & in_crop).sum()),
            n_fragments=sum(len(c.segments) for c in out_chains),
            chains=out_chains,
            ligands=out_ligands,
            n_cut_bonds=len(cut),
            centre=centre or {},
        )


def crop_keys(crop: Crop) -> set[Key]:
    """Units in a crop (without the shell)."""
    keys: set[Key] = {
        ("ligand", lig.label_asym, lig.seq_id) for lig in crop.ligands if not lig.shell
    }
    for chain in crop.chains:
        keys.update((chain.auth_chain, p) for a, b in chain.segments for p in range(a, b + 1))
    return keys


def _is_polymer(key: Key) -> bool:
    return key[0] != "ligand"


def crop_interface(
    chains: dict[str, PolymerChain],
    selections: list[ChainSelection],
    cfg: CropConfig,
    bonds: list[tuple[ResidueKey, ResidueKey]] = (),
    ligands: list[LigandSelection] = (),
    unit_tokens: TokenTable | None = None,
) -> Crop:
    """Crop the interface between the groups; `bonds` (e.g. disulfides) are kept whole."""
    if len({s.group for s in selections} | {lg.group for lg in ligands} - {None}) < 2:
        raise ValueError("cropping an interface needs at least two groups")
    cropper = Cropper(chains, selections, cfg, bonds, ligands, unit_tokens)
    interface = cropper.interface()
    if not interface.any():
        raise NoInterface("no units in contact between the groups")
    return cropper.crop(interface)
