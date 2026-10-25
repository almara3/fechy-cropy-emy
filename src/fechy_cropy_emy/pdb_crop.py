"""Crops of the `pdb` dataset: ligand sites, interface tiles and random crops.

Every chain and ligand the clean stage kept may enter a crop; there are no
groups, the crops are spatial (:class:`~fechy_cropy_emy.cropping.Cropper`)
around different seeds:

* **ligand** (``<id>_L00``, ...): one per distinct ligand site, seeded on the
  ligand group (a molecule or glycan tree) and ranked by distance to its heavy
  atoms, so the pocket comes first. The whole group must fit. Ions, groups of
  AF3 SI Table 10 ligands (buffers, solvents, UNL) only, glycans attached to a
  chain (unless ``glycan_sites``; free oligosaccharides are sites), groups with fewer than ``min_ligand_heavy_atoms`` heavy
  atoms or fewer than ``min_site_contacts`` polymer residues in contact are
  no sites; they still enter crops as context.
* **interface** (``<id>_I00``, ...): tiles along each distinct polymer chain
  pair with at least ``min_interface_residues`` residues in contact. The first
  tile is seeded on the whole interface (its central part if it is larger than
  the budget, like the antibody crops); further tiles are seeded on the
  residues not covered yet and must add ``min_interface_residues`` of them.
* **random** (``<id>_R00``, ...): seeded on a random resolved residue not in
  any crop yet (AF3's spatial crop), until ``random_coverage`` of the resolved
  polymer residues are covered; at least one if the entry has no other crop
  (e.g. a single chain without ligands).

Homo-oligomers repeat sites and interfaces: a ligand site (or interface) whose
ligand names (or entity pair) match an earlier one and whose contacting
residues, as (entity, label_seq_id), overlap it by ``same_site_overlap``
(Jaccard) is a copy and skipped; the copy with most contacts is kept. A crop
with ``max_overlap`` of its units in an earlier crop is dropped (small entries
fit whole into one crop). Limits per entry: ``max_<kind>_crops`` (default:
ligand sites all, 8 interface, 8 random) and ``max_crops`` overall, filled in
the order ligand, interface, random. Random seeds are drawn from a generator seeded with
``seed`` and the PDB id.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fechy_cropy_emy.af3_lists import GLYCAN_CCD_CODES, IONS, LIGAND_EXCLUSION_LIST
from fechy_cropy_emy.clean import Cleaned
from fechy_cropy_emy.config import CropConfig, HttpConfig, PdbCropConfig
from fechy_cropy_emy.crop import Prepared, prepare
from fechy_cropy_emy.cropping import (
    ChainSelection,
    Crop,
    Cropper,
    DoesNotFit,
    LigandSelection,
    crop_keys,
)
from fechy_cropy_emy.manifest import CropRecord
from fechy_cropy_emy.structure import disulfide_bonds

log = logging.getLogger(__name__)

LIGAND, INTERFACE, RANDOM = "ligand", "interface", "random"
PREFIX = {LIGAND: "L", INTERFACE: "I", RANDOM: "R"}


@dataclass
class Site:
    """A ligand group or chain pair to crop around, with its contact signature."""

    kind: str
    seeds: np.ndarray  # mask over the cropper's units
    label: tuple  # ligand names or entity pair; copies share it
    signature: set[tuple[str, int]]  # contacting (entity_id, label_seq_id)
    centre: dict
    copies: int = 0


def selections(
    cleaned: Cleaned, prep: Prepared
) -> tuple[list[ChainSelection], list[LigandSelection]]:
    """Every kept chain is its own group; ligands go with the chain they hang on."""
    chains = {c.auth_chain: c for c in cleaned.chains}
    chain_selections = [
        ChainSelection(auth_chain=a, group=a, role=c.molecule_type) for a, c in chains.items()
    ]
    kept = {("ligand", asym, seq_id) for lig in cleaned.ligands for asym, seq_id, _ in lig.residues}
    ligand_selections = []
    for group in prep.groups:
        residues = [k for k in group.residues if k in kept]
        owner = group.attached_to[0][0] if group.attached_to else None
        for key in residues:
            ligand_selections.append(
                LigandSelection(
                    residue=prep.ligands[key],
                    group=owner if owner in chains else None,
                    # attached ligands hang on their parent, free groups are kept whole
                    requires=[group.parents[key]]
                    if group.attached_to
                    else [k for k in residues if k != key],
                    role="ligand",
                )
            )
    return chain_selections, ligand_selections


class _Contacts:
    """Polymer atoms of a cropper, for contacts of ligands and between chains."""

    def __init__(self, cropper: Cropper, prep: Prepared, cutoff: float):
        self.cropper = cropper
        self.cutoff = cutoff
        self.polymer = np.array([k[0] != "ligand" for k in cropper.keys], dtype=bool)
        atom_mask = self.polymer[cropper.owner]
        self.atoms = cropper.atoms[atom_mask]
        self.owner = cropper.owner[atom_mask]
        self.tree = cKDTree(self.atoms) if len(self.atoms) else None
        self.entity = {a: c.entity_id for a, c in prep.chains.items()}

    def signature(self, units: np.ndarray) -> set[tuple[str, int]]:
        keys = [self.cropper.keys[i] for i in np.flatnonzero(units)]
        return {(self.entity[k[0]], k[1]) for k in keys if k[0] != "ligand"}

    def around(self, seeds: np.ndarray) -> np.ndarray:
        """Polymer units with heavy atoms within the cutoff of the seeds' atoms."""
        out = np.zeros(len(self.cropper.keys), dtype=bool)
        if self.tree is None:
            return out
        hits = self.tree.query_ball_point(
            self.cropper.atoms[seeds[self.cropper.owner]], r=self.cutoff
        )
        idx = sorted({i for h in hits for i in h})
        out[self.owner[idx]] = True
        return out & ~seeds

    def chain_pairs(self) -> dict[tuple[str, str], np.ndarray]:
        """(chain, chain) -> mask of the units in contact between the two chains."""
        if self.tree is None:
            return {}
        pairs = self.tree.query_pairs(self.cutoff, output_type="ndarray")
        keys = self.cropper.keys
        unit_a, unit_b = self.owner[pairs[:, 0]], self.owner[pairs[:, 1]]
        chain = np.array([k[0] for k in keys])
        ca, cb = chain[unit_a], chain[unit_b]
        between = ca != cb
        out: dict[tuple[str, str], np.ndarray] = {}
        for a, b, ua, ub in zip(ca[between], cb[between], unit_a[between], unit_b[between]):
            key = (str(a), str(b)) if a < b else (str(b), str(a))
            mask = out.get(key)
            if mask is None:
                mask = out[key] = np.zeros(len(keys), dtype=bool)
            mask[ua] = mask[ub] = True
        return out


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _dedup(sites: list[Site], overlap: float) -> list[Site]:
    """Drop copies; the site with most contacts of each set of copies is kept."""
    kept: list[Site] = []
    for site in sorted(sites, key=lambda s: -len(s.signature)):
        original = next(
            (
                k
                for k in kept
                if k.label == site.label and _jaccard(k.signature, site.signature) >= overlap
            ),
            None,
        )
        if original is None:
            kept.append(site)
        else:
            original.copies += 1
    return kept


def ligand_sites(cleaned: Cleaned, cropper: Cropper, contacts: _Contacts, cfg: PdbCropConfig):
    sites = []
    for lig in cleaned.ligands:
        names = [name for _, _, name in lig.residues]
        if lig.is_ion or all(n in IONS for n in names):
            continue
        if cfg.use_exclusion_list and all(n in LIGAND_EXCLUSION_LIST for n in names):
            continue
        # glycans hanging on a chain; free oligosaccharides are binding sites
        if not cfg.glycan_sites and lig.attached_to and all(n in GLYCAN_CCD_CODES for n in names):
            continue
        if lig.n_heavy < cfg.min_ligand_heavy_atoms:
            continue
        keys = [("ligand", asym, seq_id) for asym, seq_id, _ in lig.residues]
        if not all(k in cropper.index for k in keys):
            continue  # not croppable, e.g. attached to a removed chain
        seeds = cropper.mask(keys)
        signature = contacts.signature(contacts.around(seeds))
        if len(signature) < cfg.min_site_contacts:
            continue
        sites.append(
            Site(
                kind=LIGAND,
                seeds=seeds,
                label=tuple(sorted(names)),
                signature=signature,
                centre={"ligand": lig.residues},
            )
        )
    return _dedup(sites, cfg.same_site_overlap)


def interface_sites(contacts: _Contacts, cfg: PdbCropConfig) -> list[Site]:
    sites = []
    for (a, b), units in sorted(contacts.chain_pairs().items()):
        if units.sum() < cfg.min_interface_residues:
            continue
        sites.append(
            Site(
                kind=INTERFACE,
                seeds=units,
                label=tuple(sorted((contacts.entity[a], contacts.entity[b]))),
                signature=contacts.signature(units),
                centre={"chains": [a, b]},
            )
        )
    return _dedup(sites, cfg.same_site_overlap)


class _Collector:
    """Crops accepted so far, with the overlap rule and the per-entry cap."""

    def __init__(self, pdb_id: str, cfg: PdbCropConfig):
        self.pdb_id = pdb_id
        self.cfg = cfg
        self.records: list[CropRecord] = []
        self.keys: list[set] = []
        self.counts = {kind: 0 for kind in PREFIX}

    @property
    def full(self) -> bool:
        return self.cfg.max_crops is not None and len(self.records) >= self.cfg.max_crops

    def full_for(self, kind: str) -> bool:
        limit = getattr(self.cfg, f"max_{kind}_crops")
        return self.full or (limit is not None and self.counts[kind] >= limit)

    def add(self, kind: str, crop: Crop) -> set | None:
        """Keys of the crop if it was accepted, None if it overlaps an earlier one."""
        keys = crop_keys(crop)
        if not keys or any(len(keys & k) >= self.cfg.max_overlap * len(keys) for k in self.keys):
            return None
        crop_id = f"{self.pdb_id}_{PREFIX[kind]}{self.counts[kind]:02d}"
        self.counts[kind] += 1
        crop.centre = {"kind": kind, **crop.centre}
        self.records.append(CropRecord(crop_id, self.pdb_id, kind, crop.to_dict()))
        self.keys.append(keys)
        return keys


def crop_entry(
    cleaned: Cleaned,
    path: Path,
    method: str,
    crop_cfg: CropConfig,
    cfg: PdbCropConfig,
    ccd_dir: Path | None = None,
    http: HttpConfig | None = None,
) -> list[CropRecord]:
    """All crops of one entry (token costs as in :func:`fechy_cropy_emy.crop.prepare`)."""
    prep = prepare(path, method, ccd_dir, http)
    chain_selections, ligand_selections = selections(cleaned, prep)
    cropper = Cropper(
        prep.chains,
        chain_selections,
        crop_cfg,
        bonds=disulfide_bonds(prep.st),
        ligands=ligand_selections,
        unit_tokens=prep.tokens,
    )
    if not cropper.keys:
        return []
    contacts = _Contacts(cropper, prep, crop_cfg.interface_cutoff)
    out = _Collector(cleaned.pdb_id, cfg)
    covered = np.zeros(len(cropper.keys), dtype=bool)

    for site in ligand_sites(cleaned, cropper, contacts, cfg):
        if out.full_for(LIGAND):
            break
        centre = {**site.centre, "copies": site.copies}
        try:
            crop = cropper.crop(site.seeds, seed_atoms=True, required=True, centre=centre)
        except DoesNotFit as exc:
            log.debug("%s: ligand site %s skipped: %s", cleaned.pdb_id, site.label, exc)
            continue
        keys = out.add(LIGAND, crop)
        if keys:
            covered |= cropper.mask(keys)

    for site in interface_sites(contacts, cfg):
        done = np.zeros(len(cropper.keys), dtype=bool)
        tile = 0
        while not out.full_for(INTERFACE) and (cfg.max_tiles is None or tile < cfg.max_tiles):
            seeds = site.seeds & ~done
            if seeds.sum() == 0 or (tile and seeds.sum() < cfg.min_interface_residues):
                break
            centre = {**site.centre, "tile": tile, "copies": site.copies}
            crop = cropper.crop(seeds, centre=centre)
            in_crop = cropper.mask(crop_keys(crop))
            new = seeds & in_crop
            if tile and new.sum() < cfg.min_interface_residues:
                break
            done |= in_crop & site.seeds
            tile += 1
            keys = out.add(INTERFACE, crop)
            if keys:
                covered |= cropper.mask(keys)

    polymer = contacts.polymer
    rng = random.Random(f"{cfg.seed}:{cleaned.pdb_id}")
    while not out.full_for(RANDOM):
        coverage = (covered & polymer).sum() / max(polymer.sum(), 1)
        if out.records and coverage >= cfg.random_coverage:
            break
        candidates = np.flatnonzero(polymer & ~covered)
        if not len(candidates):
            break
        anchor = int(candidates[rng.randrange(len(candidates))])
        seeds = np.zeros(len(cropper.keys), dtype=bool)
        seeds[anchor] = True
        unit = cropper.keys[anchor]
        crop = cropper.crop(seeds, centre={"residue": [unit[0], unit[1]]})
        # a dropped crop lies inside an earlier one: count its units as covered too
        covered |= cropper.mask(crop_keys(crop)) | seeds
        out.add(RANDOM, crop)
    return out.records
