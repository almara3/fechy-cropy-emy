"""Stage 3: resolve the chains of each antibody copy and pick one copy per entry.

For every SAbDab2 instance of an entry:

* heavy/light chains are located in the mmCIF by author chain id; segment ids
  of chain-sharing constructs (scFv ``N1``/``N2``) map to a domain of chain
  ``N``. The variable domain and CDRs are found by matching the SAbDab2 VH/VL
  and CDR sequences, with ANARCII as fallback.
* antigen chains (protein or DNA/RNA, matching the SAbDab2 antigen types) are
  kept if they have enough resolved residues and are bound through the CDRs:
  at least ``min_cdr_residues`` (default 1) of the antibody residues
  contacting the chain lie in CDRs, and they make up at least
  ``min_cdr_fraction`` (default 0.25) of them. The fraction drops framework
  binders (protein A: 1 of 16) and is kept low because very large interfaces
  (e.g. 1BGX, a Fab in the DNA cleft of Taq polymerase) also bury much
  framework. A single CDR contact suffices so that neighbouring chains of
  multi-chain antigens that touch only the edge of the epitope (e.g. the
  second VEGF chain in 1CZ8) stay in. This admits antigen chains that are
  antibodies themselves (anti-idiotypes) when the binding is CDR-mediated.
* ligand antigens (haptens, free glycans, nucleotides) are found by contact,
  because SAbDab2's ids for them are unreliable: free ligand groups (not
  covalently attached, not ions, no crystallization aids in X-ray structures)
  that pass the same CDR rule, if SAbDab2 lists a ligand type for the copy.
  Ligands attached to a chain (glycans) belong to that chain; the crop stage
  handles them.

The copy with the largest, most complete interface is kept:
score = (paratope + epitope residues) * resolved fraction of the variable domains.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

from scipy.spatial import cKDTree

from fechy_cropy_emy.config import AnnotateConfig, Config
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED, AntibodyInstance, Entry, Manifest
from fechy_cropy_emy.numbering import Numberer
from fechy_cropy_emy.structure import (
    CRYSTALLIZATION_AIDS,
    LigandGroup,
    LigandResidue,
    PolymerChain,
    ligand_groups,
    ligand_residues,
    nonpolymer_asym_ids,
    polymer_chains,
    read_structure,
    removed_polymer_chains,
)

log = logging.getLogger(__name__)

STAGE = "annotate"
HEAVY, LIGHT, ANTIGEN = "heavy", "light", "antigen"
CHAIN_TYPES = {HEAVY: ("H",), LIGHT: ("K", "L")}
# SAbDab2 antigen types that admit protein, nucleic-acid and ligand antigens
PROTEIN_TYPES = {"PROTEIN", "PEPTIDE"}
NUCLEIC_ACID_TYPES = {"DNA", "RNA", "NUCLEOTIDE"}
LIGAND_TYPES = {"HAPTEN", "SUGAR", "NUCLEOTIDE"}


class Rejected(Exception):
    """An instance (or the whole entry) cannot be used."""


@dataclass
class ChainAnnotation:
    role: str  # heavy, light or antigen
    auth_chain: str
    label_asym: str
    entity_id: str
    sabdab_chain: str  # id used by SAbDab2, e.g. "N1" for an scFv segment
    # label_seq_id range of the residues belonging to this record (inclusive);
    # the whole chain, or only the variable domain for chain-sharing constructs
    seq_start: int
    seq_end: int
    n_resolved: int
    # label_seq_ids in contact with the partner (paratope or epitope)
    interface: list[int] = field(default_factory=list)
    # antibody chains: variable domain range and CDRs ("H1" -> [start, end])
    v_domain: list[int] | None = None
    cdrs: dict[str, list[int]] = field(default_factory=dict)
    # antigen chains: number and fraction of contacting antibody residues in CDRs
    cdr_contacts: int | None = None
    cdr_fraction: float | None = None
    is_antibody: bool = False


@dataclass
class LigandAnnotation:
    """A free (not covalently attached) ligand group bound by the antibody."""

    role: str  # antigen
    residues: list[list[str]]  # [label_asym, seq_id, name] per residue
    n_heavy: int
    cdr_contacts: int
    cdr_fraction: float


@dataclass
class Annotation:
    pdb_id: str
    release_date: str | None
    instance_id: str
    sabdab_id: str
    antibody_type: str
    score: float
    chains: list[ChainAnnotation]
    ligands: list[LigandAnnotation] = field(default_factory=list)
    # antigen chains of the chosen copy that were dropped, with the reason
    dropped_antigens: dict[str, str] = field(default_factory=dict)
    # reasons why other copies were rejected
    rejected_instances: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Annotation:
        data = dict(data)
        data["chains"] = [ChainAnnotation(**c) for c in data["chains"]]
        data["ligands"] = [LigandAnnotation(**x) for x in data.get("ligands", [])]
        return cls(**data)


# antibody chains -------------------------------------------------------------


def _locate_domain(
    sequence: str, v_seq: str, cdr_seqs: list[str]
) -> tuple[int, int, dict[str, tuple[int, int]]] | None:
    """Find the variable domain and its CDRs by exact sequence match (0-based)."""
    if not v_seq:
        return None
    start = sequence.find(v_seq)
    if start < 0:
        return None
    end = start + len(v_seq) - 1
    cdrs: dict[str, tuple[int, int]] = {}
    pos = start
    # CDRs are searched in order so that short CDRs (e.g. "YAS") match the right spot
    for number, cdr in enumerate(cdr_seqs, start=1):
        if not cdr:
            continue
        idx = sequence.find(cdr, pos, end + 1)
        if idx < 0:
            continue
        cdrs[str(number)] = (idx, idx + len(cdr) - 1)
        pos = idx + len(cdr)
    return start, end, cdrs


def _number_domain(
    sequence: str, role: str, numberer: Numberer, index: int
) -> tuple[int, int, dict[str, tuple[int, int]]] | None:
    """Variable domain of the requested type via numbering (0-based).

    `index` selects among several domains of the same type (diabodies).
    """
    domains = [d for d in numberer([sequence])[0] if d.chain_type in CHAIN_TYPES[role]]
    if not domains:
        return None
    domain = domains[min(index, len(domains) - 1)]
    return domain.start, domain.end, domain.cdr_ranges()


def _removed_reason(chain_id: str, removed: dict[str, str]) -> str | None:
    """Why OpenFold3's cleanup removes the chain (or the chain of a segment like H1)."""
    for auth in (chain_id, chain_id[:-1] if chain_id[-1:].isdigit() else None):
        if auth in removed:
            return f"removed by openfold3 cleanup: {removed[auth]}"
    return None


def _antibody_chain(
    role: str,
    sabdab_chain: str,
    v_seq: str,
    cdr_seqs: list[str],
    chains: dict[str, PolymerChain],
    numberer: Numberer | None,
    removed: dict[str, str] | None = None,
) -> ChainAnnotation:
    chain = chains.get(sabdab_chain)
    segment = False
    if chain is None and sabdab_chain[-1:].isdigit() and sabdab_chain[:-1] in chains:
        chain = chains[sabdab_chain[:-1]]
        segment = True
    if chain is None:
        reason = _removed_reason(sabdab_chain, removed or {})
        if reason:
            raise Rejected(f"{role} chain {sabdab_chain} {reason}")
        raise Rejected(f"{role} chain {sabdab_chain} not found")

    found = _locate_domain(chain.sequence, v_seq, cdr_seqs)
    if found is None and numberer is not None:
        segment_index = int(sabdab_chain[-1]) - 1 if segment else 0
        found = _number_domain(chain.sequence, role, numberer, segment_index)
    if found is None:
        raise Rejected(f"{role} variable domain not found in chain {chain.auth_chain}")
    v_start, v_end, cdrs = found

    # positions are 0-based in the sequence; label_seq_id is 1-based
    seq_start, seq_end = (v_start + 1, v_end + 1) if segment else (1, len(chain.sequence))
    prefix = "H" if role == HEAVY else "L"
    return ChainAnnotation(
        role=role,
        auth_chain=chain.auth_chain,
        label_asym=chain.label_asym,
        entity_id=chain.entity_id,
        sabdab_chain=sabdab_chain,
        seq_start=seq_start,
        seq_end=seq_end,
        n_resolved=sum(seq_start <= s <= seq_end for s in chain.residues),
        v_domain=[v_start + 1, v_end + 1],
        cdrs={f"{prefix}{n}": [s + 1, e + 1] for n, (s, e) in cdrs.items()},
    )


# contacts --------------------------------------------------------------------


def _contacts(
    antibody: list[ChainAnnotation],
    ag_coords,
    ag_owner: list,
    chains: dict[str, PolymerChain],
    cutoff: float,
) -> set[tuple[tuple[str, int], object]]:
    """Pairs ((antibody chain, label_seq), antigen owner) of atoms within `cutoff`."""
    if len(ag_owner) == 0:
        return set()
    tree = cKDTree(ag_coords)
    pairs = set()
    for ab in antibody:
        coords, owner = chains[ab.auth_chain].heavy_atoms(ab.seq_start, ab.seq_end)
        if len(owner) == 0:
            continue
        for i, hits in enumerate(tree.query_ball_point(coords, r=cutoff)):
            for j in hits:
                pairs.add(((ab.auth_chain, owner[i]), ag_owner[j]))
    return pairs


def _ligand_atoms(group: LigandGroup, ligands: dict) -> tuple[list, list]:
    coords, owner = [], []
    for key in group.residues:
        for atom in ligands[key].residue:
            if not atom.is_hydrogen():
                coords.append((atom.pos.x, atom.pos.y, atom.pos.z))
                owner.append(key)
    return coords, owner


def _cdr_check(
    pairs: set, cdr_residues: set[tuple[str, int]], cfg: AnnotateConfig
) -> tuple[int, float, str | None]:
    """CDR contacts, CDR fraction and the reason to drop the partner (None: keep)."""
    if not pairs:
        return 0, 0.0, "no contact"
    contacting = {ab_res for ab_res, _ in pairs}
    cdr_contacts = len(contacting & cdr_residues)
    cdr_fraction = cdr_contacts / len(contacting)
    counts = f"{cdr_contacts} of {len(contacting)} contacting antibody residues in CDRs"
    if cdr_contacts < cfg.min_cdr_residues:
        return cdr_contacts, cdr_fraction, f"too few CDR contacts ({counts})"
    if cdr_fraction < cfg.min_cdr_fraction:
        return cdr_contacts, cdr_fraction, f"interface not CDR-mediated ({counts})"
    return cdr_contacts, cdr_fraction, None


def _type_mismatch(chain: PolymerChain, antigen_types: set[str]) -> str | None:
    if chain.is_protein:
        return None if antigen_types & PROTEIN_TYPES else "protein, SAbDab2 lists no protein"
    if chain.is_nucleic_acid:
        if antigen_types & NUCLEIC_ACID_TYPES:
            return None
        return "nucleic acid, SAbDab2 lists no DNA/RNA"
    return f"unsupported polymer type {chain.polymer_type.name}"


def _cdr_residues(antibody: list[ChainAnnotation]) -> set[tuple[str, int]]:
    return {
        (ab.auth_chain, seq_id)
        for ab in antibody
        for start, end in ab.cdrs.values()
        for seq_id in range(start, end + 1)
    }


def _fv_completeness(antibody: list[ChainAnnotation], chains: dict[str, PolymerChain]) -> float:
    total = resolved = 0
    for ab in antibody:
        start, end = ab.v_domain
        total += end - start + 1
        resolved += sum(start <= s <= end for s in chains[ab.auth_chain].residues)
    return resolved / total if total else 0.0


# instances and entries -------------------------------------------------------


def annotate_instance(
    instance: AntibodyInstance,
    entry: Entry,
    chains: dict[str, PolymerChain],
    nonpolymers: set[str],
    cfg: AnnotateConfig,
    numberer: Numberer | None = None,
    ligands: dict[tuple, LigandResidue] | None = None,
    groups: list[LigandGroup] = (),
    removed: dict[str, str] | None = None,
) -> tuple[list[ChainAnnotation], list[LigandAnnotation], dict[str, str], float]:
    """Annotated chains and ligand antigens, dropped antigens (with reason), copy score.

    Polymer antigen chains come from SAbDab2 and must match its antigen types.
    Free ligand groups (`groups` without attachment, not ions) are antigens if
    SAbDab2 lists a ligand type for the copy and they pass the CDR rule; their
    SAbDab2 ids are unreliable, so they are found by contact instead.
    """
    antibody = []
    for role, sabdab_chain, v_seq, prefix in (
        (HEAVY, instance.heavy_chain, instance.vh_seq, "H"),
        (LIGHT, instance.light_chain, instance.vl_seq, "L"),
    ):
        if sabdab_chain:
            cdr_seqs = [instance.cdrs.get(f"{prefix}{n}", "") for n in (1, 2, 3)]
            antibody.append(
                _antibody_chain(role, sabdab_chain, v_seq, cdr_seqs, chains, numberer, removed)
            )
    if not antibody:
        raise Rejected("no antibody chain")

    antigen_types = set(instance.antigen_types)
    own_chains = {ab.auth_chain for ab in antibody}
    cdr_residues = _cdr_residues(antibody)
    paratope: dict[str, set[int]] = {ab.auth_chain: set() for ab in antibody}
    antigens: list[ChainAnnotation] = []
    ligand_antigens: list[LigandAnnotation] = []
    dropped: dict[str, str] = {}
    for chain_id in instance.antigen_chains:
        chain = chains.get(chain_id)
        if chain is None:
            # SAbDab2 refers to ligands by ids that need not exist in the mmCIF
            dropped[chain_id] = _removed_reason(chain_id, removed or {}) or (
                "non-polymer" if chain_id in nonpolymers else "not found (non-protein ligand?)"
            )
            continue
        mismatch = _type_mismatch(chain, antigen_types)
        if mismatch:
            dropped[chain_id] = mismatch
            continue
        if chain_id in own_chains:
            dropped[chain_id] = "part of the antibody"
            continue
        if len(chain.residues) < cfg.min_antigen_residues:
            dropped[chain_id] = f"only {len(chain.residues)} resolved residues"
            continue
        coords, owner = chain.heavy_atoms()
        pairs = _contacts(antibody, coords, owner, chains, cfg.contact_cutoff)
        cdr_contacts, cdr_fraction, reason = _cdr_check(pairs, cdr_residues, cfg)
        if reason:
            dropped[chain_id] = reason
            continue
        for ab_chain, seq_id in {ab_res for ab_res, _ in pairs}:
            paratope[ab_chain].add(seq_id)
        antigens.append(
            ChainAnnotation(
                role=ANTIGEN,
                auth_chain=chain.auth_chain,
                label_asym=chain.label_asym,
                entity_id=chain.entity_id,
                sabdab_chain=chain_id,
                seq_start=1,
                seq_end=len(chain.sequence),
                n_resolved=len(chain.residues),
                interface=sorted({ag_res for _, ag_res in pairs}),
                cdr_contacts=cdr_contacts,
                cdr_fraction=round(cdr_fraction, 3),
                is_antibody=chain_id in entry.antibody_chains,
            )
        )

    if ligands and antigen_types & LIGAND_TYPES:
        for group in groups:
            if group.attached_to or all(ligands[k].is_ion for k in group.residues):
                continue
            coords, owner = _ligand_atoms(group, ligands)
            pairs = _contacts(antibody, coords, owner, chains, cfg.contact_cutoff)
            if not pairs:
                continue
            cdr_contacts, cdr_fraction, reason = _cdr_check(pairs, cdr_residues, cfg)
            if reason:
                first = group.residues[0]
                dropped[f"{ligands[first].name} {first[1]}:{first[2]}"] = reason
                continue
            for ab_chain, seq_id in {ab_res for ab_res, _ in pairs}:
                paratope[ab_chain].add(seq_id)
            ligand_antigens.append(
                LigandAnnotation(
                    role=ANTIGEN,
                    residues=[[k[1], k[2], ligands[k].name] for k in group.residues],
                    n_heavy=len(coords),
                    cdr_contacts=cdr_contacts,
                    cdr_fraction=round(cdr_fraction, 3),
                )
            )

    if not antigens and not ligand_antigens:
        reasons = ", ".join(f"{k}: {v}" for k, v in dropped.items())
        raise Rejected(f"no usable antigen ({reasons})")

    for ab in antibody:
        ab.interface = sorted(
            s for s in paratope[ab.auth_chain] if ab.seq_start <= s <= ab.seq_end
        )
    n_interface = sum(len(c.interface) for c in antibody + antigens) + sum(
        len(x.residues) for x in ligand_antigens
    )
    score = n_interface * _fv_completeness(antibody, chains)
    return antibody + antigens, ligand_antigens, dropped, score


def annotate_entry(
    entry: Entry, path: Path, cfg: AnnotateConfig, numberer: Numberer | None = None
) -> Annotation:
    st = read_structure(path)
    chains = polymer_chains(st)
    removed = removed_polymer_chains(st)
    nonpolymers = nonpolymer_asym_ids(st)
    # OpenFold3 removes crystallization aids from X-ray structures only
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS if entry.method == "XRAY" else frozenset())
    groups = ligand_groups(st, ligands)

    best: Annotation | None = None
    rejected: dict[str, str] = {}
    for instance in entry.instances:
        try:
            annotated, ligand_antigens, dropped, score = annotate_instance(
                instance, entry, chains, nonpolymers, cfg, numberer, ligands, groups, removed
            )
        except Rejected as exc:
            rejected[instance.instance_id] = str(exc)
            continue
        if best is None or score > best.score:
            if best is not None:
                rejected[best.instance_id] = "lower score"
            best = Annotation(
                pdb_id=entry.pdb_id,
                release_date=entry.release_date,
                instance_id=instance.instance_id,
                sabdab_id=instance.sabdab_id,
                antibody_type=instance.antibody_type,
                score=round(score, 2),
                chains=annotated,
                ligands=ligand_antigens,
                dropped_antigens=dropped,
            )
        else:
            rejected[instance.instance_id] = "lower score"
    if best is None:
        raise Rejected("; ".join(f"{k}: {v}" for k, v in rejected.items()))
    best.rejected_instances = rejected
    return best


# stage runner ----------------------------------------------------------------

_numberer: Numberer | None = None


def _get_numberer() -> Numberer:
    """One ANARCII model per worker process, loaded on first use."""
    global _numberer
    if _numberer is None:
        from fechy_cropy_emy.numbering import AnarciiNumberer

        # one thread per worker; several workers with all threads each stall
        _numberer = AnarciiNumberer(ncpu=1)
    return _numberer


class _LazyNumberer:
    def __call__(self, sequences: list[str]):
        return _get_numberer()(sequences)


def _work(entry: Entry, path: Path, cfg: AnnotateConfig) -> tuple[str, dict | str]:
    numberer = _LazyNumberer() if cfg.anarcii_fallback else None
    try:
        return DONE, annotate_entry(entry, path, cfg, numberer).to_dict()
    except Rejected as exc:
        return SKIPPED, str(exc)
    except Exception as exc:  # noqa: BLE001 - recorded per entry, the run continues
        return FAILED, f"{type(exc).__name__}: {exc}"


def run(
    cfg: Config, manifest: Manifest, retry_failed: bool = False, limit: int | None = None
) -> dict[str, int]:
    pdb_ids = manifest.pending(STAGE, requires="fetch", retry_failed=retry_failed)[:limit]
    counts = {DONE: 0, SKIPPED: 0, FAILED: 0}
    log.info("annotating %d entries", len(pdb_ids))
    with ProcessPoolExecutor(max_workers=cfg.annotate.workers) as pool:
        futures = {
            pool.submit(
                _work, manifest.get_entry(pdb_id), cif_path(cfg.cif_dir, pdb_id), cfg.annotate
            ): pdb_id
            for pdb_id in pdb_ids
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            status, result = future.result()
            if status == DONE:
                manifest.put_result(pdb_id, STAGE, result)
                manifest.set_status(pdb_id, STAGE, DONE, result["instance_id"])
            else:
                log.info("%s %s: %s", pdb_id, status, result)
                manifest.set_status(pdb_id, STAGE, status, result)
            counts[status] += 1
    return counts
