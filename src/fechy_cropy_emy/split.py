"""Stage 7: train / validation / test split against the model's training cutoff.

Evaluation entries must be new to the model being fine-tuned (trained on the
PDB up to ``cutoff_date``) and must not resemble the training entries:

* antibody clusters: MMseqs2 clusters of the concatenated CDRs of *every*
  antibody copy in SAbDab2 (also apo antibodies and entries the selection
  dropped). An antibody is *known* if its cluster has a member released on or
  before the cutoff;
* antigen clusters: PDBe sequence clusters (``antigen_cluster_identity``, 40 %
  like OpenFold3's chain clustering) for protein antigens. An antigen is
  *known* if any PDB entity in its cluster was released on or before the
  cutoff - the model saw the whole PDB, not only antibody complexes. Antigens
  without a PDBe cluster (short peptides, DNA/RNA) use their exact sequence and
  ligand antigens their CCD components; both are compared within SAbDab2 only.
  A multi-component antigen is known if any component is known.

Entries released after the cutoff are ``both_new``, ``new_antibody``,
``new_antigen`` or ``seen``. Everything released on or before the cutoff and
the ``seen`` entries are training data; the others go to evaluation, split
into validation and test along shared antibody/antigen clusters so the two
sets never share a cluster. Groups of connected entries larger than
``max_eval_group_fraction`` of the evaluation entries go to training instead:
they share no cluster with the rest, and would otherwise fill validation with a
few well-studied antigens. With fewer than ``min_eval_entries`` ``both_new``
entries per set everything left goes to test.

Every chain also gets a cluster id (antibody chains: their antibody cluster,
antigen chains: their antigen cluster), which export targets use for
cluster-weighted sampling.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from fechy_cropy_emy.annotate import ANTIGEN, HEAVY, LIGHT, Annotation
from fechy_cropy_emy.annotate import STAGE as ANNOTATE
from fechy_cropy_emy.config import Config, HttpConfig, SplitConfig
from fechy_cropy_emy.http import get
from fechy_cropy_emy.manifest import DONE, Manifest
from fechy_cropy_emy.query import PDBE_SEARCH_URL, read_summary, release_dates, short_pdb_id

log = logging.getLogger(__name__)

STAGE = "split"
TRAIN, VALIDATION, TEST = "train", "validation", "test"
BOTH_NEW, NEW_ANTIBODY, NEW_ANTIGEN, SEEN = "both_new", "new_antibody", "new_antigen", "seen"
PRE_CUTOFF, NO_DATE = "pre_cutoff", "no_release_date"
CDR_COLUMNS = ["CDR-H1", "CDR-H2", "CDR-H3", "CDR-L1", "CDR-L2", "CDR-L3"]


@dataclass
class SplitEntry:
    pdb_id: str
    release_date: str | None
    split: str
    category: str
    antibody_cluster: str
    antibody_known: bool
    antigen_clusters: list[str]
    antigen_known: bool
    # label_asym_id -> cluster id, for cluster-weighted sampling
    chain_clusters: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# antibody clusters -------------------------------------------------------------


def cdr_sequence(row: dict[str, str]) -> str:
    return "".join(row.get(column, "") for column in CDR_COLUMNS)


def cluster_sequences(sequences: dict[str, str], cfg: SplitConfig) -> dict[str, str]:
    """MMseqs2 clusters: id -> cluster id (identical sequences share a cluster)."""
    unique = sorted(set(sequences.values()))
    index = {seq: f"s{i}" for i, seq in enumerate(unique)}
    if not unique:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fasta = tmp / "cdrs.fasta"
        fasta.write_text("".join(f">{index[seq]}\n{seq}\n" for seq in unique))
        subprocess.run(
            [cfg.mmseqs, "easy-cluster", str(fasta), str(tmp / "clu"), str(tmp / "work"),
             "--min-seq-id", str(cfg.cdr_min_seq_id), "-c", str(cfg.cdr_coverage),
             "--cov-mode", "0", "-s", "7.5", "-v", "1"],
            check=True,
        )  # fmt: skip
        member_to_rep = {}
        for line in (tmp / "clu_cluster.tsv").read_text().splitlines():
            rep, member = line.split("\t")
            member_to_rep[member] = rep
    return {key: f"ab:{member_to_rep[index[seq]]}" for key, seq in sequences.items()}


# antigen clusters --------------------------------------------------------------


def pdbe_entities(
    client: httpx.Client, http: HttpConfig, pdb_ids: list[str], identity: int, batch: int = 100
) -> dict[tuple[str, str], dict]:
    """(pdb_id, entity_id) -> molecule_type, sequence and PDBe sequence cluster."""
    field_name = f"seq_{identity}_cluster_number"
    out = {}
    for i in range(0, len(pdb_ids), batch):
        ids = pdb_ids[i : i + batch]  # noqa: E203
        params = {
            "q": f"pdb_id:({' OR '.join(ids)})",
            "fl": f"pdb_id,entity_id,molecule_type,molecule_sequence,{field_name}",
            "rows": 100 * len(ids),
            "wt": "json",
        }
        for doc in get(client, PDBE_SEARCH_URL, http, params=params).json()["response"]["docs"]:
            out[(doc["pdb_id"].lower(), str(doc["entity_id"]))] = {
                "molecule_type": doc.get("molecule_type", ""),
                "sequence": doc.get("molecule_sequence", ""),
                "cluster": doc.get(field_name),
            }
    return out


def known_pdbe_clusters(
    client: httpx.Client,
    http: HttpConfig,
    clusters: set[str],
    identity: int,
    cutoff: str,
    batch: int = 200,
) -> set[str]:
    """PDBe clusters with an entity released on or before `cutoff`."""
    field_name = f"seq_{identity}_cluster_number"
    known: set[str] = set()
    ordered = sorted(clusters)
    for i in range(0, len(ordered), batch):
        ids = ordered[i : i + batch]  # noqa: E203
        params = {
            "q": f"{field_name}:({' OR '.join(ids)}) AND release_date:[* TO {cutoff}T23:59:59Z]",
            "rows": 0,
            "facet": "true",
            "facet.field": field_name,
            "facet.limit": -1,
            "facet.mincount": 1,
            "wt": "json",
        }
        facets = get(client, PDBE_SEARCH_URL, http, params=params).json()["facet_counts"]
        values = facets["facet_fields"][field_name]
        known.update(str(v) for v in values[::2])
    return known


def antigen_components(annotation: Annotation, entities: dict) -> dict[str, list[str]]:
    """Antigen cluster key -> label_asym_ids of the chains/residues it covers."""
    out: dict[str, list[str]] = {}
    for chain in annotation.chains:
        if chain.role != ANTIGEN:
            continue
        entity = entities.get((annotation.pdb_id, str(chain.entity_id)), {})
        if entity.get("cluster"):
            key = f"pdbe:{entity['cluster']}"
        else:
            sequence = entity.get("sequence", chain.label_asym)
            key = f"seq:{entity.get('molecule_type', '')}:{sequence}"
        out.setdefault(key, []).append(chain.label_asym)
    for ligand in annotation.ligands:
        key = "ccd:" + "+".join(sorted(name for _, _, name in ligand.residues))
        out.setdefault(key, []).extend(asym for asym, _, _ in ligand.residues)
    return out


# split -------------------------------------------------------------------------


def _components(entries: list[SplitEntry]) -> list[list[SplitEntry]]:
    """Groups of entries connected by a shared antibody or antigen cluster."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for entry in entries:
        for key in entry.antigen_clusters:
            parent[find(key)] = find(entry.antibody_cluster)
    groups: dict[str, list[SplitEntry]] = {}
    for entry in entries:
        groups.setdefault(find(entry.antibody_cluster), []).append(entry)
    return list(groups.values())


def assign_evaluation(entries: list[SplitEntry], cfg: SplitConfig) -> None:
    """Validation/test for evaluation entries, never splitting a shared cluster.

    Oversized groups (see ``max_eval_group_fraction``) go to training.
    """
    groups = []
    for group in _components(entries):
        if len(group) > cfg.max_eval_group_fraction * len(entries):
            log.info("%d connected evaluation entries go to training", len(group))
            for entry in group:
                entry.split = TRAIN
        else:
            groups.append(group)
    entries = [e for group in groups for e in group]
    both_new = sum(e.category == BOTH_NEW for e in entries)
    if both_new < 2 * cfg.min_eval_entries:
        for entry in entries:
            entry.split = TEST
        return
    random.Random(cfg.seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    target = cfg.val_fraction * len(entries)
    n_val = n_test = 0
    for group in groups:
        # largest groups first, each to the set that is filled less relative to its target
        to_val = n_val / target <= n_test / (len(entries) - target)
        for entry in group:
            entry.split = VALIDATION if to_val else TEST
        if to_val:
            n_val += len(group)
        else:
            n_test += len(group)


def classify(
    pdb_id: str,
    release: str | None,
    antibody_cluster: str,
    antibody_known: bool,
    antigens: dict[str, list[str]],
    known_antigens: set[str],
    cutoff: str,
) -> SplitEntry:
    antigen_known = any(key in known_antigens for key in antigens)
    if release is None:
        split, category = TRAIN, NO_DATE
    elif release <= cutoff:
        split, category = TRAIN, PRE_CUTOFF
    elif antibody_known and antigen_known:
        split, category = TRAIN, SEEN
    else:
        split = TEST  # validation or test, decided by assign_evaluation
        if not antibody_known and not antigen_known:
            category = BOTH_NEW
        else:
            category = NEW_ANTIBODY if not antibody_known else NEW_ANTIGEN
    return SplitEntry(
        pdb_id=pdb_id,
        release_date=release,
        split=split,
        category=category,
        antibody_cluster=antibody_cluster,
        antibody_known=antibody_known,
        antigen_clusters=sorted(antigens),
        antigen_known=antigen_known,
    )


def chain_clusters(annotation: Annotation, antibody: str, antigens: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    roles: dict[str, set[str]] = {}
    for chain in annotation.chains:
        if chain.role in (HEAVY, LIGHT):
            roles.setdefault(chain.label_asym, set()).add("H" if chain.role == HEAVY else "L")
    for asym, chain_roles in roles.items():
        out[asym] = f"{antibody}:{''.join(sorted(chain_roles))}"
    for key, asyms in antigens.items():
        for asym in asyms:
            out.setdefault(asym, key)
    return out


def _extend_cache(path: Path, keys: list[str], fetch) -> dict:
    """JSON cache of `fetch(missing keys)` results, extended with keys not yet in it."""
    data = json.loads(path.read_text()) if path.exists() else {}
    missing = [k for k in keys if k not in data]
    if missing:
        data.update(fetch(missing))
        for key in missing:
            data.setdefault(key, None)  # remember keys without a result
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    return data


def run(cfg: Config, manifest: Manifest, client: httpx.Client) -> dict[str, int]:
    scfg = cfg.split
    cutoff = scfg.cutoff_date
    annotated = {
        pdb_id: Annotation.from_dict(manifest.get_result(pdb_id, ANNOTATE))
        for pdb_id in manifest.pdb_ids()
        if manifest.get_status(pdb_id, ANNOTATE) == DONE
    }
    log.info("splitting %d annotated entries at %s", len(annotated), cutoff)

    # antibody clusters over all of SAbDab2, with release dates of all its entries
    rows = [r for r in read_summary(cfg.summary_path) if cdr_sequence(r)]
    summary_ids = sorted({short_pdb_id(r["PDB"]) for r in rows})
    dates = {e.pdb_id: e.release_date for e in manifest.entries() if e.release_date}
    dates.update(
        (k, v)
        for k, v in _extend_cache(
            cfg.split_dir / "release_dates.json",
            [i for i in summary_ids if i not in dates],
            lambda ids: release_dates(client, cfg.http, ids),
        ).items()
        if v
    )
    clusters = cluster_sequences({r["INSTANCE"]: cdr_sequence(r) for r in rows}, scfg)
    known_antibodies = {
        clusters[r["INSTANCE"]]
        for r in rows
        if (d := dates.get(short_pdb_id(r["PDB"]))) and d <= cutoff
    }

    # antigen clusters
    identity = scfg.antigen_cluster_identity

    def fetch_entities(pdb_ids: list[str]) -> dict:
        # cached per entry: {entity_id: entity data}
        found: dict = {}
        for (pdb_id, entity_id), data in pdbe_entities(
            client, cfg.http, pdb_ids, identity
        ).items():
            found.setdefault(pdb_id, {})[entity_id] = data
        return found

    per_entry = _extend_cache(
        cfg.split_dir / f"pdbe_entities_{identity}.json", sorted(annotated), fetch_entities
    )
    entities = {
        (pdb_id, entity_id): data
        for pdb_id, by_entity in per_entry.items()
        if by_entity
        for entity_id, data in by_entity.items()
    }
    antigens = {pdb_id: antigen_components(a, entities) for pdb_id, a in annotated.items()}
    pdbe_clusters = {k[5:] for keys in antigens.values() for k in keys if k.startswith("pdbe:")}
    known_antigens = {
        f"pdbe:{c}"
        for c in known_pdbe_clusters(
            client, cfg.http, pdbe_clusters, scfg.antigen_cluster_identity, cutoff
        )
    }
    # antigens without a PDBe cluster: known if seen in SAbDab2 before the cutoff
    known_antigens |= {
        key
        for pdb_id, keys in antigens.items()
        if (d := dates.get(pdb_id)) and d <= cutoff
        for key in keys
        if not key.startswith("pdbe:")
    }

    results = []
    for pdb_id, annotation in annotated.items():
        antibody = clusters.get(annotation.instance_id, f"ab:{pdb_id}")
        entry = classify(
            pdb_id,
            dates.get(pdb_id),
            antibody,
            antibody in known_antibodies,
            antigens[pdb_id],
            known_antigens,
            cutoff,
        )
        entry.chain_clusters = chain_clusters(annotation, antibody, antigens[pdb_id])
        results.append(entry)
    assign_evaluation([e for e in results if e.split != TRAIN], scfg)

    for entry in results:
        manifest.put_result(entry.pdb_id, STAGE, entry.to_dict())
        manifest.set_status(entry.pdb_id, STAGE, DONE, f"{entry.split} ({entry.category})")
    _write_csv(cfg.split_dir / "split.csv", results)
    _write_target_caches(cfg, manifest, results)
    counts: dict[str, int] = {}
    for entry in results:
        key = f"{entry.split}/{entry.category}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _write_target_caches(cfg: Config, manifest: Manifest, results: list[SplitEntry]) -> None:
    """Let the export target write its dataset caches for the exported entries."""
    from fechy_cropy_emy.export import STAGE as EXPORT
    from fechy_cropy_emy.export import exporter_class

    exported = {
        pdb_id: manifest.get_result(pdb_id, EXPORT)
        for pdb_id in manifest.pdb_ids()
        if manifest.get_status(pdb_id, EXPORT) == DONE
    }
    if not exported:
        log.info("no exported entries, no dataset caches written")
        return
    try:
        exporter = exporter_class(cfg.export.target)(cfg.export, cfg.export_dir)
    except ImportError as exc:
        log.warning("dataset caches not written: %s", exc)
        return
    exporter.write_split({e.pdb_id: e.to_dict() for e in results}, exported)


def _write_csv(path: Path, entries: list[SplitEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["pdb_id", "release_date", "split", "category", "antibody_cluster",
             "antibody_known", "antigen_clusters", "antigen_known"]
        )  # fmt: skip
        for e in sorted(entries, key=lambda e: e.pdb_id):
            writer.writerow(
                [e.pdb_id, e.release_date or "", e.split, e.category, e.antibody_cluster,
                 e.antibody_known, "|".join(e.antigen_clusters), e.antigen_known]
            )  # fmt: skip
