import csv
import shutil

import httpx
import pytest

from conftest import FIXTURES
from fechy_cropy_emy import annotate, query, split
from fechy_cropy_emy.annotate import Annotation
from fechy_cropy_emy.config import AnnotateConfig, SplitConfig
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import DONE

pytestmark = pytest.mark.skipif(shutil.which("mmseqs") is None, reason="needs mmseqs2")


def _entry(pdb_id, category, antibody, antigens, split_name=split.TEST):
    return split.SplitEntry(
        pdb_id=pdb_id,
        release_date="2026-01-01",
        split=split_name,
        category=category,
        antibody_cluster=antibody,
        antibody_known=category in (split.NEW_ANTIGEN, split.SEEN),
        antigen_clusters=antigens,
        antigen_known=category in (split.NEW_ANTIBODY, split.SEEN),
    )


def test_cdr_clusters_group_similar_sequences():
    cdrs = {
        "a": "GFTFSSYAISGSGGSTARDRGYSSGWYFDYQSISSYAASQQSYSTPLT",
        "b": "GFTFSSYAISGSGGSTARDRGYSSGWYFDYQSISSYAASQQSYSTPLT",  # identical
        "c": "GFTFSSYAISGSGGSTARDRGYSSGWYFDVQSISSYAASQQSYSTPLT",  # one mutation
        "d": "GYTFTNYWIYPGNGDTARSGYYGNSWFAYKSLLHSNGNTYRMSMQHLEYPFT",
    }
    clusters = split.cluster_sequences(cdrs, SplitConfig())
    assert clusters["a"] == clusters["b"] == clusters["c"] != clusters["d"]
    assert all(c.startswith("ab:") for c in clusters.values())


def test_classify():
    cutoff = "2025-06-30"

    def cat(release, ab_known, antigen_key, known):
        return split.classify("x", release, "ab:1", ab_known, {antigen_key: ["C"]}, known, cutoff)

    assert cat("2020-01-01", False, "pdbe:1", set()).category == split.PRE_CUTOFF
    assert cat("2025-06-30", False, "pdbe:1", set()).split == split.TRAIN  # cutoff is inclusive
    assert cat("2026-01-01", True, "pdbe:1", {"pdbe:1"}).category == split.SEEN
    assert cat("2026-01-01", False, "pdbe:1", set()).category == split.BOTH_NEW
    assert cat("2026-01-01", False, "pdbe:1", {"pdbe:1"}).category == split.NEW_ANTIBODY
    assert cat("2026-01-01", True, "pdbe:1", set()).category == split.NEW_ANTIGEN
    assert cat(None, False, "pdbe:1", set()).category == split.NO_DATE
    # a multi-component antigen is known if any component is
    antigens = {"pdbe:1": ["C"], "pdbe:2": ["D"]}
    entry = split.classify("x", "2026-01-01", "ab:1", False, antigens, {"pdbe:2"}, cutoff)
    assert entry.antigen_known and entry.category == split.NEW_ANTIBODY


def test_evaluation_never_splits_shared_clusters():
    entries = [
        _entry(f"e{i}", split.BOTH_NEW, f"ab:{i}", [f"pdbe:{i // 2}"]) for i in range(8)
    ] + [_entry("x", split.NEW_ANTIBODY, "ab:x", ["pdbe:0"])]  # shares an antigen with e0/e1
    split.assign_evaluation(entries, SplitConfig(min_eval_entries=2, max_eval_group_fraction=1.0))
    by_id = {e.pdb_id: e.split for e in entries}
    assert {by_id["e0"], by_id["e1"], by_id["x"]} in ({split.VALIDATION}, {split.TEST})
    assert {by_id[f"e{i}"] for i in range(8)} == {split.VALIDATION, split.TEST}


def test_too_few_entries_go_to_test_only():
    entries = [_entry(f"e{i}", split.BOTH_NEW, f"ab:{i}", [f"pdbe:{i}"]) for i in range(10)]
    split.assign_evaluation(entries, SplitConfig(min_eval_entries=50))
    assert {e.split for e in entries} == {split.TEST}


def test_oversized_groups_go_to_training():
    # one well-studied antigen connects 6 entries, 10 others are independent
    entries = [_entry(f"big{i}", split.NEW_ANTIBODY, f"ab:b{i}", ["pdbe:hot"]) for i in range(6)]
    entries += [_entry(f"e{i}", split.BOTH_NEW, f"ab:{i}", [f"pdbe:{i}"]) for i in range(10)]
    split.assign_evaluation(entries, SplitConfig(min_eval_entries=2, max_eval_group_fraction=0.2))
    by_id = {e.pdb_id: e.split for e in entries}
    assert {by_id[f"big{i}"] for i in range(6)} == {split.TRAIN}
    assert sum(by_id[f"e{i}"] == split.VALIDATION for i in range(10)) == 5


def test_chain_clusters(cfg):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    entries = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}
    acfg = AnnotateConfig(anarcii_fallback=False)
    def labels(ann, role):
        return {c.label_asym for c in ann.chains if c.role == role}

    scfv = annotate.annotate_entry(entries["5dfw"], FIXTURES / "5dfw_updated.cif.gz", acfg)
    (antibody,) = labels(scfv, "heavy") | labels(scfv, "light")  # VH and VL share one chain
    (antigen,) = labels(scfv, "antigen")
    clusters = split.chain_clusters(scfv, "ab:7", {"pdbe:9": [antigen]})
    assert clusters == {antibody: "ab:7:HL", antigen: "pdbe:9"}
    fab = annotate.annotate_entry(entries["1vfb"], FIXTURES / "1vfb_updated.cif.gz", acfg)
    clusters = split.chain_clusters(fab, "ab:1", {"pdbe:3": ["C"]})
    assert clusters == {"B": "ab:1:H", "A": "ab:1:L", "C": "pdbe:3"}


def test_antigen_components():
    ann = Annotation.from_dict(
        {
            "pdb_id": "1abc", "release_date": None, "instance_id": "i", "sabdab_id": "s",
            "antibody_type": "FAB", "score": 1.0,
            "chains": [
                {"role": "antigen", "auth_chain": "C", "label_asym": "C", "entity_id": "3",
                 "sabdab_chain": "C", "seq_start": 1, "seq_end": 9, "n_resolved": 9},
                {"role": "antigen", "auth_chain": "P", "label_asym": "D", "entity_id": "4",
                 "sabdab_chain": "P", "seq_start": 1, "seq_end": 6, "n_resolved": 6},
            ],
            "ligands": [{"role": "antigen", "residues": [["E", "1", "NAG"], ["E", "2", "FUC"]],
                         "n_heavy": 24, "cdr_contacts": 3, "cdr_fraction": 1.0}],
        }
    )  # fmt: skip
    entities = {
        ("1abc", "3"): {"molecule_type": "Protein", "sequence": "MKV", "cluster": "123"},
        ("1abc", "4"): {"molecule_type": "Protein", "sequence": "HHHHHH", "cluster": None},
    }
    assert split.antigen_components(ann, entities) == {
        "pdbe:123": ["C"],
        "seq:Protein:HHHHHH": ["D"],
        "ccd:FUC+NAG": ["E", "E"],
    }


class FakePDBe:
    """Release dates, entity clusters and cluster facets for the fixture entries."""

    PRE_CUTOFF_CLUSTERS = {"10442"}  # lysozyme was in the PDB long before the cutoff

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        q = params["q"]
        if params.get("facet") == "true":
            ids = q.split("(")[1].split(")")[0].split(" OR ")
            values = []
            for cluster in ids:
                if cluster in self.PRE_CUTOFF_CLUSTERS:
                    values += [cluster, 5]
            return httpx.Response(
                200,
                json={"response": {"numFound": 0, "docs": []},
                      "facet_counts": {"facet_fields": {"seq_40_cluster_number": values}}},
            )  # fmt: skip
        ids = q.split("(")[1].rstrip(")").split(" OR ")
        if "release_date" in params["fl"]:
            # 7ws7 is "released after the cutoff", everything else before
            late, early = "2026-01-15T00:00:00Z", "2001-01-01T00:00:00Z"
            docs = [{"pdb_id": i, "release_date": late if i == "7ws7" else early} for i in ids]
        else:
            # every entry's antigen is entity 3; only lysozyme (1vfb) has an old cluster
            docs = [
                {"pdb_id": i, "entity_id": 3, "molecule_type": "Protein",
                 "molecule_sequence": "KVF",
                 "seq_40_cluster_number": "10442" if i == "1vfb" else f"9{i}"}
                for i in ids
            ]  # fmt: skip
        return httpx.Response(200, json={"response": {"numFound": len(docs), "docs": docs}})


def test_run(cfg, manifest):
    cfg.split = SplitConfig(min_eval_entries=1, max_eval_group_fraction=1.0)
    cfg.summary_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "sabdab2_summary_sample.csv", cfg.summary_path)
    rows = query.read_summary(cfg.summary_path)
    entries = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}
    acfg = AnnotateConfig(anarcii_fallback=False)
    for pdb_id in ("1vfb", "7ws7", "1flr"):
        ann = annotate.annotate_entry(entries[pdb_id], FIXTURES / f"{pdb_id}_updated.cif.gz", acfg)
        manifest.upsert_entries([entries[pdb_id]])
        manifest.put_result(pdb_id, annotate.STAGE, ann.to_dict())
        manifest.set_status(pdb_id, annotate.STAGE, DONE)

    with make_client(cfg.http, transport=httpx.MockTransport(FakePDBe())) as client:
        counts = split.run(cfg, manifest, client)
    assert sum(counts.values()) == 3
    results = {p: manifest.get_result(p, split.STAGE) for p in ("1vfb", "7ws7", "1flr")}
    assert results["1vfb"]["split"] == split.TRAIN
    assert results["1vfb"]["category"] == split.PRE_CUTOFF
    # 7ws7 is the only post-cutoff entry: its antibody and antigen are new
    assert results["7ws7"]["category"] == split.BOTH_NEW
    assert results["7ws7"]["split"] in (split.VALIDATION, split.TEST)
    assert results["1flr"]["antigen_clusters"] == ["ccd:FLU"]
    with open(cfg.split_dir / "split.csv") as fh:
        assert {r["pdb_id"] for r in csv.DictReader(fh)} == {"1vfb", "7ws7", "1flr"}
    # cached lookups are reused
    assert (cfg.split_dir / "release_dates.json").exists()
    assert (cfg.split_dir / "pdbe_entities_40.json").exists()


def test_large_groups_are_spread_over_validation_and_test():
    sizes = [6, 5, 4, 3, 2, 2, 1, 1, 1, 1]
    entries = [
        _entry(f"g{g}e{i}", split.BOTH_NEW, f"ab:{g}.{i}", [f"pdbe:{g}"])
        for g, n in enumerate(sizes)
        for i in range(n)
    ]
    split.assign_evaluation(entries, SplitConfig(min_eval_entries=2, max_eval_group_fraction=1.0))
    group_split = {e.pdb_id.split("e")[0]: e.split for e in entries}
    assert group_split["g0"] != group_split["g1"]  # the two largest groups
    n_val = sum(e.split == split.VALIDATION for e in entries)
    assert abs(n_val - len(entries) / 2) <= 1
