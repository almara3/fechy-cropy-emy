import httpx
import pytest

from fechy_cropy_emy import pdb_query
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import DONE
from fechy_cropy_emy.pdb_query import EVAL, TRAIN, EntityRow

CUTOFF = "2025-06-30"


def _row(pdb_id, cluster, date="2020-01-01", entity_id=1, method="XRAY"):
    return EntityRow(pdb_id, entity_id, cluster, date, 2.0, method)


ROWS = [
    # cluster 1: three training members, one evaluation member
    _row("1aaa", "1"), _row("1bbb", "1"), _row("1ccc", "1"),
    _row("9aaa", "1", "2025-08-01"),
    # 1aaa also holds a second entity in cluster 2
    _row("1aaa", "2", entity_id=2), _row("1ddd", "2"),
    _row("1eee", "3"),
    # cluster 4 only after the cutoff (new), cluster 5 after but known
    _row("9bbb", "4", "2025-07-15"), _row("9ccc", "4", "2026-01-01"),
    _row("9ddd", "5", "2025-07-01"),
]  # fmt: skip


def _cfg(cfg, train=None, eval_=None, seed=0):
    cfg.pdb_query.train_clusters = train
    cfg.pdb_query.eval_clusters = eval_
    cfg.pdb_query.seed = seed
    return cfg.pdb_query


def test_one_entry_per_cluster_and_pool(cfg):
    picks = pdb_query.sample(ROWS, _cfg(cfg), CUTOFF, known={"1", "2", "3", "5"})
    assert set(picks) == {
        (TRAIN, "1"), (TRAIN, "2"), (TRAIN, "3"), (EVAL, "1"), (EVAL, "4"), (EVAL, "5")
    }  # fmt: skip
    assert picks[(TRAIN, "1")] in {"1aaa", "1bbb", "1ccc"}
    assert picks[(EVAL, "1")] == "9aaa"
    assert picks[(EVAL, "4")] in {"9bbb", "9ccc"}


def test_cutoff_day_is_training(cfg):
    rows = [_row("1aaa", "1", CUTOFF), _row("9aaa", "1", "2025-07-01")]
    picks = pdb_query.sample(rows, _cfg(cfg), CUTOFF, known=set())
    assert picks == {(TRAIN, "1"): "1aaa", (EVAL, "1"): "9aaa"}


def test_new_evaluation_clusters_come_first(cfg):
    for seed in range(5):
        picks = pdb_query.sample(ROWS, _cfg(cfg, eval_=1, seed=seed), CUTOFF, {"1", "5"})
        assert [c for p, c in picks if p == EVAL] == ["4"]


def test_sampling_is_deterministic_and_extendible(cfg):
    small = pdb_query.sample(ROWS, _cfg(cfg, train=1, eval_=1), CUTOFF, set())
    assert small == pdb_query.sample(ROWS, _cfg(cfg, train=1, eval_=1), CUTOFF, set())
    large = pdb_query.sample(ROWS, _cfg(cfg, train=3, eval_=3), CUTOFF, set())
    assert small.items() <= large.items()
    seeds = {
        tuple(sorted(pdb_query.sample(ROWS, _cfg(cfg, train=1, seed=s), CUTOFF, set()).items()))
        for s in range(10)
    }
    assert len(seeds) > 1


def test_previous_picks_are_kept_and_exclusions_respected(cfg):
    qcfg = _cfg(cfg)
    previous = {(TRAIN, "1"): "1ccc", (TRAIN, "2"): "1ddd", (TRAIN, "3"): "gone"}
    picks = pdb_query.sample(ROWS, qcfg, CUTOFF, set(), previous=previous)
    assert picks[(TRAIN, "1")] == "1ccc" and picks[(TRAIN, "2")] == "1ddd"
    assert picks[(TRAIN, "3")] == "1eee"  # previous pick no longer a candidate

    picks = pdb_query.sample(ROWS, qcfg, CUTOFF, set(), exclude={"1eee", "1aaa"})
    assert (TRAIN, "3") not in picks
    assert picks[(TRAIN, "2")] == "1ddd"


def test_method_names():
    assert pdb_query._method(["X-ray diffraction"]) == "XRAY"
    assert pdb_query._method(["Electron Microscopy"]) == "ELECTRON_MICROSCOPY"
    assert pdb_query._method(["Neutron Diffraction", "X-ray diffraction"]) == "XRAY"


def _doc(r):
    method = {"XRAY": "X-ray diffraction", "ELECTRON_MICROSCOPY": "Electron Microscopy"}
    return {
        "pdb_id": r.pdb_id,
        "entity_id": r.entity_id,
        "seq_40_cluster_number": r.cluster,
        "release_date": f"{r.release_date}T01:00:00Z",
        "resolution": r.resolution,
        "experimental_method": [method[r.method]],
    }


def _server(rows, known, sabdab_ids=()):
    """PDBe search (entity pages and known-cluster facet) plus a SAbDab2 summary."""
    requests = []
    summary = "INSTANCE,PDB\n" + "".join(f"x,pdb_0000{i}\n" for i in sabdab_ids)

    def handler(request):
        requests.append(request)
        if request.url.host != "www.ebi.ac.uk":
            return httpx.Response(200, text=summary)
        params = request.url.params
        if params.get("facet") == "true":
            counts = [v for c in sorted(known) for v in (c, 1)]
            return httpx.Response(
                200, json={"facet_counts": {"facet_fields": {"seq_40_cluster_number": counts}}}
            )
        start, n = int(params["start"]), int(params["rows"])
        docs = [_doc(r) for r in rows[start : start + n]]  # noqa: E203
        return httpx.Response(200, json={"response": {"numFound": len(rows), "docs": docs}})

    return handler, requests


def test_download_pages_and_caches(cfg):
    cfg.pdb_query.page_size = 3
    handler, requests = _server(ROWS, set())
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        rows = pdb_query.download_entities(
            client, cfg.http, cfg.pdb_query, cfg.pdbe_entities_path
        )
    assert rows == ROWS
    assert len(requests) == 4
    assert pdb_query.read_entities(cfg.pdbe_entities_path) == ROWS
    q = requests[0].url.params["q"]
    assert 'experimental_method:("X-ray diffraction" OR "Electron Microscopy")' in q
    assert "resolution:[0 TO 3.5]" in q


def test_run_writes_manifest_and_extends(cfg, manifest):
    cfg.split.cutoff_date = CUTOFF
    handler, requests = _server(ROWS, known={"1", "2", "3", "5"}, sabdab_ids=["1eee"])
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        _cfg(cfg, train=1, eval_=1)
        assert pdb_query.run(cfg, manifest, client) == 2
        first = set(manifest.pdb_ids())
        n_requests = len(requests)

        _cfg(cfg, train=None, eval_=None)
        n = pdb_query.run(cfg, manifest, client)
    # entity index and SAbDab2 summary are cached; only the facet is asked again
    assert len(requests) == n_requests + 1
    assert first <= set(manifest.pdb_ids())
    # 1eee (cluster 3) is in SAbDab2, 1aaa may cover clusters 1 and 2
    assert "1eee" not in manifest.pdb_ids()
    assert 4 <= n == len(manifest.pdb_ids()) <= 5

    eval_entry = next(p for p in manifest.pdb_ids() if p.startswith("9b") or p.startswith("9c"))
    result = manifest.get_result(eval_entry, pdb_query.STAGE)
    assert result == {"pool": EVAL, "clusters": [[EVAL, "4"]]}
    entry = manifest.get_entry(eval_entry)
    assert entry.method == "XRAY" and entry.instances == [] and entry.release_date >= "2025"
    assert manifest.get_status(eval_entry, pdb_query.STAGE) == DONE


@pytest.mark.network
def test_live_entities_and_known_clusters(cfg):
    fields = "pdb_id,entity_id,seq_40_cluster_number,release_date,resolution,experimental_method"
    with make_client(cfg.http) as client:
        params = {"q": "pdb_id:1vfb", "fl": fields, "wt": "json"}
        docs = client.get(pdb_query.PDBE_SEARCH_URL, params=params).json()["response"]["docs"]
        known = pdb_query.known_clusters(client, cfg.http, 40, "2025-06-30")
    assert {d["entity_id"] for d in docs} == {1, 2, 3}
    assert all(d["seq_40_cluster_number"] in known for d in docs)
    assert len(known) > 50_000
