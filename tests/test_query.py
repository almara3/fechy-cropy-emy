import httpx
import pytest

from fechy_cropy_emy import query
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import DONE


def _doc(pdb_id, entity_id, name, length, chains):
    return {
        "pdb_id": pdb_id,
        "entity_id": entity_id,
        "molecule_name": [name],
        "molecule_sequence_length": length,
        "struct_asym_id": chains,
        "chain_id": chains,
        "experimental_method": ["X-ray diffraction"],
        "resolution": 2.0,
        "release_date": "2020-01-01T01:00:00Z",
    }


ANTIBODY_DOCS = [
    _doc("1aaa", 1, "heavy", 120, ["A"]),
    _doc("1aaa", 2, "light", 110, ["B"]),
    _doc("2bbb", 1, "nanobody", 125, ["A", "B"]),
    _doc("3ccc", 1, "Fab heavy", 220, ["H"]),  # no antigen -> dropped
]
ANTIGEN_DOCS = [
    _doc("1aaa", 3, "lysozyme", 129, ["C"]),
    _doc("2bbb", 2, "spike RBD", 200, ["C", "D"]),
]


class FakeSolr:
    """Serves ANTIBODY_DOCS / ANTIGEN_DOCS with start/rows paging."""

    def __init__(self):
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = request.url.params
        q = params["q"]
        if q.startswith("antibody_flag:Y"):
            docs = ANTIBODY_DOCS
        else:
            fq_ids = params.get_list("fq")[0]
            docs = [d for d in ANTIGEN_DOCS if d["pdb_id"] in fq_ids]
        start = int(params["start"])
        end = start + int(params["rows"])
        return httpx.Response(
            200, json={"response": {"numFound": len(docs), "docs": docs[start:end]}}
        )


@pytest.fixture
def solr():
    return FakeSolr()


def test_query_groups_entities_and_drops_entries_without_antigen(cfg, solr):
    cfg.query.page_size = 2  # force paging
    with make_client(cfg.http, transport=httpx.MockTransport(solr)) as client:
        entries = query.query_entries(client, cfg.query, cfg.http)

    assert [e.pdb_id for e in entries] == ["1aaa", "2bbb"]
    aaa, bbb = entries
    assert [e.name for e in aaa.antibody_entities] == ["heavy", "light"]
    assert [e.name for e in aaa.antigen_entities] == ["lysozyme"]
    assert bbb.antigen_entities[0].asym_ids == ["C", "D"]
    assert aaa.release_date == "2020-01-01"
    # 4 antibody docs at page size 2 -> 2 pages, then antigen lookup
    assert len(solr.requests) >= 3


def test_query_sends_filters(cfg, solr):
    cfg.query.max_resolution = 3.0
    with make_client(cfg.http, transport=httpx.MockTransport(solr)) as client:
        query.query_entries(client, cfg.query, cfg.http)

    first = solr.requests[0].url.params
    fq = first.get_list("fq")
    assert 'experimental_method:("X-ray diffraction" OR "Electron Microscopy")' in fq
    assert "resolution:[0 TO 3.0]" in fq
    antigen_q = solr.requests[-1].url.params["q"]
    assert "NOT antibody_flag:Y" in antigen_q
    assert f"molecule_sequence_length:[{cfg.query.min_antigen_length} TO *]" in antigen_q


def test_antigen_lookup_is_batched(cfg, solr):
    cfg.query.id_batch_size = 1
    with make_client(cfg.http, transport=httpx.MockTransport(solr)) as client:
        query.query_entries(client, cfg.query, cfg.http)
    antigen_requests = [r for r in solr.requests if not r.url.params["q"].startswith("antibody")]
    assert len(antigen_requests) == 3  # one per entry with an antibody


def test_run_writes_manifest(cfg, manifest, solr):
    with make_client(cfg.http, transport=httpx.MockTransport(solr)) as client:
        n = query.run(cfg, manifest, client)
    assert n == 2
    assert manifest.pdb_ids() == ["1aaa", "2bbb"]
    assert manifest.get_status("1aaa", query.STAGE) == DONE


def test_retries_on_server_error(cfg, solr):
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        return solr(request)

    with make_client(cfg.http, transport=httpx.MockTransport(flaky)) as client:
        entries = query.query_entries(client, cfg.query, cfg.http)
    assert len(entries) == 2


@pytest.mark.network
def test_live_pdbe_finds_1vfb(cfg):
    with make_client(cfg.http) as client:
        docs = list(
            query.solr_docs(
                client, cfg.http, "pdb_id:1vfb AND antibody_flag:Y", [], query.ENTITY_FIELDS, 10
            )
        )
    assert {d["entity_id"] for d in docs} == {1, 2}
