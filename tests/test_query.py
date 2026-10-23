import httpx
import pytest

from conftest import FIXTURES
from fechy_cropy_emy import query
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import DONE

SAMPLE = FIXTURES / "sabdab2_summary_sample.csv"


def _select(cfg):
    return {e.pdb_id: e for e in query.select_entries(query.read_summary(SAMPLE), cfg.query)}


def test_short_pdb_id():
    assert query.short_pdb_id("pdb_00001vfb") == "1vfb"
    assert query.short_pdb_id("PDB_00007KMG") == "7kmg"
    assert query.short_pdb_id("pdb_10001abc") == "pdb_10001abc"


def test_default_filters(cfg):
    entries = _select(cfg)
    # dropped: 11or (no antigen), 10ev (4.2 A), 2kh2 (NMR), 1ad9 (only an ion)
    assert sorted(entries) == [
        "10ie", "10ja", "11ol", "12er", "1a3l", "1flr", "1keg", "1ktr", "1mrf", "1s3k", "1vfb",
        "2aep", "3k7u", "5dfw", "5e08", "7kmg", "7ws7",
    ]  # fmt: skip


def test_instances_are_grouped_per_entry(cfg):
    kmg = _select(cfg)["7kmg"]
    assert [i.instance_id for i in kmg.instances] == ["pdb_00007kmg-A-B", "pdb_00007kmg-D-E"]
    assert [i.antigen_chains for i in kmg.instances] == [["C"], ["F"]]
    assert kmg.instances[0].sabdab_id == kmg.instances[1].sabdab_id
    assert kmg.method == "XRAY" and kmg.resolution == 2.16


def test_instance_fields(cfg):
    entries = _select(cfg)
    vfb = entries["1vfb"].instances[0]
    assert (vfb.heavy_chain, vfb.light_chain, vfb.antibody_type) == ("B", "A", "FV")
    assert entries["1vfb"].deposition_date == "1993-12-03"

    nanobody = entries["11ol"].instances[0]
    assert nanobody.antibody_type == "SD-H" and nanobody.light_chain is None

    scfv = entries["10ja"].instances[0]
    assert scfv.construct == "SCFV"
    assert (scfv.heavy_chain, scfv.light_chain) == ("N1", "N2")

    mixed = entries["10ie"].instances[0]
    assert mixed.antigen_chains == ["A", "B", "J"]
    assert set(mixed.antigen_types) == {"PROTEIN", "SUGAR"}


def test_filters_are_configurable(cfg):
    cfg.query.max_resolution = 2.0
    assert sorted(_select(cfg)) == ["1a3l", "1flr", "1s3k", "1vfb"]

    cfg.query.max_resolution = 3.5
    cfg.query.antigen_types = ["PROTEIN"]
    entries = _select(cfg)
    assert "12er" not in entries  # peptide antigen
    assert "1a3l" not in entries and "1keg" not in entries  # hapten, DNA
    assert "2aep" in entries  # PROTEIN|SUGAR still has a protein

    cfg.query.antibody_types = ["SD-H"]
    assert sorted(_select(cfg)) == ["11ol", "3k7u"]


def _server(content: bytes):
    """Serves the SAbDab2 summary and PDBe release dates; records summary downloads."""
    calls = []

    def handler(request):
        if request.url.host == "www.ebi.ac.uk":
            ids = request.url.params["q"].split("(")[1].rstrip(")").split(" OR ")
            docs = [{"pdb_id": i, "release_date": "2020-01-31T01:00:00Z"} for i in ids]
            return httpx.Response(200, json={"response": {"numFound": len(docs), "docs": docs}})
        calls.append(str(request.url))
        return httpx.Response(200, content=content)

    return handler, calls


def test_run_downloads_once_and_writes_manifest(cfg, manifest):
    handler, calls = _server(SAMPLE.read_bytes())
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        assert query.run(cfg, manifest, client) == 17
        assert query.run(cfg, manifest, client) == 17  # cached summary
        assert len(calls) == 1
        query.run(cfg, manifest, client, refresh=True)
        assert len(calls) == 2
    assert calls[0] == cfg.query.summary_url
    assert cfg.summary_path.exists()
    assert manifest.get_status("7kmg", query.STAGE) == DONE
    assert len(manifest.get_entry("7kmg").instances) == 2
    assert manifest.get_entry("7kmg").release_date == "2020-01-31"


def test_release_dates_are_batched(cfg):
    handler, _ = _server(b"")
    requests = []

    def recording(request):
        requests.append(request)
        return handler(request)

    with make_client(cfg.http, transport=httpx.MockTransport(recording)) as client:
        dates = query.release_dates(client, cfg.http, ["1aaa", "1bbb", "1ccc"], batch_size=2)
    assert dates == {"1aaa": "2020-01-31", "1bbb": "2020-01-31", "1ccc": "2020-01-31"}
    assert len(requests) == 2


def test_sequences_and_antibody_chains(cfg):
    entries = _select(cfg)
    vfb = entries["1vfb"].instances[0]
    assert vfb.vh_seq.startswith("QVQLQESGPGLVAPSQ")
    assert vfb.cdrs["H3"] == "ARERDYRLDY" and vfb.cdrs["L2"] == "YTT"
    assert entries["11ol"].instances[0].cdrs.keys() == {"H1", "H2", "H3"}
    assert entries["7kmg"].antibody_chains == ["A", "B", "D", "E"]


def test_run_rejects_unexpected_download(cfg, manifest):
    handler, _ = _server(b"<html>maintenance</html>")
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError):
            query.run(cfg, manifest, client)
    assert not cfg.summary_path.exists()


@pytest.mark.network
def test_live_summary_header(cfg):
    with make_client(cfg.http) as client:
        path = query.download_summary(client, cfg.http, cfg.query.summary_url, cfg.summary_path)
    rows = query.read_summary(path)
    assert len(rows) > 20_000
    for column in ("INSTANCE", "PDB", "SABDAB_ID", "Hchain", "Lchain", "antigen_chain",
                   "antigen_type", "method", "resolution", "type", "chainsharing_construct"):
        assert column in rows[0]
