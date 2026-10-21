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
    # dropped: 1a3l (hapten only), 11or (no antigen), 10ev (4.2 A), 2kh2 (NMR)
    assert sorted(entries) == ["10ie", "10ja", "11ol", "12er", "1vfb", "7kmg"]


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
    assert sorted(_select(cfg)) == ["1vfb"]

    cfg.query.max_resolution = 3.5
    cfg.query.antigen_types = ["PROTEIN"]
    assert "12er" not in _select(cfg)  # peptide antigen

    cfg.query.antibody_types = ["SD-H"]
    assert sorted(_select(cfg)) == ["11ol"]


def _server(content: bytes):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=content)

    return handler, calls


def test_run_downloads_once_and_writes_manifest(cfg, manifest):
    handler, calls = _server(SAMPLE.read_bytes())
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        assert query.run(cfg, manifest, client) == 6
        assert query.run(cfg, manifest, client) == 6  # cached summary
        assert len(calls) == 1
        query.run(cfg, manifest, client, refresh=True)
        assert len(calls) == 2
    assert calls[0] == cfg.query.summary_url
    assert cfg.summary_path.exists()
    assert manifest.get_status("7kmg", query.STAGE) == DONE
    assert len(manifest.get_entry("7kmg").instances) == 2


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
