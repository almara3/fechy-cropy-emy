import gzip

import httpx
import pytest

from conftest import FIXTURES, make_entry
from fechy_cropy_emy import fetch
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import DONE, FAILED

CIF_GZ = gzip.compress(b"data_TEST\n#\n_entry.id TEST\n")


def _server(missing=(), broken=()):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        pdb_id = name.split("_")[0]
        calls.append(pdb_id)
        if pdb_id in missing:
            return httpx.Response(404)
        if pdb_id in broken:
            return httpx.Response(200, content=b"<html>maintenance</html>")
        return httpx.Response(200, content=CIF_GZ)

    return handler, calls


def test_cif_path_is_sharded(tmp_path):
    assert fetch.cif_path(tmp_path, "1VFB") == tmp_path / "vf" / "1vfb_updated.cif.gz"


def test_fetch_one_downloads_and_caches(cfg):
    handler, calls = _server()
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        path = fetch.fetch_one(client, cfg.http, "1vfb", cfg.cif_dir)
        assert gzip.decompress(path.read_bytes()).startswith(b"data_TEST")
        fetch.fetch_one(client, cfg.http, "1vfb", cfg.cif_dir)
        assert calls == ["1vfb"]  # second call served from disk
        fetch.fetch_one(client, cfg.http, "1vfb", cfg.cif_dir, overwrite=True)
        assert calls == ["1vfb", "1vfb"]


def test_fetch_one_rejects_non_cif(cfg):
    handler, _ = _server(broken={"1vfb"})
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError):
            fetch.fetch_one(client, cfg.http, "1vfb", cfg.cif_dir)
    assert not fetch.cif_path(cfg.cif_dir, "1vfb").exists()


def test_validate_accepts_real_pdbe_file():
    fetch._validate((FIXTURES / "1vfb_updated.cif.gz").read_bytes())


def test_run_records_status(cfg, manifest):
    ids = ["1aaa", "1bbb", "1ccc"]
    manifest.upsert_entries([make_entry(p) for p in ids])
    for p in ids:
        manifest.set_status(p, "query", DONE)

    handler, calls = _server(missing={"1bbb"})
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        counts = fetch.run(cfg, manifest, client)
        assert counts == {DONE: 2, FAILED: 1}
        assert manifest.get_status("1bbb", fetch.STAGE) == FAILED
        assert "404" in dict(manifest._con.execute(
            "SELECT pdb_id, message FROM stages WHERE stage = 'fetch'"
        ).fetchall())["1bbb"]

        # resuming does nothing; retry_failed only re-requests the failed one
        assert fetch.run(cfg, manifest, client) == {DONE: 0, FAILED: 0}
        calls.clear()
        fetch.run(cfg, manifest, client, retry_failed=True)
        assert calls == ["1bbb"]


def test_run_limit(cfg, manifest):
    manifest.upsert_entries([make_entry(p) for p in ("1aaa", "1bbb", "1ccc")])
    for p in ("1aaa", "1bbb", "1ccc"):
        manifest.set_status(p, "query", DONE)
    handler, calls = _server()
    with make_client(cfg.http, transport=httpx.MockTransport(handler)) as client:
        assert fetch.run(cfg, manifest, client, limit=2) == {DONE: 2, FAILED: 0}
    assert sorted(calls) == ["1aaa", "1bbb"]


@pytest.mark.network
def test_live_fetch_1vfb(cfg):
    with make_client(cfg.http) as client:
        path = fetch.fetch_one(client, cfg.http, "1vfb", cfg.cif_dir)
    assert path.stat().st_size > 10_000
