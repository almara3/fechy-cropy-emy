import json
import shutil

import pytest

from conftest import FIXTURES, make_entry
from fechy_cropy_emy import clean, crop, pdb_crop
from fechy_cropy_emy.clean import Cleaned, clean_entry
from fechy_cropy_emy.config import CleanConfig, CropConfig, PdbCropConfig
from fechy_cropy_emy.cropping import Crop, crop_keys
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE

CCD = FIXTURES / "ccd"


def _entry(pdb_id):
    entry = make_entry(pdb_id)
    entry.method = "ELECTRON_MICROSCOPY" if pdb_id == "7ws7" else "XRAY"
    entry.instances = []
    return entry


def _cleaned(pdb_id) -> Cleaned:
    path = FIXTURES / f"{pdb_id}_updated.cif.gz"
    return clean_entry(_entry(pdb_id), path, CleanConfig())


def _crops(pdb_id, cleaned=None, crop_cfg=None, **kwargs):
    cleaned = cleaned or _cleaned(pdb_id)
    path = FIXTURES / f"{pdb_id}_updated.cif.gz"
    records = pdb_crop.crop_entry(
        cleaned, path, _entry(pdb_id).method, crop_cfg or CropConfig(), PdbCropConfig(**kwargs), CCD
    )
    return {r.crop_id: r for r in records}


def test_ligand_site_holds_the_ligand_and_its_pocket():
    crops = _crops("1flr")
    site = crops["1flr_L00"]
    assert site.kind == pdb_crop.LIGAND
    data = Crop.from_dict(site.data)
    assert data.centre == {"kind": "ligand", "ligand": [["C", "600", "FLU"]], "copies": 0}
    assert ("ligand", "C", "600") in crop_keys(data)
    assert data.n_tokens <= 256 and {c.auth_chain for c in data.chains} == {"H", "L"}
    # the rest are interface tiles of H-L
    assert {r.kind for i, r in crops.items() if i != "1flr_L00"} == {pdb_crop.INTERFACE}
    json.dumps([r.data for r in crops.values()])


def test_ligand_that_does_not_fit_is_no_site():
    crops = _crops("1flr", crop_cfg=CropConfig(crop_size=20))  # FLU has 25 heavy atoms
    assert not any(r.kind == pdb_crop.LIGAND for r in crops.values())
    assert not any(r.kind == pdb_crop.LIGAND for r in _crops("1flr", min_ligand_heavy_atoms=30).values())


def test_free_oligosaccharide_is_a_site_attached_glycans_only_on_request():
    crops = _crops("1s3k")
    sites = [r for r in crops.values() if r.kind == pdb_crop.LIGAND]
    assert len(sites) == 1 and len(sites[0].data["centre"]["ligand"]) > 1

    # 2AEP: N-glycans on chain A, and two free glucoses bound to the protein
    def site_names(crops):
        return {
            tuple(n for _, _, n in r.data["centre"]["ligand"])
            for r in crops.values()
            if r.kind == pdb_crop.LIGAND
        }

    assert site_names(_crops("2aep")) == {("GLC",)}
    with_glycans = site_names(_crops("2aep", glycan_sites=True))
    assert ("GLC",) in with_glycans and any("NAG" in names for names in with_glycans)


def test_copies_of_an_interface_are_skipped():
    crops = _crops("7ws7")
    pairs = [r.data["centre"]["chains"] for r in crops.values() if r.kind == pdb_crop.INTERFACE]
    # two Fv-antigen copies: (F, G) and (J, K); one is kept
    fv_pairs = [p for p in pairs if set(p) in ({"F", "G"}, {"J", "K"})]
    assert len(fv_pairs) == 1
    kept = next(r for r in crops.values() if r.data["centre"].get("chains") == fv_pairs[0])
    assert kept.data["centre"]["copies"] == 1


def test_long_interface_is_tiled():
    tiles = [r for r in _crops("1flr").values() if r.data["centre"].get("chains") == ["H", "L"]]
    assert [r.data["centre"]["tile"] for r in tiles] == list(range(len(tiles)))
    assert len(tiles) >= 2
    first, second = (crop_keys(Crop.from_dict(r.data)) for r in tiles[:2])
    assert len(first & second) < 0.9 * len(second)


def test_single_chain_gets_one_random_crop():
    cleaned = _cleaned("1vfb")
    cleaned.chains = [c for c in cleaned.chains if c.auth_chain == "C"]
    crops = _crops("1vfb", cleaned)
    assert list(crops) == ["1vfb_R00"]
    data = Crop.from_dict(crops["1vfb_R00"].data)
    assert data.centre["kind"] == "random" and data.centre["residue"][0] == "C"
    # lysozyme (129 residues) fits whole
    assert data.n_resolved == cleaned.chains[0].n_resolved


def test_random_crops_until_coverage_and_deterministic():
    full = _crops("2aep", random_coverage=1.0)
    randoms = [i for i, r in full.items() if r.kind == pdb_crop.RANDOM]
    assert randoms
    assert _crops("2aep", random_coverage=1.0).keys() == full.keys()
    other = _crops("2aep", random_coverage=1.0, seed=1)
    centres = lambda crops: [r.data["centre"] for r in crops.values() if r.kind == "random"]  # noqa: E731
    assert centres(other) != centres(full)


def test_cap_and_overlap():
    assert list(_crops("1flr", max_crops=1)) == ["1flr_L00"]
    # nanobody + antigen fit whole into one crop: nothing else is added
    assert list(_crops("3k7u")) == ["3k7u_I00"]


def test_crop_stage_for_pdb_dataset(cfg, manifest):
    cfg.dataset = "pdb"
    cfg.crop.workers = 1
    cfg.ccd_dir.mkdir(parents=True)
    for f in CCD.glob("*.cif"):
        shutil.copy(f, cfg.ccd_dir)
    cleaned = _cleaned("1flr")
    manifest.upsert_entries([_entry("1flr")])
    manifest.put_result("1flr", clean.STAGE, cleaned.to_dict())
    manifest.set_status("1flr", clean.STAGE, DONE)
    target = cif_path(cfg.cif_dir, "1flr")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "1flr_updated.cif.gz", target)

    cfg.http.retries = 0
    assert crop.run(cfg, manifest) == {DONE: 1, "skipped": 0, "failed": 0}
    ids = manifest.crop_ids("1flr")
    assert ids[0] == "1flr_I00" and "1flr_L00" in ids
    message = next(
        m for (m,) in manifest._con.execute("SELECT message FROM stages WHERE stage = 'crop'")
    )
    assert message.startswith(f"{len(ids)} crops: ") and "1 ligand" in message


@pytest.mark.parametrize("pdb_id", ["1keg", "1mrf", "5e08", "1vfb"])
def test_every_crop_fits_and_is_valid(pdb_id):
    for record in _crops(pdb_id).values():
        data = Crop.from_dict(record.data)
        assert 0 < data.n_tokens <= 256 and data.n_cut_bonds == 0
        assert record.crop_id.startswith(f"{pdb_id}_{pdb_crop.PREFIX[record.kind]}")


def test_limits_per_kind_and_tiles():
    assert not any(r.kind == pdb_crop.LIGAND for r in _crops("1flr", max_ligand_crops=0).values())
    tiles = [r for r in _crops("1flr", max_tiles=1).values() if r.kind == pdb_crop.INTERFACE]
    assert [r.data["centre"]["tile"] for r in tiles] == [0]
    crops = _crops("2aep", random_coverage=1.0, max_random_crops=1)
    assert sum(r.kind == pdb_crop.RANDOM for r in crops.values()) == 1
