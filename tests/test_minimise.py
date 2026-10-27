import copy
import gzip
import shutil

import gemmi
import numpy as np
import pytest

from conftest import FIXTURES
from fechy_cropy_emy import annotate, crop, minimise, query
from fechy_cropy_emy.config import AnnotateConfig, CropConfig, MinimiseConfig
from fechy_cropy_emy.cropping import Crop
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE
from fechy_cropy_emy.structure import polymer_chains, read_structure

CCD = FIXTURES / "ccd"
SMALL = CropConfig(crop_size=60, shell_cutoff=6.0)
CPU = MinimiseConfig(platform="CPU")


def _crop(cfg, pdb_id, crop_cfg=SMALL):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    entry = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}[pdb_id]
    path = FIXTURES / f"{pdb_id}_updated.cif.gz"
    annotation = annotate.annotate_entry(entry, path, AnnotateConfig(anarcii_fallback=False))
    return entry, path, crop.crop_entry(annotation, path, entry.method, crop_cfg)


@pytest.fixture(scope="module")
def light_chain():
    return polymer_chains(read_structure(FIXTURES / "1vfb_updated.cif.gz"))["A"]


def test_place_inverts_dihedral():
    a, b, c = np.array([0.0, 1, 0]), np.array([0.0, 0, 0]), np.array([1.0, 0, 0])
    for torsion in (-120.0, 0.0, 60.0, 180.0):
        d = minimise.place(a, b, c, 1.5, 110.0, torsion)
        assert np.linalg.norm(d - c) == pytest.approx(1.5)
        assert minimise.dihedral(a, b, c, d) % 360 == pytest.approx(torsion % 360, abs=1e-6)


def test_caps_copy_resolved_neighbours(light_chain):
    previous, first, nxt = (light_chain.residues[i] for i in (9, 10, 11))
    ace, ideal = minimise.ace_cap(first, previous)
    assert not ideal
    assert np.allclose(ace["CH3"], minimise._xyz(previous, "CA"))
    nme, ideal = minimise.nme_cap(first, nxt)
    assert not ideal
    assert np.allclose(nme["N"], minimise._xyz(nxt, "N"))


def test_ideal_caps_have_peptide_geometry(light_chain):
    first, nxt = light_chain.residues[10], light_chain.residues[11]
    ace, ideal = minimise.ace_cap(first, None)
    assert ideal
    assert np.linalg.norm(ace["C"] - minimise._xyz(first, "N")) == pytest.approx(1.33)
    nme, ideal = minimise.nme_cap(first, None)
    assert ideal
    # the ideal NME nitrogen lies in the peptide plane, close to the real next N
    assert np.linalg.norm(nme["N"] - minimise._xyz(nxt, "N")) < 0.3


def test_region_fills_small_gaps_so_caps_do_not_overlap(cfg):
    entry, path, result = _crop(cfg, "1vfb")
    st = read_structure(path)
    st.remove_alternative_conformations()
    region, _ = minimise._region(st, result, entry.method)
    caps = [
        xyz
        for f in region.fragments
        for cap in (f.ace, f.nme)
        if cap is not None
        for xyz in cap.values()
    ]
    distances = np.linalg.norm(np.array(caps)[:, None] - np.array(caps)[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 1.0
    for frag in region.fragments:
        assert frag.positions == list(range(frag.positions[0], frag.positions[-1] + 1))


def test_caps_around_a_frozen_residue_do_not_coincide(cfg):
    entry, path, result = _crop(cfg, "1vfb")
    st = read_structure(path)
    st.remove_alternative_conformations()
    segment = result.chains[0]
    p = (segment.segments[0][0] + segment.segments[0][1]) // 2
    # a modified residue in the middle of the crop splits it into two capped fragments
    entity = st.get_entity_of(st[0][segment.auth_chain].get_polymer())
    sequence = list(entity.full_sequence)
    sequence[p - 1] = "CIR"
    entity.full_sequence = sequence
    region, _ = minimise._region(st, result, entry.method)
    assert (segment.auth_chain, p) in region.frozen
    (nme,) = [f.nme for f in region.fragments if f.nme_source == (segment.auth_chain, p)]
    (ace,) = [f.ace for f in region.fragments if f.ace_source == (segment.auth_chain, p)]
    assert np.linalg.norm(nme["CH3"] - ace["CH3"]) == pytest.approx(minimise.CAP_NUDGE)


def test_minimise_unknown_residue(cfg, tmp_path):
    entry, path, result = _crop(cfg, "1vfb")
    st = read_structure(path)
    segment = result.chains[0]
    p = (segment.segments[0][0] + segment.segments[0][1]) // 2
    polymer = st[0][segment.auth_chain].get_polymer()
    entity = st.get_entity_of(polymer)
    sequence = list(entity.full_sequence)
    sequence[p - 1] = "UNK"
    entity.full_sequence = sequence
    (unk,) = [r for r in polymer if r.label_seq == p]
    unk.name = "UNK"
    ca = unk.find_atom("CA", "*").pos
    side_chain = {
        a.name: a.pos for a in unk if a.name not in minimise.UNK_ATOMS and not a.is_hydrogen()
    }
    unk_path = tmp_path / "1vfb_unk.cif"
    st.make_mmcif_document().write_file(str(unk_path))

    st, res = minimise.minimise_entry(unk_path, result, entry.method, SMALL, CPU, CCD)
    assert res.energy_final < res.energy_initial
    (unk,) = [r for ch in st[0] if ch.name == segment.auth_chain for r in ch if r.label_seq == p]
    assert unk.name == "UNK"
    # the poly-Ala atoms are minimised, any further side-chain atoms keep their coordinates
    assert unk.find_atom("CA", "*").pos.dist(ca) > 1e-6
    assert all(unk.find_atom(n, "*").pos.dist(pos) < 1e-6 for n, pos in side_chain.items())


def test_minimise_protein(cfg):
    entry, path, result = _crop(cfg, "1vfb")
    st, res = minimise.minimise_entry(path, result, entry.method, SMALL, CPU, CCD)
    assert res.energy_final < res.energy_initial
    assert 0 < res.rmsd_crop < 0.5
    assert res.n_caps > 0
    # only original heavy atoms are written: no hydrogens, no caps
    names = {r.name for ch in st[0] for r in ch}
    assert not names & {"ACE", "NME"}
    assert not any(a.is_hydrogen() for ch in st[0] for r in ch for a in r)


def test_minimise_with_hapten(cfg):
    entry, path, result = _crop(cfg, "1flr")
    st, res = minimise.minimise_entry(path, result, entry.method, SMALL, CPU, CCD)
    assert res.frozen_parametrised == ["FLU C:600"] and not res.frozen_steric_only
    # the frozen hapten keeps its coordinates
    original = {
        a.name: a.pos for ch in read_structure(path)[0] for r in ch if r.name == "FLU" for a in r
    }
    (flu,) = [r for ch in st[0] for r in ch if r.name == "FLU"]
    assert all(a.pos.dist(original[a.name]) < 1e-6 for a in flu)


def test_missing_ccd_falls_back_to_sterics(cfg, tmp_path):
    entry, path, result = _crop(cfg, "1flr")
    _, res = minimise.minimise_entry(path, result, entry.method, SMALL, CPU, tmp_path)
    assert list(res.frozen_steric_only) == ["FLU C:600"]
    assert "no CCD definition" in res.frozen_steric_only["FLU C:600"]
    assert res.energy_final < res.energy_initial


def test_unparametrised_molecule_fails_before_create_system():
    # OpenFF has no bond term for carbon monoxide; the error must reach the steric fallback
    cmo = gemmi.Residue()
    cmo.name = "CMO"
    for name, element, x in (("C", "C", 0.0), ("O", "O", 1.13)):
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = name, gemmi.Element(element), gemmi.Position(x, 0, 0)
        cmo.add_atom(atom)
    with pytest.raises(Exception, match="BondHandler"):
        minimise._frozen_molecule("CMO", cmo, CCD, CPU)


def test_peptide_bond_across_unresolved_residues_joins_fragments(light_chain):
    assert minimise._peptide_bonded(light_chain, 10, 11)
    assert not minimise._peptide_bonded(light_chain, 10, 12)
    # renumber residue 11 as if residues were missing in the deposited sequence
    chain = copy.copy(light_chain)
    chain.residues = dict(light_chain.residues)
    chain.residues[15] = chain.residues.pop(11)
    assert minimise._peptide_bonded(chain, 10, 15)


def test_run(cfg, manifest):
    cfg.minimise = MinimiseConfig(platform="CPU", workers=1)
    entry, path, result = _crop(cfg, "1vfb")
    manifest.upsert_entries([entry])
    manifest.put_result("1vfb", crop.STAGE, result.to_dict())
    manifest.set_status("1vfb", crop.STAGE, DONE)
    target = cif_path(cfg.cif_dir, "1vfb")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, target)

    counts = minimise.run(cfg, manifest, client=None)
    assert counts == {DONE: 1, "failed": 0}
    out = minimise.output_path(cfg.minimised_dir, "1vfb")
    with gzip.open(out, "rt") as fh:
        assert fh.read().startswith("data_")
    assert manifest.get_result("1vfb", minimise.STAGE)["rmsd_crop"] > 0
    assert Crop.from_dict(manifest.get_result("1vfb", crop.STAGE)) == result


def test_bfactor_restraint_matches_thermal_spread():
    cfg = MinimiseConfig(bfactor_scale=1.0)
    # B = 20 A^2 at 300 K: U = 0.253 A^2 per axis, k = kT / U = 2.36 kcal/mol/A^2
    assert minimise.bfactor_restraint(20.0, cfg) == pytest.approx(2.35, abs=0.02)
    assert minimise.bfactor_restraint(10.0, cfg) == pytest.approx(
        2 * minimise.bfactor_restraint(20.0, cfg)
    )
    # clamped to [restraint_min, restraint_max]
    assert minimise.bfactor_restraint(0.5, cfg) == cfg.restraint_max
    assert minimise.bfactor_restraint(500.0, cfg) == cfg.restraint_min
    # the default scale 2 doubles it
    assert minimise.bfactor_restraint(20.0, MinimiseConfig()) == pytest.approx(
        2 * minimise.bfactor_restraint(20.0, cfg)
    )


def test_uninformative_bfactors():
    assert minimise.bfactors_informative([10.0, 25.0, 40.0])
    assert not minimise.bfactors_informative([20.0, 20.0, 20.0])  # all equal
    assert not minimise.bfactors_informative([0.0, 10.0, 30.0])  # not positive
    assert not minimise.bfactors_informative([])


def test_restraint_mode_and_fallbacks(cfg):
    entry, path, result = _crop(cfg, "1vfb")
    _, res = minimise.minimise_entry(path, result, "XRAY", SMALL, CPU, CCD)
    assert res.restraint_mode == "bfactor"
    _, res = minimise.minimise_entry(path, result, "ELECTRON_MICROSCOPY", SMALL, CPU, CCD)
    assert res.restraint_mode == "fixed"
    fixed = MinimiseConfig(platform="CPU", restraint_mode="fixed")
    _, res = minimise.minimise_entry(path, result, "XRAY", SMALL, fixed, CCD)
    assert res.restraint_mode == "fixed"


def test_clash_count():
    st = read_structure(FIXTURES / "1vfb_updated.cif.gz")
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    crop_keys = {(ch.name, r.label_seq) for ch in st[0] for r in ch if r.label_seq}
    from fechy_cropy_emy.structure import disulfide_bonds

    # the deposited structure has no clashes once disulfide partners are excluded
    assert minimise.count_clashes(st, crop_keys, disulfide_bonds(st)) == 0
    assert minimise.count_clashes(st, crop_keys, []) > 0  # Cb-Sg across disulfides
    # pushing a side chain onto its neighbour creates clashes
    residue = st[0]["C"][10]
    other = st[0]["C"][40]
    shift = other["CA"][0].pos - residue["CA"][0].pos
    for atom in residue:
        atom.pos = atom.pos + shift
    assert minimise.count_clashes(st, crop_keys, disulfide_bonds(st)) > 0


def test_filled_gaps_reduce_caps(cfg):
    entry, path, result = _crop(cfg, "1vfb", CropConfig(crop_size=60, max_gap_fill=0))
    st = read_structure(path)
    st.remove_alternative_conformations()

    def caps(max_filled_gap):
        region, _ = minimise._region(st, result, entry.method, max_filled_gap)
        n_caps = sum((f.ace is not None) + (f.nme is not None) for f in region.fragments)
        return len(region.fragments), n_caps

    (frag_none, caps_none), (frag_some, caps_some) = caps(0), caps(30)
    assert frag_some < frag_none and caps_some < caps_none
