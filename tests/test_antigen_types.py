"""End-to-end (annotate -> crop -> minimise) on one real entry per antigen type."""

import pytest

from conftest import FIXTURES
from fechy_cropy_emy import annotate, crop, minimise, query
from fechy_cropy_emy.annotate import ANTIGEN, HEAVY, LIGHT
from fechy_cropy_emy.config import AnnotateConfig, CropConfig, MinimiseConfig
from fechy_cropy_emy.structure import polymer_chains, read_structure

CROP = CropConfig(crop_size=80, shell_cutoff=6.0)
MINIMISE = MinimiseConfig(platform="CPU")


def _run(cfg, pdb_id):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    entry = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}[pdb_id]
    path = FIXTURES / f"{pdb_id}_updated.cif.gz"
    ann = annotate.annotate_entry(entry, path, AnnotateConfig(anarcii_fallback=False))
    result = crop.crop_entry(ann, path, entry.method, CROP)
    _, res = minimise.minimise_entry(path, result, entry.method, CROP, MINIMISE, FIXTURES / "ccd")
    return entry, path, ann, result, res


def _by_role(ann):
    out = {}
    for c in ann.chains:
        out.setdefault(c.role, []).append(c)
    return out


@pytest.mark.parametrize("pdb_id", ["1vfb", "1ktr", "5e08", "1mrf", "3k7u", "5dfw", "7ws7"])
def test_pipeline_runs(cfg, pdb_id):
    entry, _, ann, result, res = _run(cfg, pdb_id)
    assert result.n_tokens <= CROP.crop_size and result.n_cut_bonds == 0
    assert res.energy_final < res.energy_initial
    assert res.clashes_final <= res.clashes_initial
    assert not res.frozen_steric_only
    assert 0 < res.rmsd_crop < 0.5


def test_peptide_antigen_with_single_chain_antibody(cfg):
    # 1KTR: VL-linker-VH in chain L, peptide antigen
    _, path, ann, _, _ = _run(cfg, "1ktr")
    roles = _by_role(ann)
    (heavy,), (light,), (peptide,) = roles[HEAVY], roles[LIGHT], roles[ANTIGEN]
    assert heavy.auth_chain == light.auth_chain == "L"
    assert light.seq_end < heavy.seq_start  # VL comes first in this construct
    # 6-residue peptide of which 4 are resolved
    assert peptide.auth_chain == "P" and peptide.seq_end == 6 and peptide.n_resolved == 4
    assert polymer_chains(read_structure(path))["P"].is_protein


def test_scfv_domains_do_not_overlap(cfg):
    # 5DFW: VH-linker-VL in chain H; the linker belongs to neither domain
    _, _, ann, result, _ = _run(cfg, "5dfw")
    roles = _by_role(ann)
    (heavy,), (light,) = roles[HEAVY], roles[LIGHT]
    assert heavy.auth_chain == light.auth_chain == "H"
    assert heavy.seq_end < light.seq_start - 1
    linker = set(range(heavy.seq_end + 1, light.seq_start))
    cropped = {
        p
        for c in result.chains
        if c.auth_chain == "H"
        for start, end in c.segments
        for p in range(start, end + 1)
    }
    assert not cropped & linker


def test_rna_antigen(cfg):
    _, path, ann, result, _ = _run(cfg, "5e08")
    (rna,) = _by_role(ann)[ANTIGEN]
    assert polymer_chains(read_structure(path))[rna.auth_chain].is_nucleic_acid
    assert any(c.auth_chain == rna.auth_chain for c in result.chains)


def test_nucleotide_antigen_is_a_ligand(cfg):
    _, _, ann, result, res = _run(cfg, "1mrf")
    assert ANTIGEN not in _by_role(ann)  # no antigen chain, the antigen is a ligand
    (nucleoside,) = ann.ligands
    assert [r[2] for r in nucleoside.residues] == ["DI"]
    assert any(lig.name == "DI" and not lig.shell for lig in result.ligands)
    assert any(label.startswith("DI ") for label in res.frozen_parametrised)


def test_nanobody(cfg):
    entry, _, ann, _, _ = _run(cfg, "3k7u")
    roles = _by_role(ann)
    assert entry.instances[0].antibody_type == "SD-H"
    assert len(roles[HEAVY]) == 1 and LIGHT not in roles
    assert set(roles[HEAVY][0].cdrs) == {"H1", "H2", "H3"}


def test_cryo_em_uses_fixed_restraints(cfg):
    entry, _, _, _, res = _run(cfg, "7ws7")
    assert entry.method == "ELECTRON_MICROSCOPY"
    assert res.restraint_mode == "fixed"
