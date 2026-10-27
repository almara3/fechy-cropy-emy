import copy
import shutil

import gemmi
import pytest

from conftest import FIXTURES
from fechy_cropy_emy import annotate, query
from fechy_cropy_emy.annotate import HEAVY, LIGHT, Annotation, Rejected
from fechy_cropy_emy.config import AnnotateConfig
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED
from fechy_cropy_emy.numbering import Domain
from fechy_cropy_emy.structure import PolymerChain, read_structure

VFB = FIXTURES / "1vfb_updated.cif.gz"
CFG = AnnotateConfig(anarcii_fallback=False)


@pytest.fixture
def entry(cfg):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    vfb = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}["1vfb"]
    vfb.release_date = "1994-05-31"
    return vfb


def _chains(annotation):
    return {c.role: c for c in annotation.chains}


def test_annotates_1vfb(entry):
    ann = annotate.annotate_entry(entry, VFB, CFG)
    assert ann.instance_id == "pdb_00001vfb-B-A"
    assert ann.release_date == "1994-05-31"
    chains = _chains(ann)
    heavy, light, antigen = chains[HEAVY], chains[LIGHT], chains["antigen"]
    assert (heavy.auth_chain, light.auth_chain, antigen.auth_chain) == ("B", "A", "C")
    # whole chains are kept, the variable domain is recorded separately
    assert (heavy.seq_start, heavy.seq_end) == (1, 116)
    assert heavy.v_domain[0] == 1
    assert set(heavy.cdrs) == {"H1", "H2", "H3"} and set(light.cdrs) == {"L1", "L2", "L3"}
    assert antigen.interface and heavy.interface and light.interface
    assert antigen.cdr_contacts >= 4 and antigen.cdr_fraction >= 0.25
    assert not antigen.is_antibody
    assert ann.score > 0


def test_cdrs_are_located_at_the_right_positions(entry):
    ann = annotate.annotate_entry(entry, VFB, CFG)
    heavy = _chains(ann)[HEAVY]
    sequence = "QVQLQESGPGLVAPSQSLSITCTVSGFSLTGYGVNWVRQPPGKGLEWLGMIWGDGNTDYNSALKSRLSISKDNSKSQVFLKMNSLHTDDTARYYCARERDYRLDYWGQGTTLTVSS"  # noqa: E501
    start, end = heavy.cdrs["H3"]
    assert sequence[start - 1 : end] == "ARERDYRLDY"  # noqa: E203


def test_short_cdr_is_searched_after_the_previous_one():
    #            CDR1 "YAS" also occurs before it, CDR2 "YAS" must be found after CDR1
    sequence = "YASAAAGGGCCCYASDDD"
    start, end, cdrs = annotate._locate_domain(sequence, sequence, ["GGG", "YAS", "DDD"])
    assert cdrs == {"1": (6, 8), "2": (12, 14), "3": (15, 17)}


def test_unusable_antigen_chains_are_dropped(entry):
    entry.instances[0].antigen_chains = ["C", "D", "Z", "A"]
    ann = annotate.annotate_entry(entry, VFB, CFG)
    assert ann.dropped_antigens == {
        "D": "non-polymer",
        "Z": "not found (non-protein ligand?)",
        "A": "part of the antibody",
    }
    assert [c.auth_chain for c in ann.chains if c.role == "antigen"] == ["C"]


@pytest.mark.parametrize(
    "setting",
    [
        {"min_cdr_fraction": 1.01},
        {"min_cdr_residues": 1000},
        {"min_antigen_residues": 1000},
        {"contact_cutoff": 0.1},
    ],
)
def test_entry_without_usable_antigen_is_rejected(entry, setting):
    with pytest.raises(Rejected, match="no usable antigen "):
        annotate.annotate_entry(entry, VFB, AnnotateConfig(anarcii_fallback=False, **setting))


def test_antigen_that_is_an_antibody_is_flagged(entry):
    entry.antibody_chains = ["A", "B", "C"]
    antigen = _chains(annotate.annotate_entry(entry, VFB, CFG))["antigen"]
    assert antigen.is_antibody


def test_best_copy_is_chosen(entry):
    broken = copy.deepcopy(entry.instances[0])
    broken.instance_id = "pdb_00001vfb-X-Y"
    broken.heavy_chain = "X"
    worse = copy.deepcopy(entry.instances[0])
    worse.instance_id = "pdb_00001vfb-B-A-copy"
    worse.light_chain = None  # smaller interface -> lower score
    entry.instances = [broken, worse, entry.instances[0]]

    ann = annotate.annotate_entry(entry, VFB, CFG)
    assert ann.instance_id == "pdb_00001vfb-B-A"
    assert ann.rejected_instances == {
        "pdb_00001vfb-X-Y": "heavy chain X not found",
        "pdb_00001vfb-B-A-copy": "lower score",
    }


class FakeNumberer:
    """Numbers every sequence as one heavy domain covering residues 0..115."""

    def __init__(self):
        self.calls = 0

    def __call__(self, sequences):
        self.calls += 1
        return [[Domain("H", 0, 115, list(range(1, 117)))] for _ in sequences]


def test_numbering_fallback(entry):
    entry.instances[0].vh_seq = "NOT-IN-THE-STRUCTURE"
    with pytest.raises(Rejected, match="heavy variable domain not found"):
        annotate.annotate_entry(entry, VFB, CFG)

    numberer = FakeNumberer()
    heavy = _chains(annotate.annotate_entry(entry, VFB, CFG, numberer))[HEAVY]
    assert numberer.calls == 1
    assert heavy.v_domain == [1, 116]
    # IMGT CDR1 = 27..38 -> residues 27..38 with the identity numbering above
    assert heavy.cdrs["H1"] == [27, 38]


def test_scfv_segments_map_to_domains_of_one_chain():
    vh, linker, vl = "EVQLVESGG" + "A" * 100, "GGGGS" * 3, "DIQMTQSPS" + "C" * 95
    chain = PolymerChain("N", "N", "1", None, vh + linker + vl)
    chains = {"N": chain}
    heavy = annotate._antibody_chain(HEAVY, "N1", vh, [], chains, None)
    light = annotate._antibody_chain(LIGHT, "N2", vl, [], chains, None)
    assert heavy.auth_chain == light.auth_chain == "N"
    assert (heavy.seq_start, heavy.seq_end) == (1, len(vh))
    start = len(vh) + len(linker) + 1
    assert (light.seq_start, light.seq_end) == (start, start + len(vl) - 1)


def test_annotation_roundtrip(entry):
    ann = annotate.annotate_entry(entry, VFB, CFG)
    assert Annotation.from_dict(ann.to_dict()) == ann


def test_run(cfg, manifest, entry):
    cfg.annotate = AnnotateConfig(anarcii_fallback=False, workers=1)
    missing = copy.deepcopy(entry)
    missing.pdb_id = "9zzz"
    no_antigen = copy.deepcopy(entry)
    no_antigen.pdb_id = "8zzz"
    no_antigen.instances[0].antigen_chains = ["Z"]
    manifest.upsert_entries([entry, missing, no_antigen])
    for pdb_id in ("1vfb", "9zzz", "8zzz"):
        manifest.set_status(pdb_id, "query", DONE)
        manifest.set_status(pdb_id, "fetch", DONE)
    for pdb_id in ("1vfb", "8zzz"):
        path = cif_path(cfg.cif_dir, pdb_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(VFB, path)

    counts = annotate.run(cfg, manifest)
    assert counts == {DONE: 1, SKIPPED: 1, FAILED: 1}
    assert manifest.get_status("9zzz", annotate.STAGE) == FAILED
    assert manifest.get_status("8zzz", annotate.STAGE) == SKIPPED
    result = Annotation.from_dict(manifest.get_result("1vfb", annotate.STAGE))
    assert result.instance_id == "pdb_00001vfb-B-A"


@pytest.mark.anarcii
def test_anarcii_finds_both_domains_of_an_scfv():
    from fechy_cropy_emy.numbering import AnarciiNumberer

    vh = "QVQLQESGPGLVAPSQSLSITCTVSGFSLTGYGVNWVRQPPGKGLEWLGMIWGDGNTDYNSALKSRLSISKDNSKSQVFLKMNSLHTDDTARYYCARERDYRLDYWGQGTTLTVSS"  # noqa: E501
    vl = "DIVLTQSPASLSASVGETVTITCRASGNIHNYLAWYQQKQGKSPQLLVYYTTTLADGVPSRFSGSGSGTQYSLKINSLQPEDFGSYYCQHFWSTPRTFGGGTKLEIK"  # noqa: E501
    domains = AnarciiNumberer(cpu=True)([vh + "GGGGS" * 3 + vl])[0]
    assert [d.chain_type for d in domains] == ["H", "K"]
    assert domains[0].start == 0 and domains[1].start >= len(vh)
    assert "3" in domains[0].cdr_ranges()


@pytest.mark.parametrize(
    "setting, reason",
    [
        ({"min_cdr_residues": 1000}, "too few CDR contacts"),
        ({"min_cdr_fraction": 1.01}, "interface not CDR-mediated"),
    ],
)
def test_cdr_rule_reasons(entry, setting, reason):
    with pytest.raises(Rejected, match=f"C: {reason} \\(\\d+ of \\d+ contacting"):
        annotate.annotate_entry(entry, VFB, AnnotateConfig(anarcii_fallback=False, **setting))


def _fixture_entry(cfg, pdb_id):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    return {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}[pdb_id]


def test_hapten_is_found_by_contact(cfg):
    entry = _fixture_entry(cfg, "1flr")
    ann = annotate.annotate_entry(entry, FIXTURES / "1flr_updated.cif.gz", CFG)
    # SAbDab2 names the hapten "A", which is the label id of a protein chain
    assert ann.dropped_antigens == {"A": "not found (non-protein ligand?)"}
    (fluorescein,) = ann.ligands
    assert fluorescein.residues == [["C", "600", "FLU"]]
    assert fluorescein.n_heavy == 25 and fluorescein.cdr_contacts >= 1
    assert [c.role for c in ann.chains] == [HEAVY, LIGHT]


def test_free_glycan_antigen_is_one_group(cfg):
    entry = _fixture_entry(cfg, "1s3k")
    (lewis_y,) = annotate.annotate_entry(entry, FIXTURES / "1s3k_updated.cif.gz", CFG).ligands
    assert [r[2] for r in lewis_y.residues] == ["NDG", "GAL", "FUC", "FUC"]


def test_dna_antigen_chain(cfg):
    entry = _fixture_entry(cfg, "1keg")
    ann = annotate.annotate_entry(entry, FIXTURES / "1keg_updated.cif.gz", CFG)
    antigen = _chains(ann)["antigen"]
    assert antigen.auth_chain == "A" and antigen.n_resolved == 4
    assert not ann.ligands  # the nickel ion is not an antigen


def test_polymer_type_must_match_sabdab_types(cfg):
    entry = _fixture_entry(cfg, "1keg")
    entry.instances[0].antigen_types = ["PROTEIN"]
    with pytest.raises(Rejected, match="nucleic acid, SAbDab2 lists no DNA/RNA"):
        annotate.annotate_entry(entry, FIXTURES / "1keg_updated.cif.gz", CFG)


def test_ligands_need_a_ligand_type(cfg):
    entry = _fixture_entry(cfg, "1flr")
    entry.instances[0].antigen_types = ["PROTEIN"]
    with pytest.raises(Rejected, match="no usable antigen"):
        annotate.annotate_entry(entry, FIXTURES / "1flr_updated.cif.gz", CFG)


def test_chains_removed_by_openfold3_are_reported(entry, tmp_path):
    st = read_structure(VFB)
    for residue in next(ch for ch in st[0] if ch.name == "C"):
        if residue.label_seq is not None and residue.label_seq > 60:
            for atom in residue:
                atom.pos = gemmi.Position(atom.pos.x + 20, atom.pos.y, atom.pos.z)
    path = tmp_path / "1vfb.cif"
    st.make_mmcif_document().write_file(str(path))
    with pytest.raises(Rejected) as exc:
        annotate.annotate_entry(entry, path, CFG)
    assert "C: removed by openfold3 cleanup: CA gap of 23 A after residue 60" in str(exc.value)
