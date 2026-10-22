import pytest

from conftest import FIXTURES
from fechy_cropy_emy.config import CropConfig
from fechy_cropy_emy.cropping import (
    ChainSelection,
    Crop,
    NoInterface,
    crop_interface,
    expand,
    runs,
)
from fechy_cropy_emy.structure import disulfide_bonds, polymer_chains, read_structure

VFB = FIXTURES / "1vfb_updated.cif.gz"


@pytest.fixture(scope="module")
def chains():
    return polymer_chains(read_structure(VFB))


@pytest.fixture(scope="module")
def bonds():
    return disulfide_bonds(read_structure(VFB))


def _antibody_vs_antigen():
    return [
        ChainSelection("B", "antibody", role="heavy"),
        ChainSelection("A", "antibody", role="light"),
        ChainSelection("C", "antigen", role="antigen"),
    ]


def _positions(crop: Crop, chain: str, shell: bool = False) -> set[int]:
    out = set()
    for c in crop.chains:
        if c.auth_chain == chain:
            for start, end in c.shell_segments if shell else c.segments:
                out.update(range(start, end + 1))
    return out


def test_runs():
    assert runs({7, 1, 2, 3, 8}) == [[1, 3], [7, 8]]
    assert runs([]) == []


def test_expand_fills_short_gaps_only():
    out = expand({1, 2, 3, 8, 9, 10, 30, 31, 32}, 1, 100, max_gap_fill=4, min_fragment_length=1)
    assert out == set(range(1, 11)) | {30, 31, 32}


def test_expand_extends_short_fragments_within_bounds():
    assert expand({50}, 1, 100, max_gap_fill=0, min_fragment_length=3) == {50, 51, 49}
    # at the end of the allowed range the fragment grows the other way
    assert expand({100}, 1, 100, max_gap_fill=0, min_fragment_length=3) == {98, 99, 100}
    assert expand({2}, 2, 3, max_gap_fill=0, min_fragment_length=3) == {2, 3}


def test_expand_fills_gaps_created_by_extension():
    # gap 11..15 (5) is too long to fill, after extending both fragments 12..14 (3) is not
    out = expand({10, 16}, 1, 100, max_gap_fill=3, min_fragment_length=3)
    assert out == set(range(9, 18))
    assert expand({10, 16}, 1, 100, max_gap_fill=2, min_fragment_length=3) == {
        9, 10, 11, 15, 16, 17,
    }  # fmt: skip


def test_crop_respects_budget_and_keeps_interface(chains):
    crop = crop_interface(chains, _antibody_vs_antigen(), CropConfig(crop_size=256))
    # 1VFB has 352 residues, so the budget is used up
    assert crop.n_tokens == 256
    assert crop.n_interface_in_crop == crop.n_interface > 0
    assert crop.n_tokens == sum(len(_positions(crop, c)) for c in "ABC")
    assert {c.role for c in crop.chains} == {"heavy", "light", "antigen"}


def test_large_budget_takes_everything(chains):
    crop = crop_interface(chains, _antibody_vs_antigen(), CropConfig(crop_size=1000))
    assert crop.n_tokens == 107 + 116 + 129
    assert crop.n_fragments == 3
    assert all(not c.shell_segments for c in crop.chains)


def test_small_budget_keeps_the_central_interface(chains):
    crop = crop_interface(chains, _antibody_vs_antigen(), CropConfig(crop_size=30))
    assert crop.n_tokens <= 30
    assert 0 < crop.n_interface_in_crop < crop.n_interface


def test_shell_surrounds_the_crop(chains):
    crop = crop_interface(chains, _antibody_vs_antigen(), CropConfig(crop_size=150))
    for chain in "ABC":
        crop_pos, shell_pos = _positions(crop, chain), _positions(crop, chain, shell=True)
        assert not crop_pos & shell_pos
        assert shell_pos <= set(chains[chain].residues)  # only resolved residues
    assert any(_positions(crop, c, shell=True) for c in "ABC")


def test_selection_ranges_are_respected(chains):
    selections = [
        ChainSelection("B", "antibody", seq_start=90, seq_end=116),
        ChainSelection("C", "antigen", seq_start=1, seq_end=60),
    ]
    crop = crop_interface(chains, selections, CropConfig(crop_size=1000))
    assert _positions(crop, "B") <= set(range(90, 117))
    assert _positions(crop, "C") <= set(range(1, 61))


def test_works_for_any_grouping(chains):
    # e.g. the heavy/light interface, nothing antibody-specific
    selections = [ChainSelection("A", "x"), ChainSelection("B", "y")]
    crop = crop_interface(chains, selections, CropConfig(crop_size=100))
    assert crop.n_tokens <= 100 and crop.n_interface > 0
    assert {c.auth_chain for c in crop.chains} == {"A", "B"}


def test_errors(chains):
    with pytest.raises(ValueError, match="two groups"):
        crop_interface(chains, [ChainSelection("A", "x"), ChainSelection("B", "x")], CropConfig())
    with pytest.raises(NoInterface):
        crop_interface(chains, _antibody_vs_antigen(), CropConfig(interface_cutoff=0.1))


def test_roundtrip(chains):
    crop = crop_interface(chains, _antibody_vs_antigen(), CropConfig())
    assert Crop.from_dict(crop.to_dict()) == crop


def _cut(crop: Crop, bonds, shell: bool = False) -> list:
    def inside(key):
        chain, seq_id = key
        region = _positions(crop, chain)
        if shell:
            region |= _positions(crop, chain, shell=True)
        return seq_id in region

    return [(a, b) for a, b in bonds if inside(a) != inside(b)]


def test_disulfides_are_not_cut(chains, bonds):
    sizes = range(20, 352, 12)
    selections = _antibody_vs_antigen()
    without = [crop_interface(chains, selections, CropConfig(crop_size=n)) for n in sizes]
    # without the bonds some crops cut a disulfide ...
    assert any(_cut(crop, bonds) for crop in without)
    for n in sizes:
        crop = crop_interface(chains, _antibody_vs_antigen(), CropConfig(crop_size=n), bonds)
        # ... with them neither the crop nor crop + shell does, within budget
        assert crop.n_tokens <= n
        assert not _cut(crop, bonds)
        assert not _cut(crop, bonds, shell=True)
        assert crop.n_cut_bonds == 0


def test_partner_outside_the_selection_is_counted(chains, bonds):
    # lysozyme Cys6-Cys127: residue 127 lies outside the selected range
    selections = [
        ChainSelection("B", "antibody"),
        ChainSelection("A", "antibody"),
        ChainSelection("C", "antigen", seq_end=120),
    ]
    crop = crop_interface(chains, selections, CropConfig(crop_size=1000), bonds)
    assert 6 in _positions(crop, "C") and 127 not in _positions(crop, "C")
    assert crop.n_cut_bonds == 1
