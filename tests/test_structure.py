from conftest import FIXTURES
from fechy_cropy_emy.structure import (
    disulfide_bonds,
    nonpolymer_asym_ids,
    one_letter,
    polymer_chains,
    read_structure,
)

VFB = FIXTURES / "1vfb_updated.cif.gz"


def test_one_letter_maps_modified_and_unknown_residues():
    assert one_letter(["ALA", "MSE", "SEP", "UNK", "XYZ"]) == "AMSXX"
    # microheterogeneity: first alternative wins
    assert one_letter(["SER,ALA"]) == "S"


def test_polymer_chains_of_1vfb():
    chains = polymer_chains(read_structure(VFB))
    assert sorted(chains) == ["A", "B", "C"]
    lysozyme = chains["C"]
    assert lysozyme.is_protein and lysozyme.label_asym == "C"
    assert lysozyme.sequence.startswith("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQ")
    assert len(lysozyme.sequence) == 129
    assert min(lysozyme.residues) >= 1 and max(lysozyme.residues) <= 129


def test_heavy_atoms_respect_range_and_skip_hydrogens():
    chain = polymer_chains(read_structure(VFB))["C"]
    coords, owners = chain.heavy_atoms(10, 20)
    assert coords.shape == (len(owners), 3)
    assert set(owners) <= set(range(10, 21)) and owners


def test_waters_are_not_polymer_chains():
    st = read_structure(VFB)
    assert nonpolymer_asym_ids(st) == {"D", "E", "F"}


def test_disulfide_bonds_of_1vfb():
    bonds = disulfide_bonds(read_structure(VFB))
    assert (("A", 23), ("A", 88)) in bonds  # light chain V domain
    assert (("B", 22), ("B", 95)) in bonds  # heavy chain V domain
    assert len([b for b in bonds if b[0][0] == "C"]) == 4  # lysozyme
