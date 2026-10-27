import gemmi

from conftest import FIXTURES
from fechy_cropy_emy.structure import (
    CRYSTALLIZATION_AIDS,
    STANDARD_RESIDUES,
    clashing_ligands,
    disulfide_bonds,
    ligand_groups,
    ligand_residues,
    nonpolymer_asym_ids,
    one_letter,
    polymer_chains,
    removed_polymer_chains,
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


def test_ligands_exclude_waters_and_crystallization_aids():
    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    names = {lig.name for lig in ligand_residues(st, CRYSTALLIZATION_AIDS).values()}
    assert "SO4" not in names and "HOH" not in names
    assert {"NAG", "MAN", "BMA", "CA", "GLC"} <= names
    assert "SO4" in {lig.name for lig in ligand_residues(st).values()}


def test_glycan_trees_hang_on_their_asparagine():
    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    groups = ligand_groups(st, ligand_residues(st, CRYSTALLIZATION_AIDS))
    tree = next(g for g in groups if len(g.residues) == 7)
    assert tree.attached_to == [("A", 126)]
    root = ("ligand", "D", "1")
    assert tree.parents[root] == ("A", 126)
    # every other sugar hangs on another sugar of the tree
    assert all(tree.parents[k][0] == "ligand" for k in tree.residues if k != root)
    single = [g for g in groups if g.attached_to and len(g.residues) == 1]
    assert len(single) == 4  # four NAGs directly on asparagines


def test_free_ligand_groups():
    st = read_structure(FIXTURES / "1s3k_updated.cif.gz")
    groups = ligand_groups(st, ligand_residues(st, CRYSTALLIZATION_AIDS))
    (lewis_y,) = [g for g in groups if len(g.residues) > 1]
    assert not lewis_y.attached_to and not lewis_y.parents
    assert len(lewis_y.residues) == 4


def test_ions_and_modified_polymer_residues():
    st = read_structure(FIXTURES / "1keg_updated.cif.gz")
    (nickel,) = ligand_residues(st).values()
    assert nickel.name == "NI" and nickel.is_ion
    dna = polymer_chains(st)["A"]
    assert dna.is_nucleic_acid and dna.residue_names[1] == "64T"
    assert "64T" not in STANDARD_RESIDUES


def test_bonds_are_found_without_connection_records():
    for name, n_disulfides in (("1vfb", 6), ("2aep", 11)):
        st = read_structure(FIXTURES / f"{name}_updated.cif.gz")
        recorded = disulfide_bonds(st)
        st.connections.clear()
        assert disulfide_bonds(st) == recorded and len(recorded) == n_disulfides

    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS)
    attached = {g.residues[0]: g.attached_to for g in ligand_groups(st, ligands) if g.attached_to}
    st.connections.clear()
    groups = ligand_groups(st, ligands)
    assert {g.residues[0]: g.attached_to for g in groups if g.attached_to} == attached
    tree = next(g for g in groups if len(g.residues) == 7)  # glycan tree still connected
    assert tree.parents[("ligand", "D", "1")] == ("A", 126)


def test_ions_are_not_linked_geometrically():
    # Ni in 1KEG is coordinated at ~2 A by the light chain but not covalently bound
    st = read_structure(FIXTURES / "1keg_updated.cif.gz")
    st.connections.clear()
    (nickel,) = ligand_groups(st, ligand_residues(st))
    assert not nickel.attached_to


def test_ligands_removed_by_openfold3_are_left_out():
    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    # no clashes in a deposited structure, glycans bonded to asparagines included
    assert not clashing_ligands(st, CRYSTALLIZATION_AIDS)

    # a copy of an ion on top of the original: tie, the later one goes
    chain, ion = next((ch, r) for ch in st[0] for r in ch if r.name == "CA")
    original = ("ligand", ion.subchain, str(ion.seqid))
    copy = ion.clone()
    copy.subchain, copy.seqid = "ZZ", gemmi.SeqId(999, " ")
    chain.add_residue(copy)
    assert clashing_ligands(st, CRYSTALLIZATION_AIDS) == {"ZZ"}
    keys = ligand_residues(st, CRYSTALLIZATION_AIDS)
    assert original in keys and ("ligand", "ZZ", "999") not in keys

    # the CCD defines no atoms for unknown ligands
    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    ion = next(r for ch in st[0] for r in ch if r.name == "CA")
    key = ("ligand", ion.subchain, str(ion.seqid))
    assert key in ligand_residues(st, CRYSTALLIZATION_AIDS)
    ion.name = "UNX"
    assert key not in ligand_residues(st, CRYSTALLIZATION_AIDS)


def _shift_after(chain, label_seq):
    for residue in chain:
        if residue.label_seq is not None and residue.label_seq > label_seq:
            for atom in residue:
                atom.pos = gemmi.Position(atom.pos.x + 20, atom.pos.y, atom.pos.z)


def test_chains_removed_by_openfold3_are_left_out():
    st = read_structure(VFB)
    assert not removed_polymer_chains(st)
    # a deposited sequence without the disordered loop: consecutive CAs far apart
    _shift_after(next(ch for ch in st[0] if ch.name == "C"), 60)
    assert removed_polymer_chains(st) == {"C": "CA gap of 23 A after residue 60"}
    assert sorted(polymer_chains(st)) == ["A", "B"]

    st = read_structure(VFB)
    for residue in next(ch for ch in st[0] if ch.name == "C").get_polymer():
        residue.name = "UNK"
    assert removed_polymer_chains(st) == {"C": "only unknown (UNK) residues"}

    # ligands go together with their chain
    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    assert ("ligand", "D", "1") in ligand_residues(st, CRYSTALLIZATION_AIDS)
    _shift_after(next(ch for ch in st[0] if ch.name == "A"), 300)
    assert "A" in removed_polymer_chains(st)
    keys = ligand_residues(st, CRYSTALLIZATION_AIDS)
    assert ("ligand", "D", "1") not in keys and ("ligand", "D", "2") not in keys  # Asn126 tree
