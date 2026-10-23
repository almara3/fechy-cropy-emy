from conftest import FIXTURES
from fechy_cropy_emy.structure import (
    CRYSTALLIZATION_AIDS,
    ligand_groups,
    ligand_residues,
    polymer_chains,
    read_structure,
)
from fechy_cropy_emy.tokenisation import (
    TokenTable,
    atomizing_links,
    required_components,
    unit_tokens,
)

CCD = FIXTURES / "ccd"


def _table(pdb_id):
    st = read_structure(FIXTURES / f"{pdb_id}_updated.cif.gz")
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS)
    groups = ligand_groups(st, ligands)
    links = atomizing_links(st, groups)
    return st, ligands, links, unit_tokens(polymer_chains(st), ligands, groups, links, CCD)


def test_glycosylated_asparagine_is_per_atom_only_with_its_glycan():
    _, _, links, table = _table("2aep")
    asn, nag = ("A", 126), ("ligand", "D", "1")
    assert links[asn] == {nag}
    assert table.conditional[asn] == (8, frozenset({nag}))  # ASN without OXT
    assert table.cost(asn, present={asn, nag}) == 8
    assert table.cost(asn, present={asn}) == 1


def test_attached_glycans_count_observed_atoms_free_sugars_ccd_atoms():
    st, ligands, _, table = _table("2aep")
    nag = ("ligand", "D", "1")
    assert table.fixed[nag] == ligands[nag].n_heavy == 14
    # free mannose lacks its O1 in the deposited structure; OpenFold3 adds it
    man = ("ligand", "M", "217H")
    assert ligands[man].n_heavy == 11 and table.fixed[man] == 12
    ion = ("ligand", "J", "601")
    assert table.fixed[ion] == 1


def test_modified_nucleotide_and_its_non_backbone_neighbour():
    _, _, links, table = _table("1keg")
    # 64T (position 2) is bonded C6-C4 to DT3 besides the phosphodiester bond
    assert links[("A", 3)] == {("A", 2)}
    assert table.fixed[("A", 2)] > 20  # modified: CCD heavy atoms without OP3
    assert table.conditional[("A", 3)] == (20, frozenset({("A", 2)}))  # DT without OP3


def test_disulfides_do_not_make_residues_per_atom():
    _, _, links, table = _table("1vfb")
    assert links == {} and table.conditional == {} and table.fixed == {}


def test_required_components():
    st = read_structure(FIXTURES / "2aep_updated.cif.gz")
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS)
    links = atomizing_links(st, ligand_groups(st, ligands))
    names = required_components(polymer_chains(st), ligands, links)
    assert {"NAG", "MAN", "BMA", "GLC", "ASN"} <= names
    assert "CA" not in names  # ions need no definition
    assert "ALA" not in names  # plain standard residues are one token


def test_empty_table_defers_to_defaults():
    assert TokenTable().cost(("A", 1), present=set()) is None
