import gzip

import gemmi
import numpy as np
import pytest

from conftest import FIXTURES, make_entry
from fechy_cropy_emy import clean
from fechy_cropy_emy.clean import Cleaned, Rejected, clean_entry, clashing_chains
from fechy_cropy_emy.config import CleanConfig
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, SKIPPED
from fechy_cropy_emy.structure import read_structure


def _entry(pdb_id, method="XRAY"):
    entry = make_entry(pdb_id)
    entry.method = method
    entry.instances = []
    return entry


def _clean(pdb_id, path=None, method="XRAY"):
    path = path or FIXTURES / f"{pdb_id}_updated.cif.gz"
    return clean_entry(_entry(pdb_id, method), path, CleanConfig())


def _edit(pdb_id, tmp_path, edit):
    st = read_structure(FIXTURES / f"{pdb_id}_updated.cif.gz")
    edit(st)
    path = tmp_path / f"{pdb_id}.cif"
    st.make_mmcif_document().write_file(str(path))
    return path


def _chains(cleaned):
    return {c.auth_chain: c for c in cleaned.chains}


def test_fixture_keeps_all_chains_and_ligands():
    cleaned = _clean("2aep")
    assert sorted(_chains(cleaned)) == ["A", "H", "L"]
    assert cleaned.removed == {}
    assert _chains(cleaned)["A"].molecule_type == "protein"
    glycans = [lig for lig in cleaned.ligands if lig.attached_to]
    assert glycans and all(lig.attached_to[0][0] == "A" for lig in glycans)
    assert sum(lig.is_ion for lig in cleaned.ligands) == 1  # Ca2+


def test_molecule_types():
    assert _chains(_clean("1keg"))["A"].molecule_type == "dna"
    assert _chains(_clean("5e08"))["N"].molecule_type == "rna"


def test_small_polymer_is_removed_with_its_glycans(tmp_path):
    def shrink(st):
        # keep three glycosylated asparagines of chain A (of 12, 72, 126, 160, 255)
        chain = st[0]["A"]
        for i in range(len(chain) - 1, -1, -1):
            residue = chain[i]
            if residue.entity_type == gemmi.EntityType.Polymer and residue.label_seq not in (
                12, 72, 126
            ):
                del chain[i]

    cleaned = _clean("2aep", _edit("2aep", tmp_path, shrink))
    assert "A" not in _chains(cleaned)
    assert cleaned.removed[_label_asym("2aep", "A")] == "3 resolved residues"
    # glycans on 12, 72 and 126 go with the chain; those on 160 and 255 lost their
    # Asn and are free now (OpenFold3 sees the same)
    assert not any(lig.attached_to for lig in cleaned.ligands)
    assert list(cleaned.removed.values()).count("attached to a removed chain") >= 3


def _label_asym(pdb_id, auth_chain):
    st = read_structure(FIXTURES / f"{pdb_id}_updated.cif.gz")
    return st[0][auth_chain].get_polymer().subchain_id()


def test_unknown_polymer_is_removed(tmp_path):
    def unknown(st):
        for residue in st[0]["C"].get_polymer():
            residue.name = "UNK"

    cleaned = _clean("1vfb", _edit("1vfb", tmp_path, unknown))
    assert sorted(_chains(cleaned)) == ["A", "B"]
    assert cleaned.removed == {_label_asym("1vfb", "C"): "all residues unknown"}


def test_ca_gap_removes_protein_chain(tmp_path):
    def gap(st):
        polymer = st[0]["C"].get_polymer()
        for residue in list(polymer)[60:]:
            for atom in residue:
                atom.pos = gemmi.Position(atom.pos.x + 30, atom.pos.y, atom.pos.z)

    cleaned = _clean("1vfb", _edit("1vfb", tmp_path, gap))
    reason = cleaned.removed[_label_asym("1vfb", "C")]
    assert reason.startswith("consecutive C-alpha atoms") and "C" not in _chains(cleaned)


def test_clashing_copy_is_removed(tmp_path):
    def duplicate(st):
        model = st[0]
        copy = model["C"].clone()
        copy.name = "X"
        for residue in copy:
            residue.subchain = "X1"
            for atom in residue:
                atom.pos = gemmi.Position(atom.pos.x + 0.3, atom.pos.y, atom.pos.z)
        model.add_chain(copy)
        st.get_entity_of(model["C"].get_polymer()).subchains.append("X1")

    cleaned = _clean("1vfb", _edit("1vfb", tmp_path, duplicate))
    # equal clash fractions: the larger label_asym_id goes, as in OpenFold3
    assert sorted(_chains(cleaned)) == ["A", "B", "C"]
    assert cleaned.removed == {"X1": "clashes with another chain"}


def test_clash_rule():
    units = {
        "A": (np.zeros((10, 3)), [("A", i) for i in range(10)]),
        # 4 of 10 atoms on top of A: fraction 0.4 > 0.3; A has 10 of 10 clashing
        "B": (np.vstack([np.zeros((4, 3)), np.full((6, 3), 50.0)]), [("B", i) for i in range(10)]),
        "C": (np.full((10, 3), 100.0), [("C", i) for i in range(10)]),
    }
    assert clashing_chains(units, set(), 1.7, 0.3) == {"A"}
    # covalently linked atom pairs do not count
    links = {frozenset((("A", i), ("B", j))) for i in range(10) for j in range(4)}
    assert clashing_chains(units, links, 1.7, 0.3) == set()
    assert clashing_chains(units, set(), 1.7, 1.0) == set()


def test_entry_without_usable_chain_is_rejected(tmp_path):
    def unknown(st):
        for chain in st[0]:
            for residue in chain.get_polymer():
                residue.name = "UNK"

    with pytest.raises(Rejected, match="no usable polymer chain"):
        _clean("1vfb", _edit("1vfb", tmp_path, unknown))


def test_roundtrip():
    cleaned = _clean("2aep")
    assert Cleaned.from_dict(cleaned.to_dict()) == cleaned


def test_run(cfg, manifest, tmp_path):
    cfg.clean.workers = 1

    def unknown(st):
        for chain in st[0]:
            for residue in chain.get_polymer():
                residue.name = "UNK"

    broken = _edit("1vfb", tmp_path, unknown)
    sources = {"2aep": FIXTURES / "2aep_updated.cif.gz", "1vfb": broken}
    for pdb_id, source in sources.items():
        target = cif_path(cfg.cif_dir, pdb_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(gzip.compress(source.read_bytes()) if source == broken else source.read_bytes())
    manifest.upsert_entries([_entry(p) for p in sources])
    for pdb_id in sources:
        manifest.set_status(pdb_id, "fetch", DONE)

    assert clean.run(cfg, manifest) == {DONE: 1, SKIPPED: 1, "failed": 0}
    assert manifest.get_status("1vfb", clean.STAGE) == SKIPPED
    result = Cleaned.from_dict(manifest.get_result("2aep", clean.STAGE))
    assert sorted(_chains(result)) == ["A", "H", "L"]


def _metal_onto_partner(st, drop_records=False):
    """Move the Ni of 1KEG to 1 A of an atom it is recorded to coordinate."""
    conn = next(c for c in st.connections if c.type == gemmi.ConnectionType.MetalC)
    metal, partner = (
        (conn.partner1, conn.partner2)
        if conn.partner1.res_id.name == "NI"
        else (conn.partner2, conn.partner1)
    )
    model = st[0]
    target = model.find_cra(partner).atom.pos
    model.find_cra(metal).atom.pos = gemmi.Position(target.x + 1.0, target.y, target.z)
    if drop_records:
        for i in range(len(st.connections) - 1, -1, -1):
            if st.connections[i].type == gemmi.ConnectionType.MetalC:
                del st.connections[i]


def test_metal_coordination_is_not_a_clash(tmp_path):
    kept = _clean("1keg", _edit("1keg", tmp_path, _metal_onto_partner))
    assert kept.removed == {} and sum(lig.is_ion for lig in kept.ligands) == 1

    path = _edit("1keg", tmp_path, lambda st: _metal_onto_partner(st, drop_records=True))
    assert list(_clean("1keg", path).removed.values()) == ["clashes with another chain"]


def test_main_conformer_follows_occupancy():
    residue = gemmi.Residue()
    for name, altloc, occ, x in [("N", "\0", 1.0, 0), ("CB", "A", 0.3, 1), ("CB", "B", 0.7, 2)]:
        atom = gemmi.Atom()
        atom.name, atom.altloc, atom.occ = name, altloc, occ
        atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(x, 0, 0)
        residue.add_atom(atom)
    assert [xyz[0] for xyz in clean.main_conformer_atoms(residue)] == [0, 2]
