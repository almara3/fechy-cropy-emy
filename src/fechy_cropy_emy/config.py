"""Pipeline configuration.

Every stage has its own dataclass with defaults. A YAML file only needs to
contain the values that differ from the defaults, e.g.::

    work_dir: data
    query:
      max_resolution: 3.0
    crop:
      crop_size: 256
"""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

DATASETS = ("antibody", "pdb")


@dataclass
class QueryConfig:
    summary_url: str = "https://sabdab.opig.stats.ox.ac.uk/api/download/all-summary"
    # values of the SAbDab2 summary columns `method`, `type` and `antigen_type`
    methods: list[str] = field(default_factory=lambda: ["XRAY", "ELECTRON_MICROSCOPY"])
    max_resolution: float = 3.5
    antibody_types: list[str] = field(
        default_factory=lambda: ["FAB", "FV", "SD-H", "SD-L", "VNAR", "FAB+FC"]
    )
    # everything OpenFold3 can model; copies whose only antigen is an ion are dropped
    antigen_types: list[str] = field(
        default_factory=lambda: [
            "PROTEIN", "PEPTIDE", "HAPTEN", "SUGAR", "NUCLEOTIDE", "DNA", "RNA"
        ]
    )  # fmt: skip


@dataclass
class PdbQueryConfig:
    """Selection of the `pdb` dataset: one entry per sequence cluster.

    Training entries (released on or before `split.cutoff_date`) and evaluation
    entries (released later) are sampled separately so that evaluation is large
    enough; evaluation clusters without a member released before the cutoff
    (all methods) come first. Clusters and members are ordered by a hash of the
    seed, so raising a count only adds entries.
    """

    # values of the PDBe search field `experimental_method`
    methods: list[str] = field(
        default_factory=lambda: ["X-ray diffraction", "Electron Microscopy"]
    )
    max_resolution: float = 3.5
    # protein sequence clusters of PDBe (30/40/50/70/90/95/100); 40 is OpenFold3's
    cluster_identity: int = 40
    # number of clusters to sample entries from (null: all)
    train_clusters: int | None = 5000
    eval_clusters: int | None = None
    # leave out entries of SAbDab2 (antibody route), so the datasets can be merged
    exclude_antibodies: bool = True
    seed: int = 0
    # documents per request to the PDBe search index
    page_size: int = 50000


@dataclass
class FetchConfig:
    workers: int = 4
    overwrite: bool = False


@dataclass
class AnnotateConfig:
    # heavy-atom distance defining antibody-antigen contacts (Angstrom)
    contact_cutoff: float = 5.0
    # antigen chains with fewer resolved residues are dropped (OpenFold3 removes
    # polymers with up to 3 resolved residues)
    min_antigen_residues: int = 4
    # an antigen chain is kept only if at least this many of the antibody residues
    # contacting it lie in CDRs, and at least this fraction of them
    # (rejects framework binders such as protein A/L and stray contacts)
    min_cdr_residues: int = 1
    min_cdr_fraction: float = 0.25
    # number the chain with ANARCII when the SAbDab2 sequences are not found in it
    anarcii_fallback: bool = True
    workers: int = 4


@dataclass
class CleanConfig:
    """Chain filters of the `pdb` dataset, as in OpenFold3's cleanup (AF3 SI 2.5.4)."""

    # polymers with fewer resolved residues are removed (OpenFold3: up to 3)
    min_polymer_residues: int = 4
    # a chain with more than `clash_fraction` of its heavy atoms within
    # `clash_distance` (Angstrom) of another chain clashes with it
    clash_distance: float = 1.7
    clash_fraction: float = 0.3
    # protein chains with consecutive resolved C-alpha atoms further apart are removed
    max_ca_distance: float = 10.0
    workers: int = 4


@dataclass
class CropConfig:
    # token budget of a crop (one token per residue, unresolved ones included)
    crop_size: int = 256
    # heavy-atom distance defining interface residues (Angstrom)
    interface_cutoff: float = 5.0
    # transition zone: fill sequence gaps up to this length between crop residues
    # (8 -> 16 cut the mean number of fragments per crop from 7.5 to 5.8)
    max_gap_fill: int = 16
    # shorter fragments are extended to this length
    min_fragment_length: int = 3
    # token cost assumed for an unresolved modified residue (OpenFold3 tokenises
    # modified residues per atom; the atoms of unresolved ones are unknown here)
    unresolved_atomized_tokens: int = 10
    # resolved residues within this distance of the crop are minimised with it
    shell_cutoff: float = 10.0
    workers: int = 4


@dataclass
class PdbCropConfig:
    """Crops of the `pdb` dataset (budget, transition zone and shell from `crop`).

    Every entry gets one crop per distinct ligand site, crops tiled along every
    distinct chain-chain interface, and random crops until `random_coverage` of
    its resolved polymer residues are in a crop (at least one if nothing else).
    Copies of a site or interface in other chains of the same entities are
    skipped; so is a crop lying almost entirely inside an earlier one.
    """

    # ligand sites: ligand groups (molecule or glycan tree) other than ions,
    # with at least this many heavy atoms and polymer residues in contact
    min_ligand_heavy_atoms: int = 4
    min_site_contacts: int = 3
    # skip groups made only of AF3 SI Table 10 ligands (buffers, solvents, UNL),
    # and glycans (AF3 SI Table 11) attached to a chain unless `glycan_sites`
    use_exclusion_list: bool = True
    glycan_sites: bool = False
    # interfaces: polymer chain pairs with at least this many residues in contact
    # (both chains); a further tile must add this many uncovered ones
    min_interface_residues: int = 10
    # copies: same ligand names / entity pair and this Jaccard overlap of the
    # contacting residues, as (entity, label_seq_id)
    same_site_overlap: float = 0.5
    # a crop with this fraction of its units in one earlier crop is dropped
    max_overlap: float = 0.9
    random_coverage: float = 0.5
    # limits per entry (null: none): all crops, tiles of one interface, crops per
    # kind. Large complexes have many distinct interfaces (60 dev entries,
    # uncapped: 65 % interface crops, a third from 3 entries); every ligand site
    # is kept
    max_crops: int | None = None
    max_tiles: int | None = None
    max_ligand_crops: int | None = None
    max_interface_crops: int | None = 8
    max_random_crops: int | None = 8
    seed: int = 0


@dataclass
class MinimiseConfig:
    # harmonic position restraints on heavy atoms (kcal/mol/A^2). "bfactor": each
    # atom's restraint matches its B-factor, k = scale * kT * 8 pi^2 / B, clamped
    # to [restraint_min, restraint_max]; "fixed" (and the fallback for cryo-EM or
    # uninformative B-factors): `restraint_crop`. Towards the outer edge of the
    # shell the restraint rises linearly to `restraint_edge`.
    restraint_mode: str = "bfactor"
    # B-factors include static disorder and model error besides thermal motion;
    # 2 (about half of B thermal) removed all but one of 81 clashes on 40 X-ray
    # entries with the smallest crop RMSD (median 0.22 A; scale 1: 0.28 A)
    bfactor_scale: float = 2.0
    temperature: float = 300.0
    restraint_min: float = 0.5
    restraint_max: float = 10.0
    restraint_crop: float = 2.5
    restraint_edge: float = 10.0
    # ligands, glycans, ions and modified residues stay at their positions
    restraint_frozen: float = 1000.0
    # convergence tolerance (kJ/mol/nm, OpenMM default) and iteration limit (0: none)
    tolerance: float = 10.0
    max_iterations: int = 5000
    # resolved gaps up to this length between region fragments join the region
    # (as shell), avoiding two caps; costs only atoms (30: caps per entry 15 -> 5
    # for 17 % more atoms on the dev set)
    max_filled_gap: int = 30
    # non-bonded and GB cutoff (Angstrom)
    nonbonded_cutoff: float = 16.0
    # OpenFF force field for the non-bonded terms of frozen ligands, NAGL charge model
    small_molecule_forcefield: str = "openff-2.2.0"
    charge_model: str = "openff-gnn-am1bcc-1.0.0.pt"
    # OpenMM platform ("" = fastest available)
    platform: str = ""
    workers: int = 2


@dataclass
class ExportConfig:
    # output format; each target is an exporter with its own optional dependencies
    # (see fechy_cropy_emy.export.TARGETS), e.g. "openfold3==0.5.0"
    target: str = "openfold3==0.5.0"
    # Chemical Component Dictionary (components.cif from wwPDB), needed by the
    # openfold3 targets to add unresolved atoms and build reference molecules
    ccd_path: str = ""
    # each worker loads the CCD once (the full CCD takes a few GB of memory)
    workers: int = 2


@dataclass
class SplitConfig:
    # training cutoff of the model to fine-tune (openbind-2025-06-30-174k); entries
    # released later are evaluation candidates
    cutoff_date: str = "2025-06-30"
    # antibodies: MMseqs2 clusters of the concatenated CDRs
    cdr_min_seq_id: float = 0.8
    cdr_coverage: float = 0.8
    # antigens: PDBe sequence clusters at this identity (30/40/50/70/90/95/100);
    # 40 is OpenFold3's protein chain clustering
    antigen_cluster_identity: int = 40
    # share of the evaluation clusters that go to validation (rest: test)
    val_fraction: float = 0.5
    # validation and test each need this many "both new" entries, else test only
    min_eval_entries: int = 50
    seed: int = 0
    mmseqs: str = "mmseqs"


@dataclass
class HttpConfig:
    timeout: float = 60.0
    retries: int = 3
    backoff: float = 2.0


@dataclass
class Config:
    work_dir: Path = Path("data")
    # "antibody": antibody-antigen interfaces from SAbDab2; "pdb": clusters of the PDB
    dataset: str = "antibody"
    http: HttpConfig = field(default_factory=HttpConfig)
    query: QueryConfig = field(default_factory=QueryConfig)
    pdb_query: PdbQueryConfig = field(default_factory=PdbQueryConfig)
    fetch: FetchConfig = field(default_factory=FetchConfig)
    annotate: AnnotateConfig = field(default_factory=AnnotateConfig)
    clean: CleanConfig = field(default_factory=CleanConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    pdb_crop: PdbCropConfig = field(default_factory=PdbCropConfig)
    minimise: MinimiseConfig = field(default_factory=MinimiseConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    split: SplitConfig = field(default_factory=SplitConfig)

    @property
    def manifest_path(self) -> Path:
        return self.work_dir / "manifest.sqlite"

    @property
    def summary_path(self) -> Path:
        return self.work_dir / "sabdab2_summary.csv"

    @property
    def pdbe_entities_path(self) -> Path:
        return self.work_dir / "pdbe_entities.csv"

    @property
    def cif_dir(self) -> Path:
        return self.work_dir / "cif"

    @property
    def ccd_dir(self) -> Path:
        return self.work_dir / "ccd"

    @property
    def minimised_dir(self) -> Path:
        return self.work_dir / "minimised"

    @property
    def split_dir(self) -> Path:
        return self.work_dir / "split"

    @property
    def export_dir(self) -> Path:
        """Output of the export stage, one folder per target ("openfold3-0.5.0")."""
        return self.target_dir(self.export.target)

    def target_dir(self, target: str) -> Path:
        return self.work_dir / "export" / target.replace("==", "-")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["work_dir"] = str(self.work_dir)
        return d


def _build(cls: type, values: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        f = known[name]
        default = f.default_factory() if f.default_factory is not MISSING else f.default
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Load a config from YAML (optional) and apply top-level overrides."""
    values: dict[str, Any] = {}
    if path is not None:
        with open(path) as fh:
            values = yaml.safe_load(fh) or {}
    values.update({k: v for k, v in overrides.items() if v is not None})
    cfg = _build(Config, values)
    cfg.work_dir = Path(cfg.work_dir)
    if cfg.dataset not in DATASETS:
        raise ValueError(f"unknown dataset {cfg.dataset!r}, expected one of {DATASETS}")
    return cfg
