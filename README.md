# fechy-cropy-emy

Builds a fine-tuning dataset for OpenFold3 from antibody–antigen structures:
**fetch** complexes from PDBe, **crop** the antibody–antigen interface to fit
a 16 GB GPU, and **e**nergy-**m**inimise the crop.

## Install

```bash
mamba env create -f environment.yml   # creates env "fce", installs the package in editable mode
mamba activate fce
pip install -e ".[openfold3-0.5]"     # only for the export target openfold3==0.5.0
```

Export targets are optional dependencies: install the extra of the target set
in `export.target`. `openfold3-0.5` pins `openfold3==0.5.0` together with
`biotite<2` (openfold3 0.5.0 does not pin biotite, but its mmCIF parser relies
on biotite 1.x defaults).

## Pipeline

Each stage is a sub-command. Progress is tracked in
`<work_dir>/manifest.sqlite`, so every stage can be re-run and resumes where it
stopped. Stages up to crop work per entry; the crop stage turns an entry into
crops (antibody dataset: one, named like the entry, e.g. `1vfb`; pdb dataset:
several), and minimise and export work per crop. Cropping an entry again
replaces its crops and discards their minimisation and export. Manifests from
before crops had their own tables are converted when opened.

| stage | command | output |
|---|---|---|
| 1 query | `fce query [--refresh]` | antibody–antigen entries from the SAbDab2 summary |
| 2 fetch | `fce fetch [--retry-failed]` | `<work_dir>/cif/<xy>/<id>_updated.cif.gz` |
| 3 annotate | `fce annotate [--retry-failed]` | resolved antibody/antigen chains, CDRs, interface, one copy per entry |
| 3 clean (`pdb`) | `fce clean [--retry-failed]` | instead of annotate: the chains and ligands OpenFold3 keeps |
| 4 crop | `fce crop [--retry-failed]` | interface crop (default 256 tokens) + minimisation shell |
| 5 minimise | `fce minimise [--retry-failed]` | `<work_dir>/minimised/<crop_id>.cif.gz`: crop + shell with minimised coordinates |
| 6 export | `fce export [--retry-failed]` | training data in the format of `export.target`, e.g. OpenFold3 0.5.0 |
| 7 split | `fce split` | `<work_dir>/split/split.csv`; with an export: training/validation/test dataset caches |

Other commands: `fce status`, `fce show-config`, and `fce prune [--yes]`, which
removes the files of crops no longer in the manifest (left behind when an entry
is cropped again; without `--yes` it only lists them).

### Datasets

`dataset` in the config chooses the route; each needs its own `work_dir`
(the manifest records its dataset and refuses the other):

- `antibody` (default): antibody–antigen interfaces from SAbDab2, described
  below.
- `pdb`: entries sampled from the whole PDB by sequence cluster (in progress:
  stages 1–4 so far).

### Selection of the `pdb` dataset (stage 1)

All protein entities from X-ray or cryo-EM at ≤ 3.5 Å are read from the PDBe
search index (about 450k entities in 52k clusters at 40 % identity, cached in
`<work_dir>/pdbe_entities.csv`), and one entry is sampled per cluster.
Training entries (released on or before `split.cutoff_date`) and evaluation
entries (released later) are sampled separately, `pdb_query.train_clusters`
(default 5000) and `pdb_query.eval_clusters` (default all), because a plain
sample would hold only ~5 % evaluation candidates. Evaluation clusters with no
protein released before the cutoff come first. Clusters and members are
ordered by a hash of `pdb_query.seed` and earlier picks are kept, so raising a
count only adds entries. SAbDab2 entries are left out so that both datasets
can be merged.

With the defaults (October 2026): 10,893 entries, 4,749 for training from
5,000 clusters and 6,144 for evaluation from 9,245 clusters, 3,568 of them new.

### Cleaning of the `pdb` dataset (stage 3)

There is no annotation: every chain OpenFold3 can model may be cropped. The
export runs OpenFold3's cleanup (AF3 SI 2.5.4) on the full structure, so this
stage applies the same filters in the same order and crops never hold
anything the export drops: waters, hydrogens and crystallization aids (X-ray);
polymers with ≤ 3 resolved residues; all-UNK polymers; clashing chains (> 30 %
of the heavy atoms within 1.7 Å of another chain; the chain with the higher
fraction goes, ties to the larger `label_asym_id`); protein chains with
consecutive Cα atoms > 10 Å apart. Removing a polymer removes its attached
glycans. As in OpenFold3, bonded pairs (covalent, disulfide and metal
coordination records) are no clashes and alternate locations are read by
highest occupancy. Only protein, DNA and RNA polymers are kept.

On 60 random entries of the default selection (0.07 s per entry), 6 lost a
chain: 3 short peptides or nucleic acids, one two cryo-EM chains with Cα
gaps of 17 and 61 Å, and two an ion each (an alternative Mn on the site of a Mg,
a Zn 1.6 Å from a Cys SG without a coordination record).

### Selection (stage 1)

Entries come from the [SAbDab2](https://sabdab.opig.stats.ox.ac.uk) summary
table (CC BY 4.0), which lists every antibody copy with its heavy, light and
antigen chains. Default filters: X-ray or cryo-EM, ≤ 3.5 Å, all antibody
formats (Fab, Fv/scFv, VHH, VL, VNAR) and every antigen type OpenFold3 can
model: protein, peptide, hapten, sugar, nucleotide, DNA and RNA. Copies whose
only antigen is an ion are dropped (these are crystallization ions).
Structures are downloaded from PDBe (stage 2) because the full deposited
sequence is needed to handle unresolved residues.

What is kept follows OpenFold3's own training preprocessing: waters and
hydrogens are removed, and in X-ray structures the 16 crystallization aids of
AlphaFold3 SI Table 9 (SO4, GOL, EDO, PEG, MPD, ...); ions, ligands, glycans
and modified residues stay.

### Annotation (stage 3)

For every antibody copy SAbDab2 lists, the heavy/light chains are located in
the mmCIF (scFv segment ids such as `N1`/`N2` map to domains of chain `N`) and
the variable domain and IMGT CDRs are found by matching the SAbDab2 sequences;
ANARCII numbers the chain if they cannot be matched.

Antigens are bound through the CDRs: at least one of the contacting antibody
residues lies in a CDR and the CDR residues make up at least 25 % of them
(contacts = heavy atoms within 5 Å). The fraction drops framework binders
such as protein A/L (1DEE: 1 of 16 in CDRs) and is low on purpose because very
large interfaces also bury much framework (1BGX: 27 of 74). A single CDR
contact suffices so that neighbouring chains of multi-chain antigens touching
only the edge of the epitope stay in (1CZ8: the second VEGF chain, 3 of 3).
This keeps antibodies that are themselves antigens (anti-idiotypes) when the
binding is CDR-mediated.

- Antigen chains (protein or DNA/RNA) come from SAbDab2; their polymer type
  must match the antigen types SAbDab2 lists for the copy, and they need ≥ 4
  resolved residues (OpenFold3 removes smaller polymers).
- Ligand antigens (haptens, free glycans, nucleotides) are found by contact
  because SAbDab2's ids for them often do not exist in the mmCIF: free ligand
  groups (not covalently attached, not ions) that pass the CDR rule, if
  SAbDab2 lists a ligand type for the copy. Haptens that are crystallization
  aids (e.g. MPD, glycerol) are removed, as OpenFold3 would.

Of the remaining copies the one with the largest, most complete interface is
kept. Polymer residues are identified by `label_seq_id` throughout, i.e. their
position in the full deposited sequence.

### Cropping (stage 4)

The cropping itself (`fechy_cropy_emy.cropping`) is generic: polymer chains
and ligands are sorted into groups and the interface between the groups is
cropped; ligands can also be context (no group). The stage puts the antibody
chains in one group and the antigen chains and ligand antigens in the other;
glycans and other ligands covalently attached to a chain belong to that
chain's group, the remaining free ligands and ions are context.

1. Interface units: resolved residues and ligand residues with heavy atoms
   within 5 Å of another group.
2. Units are ranked by distance (CA, C1' or centroid) to the nearest
   interface unit, ties broken by distance to the interface centre, so an
   interface larger than the budget is cut down to its central part.
3. Units are added in that order while the expanded crop fits the budget
   (`crop_size`, default 256 tokens). Expansion builds the transition zone:
   sequence gaps of ≤ 16 residues between crop residues are filled, including
   unresolved residues (masked tokens), and fragments shorter than 3 residues
   are extended.
4. Units within 10 Å of the crop form the shell that is minimised together
   with the crop (stage 5) but not used for training.

Tokens are counted as in OpenFold3: one per standard amino acid or
nucleotide, one per heavy atom for ligands, glycan sugars and modified
residues (MSE counts as MET, which OpenFold3 converts it to); see the export
section for the exact rules.

The crop only cuts peptide/phosphodiester bonds between polymer residues,
never inside a residue. Other bonds are kept whole:

- disulfides: when one cysteine enters the crop or the shell its partner is
  added too (with its own transition zone); partners on chains outside the
  complex cannot be added and are counted as `n_cut_bonds`;
- glycans: a sugar only enters with the residue it hangs on, so glycan trees
  are trimmed from their tips;
- free ligand groups (e.g. a free oligosaccharide antigen) enter whole.

A unit whose required partners do not fit the budget is not added.

### Cropping of the `pdb` dataset (stage 4)

Same budget, transition zone, bond rules and shell as above, but spatial
crops around three kinds of seeds instead of one interface (`pdb_crop`
settings):

- **ligand** (`<id>_L00`, …): one crop per distinct ligand site, seeded on the
  ligand group and ranked by distance to its heavy atoms, so the pocket comes
  first; the whole group must fit. No sites: ions, groups made only of AF3 SI
  Table 10 codes (buffers, solvents, UNL; note it also lists STU, CLR, GSH and
  PLM, `use_exclusion_list: false` turns it off), N-glycans attached to a chain
  (`glycan_sites`), groups with < 4 heavy atoms or < 3 polymer residues in
  contact. Free sugars are sites. All sites are kept.
- **interface** (`<id>_I00`, …): tiles along each distinct polymer chain pair
  with ≥ 10 residues in contact; the first tile is the central part of the
  interface, further ones cover what is left. At most 8 per entry.
- **random** (`<id>_R00`, …): around random residues not in a crop yet, until
  half of the resolved residues are covered, at least one per entry (e.g. a
  single chain without ligands). At most 8 per entry.

Copies in homo-oligomers (same ligand names or entity pair, ≥ 50 % overlap of
the contacting residues) are skipped and counted in the crop's `centre`, which
records what each crop is centred on; a crop lying ≥ 90 % inside an earlier
one is dropped. On 60 random entries: 364 crops (6.1 per entry; 35 % ligand,
47 % interface, 18 % random), median 256 tokens and 10 fragments. Large
complexes give most crops (a photosystem: 33 chlorophyll sites); average
evaluation metrics per entry rather than per crop.

### Minimisation (stage 5)

Crop and shell are minimised together with OpenMM (Amber14: ff14SB, OL15/OL3,
ion parameters; GB/OBC2 implicit solvent). Only the crop is used for training.

- **Cut ends** of protein fragments get neutral caps (ACE before the first
  residue, NME after the last) instead of charged termini. The cap atoms take
  the real coordinates of the neighbouring residue (C, O, CA / N, CA) where it
  is resolved; next to unresolved residues they are built with ideal geometry
  (the orientation farthest from other atoms) and left unrestrained. True chain
  termini stay charged. Gaps of up to 30 resolved residues between fragments
  are added to the region (as shell): fewer caps and real surroundings, at the
  cost of only atoms, not tokens. Cut nucleic-acid fragments
  lose their 5' phosphate (5'-terminal templates).
- **Ligands, glycan sugars, ions and modified residues are frozen** but
  interact with the protein through their full non-bonded terms: ions with
  Amber parameters, everything else with OpenFF (Sage) Lennard-Jones and NAGL
  partial charges, built from the PDBe Chemical Component Dictionary (cached
  in `<work_dir>/ccd/`). If that fails, a unit gets element Lennard-Jones only
  and is reported under `frozen_steric_only`. Non-bonded interactions are
  excluded between covalently linked units (e.g. glycan and Asn). Disulfides
  and covalent ligand links are taken from the mmCIF connection records and,
  because older entries often lack them, also detected geometrically
  (SG–SG < 2.5 Å; non-ion ligand atom within 2.0 Å of another residue).
- **Restraints** on heavy atoms follow the B-factors: an atom with isotropic
  displacement U = B / 8π² per axis gets k = scale · kT / U, so well-ordered
  atoms are held tightly and mobile ones loosely (clamped to 0.5–10
  kcal/mol/Å²). The default scale 2 assumes about half of B is thermal motion
  (the rest is static disorder and model error). Cryo-EM entries and X-ray
  entries without informative B-factors use a fixed 2.5 kcal/mol/Å². Towards
  the outer edge of the shell restraints rise to 10 kcal/mol/Å².

  Calibration on 40 X-ray entries (crop RMSD median / clashes before → after):
  fixed 2.5: 0.24 Å, 81 → 1; B-factor scale 0.5: 0.33 Å, 81 → 0; scale 1:
  0.28 Å, 81 → 0; scale 2: 0.22 Å, 81 → 1. Clashes are heavy-atom pairs
  overlapping by more than 0.4 Å (MolProbity's criterion), ignoring hydrogen
  bonds, metal coordination and covalently linked residues.
- MSE is minimised as MET (as in OpenFold3) and written back as MSE.

The output contains only the original heavy atoms (no hydrogens, caps or atoms
added by PDBFixer). Metrics per entry: energies, crop RMSD, largest shift,
clashes before and after, restraint mode used, parametrised and steric-only
frozen units. OpenMM uses the fastest platform
(CUDA on a GPU machine); on a 12-core CPU an entry takes about 15 s.

### Export (stage 6)

The output format is chosen with `export.target`; each target is an exporter
in `fechy_cropy_emy/exporters/` with its own optional dependencies. All of them
start from a copy of the deposited mmCIF in which the minimised coordinates
replace the deposited ones (first conformation only, a release date record
added, assembly records removed so the asymmetric unit is used).

**`openfold3==0.5.0`** writes OpenFold3's preprocessed training data, laid
out like the output of its `preprocess_pdb_of3.py`:

```
<work_dir>/export/openfold3-0.5.0/
  structure_files/<crop_id>/<crop_id>.npz   cropped structure (biotite atom array)
  reference_mols/<CCD>.sdf        reference molecules
  metadata.json                   structure_data + reference_molecule_data
```

OpenFold3's own preprocessing runs unchanged on the full structure (cleanup,
unresolved residues and atoms from the CCD, reference molecules); the result
is then cut down to the crop. It cannot read a cropped mmCIF directly: it
refills every gap in the residue numbering from the entity sequence. Cutting
afterwards keeps the deposited residue numbers, so gaps between crop fragments
of one chain stay visible to the model. Needs `export.ccd_path` pointing to
`components.cif` from wwPDB. Train with OpenFold3's token cropping disabled
(`crop.token_crop.enabled: false`) or a budget of at least `crop_size`.

Token counts of the crop stage follow OpenFold3's tokenisation exactly
(`fechy_cropy_emy/tokenisation.py`, checked against OpenFold3 on all fixtures):
standard residues are one token; modified residues, ligands and standard
residues with an extra covalent bond to a ligand or to the next residue (e.g.
a glycosylated Asn whose glycan is in the crop) count their heavy atoms,
including the unresolved ones OpenFold3 adds from the CCD.

### Split (stage 7)

Evaluation entries must be new to the model being fine-tuned
(`openbind-2025-06-30-174k`: PDB up to `split.cutoff_date`, 2025-06-30) and
must not resemble the training entries.

- **Antibody clusters:** MMseqs2 on the concatenated CDRs (≥ 80 % identity and
  coverage) of every antibody copy in SAbDab2, including apo antibodies. An
  antibody is *known* if its cluster has a member released on or before the
  cutoff.
- **Antigen clusters:** PDBe's 40 % sequence clusters (OpenFold3 clusters
  protein chains at 40 %). An antigen is *known* if any PDB entity in its
  cluster was released on or before the cutoff — the model saw the whole PDB,
  not only antibody complexes. Antigens without a PDBe cluster (short peptides,
  DNA/RNA) are compared by exact sequence and ligand antigens by CCD
  components, both within SAbDab2 only. An antigen with several components is
  known if any of them is.

| category (released after the cutoff) | antibody | antigen | split |
|---|---|---|---|
| `both_new` | new | new | evaluation (main benchmark) |
| `new_antibody` | new | known | evaluation |
| `new_antigen` | known | new | evaluation |
| `seen` | known | known | training |

Entries released on or before the cutoff are training data. Evaluation entries
are split into validation and test along shared antibody/antigen clusters, so
the two never share a cluster; with fewer than `min_eval_entries` (50)
`both_new` entries per set, everything goes to test. Evaluate each category
separately: `both_new` is the main number.

Every chain gets a cluster id (antibody chains their antibody cluster, antigen
chains their antigen cluster). The `openfold3==0.5.0` export writes
`training_cache.json` (OpenFold3's clustered format: entries are sampled with
weight 1 / cluster size, so near-duplicate complexes on popular targets do not
dominate) and `validation_cache.json` / `test_cache.json` (OpenFold3's
validation format with `sabdab_annotation` AB-H/AB-L/AG and metrics on the
antibody–antigen interfaces). Run `fce split` after `fce export`; it writes
the caches for all exported crops; every crop takes the split, category and
chain clusters of its entry.

PDB release dates come from the PDBe search index (stage 1); they are needed
to split the data against the OpenFold3 training cutoff (2025-06-30 for the
default `openbind-2025-06-30-174k` parameters).

## Full run and fine-tuning

[docs/workstation_run.md](docs/workstation_run.md) describes the full run on a
GPU workstation (setup, CCD download, all stages, checks) and fine-tuning
OpenFold3 0.5.0 on the result, with a training config template in
[docs/openfold3_finetune.example.yml](docs/openfold3_finetune.example.yml).

## Configuration

All settings have defaults; a YAML file overrides any subset of them (see
`configs.example.yml`):

```bash
fce query -c my.yml -w /scratch/fce
```

## Tests

```bash
pytest                 # offline tests
pytest -m network      # live SAbDab2/PDBe tests
pytest -m anarcii      # runs the ANARCII model (slow on CPU)
```

Fixtures in `tests/fixtures/` are real PDBe structures covering every antigen
type and antibody format; `tests/test_antigen_types.py` runs each through
annotate → crop → minimise:

| entry | covers |
|---|---|
| 1VFB | Fv + protein (lysozyme) |
| 2AEP | Fv + glycoprotein, glycan trees and single NAGs, Ca²⁺ |
| 1FLR | Fab + hapten (fluorescein) |
| 1S3K | Fab + free oligosaccharide (Lewis Y) |
| 1KEG | Fab + DNA with a modified nucleotide (64T), Ni²⁺ |
| 5E08 | Fab + RNA |
| 1MRF | Fab + nucleoside ligand (DI) |
| 1KTR | scFv (VL–linker–VH) + peptide |
| 5DFW | scFv (VH–linker–VL) + protein |
| 3K7U | nanobody (VHH) + protein |
| 7WS7 | cryo-EM Fv + protein (fixed-restraint fallback) |

`tests/fixtures/sabdab2_summary_sample.csv` holds their SAbDab2 summary rows
plus rows exercising the stage 1 filters; `tests/fixtures/ccd/` the CCD
definitions the minimisation tests need.
