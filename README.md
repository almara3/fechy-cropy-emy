# fechy-cropy-emy

Builds a fine-tuning dataset for OpenFold3 from antibody–antigen structures:
**fetch** complexes from PDBe, **crop** the antibody–antigen interface to fit
a 16 GB GPU, and **e**nergy-**m**inimise the crop.

## Install

```bash
mamba env create -f environment.yml   # creates env "fce", installs the package in editable mode
mamba activate fce
```

## Pipeline

Each stage is a sub-command. Progress is tracked per entry in
`<work_dir>/manifest.sqlite`, so every stage can be re-run and resumes where it
stopped.

| stage | command | output |
|---|---|---|
| 1 query | `fce query [--refresh]` | antibody–antigen entries from the SAbDab2 summary |
| 2 fetch | `fce fetch [--retry-failed]` | `<work_dir>/cif/<xy>/<id>_updated.cif.gz` |
| 3 annotate | `fce annotate [--retry-failed]` | resolved antibody/antigen chains, CDRs, interface, one copy per entry |
| 4 crop | `fce crop [--retry-failed]` | interface crop (default 256 tokens) + minimisation shell |
| 5 minimise | *todo* | restrained OpenMM minimisation |
| 6 export | *todo* | OpenFold3 training inputs |
| 7 split | *todo* | deduplicated, clustered train/val split |

Other commands: `fce status`, `fce show-config`.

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
   sequence gaps of ≤ 8 residues between crop residues are filled, including
   unresolved residues (masked tokens), and fragments shorter than 3 residues
   are extended.
4. Units within 10 Å of the crop form the shell that is minimised together
   with the crop (stage 5) but not used for training.

Tokens are counted as in OpenFold3: one per standard amino acid or
nucleotide, one per heavy atom for ligands, glycan sugars and modified
residues (MSE counts as MET, which OpenFold3 converts it to).

The crop only cuts peptide/phosphodiester bonds between polymer residues,
never inside a residue. Other bonds are kept whole:

- disulfides: when one cysteine enters the crop or the shell its partner is
  added too (with its own transition zone); partners on chains outside the
  complex cannot be added and are counted as `n_cut_bonds`;
- glycans: a sugar only enters with the residue it hangs on, so glycan trees
  are trimmed from their tips;
- free ligand groups (e.g. a free oligosaccharide antigen) enter whole.

A unit whose required partners do not fit the budget is not added.

PDB release dates come from the PDBe search index (stage 1); they are needed
to split the data against the OpenFold3 training cutoff (2025-06-30 for the
default `openbind-2025-06-30-174k` parameters).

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
