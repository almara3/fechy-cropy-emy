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
| 4 crop | *todo* | interface crop (default 256 residues) + minimisation region |
| 5 minimise | *todo* | restrained OpenMM minimisation |
| 6 export | *todo* | OpenFold3 training inputs |
| 7 split | *todo* | deduplicated, clustered train/val split |

Other commands: `fce status`, `fce show-config`.

### Selection (stage 1)

Entries come from the [SAbDab2](https://sabdab.opig.stats.ox.ac.uk) summary
table (CC BY 4.0), which lists every antibody copy with its heavy, light and
antigen chains. Default filters: X-ray or cryo-EM, ≤ 3.5 Å, protein or peptide
antigen, all antibody formats (Fab, Fv/scFv, VHH, VL, VNAR). Structures are
downloaded from PDBe (stage 2) because the full deposited sequence is needed
to handle unresolved residues.

### Annotation (stage 3)

For every antibody copy SAbDab2 lists, the heavy/light chains are located in
the mmCIF (scFv segment ids such as `N1`/`N2` map to domains of chain `N`) and
the variable domain and IMGT CDRs are found by matching the SAbDab2 sequences;
ANARCII numbers the chain if they cannot be matched. Antigen chains are kept
if they are protein, have ≥ 5 resolved residues and are bound through the
CDRs: at least 4 of the contacting antibody residues lie in CDRs and they
make up at least 25 % of them (contacts = heavy atoms within 5 Å). The count
removes stray and framework contacts; the fraction is low on purpose because
very large interfaces also bury much framework (1BGX: 27 of 74 in CDRs). This keeps antibodies that are themselves antigens
(anti-idiotypes) when the binding is CDR-mediated and drops framework binders
such as protein A/L. Of the remaining copies the one with the largest, most
complete interface is kept. Residues are identified by `label_seq_id`
throughout, i.e. their position in the full deposited sequence.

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
