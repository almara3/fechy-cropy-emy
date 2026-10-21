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
| 3 annotate | *todo* | heavy / light / VHH / antigen chains, one complex copy per entry |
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
```
