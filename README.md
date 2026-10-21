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
| 1 query | `fce query` | antibody–antigen entries from the PDBe search API |
| 2 fetch | `fce fetch [--retry-failed]` | `<work_dir>/cif/<xy>/<id>_updated.cif.gz` |
| 3 annotate | *todo* | heavy / light / VHH / antigen chains, one complex copy per entry |
| 4 crop | *todo* | interface crop (default 256 residues) + minimisation region |
| 5 minimise | *todo* | restrained OpenMM minimisation |
| 6 export | *todo* | OpenFold3 training inputs |
| 7 split | *todo* | deduplicated, clustered train/val split |

Other commands: `fce status`, `fce show-config`.

### Selection (stage 1)

Entries with at least one entity flagged as antibody in PDBe
(`antibody_flag:Y`), solved by X-ray or cryo-EM at ≤ 3.5 Å, and with at
least one non-antibody protein entity of ≥ 20 residues.

## Configuration

All settings have defaults; a YAML file overrides any subset of them (see
`configs.example.yml`):

```bash
fce query -c my.yml -w /scratch/fce
```

## Tests

```bash
pytest                 # offline tests
pytest -m network      # live PDBe tests
```
