# Full run on the workstation

Building the full dataset (stages 1–7) and fine-tuning OpenFold3 0.5.0 on it.
Times are estimates from the development machine (12-core CPU, no GPU) for
about 8,500 entries.

## 1. Setup

```bash
git clone <repo> fechy-cropy-emy && cd fechy-cropy-emy
mamba env create -f environment.yml      # if mamba crashes: conda env create -f environment.yml
mamba activate fce
pip install -e ".[openfold3-0.5]"        # export target openfold3==0.5.0 (pins biotite<1.8)
pytest                                   # ~5 min; the export tests run because openfold3 is installed
```

- **GPU for the minimisation (stage 5):** OpenMM picks the fastest platform. On
  NVIDIA that is CUDA. On AMD it is HIP, which needs ROCm 6. A platform being
  listed is not enough, so check that a context can actually be created on each:
  ```bash
  python - <<'EOF'
  import openmm as mm
  print(mm.version.version)
  s = mm.System(); s.addParticle(1.0)
  for i in range(mm.Platform.getNumPlatforms()):
      name = mm.Platform.getPlatform(i).getName()
      try:
          c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(name))
          p = c.getPlatform()
          print(name, "OK", {k: p.getPropertyValue(c, k) for k in p.getPropertyNames()})
      except Exception as e:
          print(name, "FAIL:", e)
  EOF
  ```
  Expect `OK` for `HIP` (AMD) or `CUDA` (NVIDIA); `OpenCL` and `CPU` are fallbacks.
  If the GPU platform fails, stage 5 falls back to the CPU (~15 s per entry), or
  set `platform: OpenCL` in the config.

  On AMD, `Error loading library ... libOpenMMCUDA.so: libcuda.so.1` messages from
  `mm.Platform.getPluginLoadFailures()` are expected (the conda build ships CUDA
  plugins that cannot load without an NVIDIA driver) and can be ignored. Likewise
  on NVIDIA the HIP plugin errors are harmless.
- **Chemical Component Dictionary** (stage 6, ~120 MB download, 520 MB unpacked):
  ```bash
  mkdir -p ~/data/ccd && cd ~/data/ccd
  curl -O https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz && gunzip components.cif.gz
  ```

## 2. Configuration

`workstation.yml` (only values that differ from the defaults; `fce show-config -c workstation.yml` prints everything):

```yaml
work_dir: /data/fce                   # ~5 GB in total
annotate:
  workers: 8
crop:
  workers: 8
minimise:
  workers: 2                          # GPU: 1-2 per GPU; CPU only: number of cores / 4
  platform: ""                        # or CUDA / HIP explicitly
export:
  target: openfold3==0.5.0
  ccd_path: /home/<user>/data/ccd/components.cif
  workers: 2                          # each worker holds the CCD in memory (a few GB)
```

## 3. Building the dataset

Every stage is resumable: if it stops, run the same command again and it
continues with the remaining entries. `--retry-failed` reruns failed entries.

```bash
C="-c workstation.yml"
fce query    $C      # ~1–2 min: SAbDab2 summary + PDBe release dates   -> ~8,500 entries
fce fetch    $C      # ~15–30 min, ~3 GB of mmCIF from PDBe
fce annotate $C      # ~20–40 min (ANARCII fallback for a few % of chains)
fce crop     $C      # ~5–10 min (downloads the CCD components it needs)
fce minimise $C      # GPU: ~1–3 h; CPU only: ~1–2 days
fce export   $C      # ~1–2 h
fce split    $C      # ~5 min; writes split.csv and the OpenFold3 caches
fce status   $C
```

**Order:** `split` comes after `export`, because the caches only contain
exported entries. If you export more entries later, rerun `split`.

**Exports from before the query-only alignments** (no `alignments/` folder)
must be redone, because the alignments come from OpenFold3's preprocessing:

```bash
sqlite3 /data/fce/manifest.sqlite "delete from stages where stage = 'export'"
fce export $C && fce split $C
```

### Checking a stage

`fce status` shows counts per stage. To see the reasons for skipped/failed entries:

```bash
sqlite3 /data/fce/manifest.sqlite \
  "select stage, status, message, count(*) from stages where status != 'done'
   group by stage, status, message order by count(*) desc limit 30"
```

What to look at:

| stage | expected | worth checking |
|---|---|---|
| annotate | ~95 % done | skipped entries: mostly haptens that are crystallization aids, or antigens bound outside the CDRs |
| crop | all done | — |
| minimise | all done | messages with `steric only:` (ligands without OpenFF parameters); `clashes a -> b` with b > 0 |
| export | all done | messages `(crop counted N)`: OpenFold3 sees a different token count than the crop. The fixtures all match, so any such entry is worth a look |
| split | — | `fce split` prints counts per split/category. If validation is missing, there were fewer than 2 × 50 `both_new` entries; lower `split.min_eval_entries` or use test only. Entries listed as `train/both_new`, `train/new_antibody` or `train/new_antigen` are oversized connected groups moved to training (`split.max_eval_group_fraction`) |

### Outputs

```
/data/fce/
  manifest.sqlite                              status and results of every entry
  split/split.csv                              split and category per entry
  minimised/<id>.cif.gz                        minimised crop + shell (for inspection)
  export/openfold3-0.5.0/
    structure_files/<id>/<id>.npz              training structures
    reference_mols/                            ligand reference molecules
    alignments/<id>_<entity>/dummy.a3m         query-only "MSA" per protein/RNA entity
    training_cache.json                        train set, cluster weights
    validation_cache.json, test_cache.json     evaluation sets (validation only if large enough)
```

### Optional: comparing with SAbDab2's own split

SAbDab2's ML dataset (Zenodo record 20083995, `splits.tar.gz`, 876 MB) has its
own antibody–antigen split (`abag_split.csv`). As a sanity check, entries in
our test set should rarely be in their train set *with the same antibody*.
That is not built in yet.

## 4. Fine-tuning OpenFold3 0.5.0

```bash
python -c "import biotite; print(biotite.__version__)"   # must be < 1.8, see below
setup_openfold        # downloads the default parameters openbind-2025-06-30-174k (of3-ob-2025-06-30-174k.pt)
```

**biotite 1.8 breaks OpenFold3 0.5.0:** from 1.8 `AtomArray` is a `Sequence`,
and Lightning's transfer of the batch to the GPU rebuilds it element by element.
Inference and validation then fail with `ValueError: maximum supported dimension
for an ndarray is currently 64, found <number of atoms>`. The `openfold3-0.5`
extra pins `biotite<1.8`; in an existing environment run
`pip install "biotite>=1.6,<1.8"` and then `setup_openfold` again, because
reinstalling biotite replaces the CCD file (`components.bcif`) that
`setup_openfold` puts into the biotite package.

Training config: [openfold3_finetune.example.yml](openfold3_finetune.example.yml).
Fill in the paths, then:

```bash
mkdir -p /data/fce/openfold3_finetune
WANDB_MODE=offline run_openfold train --runner-yaml finetune.yml --seed 42 \
  2>&1 | tee /data/fce/openfold3_finetune/train.log
```

**Metrics are only recorded through Weights & Biases.** OpenFold3 attaches no
other Lightning logger, so without `logging_config.wandb_config` the losses,
learning rate and validation metrics are discarded (only checkpoints and the
progress bar remain). The example config enables W&B; `WANDB_MODE=offline`
keeps everything local under `/data/fce/openfold3_finetune/wandb/` (the
`offline` field of `wandb_config` is ignored by 0.5.0). Look at the run later
with `wandb sync <run dir>` or read it with the `wandb` Python API.

What the config does:

- trains only on our dataset (`WeightedPDBDataset`, weights from the cache) and
  validates on `validation_cache.json`;
- **no MSAs and no templates**: OpenFold3 0.5.0 refuses to train without an
  alignment path, so `fce export` writes a query-only alignment per protein/RNA
  entity (`alignments/<id>_<entity>/dummy.a3m`). It holds the full entity
  sequence because OpenFold3 reads MSA column `res_id - 1` for each token, so
  the model sees only the crop's residues. `msa.max_seq_counts: {dummy: 1}` is
  needed, otherwise OpenFold3 skips the file. Template paths are `none`,
  `n_templates: 1` (0 crashes OpenFold3 0.5.0 with "cannot call `vectorize` on size 0
  inputs"; with no template directories the single template is fully masked);
- **crop fragments:** fragments of one chain stay one chain with their
  deposited residue numbers, so the gaps between them are visible (same as
  OpenFold3's own spatial crops of PDB entries);
- **crop:** `token_budget: 256` (= our `crop.crop_size`). Our crops are at
  most 256 tokens, so OpenFold3's cropper keeps them whole;
- 1 GPU, batch size 1, bf16, activation checkpointing (preset `train`).

**Check these in a smoke test first** (a few hundred steps). I could not test
them without a GPU:

1. **Starting from the released weights:** `restart_checkpoint_path` points
   to `of3-ob-2025-06-30-174k.pt`, a bare state dict rather than a Lightning
   checkpoint. It needs `ckpt_load_settings.manual_checkpoint_loading: true`;
   without it Lightning fails with `KeyError: 'pytorch-lightning_version'`.
   Check the log for "Restoring model and EMA weights from ...".
2. **Memory on 16 GB:** the largest knob besides the token budget is the number
   of diffusion samples per example (`no_samples`; AlphaFold3 uses 48, the
   OpenFold3 fine-tuning example 32). Start low (e.g. 8) and raise it while it
   fits. If 256 tokens do not fit even then, rerun the pipeline from
   `fce crop` with a smaller `crop.crop_size` (and set `token_budget` to match).

**Evaluation:** use the validation set during fine-tuning (choosing checkpoints,
learning rate). Evaluate on `test_cache.json` once at the end, per category
(`both_new` as the main number, then `new_antibody`, `new_antigen`; the
category of each entry is in `split/split.csv`).

## 5. Recording what was run

For the publication, keep with the results:

```bash
git rev-parse HEAD > /data/fce/RUN_INFO
conda env export > /data/fce/environment.lock.yml
fce show-config -c workstation.yml > /data/fce/config.used.yml
```

The SAbDab2 summary used is cached as `/data/fce/sabdab2_summary.csv`
(SAbDab2 updates weekly); keep it too. For the fine-tuning, keep
`finetune.yml`, `openfold3_finetune/train.log` and `openfold3_finetune/wandb/`
with the checkpoints.
