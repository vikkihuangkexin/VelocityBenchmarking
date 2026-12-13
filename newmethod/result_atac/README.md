# result_atac — multi-omic run scripts (ATAC side)

Normalized delivery of the multi-omic part of the velocity benchmark: the ATAC
preprocessing pipeline plus the nine multi-omic methods, all reorganized from
`newmethod/ATAC_code/` into the repository conventions.

**The code has moved into the repository.** `Benchmarked_tools/Multiomics/`,
`Benchmarked_tools/ATAC_preprocessing/` and `Benchmarked_tools/_integration_notes/` now
live under `../../Benchmarked_tools/`, inside the grouped `RNA/ Multiomics/ Spatial/`
layout. What is left here is the part that drives the other branches too:

- `Batch_run/` — the five multi-run drivers;
- `Dockerfile/` — the eight method images;
- this README.

A dated backup of both the pre-grouping repository code and the moved code is in
`../ATAC_multiomics_backup_20261213/`.

## Layout

```text
result_atac/
├── Batch_run/                   # multi-run drivers for the deep-learning methods
└── Dockerfile/                  # images for the eight methods that had one

../../Benchmarked_tools/         # <- the methods and the preprocessing live here now
├── RNA/                         # 30 RNA-velocity tools
├── Spatial/                     # 7 spatial tools
└── Multiomics/                  # self-contained multi-omic branch
    ├── common.py                # canonical shared loader (+ a copy in each method)
    ├── README.md
    ├── <Method>/                # 9 wrappers, each with <Method>.py, common.py, README.md
    ├── ATAC_preprocessing/      # preprocess_atac.py, cistopic_r3.py, chromvar.R, datasets.tsv
    ├── patches/                 # DynaVelo / CRAK-Velo / InterVelo patches + licences
    └── _integration_notes/      # conventions and the runnable static checker
```

The agreed layout for `Benchmarked_tools/` is three branches — `RNA`, `Multiomics`,
`Spatial` — of which this delivery supplies `Multiomics`; the RNA and spatial branches
come from `../result_ds/`. Inside `Multiomics/` both the preprocessing and the notes are
kept next to the methods, so the branch can be moved as one folder.

## Methods

| Method | Wrapper | Extra input (from `ATAC_preprocessing/`) | Native velocity layer | Deep learning |
|---|---|---|---|---|
| MoFlow | `Benchmarked_tools/Multiomics/MoFlow/MoFlow.py` | `<dataset>_atac_preprocessed.h5ad` | `velo_s` | yes |
| ArchVelo | `Benchmarked_tools/Multiomics/ArchVelo/ArchVelo.py` | `<dataset>_atac_preprocessed.h5ad` | `velo_s` | yes |
| DynaVelo | `Benchmarked_tools/Multiomics/DynaVelo/DynaVelo.py` | `chromvar_dynavelo.h5ad` | `vx_pred_mean` | yes |
| CRAK-Velo | `Benchmarked_tools/Multiomics/CRAK-Velo/CRAK-Velo.py` | `cistopic.h5ad` | `velocity` | yes |
| MultiVeloVAE | `Benchmarked_tools/Multiomics/MultiVeloVAE/MultiVeloVAE.py` | `<dataset>_atac_preprocessed.h5ad` | `vae_velocity` | yes |
| InterVelo | `Benchmarked_tools/Multiomics/InterVelo/InterVelo.py` | `<dataset>_atac_preprocessed.h5ad` | `velocity` | yes |
| MultiVelo | `Benchmarked_tools/Multiomics/MultiVelo/MultiVelo.py` | `<dataset>_atac_preprocessed.h5ad` | `velo_s` | yes |
| scKINETICS | `Benchmarked_tools/Multiomics/scKINETICS/scKINETICS.py` | `<dataset>_sckinetics_da_peaks.bed` | `velocity` | yes |
| GraphVelo | `Benchmarked_tools/Multiomics/GraphVelo/GraphVelo.py` | `lsi.h5ad` | `velocity_gv` | yes |

The wrapper paths above are relative to the repository root (they are no longer under
`result_atac/`).

`Batch_run/` ships a driver for each of the five methods that were already driven in the
RNA delivery: `moflow_robust.py`, `dynavelo_robust.py`, `intervelo_robust.py`,
`multivelovae_robust.py`, `crakvelo_robust.py`. The other four are not driven because the
RNA delivery does not drive them either (ArchVelo, GraphVelo, MultiVelo) or because they
are superseded by the same entry point (MultiVelo is covered by the multi-omic wrapper).

`Dockerfile/` carries the eight images that existed for these methods (MoFlow, ArchVelo,
DynaVelo, CRAK-Velo, MultiVeloVAE, InterVelo, MultiVelo, scKINETICS). They were moved here
with the methods and keep their original conda environment names (`moflow`, `archvelo`,
`dynavelo`, `crakvelo`, `MultiVeloVAE`, `intervelo`, `multivelo`, `sckinetics`), so they
still match the `Installation` sections. They predate the ATAC rewrite and were **not
rebuilt** against this release; the recorded differences are MultiVeloVAE (image pins
Python 3.10.8, the benchmark example ran 3.11) and MultiVelo (benchmark environment name
`multivelo_handover`, image `multivelo`). GraphVelo has no image of its own here: the RNA
delivery's `../result_ds/Dockerfile/GraphVelo` installs the same checkout and covers the
multi-omic entry as well.

## Data contract

```text
/data/simdata/                     # mounted from the host
└── <dataset>/
    ├── <dataset>_rna.h5ad         # obs["cell_type"], obsm["X_umap"], spliced/unspliced
    ├── <dataset>_atac.h5ad        # peak counts, used by ATAC_preprocessing
    ├── <dataset>_atac_preprocessed.h5ad     # gene-level, from the preprocessing step
    ├── <dataset>_sckinetics_da_peaks.bed    # scKINETICS input
    ├── lsi.h5ad                             # from the preprocessing step
    ├── cistopic.h5ad                        # from the preprocessing step
    ├── chromvar_z.h5ad                      # from the preprocessing step
    └── chromvar_dynavelo.h5ad               # from the preprocessing step
```

The container path is `/data/simdata`; every script takes `--data-root` (default:
`$DATA_ROOT`, then `/data/simdata`) and `--output-root` (default: `results`).

## Usage

```bash
# 1) build the ATAC inputs from the RNA/ATAC pair
cd Benchmarked_tools/Multiomics/ATAC_preprocessing
python preprocess_atac.py 76_Mm_BrainE18 --data-root /data/simdata \
    --output-root /data/simdata --cistopic-source ./cisTopic-source \
    --motifs ./Vierstra_Individual_Motifs.rds --device cuda:0

# 2) fit one method
cd ../Multiomics
python DynaVelo/DynaVelo.py 76_Mm_BrainE18 --data-root /data/simdata \
    --source /opt/DynaVelo --output-root results

# 3) or drive the five deep-learning methods over all released datasets
cd ../../../newmethod/result_atac/Batch_run
INPUT_DIR=/data/simdata OUTPUT_DIR=./output/MoFlow python moflow_robust.py
```

## Conventions kept from the repository

- English only, no host-specific paths; the only fixed path is the container mount
  `/data/simdata` and the checkout locations are `--source` / environment variables.
- Every method exposes `run_<method>_analysis(...)` next to its CLI, so `Batch_run` can
  call it without shelling out.
- Every result keeps the native velocity layer, records it in
  `uns["benchmark_velocity_key"]`, and restores the released `obs["cell_type"]` and
  `obsm["X_umap"]` that the upstream fit may reorder or drop.
- One README per method with the fixed order: intro, Installation, Input Requirements,
  Output, Parameters, Usage, Notes.

## Validation scope

Static and unit-level checks only (`Benchmarked_tools/Multiomics/_integration_notes/03_verify.ps1`): Python parses, no
Chinese characters, no host-specific paths, README sections, the shared-result contract,
the per-method `run_*` entry points and the dataset table. **No Docker image was built,
no method was fitted and no H5AD result was produced here**; the reproductions follow the
released benchmark examples, and their numerical output depends on the pinned upstream
checkouts and on GPU/package versions.
