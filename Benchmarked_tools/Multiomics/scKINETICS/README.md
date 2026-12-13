# scKINETICS Script

scKINETICS fits a kinetic model with TF-target annotations derived from the
differential peak BED, then builds the velocity graph. This script fits one released
dataset.

## Installation

```bash
git clone https://github.com/sd68515/scKINETICS_py311_r441.git /opt/scKINETICS
git -C /opt/scKINETICS checkout 980118e
conda env create -f /opt/scKINETICS/environment.yml
conda activate py311-r441-mm39
```

The first run downloads the requested assembly into `/opt/scKINETICS/genomes/`, so the
checkout must be writable.

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
  `obsm["X_pca"]` is used when present, otherwise PCA is recomputed. The spliced and
  unspliced layers are optional for this method.
- `<dataset>_sckinetics_da_peaks.bed`: three columns `chrom`, `chromStart`, `chromEnd`,
  with or without a header row. Peaks outside `(0, 2000)` bp are dropped.

## Output

```text
results/
└── sckinetics/
    └── 76_Mm_BrainE18/
        └── velocity.h5ad       # benchmark result
```

`velocity.h5ad` keeps the native `velocity` layer, records it in
`uns["benchmark_velocity_key"]`, stores `obsm["velocity_umap"]`, and keeps the scKINETICS
internals (`uns["sckinetics_params"]`, `uns["sckinetics_curves"]`,
`obsp["sckinetics_T"]`, `layers["sckinetics_alpha"]` / `beta`). The file is written with
gzip compression because it carries the per-cell-type matrices.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/sckinetics/<dataset>`. Default: `results`
- `--threads`: EM / graph jobs. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted
- `--source`: scKINETICS checkout containing `sckinetics/` (required for a real run)
- `--genome`: override the assembly (`mm10`, `mm39`, `hg38`). Default: resolved per dataset

## Usage

```bash
python scKINETICS.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/scKINETICS
python scKINETICS.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/scKINETICS \
    --genome mm10
```

## Notes

- The default assembly is `hg38` for `_Hs_` datasets, `mm39` otherwise, except the
  eight datasets that were benchmarked on `mm10` (76, 77, 82, 83, 84, 88, 89, 91).
- Motif calling uses `pvalue=1e-10` and the target annotations are prepared per cell
  type; the EM then runs with `maxiter=20`, `tol=0.005`, `knn=50`, `sigma=5.0` and
  `sigma_prior=1.0`.
- BLAS threads are pinned to 1 at import time (the upstream script does the same) to
  keep the EM deterministic; the working directory is switched to the checkout so the
  genome cache is found.
- If scVelo cannot build the compatibility graph, the method still writes the result and
  only warns.
