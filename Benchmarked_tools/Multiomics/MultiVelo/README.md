# MultiVelo Script

MultiVelo fits the coupled RNA/chromatin switch model with a shared latent time. The
benchmark starts from the prepared gene-level chromatin matrix and uses the upstream
dynamics fitter on one released dataset.

## Installation

```bash
conda create -n multivelo python=3.9 -y
conda activate multivelo
pip install anndata==0.8.0 scanpy==1.9.8 scvelo==0.2.5 MultiVelo==0.1.5
```

The benchmark environment was recorded as `multivelo_handover`; the conda environment in
the shipped image is named `multivelo`, so that is the name used here.

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `<dataset>_atac_preprocessed.h5ad`, the gene-level chromatin matrix.

## Output

```text
results/
└── multivelo/
    └── 76_Mm_BrainE18/
        └── velocity.h5ad       # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `velo_s` layer,
records it in `uns["benchmark_velocity_key"]` and adds `obsm["velo_s_umap"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/multivelo/<dataset>`. Default: `results`
- `--threads`: parallel jobs of `recover_dynamics_chrom`. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted
- `--source`: directory containing the `multivelo` package (required for a real run)

## Usage

```bash
python MultiVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/multivelo
python MultiVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/multivelo --check-inputs
```

## Notes

- The fit uses `max_iter=5`, `init_mode="invert"`, `n_anchors=500` and the per-cell-type
  colour table required by the upstream plotting helpers, exactly as the original
  example.
- The benchmark used a local 0.1.5 copy with a sparse raw-peak aggregation update; this
  script starts at the prepared gene-level matrix, so that update is not needed.
- The working directory is switched to the result folder before fitting because
  upstream MultiVelo writes relative artefacts.
