# DynaVelo Script

DynaVelo fits a coupled RNA/TF-accessibility model. The benchmark supplies scVelo
dynamics for the RNA side and the TF-level chromVAR matrix produced by
`../ATAC_preprocessing/` for the accessibility side. This script fits one released
dataset.

## Installation

```bash
conda create -n dynavelo python=3.9 -y
conda activate dynavelo
pip install anndata==0.10.2 scanpy==1.9.5 scvelo==0.2.4 torch
git clone https://github.com/karbalayghareh/DynaVelo.git /opt/DynaVelo
git -C /opt/DynaVelo checkout 0503dc0
git -C /opt/DynaVelo apply "$PWD/../patches/dynavelo.patch"
```

The patch in `Benchmarked_tools/Multiomics/patches/` uses online moments to reduce
the evaluation memory; its licence notice is stored beside it.

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `chromvar_dynavelo.h5ad` from `../ATAC_preprocessing/`: cell-by-TF deviation scores with
  the TF names in `var["TF"]`.

## Output

```text
results/
└── dynavelo/
    └── 76_Mm_BrainE18/
        ├── rna_scvelo.h5ad     # cached scVelo dynamics (reused on re-runs)
        ├── model.pth
        ├── motif_velocity.h5ad # motif-level prediction
        └── velocity.h5ad       # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `vx_pred_mean`
layer, records it in `uns["benchmark_velocity_key"]` and adds
`obsm["vx_pred_mean_umap"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/dynavelo/<dataset>`. Default: `results`
- `--threads`: scVelo jobs for the dynamics and velocity graph. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted
- `--source`: DynaVelo checkout containing `dynavelo/` (required for a real run)
- `--genes-of-interest`: optional text file with one gene per line; those genes are
  added to the model gene set

## Usage

```bash
python DynaVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/DynaVelo
python DynaVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/DynaVelo \
    --genes-of-interest genes.txt
```

## Notes

- The scVelo side runs `recover_dynamics` on all genes, then differential velocity,
  the velocity graph and latent time; the result is cached in `rna_scvelo.h5ad`.
- The model gene set is the union of HVGs, scVelo velocity genes, expressed TFs from
  the motif catalogue and the optional genes of interest.
- Upstream DynaVelo writes to `../log` and `../checkpoints`, so the fit runs inside
  `<result>/work` under a file lock.
- Random state is fixed (`torch.manual_seed(0)`, `RandomState(0)`, 10 percent test
  split), matching the original example.
- The upstream example imports `fcntl` for the result lock, so this entry runs on Linux
  (the container) and is not importable on Windows. The import is kept at module level to
  stay faithful to the upstream driver.
