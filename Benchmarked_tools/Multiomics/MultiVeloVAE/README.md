# MultiVeloVAE Script

MultiVeloVAE fits a variational autoencoder over the spliced, unspliced and chromatin
layers. This script fits one released multiome dataset and writes the fitted velocity.

## Installation

```bash
conda create -n MultiVeloVAE python=3.10.8 -y
conda activate MultiVeloVAE
pip install anndata==0.12.19 scanpy==1.11.5 scvelo==0.3.4
pip install MultiVeloVAE==0.1.0
```

The benchmark server ran this method on Python 3.11; the shipped image pins 3.10.8. Both
satisfy the upstream requirement, but the image has not been rebuilt against the 3.11
environment recorded for the other ATAC examples.

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `<dataset>_atac_preprocessed.h5ad`, the gene-level chromatin matrix.

## Output

```text
results/
└── multivelovae/
    └── 76_Mm_BrainE18/
        ├── model/                  # saved encoder/decoder weights
        ├── model_diagnostics/      # training figures
        ├── model_velocity.h5ad     # the upstream VAEChrom export
        └── velocity.h5ad           # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `vae_velocity`
layer, records it in `uns["benchmark_velocity_key"]` and adds
`obsm["vae_velocity_umap"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/multivelovae/<dataset>`. Default: `results`
- `--threads`: threads for the velocity graph projection. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted

## Usage

```bash
python MultiVeloVAE.py 76_Mm_BrainE18 --data-root /data/simdata --output-root results
python MultiVeloVAE.py 76_Mm_BrainE18 --data-root /data/simdata --check-inputs
```

## Notes

- Random state is fixed (`torch.manual_seed(2022)`, `np.random.seed(2022)`).
- `model_velocity.h5ad` is reused when it matches the input cells and already carries
  `vae_velocity`.
- The result writer has three fallbacks specific to this method: it relaxes neighbour
  rows whose stored distances are all zero, projects only finite nonzero velocity genes
  when the VAE velocity mask is empty, and zeroes the UMAP displacement of cells with no
  outgoing transition. Each fallback logs the affected count.
