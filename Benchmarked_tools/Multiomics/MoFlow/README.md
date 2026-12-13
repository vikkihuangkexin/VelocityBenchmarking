# MoFlow Script

MoFlow couples the spliced/unspliced RNA kinetics with gene-level chromatin
accessibility in a normalizing flow. This script fits one released multiome dataset
and writes the fitted velocity.

## Installation

```bash
conda create -n moflow python=3.7 -y
conda activate moflow
pip install MoFlow==0.1.1 importlib-metadata anndata==0.8.0 scanpy==1.9.3 scvelo==0.2.5
```

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `<dataset>_atac_preprocessed.h5ad`, a gene-level chromatin matrix indexed by the
  same gene identifiers as the RNA object.

Both files must have unique cell barcodes; the ATAC object is reordered to the RNA
order before fitting.

## Output

```text
results/
└── moflow/
    └── 76_Mm_BrainE18/
        ├── model_velocity.h5ad   # the upstream MoFlow fit
        └── velocity.h5ad         # benchmark result
```

`velocity.h5ad` keeps the released `obs["cell_type"]` and `obsm["X_umap"]`, stores the
native `velo_s` layer, records it in `uns["benchmark_velocity_key"]` and adds the
projected `obsm["velo_s_umap"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/moflow/<dataset>`. Default: `results`
- `--threads`: threads passed to `model.velocity(n_jobs=...)`. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted

## Usage

```bash
python MoFlow.py 76_Mm_BrainE18 --data-root /data/simdata --output-root results
python MoFlow.py 76_Mm_BrainE18 --data-root /data/simdata --check-inputs
python MoFlow.py 76_Mm_BrainE18 --data-root /data/simdata --threads 8
```

## Notes

- The shared loader is `Benchmarked_tools/Multiomics/common.py`; it selects up to
  2,000 HVGs, keeps the genes present in both modalities and computes scVelo moments
  with 40 neighbours, matching the original example.
- MoFlow is the one method pinned to Python 3.7, so the loader shims
  `importlib.metadata` with `importlib_metadata`.
- Model checkpoints stay in the result folder, so a re-run reuses the fitted state.
