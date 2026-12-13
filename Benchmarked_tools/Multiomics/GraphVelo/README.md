# GraphVelo Script

GraphVelo builds a coupled RNA/ATAC graph, uses the ATAC LSI embedding for the joint
neighbourhood graph and fits the velocity on the MacK-ranked core genes. This script
fits the multi-omic variant on one released dataset.

## Installation

```bash
conda create -n graphvelo python=3.8 -y
conda activate graphvelo
pip install anndata==0.9.2 scanpy==1.9.8 scvelo==0.2.5 torch
git clone https://github.com/xing-lab-pitt/GraphVelo.git /opt/GraphVelo
git -C /opt/GraphVelo checkout 0d2bb4e
```

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `layers["Mc"]`, `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `lsi.h5ad` from `../ATAC_preprocessing/`: the cell-by-component ATAC LSI embedding.

## Output

```text
results/
└── graphvelo/
    └── 76_Mm_BrainE18/
        └── velocity.h5ad       # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `velocity_gv`
layer, records it in `uns["benchmark_velocity_key"]` and adds
`obsm["velocity_gv_umap"]`. The chromatin velocity is also kept as
`layers["velocity_c"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/graphvelo/<dataset>`. Default: `results`
- `--threads`: scVelo jobs and GraphVelo training jobs. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted
- `--source`: GraphVelo checkout containing `graphvelo/` (required for a real run)

## Usage

```bash
python GraphVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/GraphVelo
python GraphVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/GraphVelo --check-inputs
```

## Notes

- The LSI embedding is dense and is stored as `obsm["X_lsi"]`; the joint graph is built
  with `gen_wnn(k=50)` and the chromatin layer is smoothed over that graph.
- scVelo dynamics, velocity, the velocity graph and latent time run on the joint graph;
  MacK scores then rank the core genes and the top 100 are used by `GraphVelo`.
- `velocity_c` (chromatin) and `velocity_gv_umap` are kept in addition to the benchmark
  layer so the projections can be inspected later.
- This is the multi-omic entry only. The RNA-only GraphVelo wrapper stays in
  `Benchmarked_tools/RNA/GraphVelo/` of the RNA delivery.
