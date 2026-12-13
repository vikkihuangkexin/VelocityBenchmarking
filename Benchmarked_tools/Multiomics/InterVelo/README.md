# InterVelo Script

InterVelo fits a neural ODE over the spliced, unspliced and chromatin layers. This
script fits one released multiome dataset and writes the fitted velocity.

## Installation

```bash
conda create -n intervelo python=3.11 -y
conda activate intervelo
pip install anndata==0.12.10 scanpy==1.11.5 scvelo==0.3.4 torch
git clone https://github.com/yurouwang-rosie/InterVelo.git /opt/InterVelo
git -C /opt/InterVelo checkout 305400c
git -C /opt/InterVelo apply "$PWD/../patches/intervelo.patch"
```

The patch carries the benchmark's multiome input handling and the velocity graph
thread settings; its licence notice is stored beside it.

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `<dataset>_atac_preprocessed.h5ad`, the gene-level chromatin matrix.

The chromatin values are paired by gene identifier before fitting.

## Output

```text
results/
└── intervelo/
    └── 76_Mm_BrainE18/
        ├── model/
        └── velocity.h5ad       # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `velocity` layer,
records it in `uns["benchmark_velocity_key"]` and adds `obsm["velocity_umap"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/intervelo/<dataset>`. Default: `results`
- `--threads`: velocity graph jobs and backend threads. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted
- `--source`: directory containing the `InterVelo` package (required for a real run)

## Usage

```bash
python InterVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/InterVelo
python InterVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/InterVelo --check-inputs
```

## Notes

- Training uses the upstream defaults with `n_latent=20`, `pred_unspliced=False`,
  batch size `min(1024, cells)`, a 0.1 validation split and the `threading` velocity
  graph backend; only the seed (42) and the thread count are fixed here.
- `autoset_coeff_s` sets the spliced Pearson coefficient from the fitted data, as the
  original example does.
- `sc.pp.moments` uses 30 neighbours through the shared loader.
