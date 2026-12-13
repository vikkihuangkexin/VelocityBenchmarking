# CRAK-Velo Script

CRAK-Velo couples the RNA kinetics with peak-level cisTopic factors through
peak-to-gene links. The benchmark supplies the cisTopic factors produced by
`../ATAC_preprocessing/` and the method's own configuration file. This script fits one
released dataset.

## Installation

```bash
conda create -n crakvelo python=3.8 -y
conda activate crakvelo
pip install anndata==0.8.0 scanpy==1.8.2 scvelo==0.2.5 tensorflow==2.13.1
apt-get install -y bedtools
git clone https://github.com/StatBiomed/CRAK-Velo.git /opt/CRAK-Velo
git -C /opt/CRAK-Velo checkout 938ba27
git -C /opt/CRAK-Velo apply "$PWD/../patches/crakvelo.patch"
```

The patch handles missing gene coordinates and Ensembl gene identifiers; its licence
notice is stored beside it in `Benchmarked_tools/Multiomics/patches/`.

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `cistopic.h5ad` from `../ATAC_preprocessing/` with `obsm["cell_topic"]`,
  `varm["peak_topic"]` and the peak coordinates `var["chrom"]`, `var["chromStart"]`,
  `var["chromEnd"]`.

Gene coordinates are taken from the RNA `var` columns `Chromosome` / `Start` / `End`
when present. Dataset `78_Hs_Brain` borrows them from the project hg38 reference in
`75_Hs_Blood`, as the original example does.

## Output

```text
results/
└── crakvelo/
    └── 76_Mm_BrainE18/
        ├── config.json
        ├── peak_gene_links.npz
        └── velocity.h5ad       # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `velocity`
layer, records it in `uns["benchmark_velocity_key"]` and adds
`obsm["velocity_umap"]`. The retained peak-gene link matrix is recorded in
`uns["benchmark_*"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/crakvelo/<dataset>`. Default: `results`
- `--threads`: threads for the velocity graph projection. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted
- `--source`: the CRAK-Velo checkout's `crak-velo/` subdirectory (required for a real run)

## Usage

```bash
python CRAK-Velo.py 76_Mm_BrainE18 --data-root /data/simdata \
    --source /opt/CRAK-Velo/crak-velo
python CRAK-Velo.py 76_Mm_BrainE18 --data-root /data/simdata \
    --source /opt/CRAK-Velo/crak-velo --check-inputs
```

## Notes

- The run parameters live in `crakvelo.json` next to the script (10,000 epochs,
  learning rate 0.01, `reg_threshold` 1, seed 42); they are written to the result
  folder as `config.json` for provenance.
- Peak-gene links are rebuilt from the coordinate intersections and the
  `reg_threshold` filter before the model is created; the link matrix is saved.
- cisTopic accessibility is reconstructed as `cell_topic @ peak_topic.T` for the
  retained peaks.
