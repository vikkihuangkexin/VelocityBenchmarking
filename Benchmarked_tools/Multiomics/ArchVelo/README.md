# ArchVelo Script

ArchVelo denoises the chromatin layer with an archetypal analysis pass and then fits
the coupled RNA/chromatin kinetics on the denoised accessibility. This script fits one
released multiome dataset.

## Installation

```bash
conda create -n archvelo python=3.11 -y
conda activate archvelo
pip install anndata==0.9.2 scanpy==1.9.8 scvelo==0.3.2
git clone https://github.com/pritykinlab/ArchVelo.git /opt/ArchVelo
git -C /opt/ArchVelo checkout e4eb4f5
git clone https://github.com/MariaAvdeeva/MultiVelo-for-ArchVelo.git /opt/MultiVelo-for-ArchVelo
git -C /opt/MultiVelo-for-ArchVelo checkout b55b026
```

## Input Requirements

The dataset folder `<data-root>/<dataset>/` must contain:

- `<dataset>_rna.h5ad` with `layers["spliced"]`, `layers["unspliced"]`,
  `obs["cell_type"]` and a two-column `obsm["X_umap"]`.
- `<dataset>_atac_preprocessed.h5ad`, the gene-level chromatin matrix.

Both objects must share unique cell barcodes and gene identifiers.

## Output

```text
results/
└── archvelo/
    └── 76_Mm_BrainE18/
        ├── archetypes/                        # cell_on_peaks / peak_on_peaks scores
        ├── model/multivelo_result_denoised_chrom.h5ad
        └── velocity.h5ad                      # benchmark result
```

`velocity.h5ad` keeps the released labels and UMAP, stores the native `velo_s` layer,
records it in `uns["benchmark_velocity_key"]` and adds `obsm["velo_s_umap"]`.

## Parameters

- `dataset`: dataset folder name. Default: `76_Mm_BrainE18`
- `--data-root`: directory containing one folder per dataset. Default: `$DATA_ROOT` or `/data/simdata`
- `--output-root`: results are written to `<output-root>/archvelo/<dataset>`. Default: `results`
- `--threads`: passed to `apply_ArchVelo(..., n_jobs=...)`. Default: 4
- `--check-inputs`: only inspect the inputs and barcode coverage; no model is fitted

## Usage

```bash
python ArchVelo.py 76_Mm_BrainE18 --data-root /data/simdata --output-root results
python ArchVelo.py 76_Mm_BrainE18 --data-root /data/simdata --check-inputs
```

## Notes

- The archetypal analysis runs once: when
  `model/multivelo_result_denoised_chrom.h5ad` already exists the script reuses it and
  calls `apply_ArchVelo` instead of `apply_ArchVelo_full`.
- The chromatin layer is densified before the archetype pass, as the upstream example
  requires; this is the main memory cost of the method.
- HVG selection, moments (50 neighbours) and the shared result writer live in
  `Benchmarked_tools/Multiomics/common.py`.
