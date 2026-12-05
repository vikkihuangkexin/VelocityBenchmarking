# cell2fate

Fit [cell2fate](https://github.com/BayraktarLab/cell2fate) once per real or simulated scRNA-seq dataset and export posterior-mean RNA velocity.

## Install

In a Python 3.9 environment:

```bash
python -m pip install 'git+https://github.com/BayraktarLab/cell2fate.git@c03d1ca0bb963f550001c6070d4986a61ec8456a'
```

A local upstream checkout can also be imported through `PYTHONPATH` in an environment with its dependencies installed.

## Input and run

Each H5AD requires count layers `spliced` and `unspliced`, the specified cluster column in `obs`, and existing finite 2D coordinates in `obsm`. The selected coordinates are preserved for velocity projection.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

Paths may be absolute or relative to the CSV. A one-row CSV runs one dataset. From the repository root:

```bash
python Benchmarked_tools/cell2fate/run_cell2fate.py \
  --metadata-file datasets.csv --output-dir results/cell2fate
```

## Output

`results/cell2fate/<dataset_name>/<dataset_name>_cell2fate.h5ad` contains `layers["Velocity"]`, `obsm["Velocity_<basis>"]`, and model time in `obs["Time (hours)"]`. The basis is the coordinate key without its `X_` prefix. Existing results are skipped unless `--overwrite` is set.

<details>
<summary>Preprocessing and training options</summary>

Real data uses `min_shared_counts=20`, a target of 2,000 highly variable genes, and a sampling cap of 100,000 cells per cluster. `--cells-per-cluster` changes the real-data cap. Simulated data uses `min_shared_counts=0` and retains all cells and genes for training. Upstream module initialization requires enough variable genes for Leiden clustering.

Defaults are 1,000 epochs, batch size 512, seed 42, and CPU execution. The options are `--epochs`, `--batch-size`, `--seed`, and `--use-gpu`. CUDA-enabled PyTorch is required for GPU training and posterior sampling.

</details>
