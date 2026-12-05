# NeuroVelo

Fit [NeuroVelo](https://github.com/idriskb/NeuroVelo) once per real or simulated scRNA-seq dataset.

## Install

In a Python 3.9 environment:

```bash
python -m pip install neurovelo==1.2.0
```

A local upstream checkout can also be imported through `PYTHONPATH` in an environment with its dependencies installed.

## Input and run

Each H5AD requires count layers `spliced` and `unspliced`, the specified annotation column in `obs`, and existing finite 2D coordinates in `obsm`. The selected coordinates are preserved for velocity projection.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

Paths may be absolute or relative to the CSV. A one-row CSV runs one dataset. From the repository root:

```bash
python Benchmarked_tools/NeuroVelo/run_neurovelo.py \
  --metadata-file datasets.csv --output-dir results/neurovelo
```

**GPU training requires `--use-gpu` and CUDA-enabled PyTorch.** The upstream `Trainer` signature defaults to `use_gpu=False`. The flag explicitly passes `use_gpu=True`; velocity decoding and projection use CPU.

## Output

`results/neurovelo/<dataset_name>/<dataset_name>_neurovelo.h5ad` contains `layers["spliced_velocity"]`, `obsm["spliced_velocity_<basis>"]`, and scVelo pseudotime in `obs["spliced_velocity_pseudotime"]`. The basis is the coordinate key without its `X_` prefix. Existing results are skipped unless `--overwrite` is set.

<details>
<summary>Preprocessing and training options</summary>

Real data uses `min_shared_counts=20` and a target of 2,000 highly variable genes. Simulated data uses zero count and detection thresholds and retains at most 2,000 highly variable genes, breaking cutoff ties by input gene order. Both modes normalize and log-transform the count layers.

Defaults are 100 epochs, batch size 100, ODE and VAE hidden sizes 100, latent size 50, and seed 0. The options are `--epochs`, `--batch-size`, `--n-ode-hidden`, `--n-vae-hidden`, `--n-latent`, and `--seed`. `--n-jobs` controls velocity-graph workers (default 1).

</details>
