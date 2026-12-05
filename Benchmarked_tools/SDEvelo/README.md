# SDEvelo

Run SDEvelo 0.2.12 on real or simulated scRNA counts. Install
[SDEvelo](https://github.com/Liao-Xu/SDEvelo) with its PyTorch dependencies, and
use scVelo 0.3.4 for the explicit preprocessing steps in this runner.

```bash
python -m pip install 'sdevelo==0.2.12' 'scvelo==0.3.4' torchsde
```

## Run

Each H5AD needs counts in `X` and in the `spliced` and `unspliced` layers, one
annotation column in `obs`, and finite 2D coordinates in `obsm`. Paths in the CSV
are relative to the CSV file. Use a unique name for each dataset.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

```bash
python SDEvelo.py --metadata-file datasets.csv --output-dir results
```

For one file, use `--input` with `--modality real|sim`, `--cluster-key`, and
`--dimred-key`. The default device is CPU. Use `--gpu 0` for the first visible
CUDA device, `--jobs` to set velocity-graph parallelism, or `--n-epochs` to change
the training length. Use `--overwrite` to replace an existing result.

## Output

Each dataset writes `results/<dataset_name>/adata.h5ad` with
`layers['sde_velocity']`, `obsm['sde_velocity_<basis>']` projected by scVelo on
the supplied coordinates, and `obs['latent_time']` (also saved as
`obs['pseudotime']`). For `X_dimred`, the projection key is
`sde_velocity_dimred`.

<details>
<summary>Preprocessing</summary>

Real data use a 20 shared-count minimum and up to 2,000 highly variable
genes. Simulated data use a zero shared-count minimum and no HVG cap.
Both modes normalize counts and compute expression-space neighbors and
moments before training. Existing cell annotations and supplied projection
coordinates are retained.

</details>
