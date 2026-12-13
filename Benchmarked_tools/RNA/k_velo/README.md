# κ-velo

Fit [κ-velo](https://github.com/ValerieMarot/velocity_package) to spliced and
unspliced RNA counts. Install the model package and scVelo in the same
environment, for example Python 3.12 with NumPy 1.x.

```bash
python -m pip install 'git+https://github.com/ValerieMarot/velocity_package.git@957a11f7ea420b5f33fc2fdaa1c28c647a8ac004' \
  'numpy<2' 'anndata<0.12' 'scanpy==1.10.4' 'scvelo==0.3.4' 'joblib>=1.3'
```

## Run

Supply H5AD files with `spliced` and `unspliced` count layers, an annotation
column in `obs`, and finite 2D coordinates in `obsm`. The fit requires more than
100 cells. CSV paths resolve relative to the CSV file.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

```bash
python k_velo.py --metadata-file datasets.csv --output-dir results
```

For one file, use `--input` with `--modality real|sim`, `--cluster-key`, and
`--dimred-key`. Set `--jobs` for CPU parallelism. Use `--overwrite` to replace an
existing result.

## Output

Each dataset writes `results/<dataset_name>/adata.h5ad` with kinetic estimates
in `var`, `layers['velocity']`, and scVelo-derived
`obsm['velocity_<basis>']` and `obs['velocity_pseudotime']`. The latter is also
saved as `obs['pseudotime']`.

<details>
<summary>Filtering and imputation</summary>

Real data use up to 1,000 Pearson-residual HVGs and require a maximum count
above 3 in both layers. Simulated data skip HVG and `top_genes` subsetting
and use a count threshold of 0. Genes with no signal in one or both layers or
unusable kinetic estimates cannot contribute a velocity vector. Both
layers use combined L1 normalization and a shared unspliced-PCA neighborhood
for imputation.

</details>
