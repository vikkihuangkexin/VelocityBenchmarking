# Pyro-Velocity

`pyro_velocity.py` fits Pyro-Velocity model1 once per dataset with the upstream
preprocessing, training, and posterior analysis functions.

## Install

Use Python 3.11 and install PyTorch for your CPU or CUDA device, then install
[Pyro-Velocity 0.4.5](https://pypi.org/project/pyrovelocity/0.4.5/).

```bash
pip install pyrovelocity==0.4.5 scvi-tools==1.1.1 anndata==0.10.5 scanpy==1.11.1 scvelo==0.3.3 mlflow==3.4.0 numpy==1.26.4 jax==0.5.3 jaxlib==0.5.3
```

## Run

Download `pyro_velocity.py`. Each H5AD must contain `X`, raw integer-valued
non-negative `spliced` and `unspliced` layers, an annotation in `obs`, and an
embedding in `obsm`. Cell and gene names must be unique. For real data, supply
raw expression in `X`.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample_a,data/sample_a.h5ad,real,cell_type,X_umap
sample_b,data/sample_b.h5ad,sim,milestone,X_dimred
```

Paths can be absolute or relative to the CSV. Results are stored at
`results/<dataset_name>/<dataset_name>_pyro_velocity.h5ad`.

```bash
python pyro_velocity.py --metadata-file datasets.csv --output-dir results
```

Use `--device cuda` for a visible GPU and `--overwrite` to refit existing results.

## Output

The output keeps the input cells, their annotation, and the requested embedding.
`var_names` identify the modeled genes. `layers['velocity_pyro']` and
`obsm['velocity_pyro_<basis>']` are the upstream posterior mean vector field in
gene and embedding space. The basis is the coordinate key without an initial
`X_`. `obs['pseudotime']` is the mean posterior `cell_time` over the same draws.

<details>
<summary>Preprocessing and model settings</summary>

- The [upstream 0.4.5 workflow](https://github.com/pyrovelocity/pyrovelocity/blob/v0.4.5/src/pyrovelocity/tasks/preprocess.py) retains raw splicing layers for the Poisson likelihood and operates on normalized, log-transformed `X` and smoothed splicing layers for neighborhood and scVelo dynamics calculations. The runner computes raw library sizes by sparse summation. Count maxima, neighbor construction, and the model's inference criteria remain in the upstream functions.
- For `real`, this benchmark starts at `min_shared_counts=30` and 2,000 HVGs, and trains on up to 200 genes ranked by `fit_likelihood`. Upstream preprocessing may relax the shared-count threshold to 5 when too few genes pass. Cell subsampling and the optional CytoTRACE pass are disabled. The model uses `auto_t0_constraint`, `offset=False`, 300 epochs, and seed 42. It draws 30 posterior samples and uses the first four for the velocity field and pseudotime.
- For `sim`, `X` is built from `spliced + unspliced` before applying the upstream normalization and log transform. Preliminary count and expression-cell thresholds are zero. As in `real`, scVelo targets 2,000 HVGs and the benchmark passes up to 200 genes ranked by `fit_likelihood` to the Pyro fit. The input `uns['top_genes']` is ignored.
- `--epochs`, `--seed`, `--threads`, and `--batch-size` control the run. `--batch-size -1` uses the entire dataset per batch. Modeling every simulated gene can be memory-intensive. The upstream QC reports and loss plot are temporary.

</details>
