# scRNAKinetics

`scRNAKinetics.py` fits the upstream coarse-grained RNA kinetic model once per
dataset, using a CytoTRACE pseudotime prior.

## Install

Use Python 3.9 and install the following CPU configuration.

```bash
pip install 'numpy<2' scipy==1.11.4 anndata==0.10.8 scanpy==1.10.3 scvelo==0.3.3 cellrank==2.0.6
pip install RNAkinetics==0.2.4 jax==0.4.30 jaxlib==0.4.30 equinox==0.11.10 optax==0.2.4 chex==0.1.88
```

For `--device cuda`, install `jax[cuda12]==0.4.30` on a machine with a compatible
NVIDIA driver.

## Run

Download `scRNAKinetics.py`. Each H5AD must contain `X`, raw `spliced` and
`unspliced` layers, a label column in `obs`, and an embedding in `obsm`. Cell and
gene names must be unique. For real data, supply raw expression in `X`.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample_a,data/sample_a.h5ad,real,cell_type,X_umap
sample_b,data/sample_b.h5ad,sim,milestone,X_dimred
```

Paths can be absolute or relative to the CSV. Results are stored at
`results/<dataset_name>/<dataset_name>_scRNAKinetics.h5ad`.

```bash
python scRNAKinetics.py --metadata-file datasets.csv --output-dir results
```

Use `--overwrite` to refit existing results.

## Output

The result retains cell names, labels, and the requested coordinates. Native
gene-space layers include `alpha`, `beta`, `gamma`, `spliced_velocity`, and
`unspliced_velocity`. `obsm['spliced_velocity_<basis>']` is the scVelo
projection. The basis is the coordinate key without an initial `X_`.
`obs['ct_pseudotime']`, also stored as `obs['pseudotime']`, is the prior used
for fitting.

<details>
<summary>Preprocessing and model settings</summary>

- The [upstream CytoTRACE example](https://github.com/poseidonchan/scRNAkinetics/blob/9a0fc3d04f8fc3723b24652eae44af4c0a55da42/Experiments/scripts/ct_gastrulation.py) derives a prior from all-gene spliced moments and fits on a separately preprocessed expression matrix. The real benchmark uses `min_shared_counts=20`, 2,000 HVGs, 30-neighbor moments, coarse-grained groups supplied by `cluster_key`, and 2,000 optimizer iterations. Each observed group needs at least two distinct prior times.
- For `sim`, both preprocessing passes start from the supplied `X` and receive zero count and expression-cell thresholds. The CytoTRACE prior uses the all-gene pass, excluding constant genes when computing correlations. The separate kinetic fit uses the same 2,000-HVG target as `real`. The input `uns['top_genes']` is ignored. A single internal group matches the original simulated workflow and preserves input annotations in the result.
- The script stores the all-gene spliced moment sparsely for CytoTRACE. It aligns fitted layers back to input order before projecting on the original graph. The upstream coarse-grained API uses its SciPy solver when at most 100 genes are modeled, even when the JAX optimizer is requested. Model tolerances and pseudotime jitter come from the upstream solver.
- `--iterations`, `--seed`, and `--threads` control the run. On CPU, the upstream solver can use multiple workers across groups. Use `--threads 1` for a seeded single-process fit. CUDA uses one kinetic worker.

</details>
