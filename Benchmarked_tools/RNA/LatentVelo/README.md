# LatentVelo

`LatentVelo.py` fits the annotated LatentVelo model once per dataset.

## Install

Use Python 3.9 and install PyTorch for your CPU or CUDA device. The benchmark
uses PyTorch 2.6.0 and the pinned LatentVelo source below.

```bash
pip install 'numpy<2' scipy==1.11.4 scikit-learn==1.6.0 anndata==0.10.8 scanpy==1.10.3 scvelo==0.3.3 torchdiffeq==0.2.5
pip install scvi-tools==1.1.6.post2 jax==0.4.30 jaxlib==0.4.30 flax==0.8.5 optax==0.2.4 chex==0.1.88
pip install 'git+https://github.com/Spencerfar/LatentVelo.git@3cdf02946e53411aad68700ea0bba1254c48ec54'
```

## Run

Download `LatentVelo.py`. Each H5AD must contain `X`, raw splicing count layers
`spliced` and `unspliced`, a label column in `obs`, and an existing embedding in
`obsm`. Cell and gene names must be unique. Put the inputs in a CSV such as

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample_a,data/sample_a.h5ad,real,cell_type,X_umap
sample_b,data/sample_b.h5ad,sim,milestone,X_dimred
```

Paths can be absolute or relative to the CSV. The script saves one H5AD per row
at `results/<dataset_name>/<dataset_name>_LatentVelo.h5ad`.

```bash
python LatentVelo.py --metadata-file datasets.csv --output-dir results
```

Use `--device cuda` for a visible GPU and `--overwrite` to refit existing results.

## Output

The output retains input cell names, labels, and the requested coordinates.
`layers['spliced_velocity']` and `layers['unspliced_velocity']` are native
**latent-space** velocities with 20 columns. `uns['modeled_gene_names']` lists
training genes. `obs['latent_time']` is model time, also available as
`obs['pseudotime']`.

The runner computes a scVelo graph and stores the spliced velocity projection in
`obsm['spliced_velocity_<basis>']`. The basis is the coordinate key without an
initial `X_`, so `X_umap` produces `spliced_velocity_umap`.

<details>
<summary>Preprocessing, model settings, and compatibility</summary>

- The [upstream annotated workflow](https://github.com/Spencerfar/LatentVelo/blob/3cdf02946e53411aad68700ea0bba1254c48ec54/paper_notebooks/Hindbrain.ipynb) uses spliced expression as `X`, library normalization, 30-neighbor moments, AnnotVAE, and latent-state reconstruction. Here the real benchmark uses `min_shared_counts=20`, 2,000 HVGs, 50 epochs, batch size 1,000, gradient clipping at 100, and seed 521. The constructor uses the installed AnnotVAE defaults.
- In `sim`, count and expression-cell thresholds are zero. The upstream 2,000-HVG target still applies and `uns['top_genes']` is ignored. The original simulation workflow fits one annotation group internally. Input labels are retained in the result. LatentVelo uses its velocity-gene mask for the correlation regularizer within the modeled gene set.
- The runner reproduces the upstream per-layer library normalization with CSR matrices and leaves empty rows at zero. A positive median library size per splicing layer is required. Compatibility adapters translate legacy encoder and scheduler arguments and route the pinned workflow's explicit CUDA calls to CPU in `--device cpu` mode.
- `--epochs`, `--batch-size`, `--seed`, and `--threads` control the run. The columns of a latent velocity layer correspond to latent coordinates. Use these layers with latent-space metrics or use the projected vectors with embedding-space metrics.

</details>
