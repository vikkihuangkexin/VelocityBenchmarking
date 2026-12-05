# VeloAE

`VeloAE.py` fits the VeloAE graph autoencoder once per dataset and exports its
latent-space velocity.

## Install

Use Python 3.9 and install PyTorch 2.5.1 for your CPU or CUDA device. Install the
benchmark dependencies and the [pinned VeloAE 0.2.0 source](https://github.com/qiaochen/VeloAE/tree/2998bafddcd22de47555ba4fb878ab948a15728a).

```bash
pip install 'numpy<2.1' scipy==1.13.1 anndata==0.10.9 scanpy==1.10.3 scvelo==0.3.3 scikit-learn==1.6.1 torch-geometric==2.6.1
pip install 'git+https://github.com/qiaochen/VeloAE.git@2998bafddcd22de47555ba4fb878ab948a15728a'
```

## Run

Download `VeloAE.py`. Each H5AD must contain `X`, raw `spliced` and `unspliced`
layers, an annotation in `obs`, and an embedding in `obsm`. Cell and gene names
must be unique. For real data, supply raw expression in `X`.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample_a,data/sample_a.h5ad,real,cell_type,X_umap
sample_b,data/sample_b.h5ad,sim,milestone,X_dimred
```

Paths can be absolute or relative to the CSV. Results are stored at
`results/<dataset_name>/<dataset_name>_veloae.h5ad`.

```bash
python VeloAE.py --metadata-file datasets.csv --output-dir results
```

Use `--device cuda` for a visible GPU and `--overwrite` to refit existing results.

## Output

The result retains cell names, labels, and the requested coordinates. The native
`layers['velocity']` is a 100-dimensional **latent-space** array.
`uns['modeled_gene_names']` lists the input genes used to train the model.

scVelo computes `obsm['velocity_<basis>']` and
`obs['velocity_pseudotime']` from the latent velocity graph. The basis is the
coordinate key without an initial `X_`. The derived time is also stored in
`obs['pseudotime']` and can be undefined for some disconnected cells.

<details>
<summary>Preprocessing, model settings, and compatibility</summary>

- The [upstream initialization](https://github.com/qiaochen/VeloAE/blob/2998bafddcd22de47555ba4fb878ab948a15728a/veloproj/util.py) uses `min_shared_counts=30`, 2,000 HVGs, 30-neighbor splicing moments, and an initial stochastic scVelo velocity. The real benchmark retains those settings. It uses the expression neighbor graph (`X`), temperature 5, offset fitting for latent velocity, a learning rate of `1e-5`, 10,000 epochs, and seed 42. The epoch budget follows the benchmark wrapper.
- For `sim`, `X` is built from `spliced + unspliced` before upstream normalization. The upstream filtering call receives zero count and expression-cell thresholds and retains its 2,000-HVG target. The input `uns['top_genes']` is ignored. Stochastic velocity fitting and latent velocity regression apply their usual criteria.
- The compatibility adapter recovers upstream kNN indices from the Scanpy 1.10 sparse distance graph. It caps PCA components on small matrices, preserving the default component count when the dimensions allow it.
- `--epochs`, `--seed`, and `--threads` control the run. The native velocity columns belong to the VeloAE latent space. Training checkpoints and the loss plot are temporary.

</details>
