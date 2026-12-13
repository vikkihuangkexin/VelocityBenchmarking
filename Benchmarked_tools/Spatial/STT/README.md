# STT

Run STT on scRNA or spatial RNA counts using the
[benchmark source fork](https://github.com/sd68515/STT_benchmark). Install its
dependencies, including CellRank, Scanpy, and scVelo 0.3.4. Put the fork's
`example_notebooks` directory on `PYTHONPATH` so the runner can import `stt`.

```bash
git clone https://github.com/sd68515/STT_benchmark.git
export PYTHONPATH="$PWD/STT_benchmark/example_notebooks:$PWD/STT_benchmark/example_notebooks/stt/pl${PYTHONPATH:+:$PYTHONPATH}"
```

## Run

Each H5AD needs `spliced` and `unspliced` layers, an annotation column in `obs`
with at least two states, and finite 2D coordinates in `obsm`. CSV paths
resolve relative to the CSV file.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

```bash
python STT.py --metadata-file datasets.csv --output-dir results
```

For one file, use `--input` with `--modality`, `--cluster-key`, and
`--dimred-key`. Use `--overwrite` to replace an existing result.

## Output

Each dataset writes `results/<dataset_name>/adata_aggr.h5ad`. The joint
unspliced and spliced features retain STT's `_u` suffix for the unspliced block.
Use `layers['vj']` for joint velocity, `layers['Ms']` for the paired moments,
and `var['stt_source_gene']` and `var['stt_rna']` for feature mapping.
The script restores the input cell names, annotation, and requested
coordinates, then saves scVelo-derived `obsm['vj_<basis>']` and
`obs['vj_pseudotime']`. Pseudotime is also saved as `obs['pseudotime']`.

<details>
<summary>Spatial and preprocessing settings</summary>

Use `spatial-real` or `spatial-sim` in the same CSV and point `dimred_key` to
the existing spatial coordinates. The runner builds a spatial neighbor
graph from those coordinates. Spatial real data use a 10-cell minimum per
annotation class, a shared-count minimum of 1, and up to 2,000
`seurat_v3` HVGs (requires scikit-misc). Real scRNA uses a 20 shared-count
minimum and up to 2,000 HVGs. RNA and spatial simulations use zero QC
thresholds and no HVG cap. STT still applies its zero-threshold multistable
feature selection during fitting. For scRNA, expression-space fitting is the
default. Enable the spatial kernel on a precomputed spatial graph with
`--dyn-use-spatial true`.

</details>
