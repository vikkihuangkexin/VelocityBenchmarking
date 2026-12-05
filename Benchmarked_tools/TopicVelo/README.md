# TopicVelo

Run the [TopicVelo](https://github.com/chengfgao/TopicVelo) burst model and
integrate its topic-specific cell transitions. The standalone Python runner
calls R's fastTopics through `Rscript`.

```bash
python -m pip install 'topicvelo==0.0.2' 'scvelo==0.3.3'
Rscript -e 'install.packages("fastTopics", repos = "https://cloud.r-project.org")'
```

## Run

Each H5AD needs raw integer `spliced` and `unspliced` counts, an annotation
column in `obs`, and finite 2D coordinates in `obsm`. CSV paths resolve
relative to the CSV file.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

```bash
python TopicVelo.py --metadata-file datasets.csv --output-dir results
```

For one file, use `--input` with `--modality real|sim`, `--cluster-key`, and
`--dimred-key`. Set `--jobs` for CPU parallelism or `--rscript` to select a
different R installation. Use `--overwrite` to replace an existing result.

## Output

Each dataset writes `results/<dataset_name>/adata.h5ad`. Use
`obsp['topicVelo_T']` for integrated cell transitions,
`obsm['velocity_<basis>']` for the projection of those transitions, and
`obs['pseudotime']` for diffusion pseudotime on the symmetrized transition
graph. Pseudotime is computed separately in each connected component.
Topic-specific kinetic estimates are in `varm`. TopicVelo's integrated
result has no cell-by-gene velocity layer.

<details>
<summary>Preprocessing and topic fitting</summary>

Real data require shared expression in at least 20 cells and use up to
2,000 HVGs. Simulated data use a shared-cell threshold of zero and no HVG
cap. fastTopics fits nonempty count rows and features, and its outputs are
mapped back to the input axes. Topic-gene and steady-state cell selection
are part of the burst model in both modes.

</details>
