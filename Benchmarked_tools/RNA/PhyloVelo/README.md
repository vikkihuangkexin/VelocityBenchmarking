# PhyloVelo

Run PhyloVelo with an observed or user-supplied lineage clock. Install
[the benchmark fork](https://github.com/sd68515/PhyloVelo_forward_benchmark),
which provides forward projections, after setting up its Python dependencies.

```bash
python -m pip install --no-deps 'git+https://github.com/sd68515/PhyloVelo_forward_benchmark.git@0741ff3fd890c79239a0d774ff8615063a69e0e4'
```

## Run

Supply an H5AD with raw integer counts, an annotation column in `obs`, and
finite 2D coordinates in `obsm`. Select a numeric clock with `clock_key`, or
provide the ordered annotation labels in `lineage_paths`. Paths in the CSV
resolve relative to the CSV file.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key,clock_key,lineage_paths
sample,data/sample.h5ad,real,cell_type,X_umap,,"progenitor,intermediate,terminal_a|progenitor,intermediate,terminal_b"
simulation,data/simulation.h5ad,sim,milestone,X_dimred,true_time,
```

```bash
python phylovelo.py --metadata-file datasets.csv --output-dir results
```

For a single H5AD, use `--input`, `--modality real|sim`, `--cluster-key`,
`--dimred-key`, and either `--clock-key` or repeated `--lineage-path`.
Use `--plot-dir` to write the optional embedding, grid, stream, and pseudotime
PNGs. Use `--overwrite` to replace an existing result.

## Output

Each dataset writes `results/<dataset_name>.h5ad`.
`var['phylovelo_gene_velocity']` holds one slope per gene.
`obsm['phylovelo_velocity_<basis>']` and `obsm['phylovelo_velocity']` hold the
same forward projection. The script also saves
`obsm['phylovelo_velocity_backward_<basis>']` and
`obs['phylovelo_pseudotime']`. The benchmark graph in
`uns['phylovelo_velocity_graph']` uses forward 2D velocities, while
pseudotime uses the backward projection.

<details>
<summary>Count sources, clocks, and lineage datasets</summary>

Real datasets use `X` by default, remove zero-library cells, and select
1,000 HVGs from genes with at least 20 counts in the training cells.
Simulation uses the `spliced` layer by default and disables those filters.
Use `count_layer` or `--count-layer` to select a different count source.
Constant genes are uninformative for the clock fit and have zero fitted
slope. PhyloVelo still selects monotonically expressed genes as part of
the model.

A path clock maps labels to their zero-based path positions. Shared labels
must have the same position across branches. A clock used as evaluation
ground truth cannot provide an independent direction check.

For lineage data, use `modality=lineage` with a numeric `clock_key`, or set
`clock_mode=clone_size` and supply a one-hot membership matrix via
`clone_key`. The clone clock uses rounded log clone size and fits cells in
clones of 11–99 cells by default. It requires at least 100 training cells
and three eligible clone sizes. The script projects all retained cells.
Sampling day is a clock proxy when cell generation is unavailable.

Optional per-row settings include `count_layer`, `clock_mode`, `clone_key`,
`clone_min`, `clone_max`, `genes`, `cutoff`, `embedding_neighbors`,
`pseudotime_neighbors`, `pseudotime_sample`, `graph_neighbors`, and `seed`.

</details>
