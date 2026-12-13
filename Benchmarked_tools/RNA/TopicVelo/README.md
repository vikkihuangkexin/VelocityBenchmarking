# TopicVelo

Run the [TopicVelo](https://github.com/chengfgao/TopicVelo) burst model and
integrate its topic-specific cell transitions. The standalone Python runner
calls R's fastTopics through `Rscript`.

```bash
python -m pip install 'topicvelo==0.0.2' 'scvelo==0.3.3'
Rscript -e 'install.packages("fastTopics", repos = "https://cloud.r-project.org")'
```

## Prevent integer overflow in TopicVelo 0.0.2

Before running, edit `topicvelo/transcription_simulation.py` in the installed
environment's `site-packages` directory. In `GeometricBurstTranscription`
(around lines 88–89), change the dtype of both trajectory arrays, `U` and
`S`, from `np.int16` to `np.int64`:

```python
U = np.zeros(num_reactions + 1, dtype=np.int64)
S = np.zeros(num_reactions + 1, dtype=np.int64)
```

Simulated counts above 32,767 can wrap around with `int16`. The wrapped
values can become invalid indices in the joint-distribution histogram and
cause a segmentation fault during burst fitting.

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

Each dataset writes `results/<dataset_name>/adata.h5ad`. TopicVelo
estimates gene velocities separately for each topic, using that topic's
cells, genes, and kinetic parameters. It combines the resulting cell
transition probabilities, so the integrated result has no single
cell-by-gene velocity matrix.

The script projects TopicVelo's integrated transitions onto the supplied
embedding. The resulting vectors, saved as `obsm['velocity_umap']` when
using UMAP, can be used to visualize and analyze the inferred directions in
that embedding. The H5AD also contains the integrated transitions, topic-specific
kinetic estimates, and diffusion pseudotime.

<details>
<summary>Preprocessing and topic fitting</summary>

Real data require shared expression in at least 20 cells and use up to
2,000 HVGs. Simulated data use a shared-cell threshold of zero and no HVG
cap. fastTopics fits nonempty count rows and features, and its outputs are
mapped back to the input axes. Topic-gene and steady-state cell selection
are part of the burst model in both modes.

</details>
