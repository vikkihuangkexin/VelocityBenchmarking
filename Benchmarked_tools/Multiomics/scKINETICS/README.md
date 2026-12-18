# scKINETICS

Run scKINETICS on real multiome data or paired scMultiSim data. Benchmark data
archives are linked in the [repository README](../../../README.md#datasets).

## Setup

Run these commands from the VelocityBenchmarking repository root. The checkout
provides the importable package and its Python 3.10 environment definition.

```bash
git clone https://github.com/sd68515/scKINETICS_py311_r441.git ../scKINETICS_py311_r441
git -C ../scKINETICS_py311_r441 checkout --detach 851f1ba112157fe2b7e57e6637fbe57c9db57653
CONDA_CHANNELS=conda-forge,bioconda CONDA_CHANNEL_PRIORITY=strict \
  conda env create -f ../scKINETICS_py311_r441/environment-sckinetics.yml
conda activate sckinetics
export PYTHONPATH="$PWD/../scKINETICS_py311_r441${PYTHONPATH:+:$PYTHONPATH}"
```

Keep `scmultisim_grn_params_100.csv` and `common.py` alongside `scKINETICS.py`.
The optional `--source` argument selects the fork checkout and uses it as the
genome cache directory for real inputs. Otherwise the current directory is used.
The [Dockerfile](../../../Dockerfile/scKINETICS/Dockerfile) uses the same pinned fork.

## Run a released real dataset

From the repository root, use the shared Multiomics data layout:

```text
data-root/
└── 76_Mm_BrainE18/
    ├── 76_Mm_BrainE18_rna.h5ad
    └── 76_Mm_BrainE18_sckinetics_da_peaks.bed
```

The RNA object must contain `obs['cell_type']` and `obsm['X_umap']`.
Dataset `81_Hs_Cortex` also needs its released `81_Hs_Cortex_atac.h5ad`
for the shared barcode alignment, retaining 39,592 cells.

```bash
python Benchmarked_tools/Multiomics/scKINETICS/scKINETICS.py 76_Mm_BrainE18 \
  --data-root /data/simdata --output-root results \
  --source ../scKINETICS_py311_r441
```

Use `--check-inputs` to inspect released files and cell coverage without fitting.
The default genome is `hg38` for human datasets and `mm39` for mouse datasets,
except datasets 76, 77, 82, 83, 84, 88, 89 and 91, which use `mm10`. Override
with `--genome` when needed. The Python API
`run_sckinetics_analysis(dataset, data_root, output_root, threads, check_inputs, source, genome)`
uses the same released-data workflow and returns the output path.

The result is `results/sckinetics/<dataset>/velocity.h5ad`.

## Run custom real or paired simulated data

| Data | Files to provide |
| --- | --- |
| Real data | RNA h5ad and differential-accessibility peak BED |
| scMultiSim data | Paired RNA and ATAC h5ad files |

Edit [inputs.example.csv](inputs.example.csv) with your local file paths.
Each row describes one dataset, with both simulated modalities on the same row.
Use a unique directory name in `dataset_name`.
`file_path` is the RNA file; fill exactly one of `peaks_bed` or `atac_h5ad`.
A row with `atac_h5ad` automatically selects simulation mode and reads the
differential peak mask and regulatory annotations from that ATAC file.
For real data, set `genome` to the matching assembly (`mm10`, `mm39`, or `hg38`).
Paths are relative to the working directory.

```bash
python Benchmarked_tools/Multiomics/scKINETICS/scKINETICS.py \
  --metadata-file Benchmarked_tools/Multiomics/scKINETICS/inputs.example.csv \
  --output-dir ./output \
  --fig-dir ./figures
```

Omit `--fig-dir` if figures are not needed. For your own datasets, check the input
requirements below before running.

## Results

Released-data mode writes `<output-root>/sckinetics/<dataset>/velocity.h5ad`.
Explicit input and CSV modes write `<output-dir>/<dataset_name>/scKINETICS_<dataset_name>.h5ad`.
The H5AD contains the modeled genes, `layers['velocity']`,
`uns['benchmark_velocity_key']`, and `obsm['velocity_<basis>']` (for example,
`velocity_tsne`). Original gene names are preserved. Optional scatter, stream and
grid figures are saved under `figures/<dataset_name>/`, along with pseudotime
figures when pseudotime can be calculated. Input files are not modified.

## Additional usage

<details>
<summary>Single-dataset commands and annotation defaults</summary>

Real data:

```bash
python Benchmarked_tools/Multiomics/scKINETICS/scKINETICS.py \
  --input-h5ad /data/sample_rna.h5ad \
  --peaks-bed /data/sample_peaks.bed \
  --genome mm10 \
  --output-dir ./output
```

Paired scMultiSim data:

```bash
python Benchmarked_tools/Multiomics/scKINETICS/scKINETICS.py \
  --input-h5ad /data/01_linear_cell1000_gene1000_rna.h5ad \
  --atac-h5ad /data/01_linear_cell1000_gene1000_atac.h5ad \
  --dataset-name 01_linear_cell1000_gene1000 \
  --output-dir ./output
```

| Data | Default grouping in `obs` | Default embedding in `obsm` |
| --- | --- | --- |
| Custom real data | First available of `celltype`, `cell_type`, `cluster` | `X_umap` |
| Simulation ID containing `linear` | First available of `pseudo_celltype`, `celltype`, `true_cell_type`, `cell_type` | `X_tsne` |
| Other simulation | First available of `celltype`, `true_cell_type`, `cell_type` | `X_tsne` |

In single-dataset mode, `--dataset-name` defaults to the RNA filename stem.
For your own data, use `--cluster-key` and `--embedding-basis` to select the
appropriate annotations. In a CSV, use `cluster_key` and `dimred_key` instead;
blank fields use the defaults above. Provide the published dataset ID when
using the benchmark's naming-based defaults. For linear simulations, provide
the original pseudo-cell-type labels when reproducing runs that used them.
The generator's unmodified output supplies `true_cell_type`.

</details>

<details>
<summary>Requirements for your own data</summary>

### RNA and preprocessing

Use cells by genes, with unique gene identifiers in `var_names` and non-missing
group labels in the selected `obs` column. Gene identifiers must also remain unique
after uppercasing to match TF-target annotations. Real data uses `X` as expression;
scMultiSim data uses `layers['spliced']`. `layers['Mc']` is not used.
For real data, gene identifiers must match the reference annotation's gene
symbols.

The benchmark workflow retains the input cells and removes genes with zero total
expression. Released data also uses the shared barcode selection from `common.py`.
The script normalizes the expression to 10,000 counts per cell, saves the normalized
counts in `layers['norm_counts']`, computes PCA if it is missing, then applies
`log1p`. scKINETICS prepares its TF-target annotations and expression transformation
internally before EM fitting. No HVG or spliced/unspliced shared-count selection is
applied. Optional `--min-genes` and `--min-cells` thresholds default to 0.
Use `--skip-normalize` and/or `--skip-log1p` only if those steps have already been
applied to the expression matrix used for fitting. More than 50 cells and genes
must remain.

For custom real data, `X_umap` is computed if missing. Other embeddings,
including `X_tsne`, must be supplied. Existing `X_pca` (or `X_PCA`) is used
when available at this preprocessing stage; otherwise PCA is computed before log1p.
The annotation stage recomputes PCA on the log-transformed expression before MAGIC imputation.

### Real-data peaks

Provide a tab-separated BED whose first three columns are chromosome, start,
and end. A header with `chrom`, `chromStart`, and `chromEnd` is also accepted.
Use peak coordinates and a reference genome from the same assembly. The default
width filter retains peaks with positive width strictly below 2,000 bp.

To generate this BED from paired RNA labels and raw ATAC peak counts, see
[real-data peak preprocessing](real_peak_preprocessing/README.md). The script
supports Cell Ranger ARC matrices, H5/H5AD and separate peak-count, coordinate
and barcode files.

### Simulated ATAC annotations

The [scMultiSim multiome generation workflow](../../../Simulation_generate/scMultisim_Multiome/README.md)
runs `02_compute_diff_peaks.py` on the observed simulated ATAC counts and embeds the
selected peak union as `var['sckinetics_diff_peak']` in the paired ATAC H5AD.
It also exports a separate differential peak BED and keeps latent ground-truth
peak annotations separately. Use the paired H5ADs directly for scKINETICS.

RNA and ATAC must contain the same cells. The script aligns them using unique
`obs['simulation_cell_id']` values when present in both files, otherwise unique
`obs_names`. Cell sets that differ are rejected.

The ATAC h5ad must contain:

| Field | Content |
| --- | --- |
| `var['chrom']`, `var['chromStart']`, `var['chromEnd']` | Valid peak coordinates |
| `var['sckinetics_diff_peak']` | Boolean peak-selection mask |
| `varm['region_to_tf']` | Peak-by-TF link matrix |
| `uns['region_to_tf_names']` | TF identifiers in matrix-column order |
| `varm['region_to_gene']` | Peak-by-gene link matrix |
| `uns['region_to_gene_genes']` | Gene identifiers in matrix-column order |

Link matrices may be dense or sparse and must contain finite, nonnegative
values. Each name array must contain unique identifiers and match its matrix's
columns. RNA gene names must also remain unique after uppercasing. TFs and
targets are matched to RNA genes by name; subsetting RNA can therefore remove
regulators or targets from the fitted network.

`--diff-peak-key` selects another mask column. Alternatively,
`uns['sckinetics_diff_peaks']` can supply a per-peak `selected` mask or a table
containing `region` identifiers and `selected` values from multiple comparisons.
The latter uses the union of selected regions. The same width filter applies as
for real peaks. `--all-peaks` explicitly uses all peaks passing that filter. A
selection with no RNA-compatible TF-target pairs raises an error.

The simulation workflow fits RNA expression using the supplied regulatory
annotations. Only ATAC cell identities and peak annotations are loaded, so the
cell-by-peak count and auxiliary matrices do not need to be loaded into memory.
Synthetic coordinates are not scanned against a real genome. Simulator-derived network
information is part of the model input and should be reported in comparisons.

</details>

<details>
<summary>TF identities for simulated data</summary>

For annotations generated with scMultiSim's
[`GRN_params_100` reference](https://github.com/ZhangLabGT/scMultiSim/blob/563c3b542ada289fb4d9789bb1bc944229e78699/data/GRN_params_100.RData),
the script can recover TF identities using the adjacent
[reference CSV](scmultisim_grn_params_100.csv). This requires
`uns['simulation']['simulator']` to be `scMultiSim`, matching TF labels/order and
template gene identifiers, and complete agreement between the stored
region-to-TF links and those reconstructed from the reference and region-to-gene
links across all peaks. Every TF column must have nonzero links. A mismatch
raises an error.

For another regulatory network, use TF identifiers that are already RNA gene
names, or provide an explicit mapping through `--tf-map tf_map.csv`. The CSV
must have columns `tf,gene`, with one RNA gene per TF label. A batch input table
can supply a different mapping file per row through an optional `tf_map` column.
The same dictionary can instead be stored in the ATAC h5ad's
`uns['sckinetics_tf_to_gene']`; a mapping CSV takes precedence. All TF labels
that are not already RNA gene names must be mapped to genes in the RNA input.

</details>

<details>
<summary>Parameters and additional outputs</summary>

List all parameters and their defaults:

```bash
python Benchmarked_tools/Multiomics/scKINETICS/scKINETICS.py --help
```

Common adjustments are `--min-genes`, `--min-cells`, `--target-sum`,
`--peak-width-max`, `--maxiter` (15–30), and `--tol`. EM, nearest-neighbor, and plotting
job counts are controlled by `--threads`, `--sklearn-n-jobs`, and `--n-jobs`,
respectively. Released-data mode defaults to four threads, with neighbor and
scVelo jobs following that value. Explicit input and CSV modes default to one
job each.

The result also includes transition and neighbor graphs in `obsp`, model
settings in `uns['sckinetics_params']`, and, for simulations, the TF mapping and
peak-selection provenance in `uns['sckinetics_simulation']`. Released-data
mode also generates scVelo compatibility fields when possible. Explicit input
and CSV modes additionally save the fitted model and runtime AnnData pickles,
plus the projected velocity array `velocity_<basis>.npy`.

Stream-PDF rendering may use SVG conversion. If that conversion is needed,
install `cairosvg`, `svglib`/`reportlab`, or Inkscape.

</details>
