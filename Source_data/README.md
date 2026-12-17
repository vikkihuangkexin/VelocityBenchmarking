# Source data

Inputs for the [figure reproduction workflows](../Figure_code/figures/README.md).
Measurement summaries come from benchmark outputs. Resource and usability tables
come from the supplementary workbook. The provenance manifest gives the source
archives or worksheets for the current inputs.

## Layout

```
multimodal_sources.csv              provenance manifest (upload -> repo file, sha256)
measurements_raw/
  scRNA/  ATAC/  Spatial/
    methods.csv                     method order used as the row order
    real_dataset_ids.csv            real dataset number -> dataset id
    ATAC/dataset_pairs.csv          scRNA <-> ATAC paired datasets
    ATAC/sparse_tasks.csv           four sparse-stress tasks
    measurement/
      summary/                      accuracy / consistency metric matrices
      downsampling/                 downsampling-perturbation stability
      std/                          multi-run batch-run SD (scRNA only)
      auxiliary/                    per-cell eSVC values (Spatial only)
    measurements_corr/              paired metric vs ground-truth values (scRNA only)
scalability/                        runtime / CPU RAM / GPU VRAM
usability/                          scoring rules and per-item scores
Rank/                               benchmark score and rank exports
GRN/                                GRN input provenance for TSvelo and RegVelo
```

## `measurements_raw/`

Shared index files:

| File | Contents |
|---|---|
| `methods.csv` | `method_order`, `method` — row order of every matrix in that modality |
| `real_dataset_ids.csv` | `dataset_number`, `dataset_id` |
| `ATAC/dataset_pairs.csv` | `pair_id`, RNA/ATAC dataset names and ids, `pair_label` |
| `ATAC/sparse_tasks.csv` | `task_order`, `dataset_id`, `topology`, `sparsity_label`, `shape`, `nominal_cells`, `nominal_genes` |

`measurement/summary/` — one wide matrix per metric, `method` x `dataset_id`:

| Metric | scRNA | ATAC | Spatial |
|---|---|---|---|
| `AngleConsistency` | real + simulation | real + simulation | real |
| `CBDir` | real + simulation | real + simulation | real |
| `ConsistencyScore` | real + simulation | real + simulation | — |
| `ICCoh` | real + simulation | real + simulation | — |
| `TransitionScore` | real + simulation | real + simulation | real |
| `GroundTruthCorrelation` | simulation | simulation | — |
| `STC`, `SVC` | — | — | real |

File name pattern: `<Metric>_<Modality>_<real\|simulation>_02_summary.csv`, where
`02` is an export version tag.

`measurement/downsampling/` — robustness to downsampling, supplied for all three
modalities:

| File | Modality |
|---|---|
| `GroundTruthCorrelation_scRNA_simulation_02_summary.csv` and `GroundTruthCorrelation_scRNA_simulation_03_batchrun_std.csv` | scRNA |
| `GroundTruthCorrelation_ATAC_downsampling_02_summary.csv` | ATAC |
| `AngleConsistency/CBDir/TransitionScore/STC/SVC_Spatial_downsampling_02_summary.csv` | Spatial |
| `aggregation_counts.csv` (per-run value + `n_scored_cells`) | ATAC |
| `aggregation_receipt.json`, `source_comparison.json` | ATAC (export provenance) |

`measurement/std/` — scRNA only. `*_03_batchrun_std.csv` hold the per-metric
standard deviation across the multi-run batch runs (deep-learning tools).
The separately exported RNA downsampling SD is stored beside the downsampling
summary. The ATAC downsampling summary is aggregated from scored cell-level
measurements. The shared ATAC and Spatial stability profiles use downsampling.

`measurements_corr/` — scRNA only. `gtc_paired_values.csv` has
`metric`, `method`, `dataset_id`, `simulation_family`, `metric_value`,
`groundtruth_correlation`; it feeds the Figure 2 correlation panels.

`auxiliary/` — Spatial only. Per-cell eSVC values:
`esvc_{all_cell,annotation_matched}_Spatial_{real,downsampling}.csv`.

## `scalability/`

`{scRNA,ATAC,Spatial}_{runtime,cpu_ram,gpu_vram}.csv`. Long format with
`protocol`, `measure`, `dataset_id`, `unit`, `cells`, `genes`, `method`,
`clean_value`, `value_status` and full source locators (`source_path`,
`source_locator`, `source_workbook`). Missing entries stay in the file with a
`value_status` such as `method_not_provided` instead of being dropped. The shared engine scores the main resource protocol for each modality using
runtime and CPU RAM. GPU VRAM is reported separately.

## `usability/`

| File | Contents |
|---|---|
| `usability_rules.csv` | 24 subcategories with category/subcategory weights (Table S7) |
| `{scRNA,ATAC,Spatial}_usability_items.csv` | per-method item scores, `evidence_note`, `source_url` (Table S8) |

The weighted usability score uses Installability (25%), Code quality (25%),
Usage guidance (20%), Maintenance (15%), and Publication quality (15%).

See [rank exports](Rank/) for the shared benchmark tables and manuscript
directional ranks.
