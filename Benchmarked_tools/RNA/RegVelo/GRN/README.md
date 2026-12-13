# RegVelo GRN Priors

This folder stores the pre-computed pySCENIC GRN priors consumed by the
real-data RegVelo entry point (`../RegVelo.py`, `--grn-parquet`).

## Naming rule

Each file is named after its real dataset by the numeric dataset ID:

```text
<dataset_number>.parquet   <-->   <dataset_number>_<dataset_name>  (real data)
```

`<dataset_number>` is the same numeric ID the real dataset has at its usual
location. For example, `4.parquet` is the GRN prior of
`4_Mm_VisualCortex` (`4_Mm_VisualCortex.h5ad`), and `54.parquet` belongs to
`54_Hs_Cortex`. The authoritative ID -> dataset mapping is
`Source_data/measurements_raw/scRNA/real_dataset_ids.csv` (columns
`dataset_number` and `dataset_id`). The same IDs are shared with the other
GRN-based methods, e.g. `Benchmarked_tools/RNA/TSvelo/GRN/<ID>_grn.csv`.

## File format

Square `genes x genes` 0/1 regulator-target matrix (rows and columns are gene
names), identical to the parquet produced by `generate_grn_parquet()` in
`../RegVelo.py` (pySCENIC AUCell output -> 0/1 matrix, all-zero genes
dropped). One file per real dataset that went through the pySCENIC
`grn -> ctx -> aucell` pipeline.

## Files in this folder

| ID | Real dataset | ID | Real dataset |
|----|--------------|----|--------------|
| 1  | `1_Mm_DentateGyrus`   | 22 | `22_Mm_BrainE18` |
| 2  | `2_Mm_PNSGlia`        | 23 | `23_Hs_Embryo` |
| 3  | `3_Mm_BoneMarrow`     | 24 | `24_Mm_Skin` |
| 4  | `4_Mm_VisualCortex`   | 25 | `25_Hs_Brain` |
| 5  | `5_Mm_SmallIntEpith`  | 26 | `26_Hs_Blood` |
| 6  | `6_Hs_Forebrain`      | 27 | `27_Mm_Embryo` |
| 7  | `7_Mm_PancreasE15.5`  | 28 | `28_Hs_FetalLungFib` |
| 9  | `9_Mm_AgedBrain`      | 29 | `29_Hs_RPE` |
| 10 | `10_Mm_PFC`           | 30 | `30_Hs_A549` |
| 11 | `11_Mm_Gastrulation`  | 36 | `36_Mm_Brain` |
| 13 | `13_Hs_FetalLiver`    | 37 | `37_Hs_BoneMarrow` |
| 15 | `15_Mm_Retina`        | 38 | `38_Mm_BoneMarrow` |
| 16 | `16_Mm_CortexCulture` | 39 | `39_Mm_DentateGyrus` |
| 17 | `17_Mm_HindbrainPons` | 41 | `41_Mm_Gastrulation` |
| 18 | `18_Hs_PBMC-CITE`     | 46 | `46_Mm_Skin` |
| 19 | `19_Hs_PBMC-REAP`     | 49 | `49_Gg_HeartD14` |
| 20 | `20_Hs_PBMC1k`        | 52 | `52_Mm_Thymus` |
| 21 | `21_Hs_PBMC10k`       | 54 | `54_Hs_Cortex` |

A missing `<ID>.parquet` simply means no pySCENIC prior was generated for that
dataset; run `../pipeline.sh` (or the pySCENIC steps) to produce one.

## Usage

```bash
python ../RegVelo.py \
    --input /path/to/<ID>_<dataset_name>.h5ad \
    --grn-parquet GRN/<ID>.parquet \
    --output-dir /path/to/output \
    --cluster-key vis_annotation
```

Or pass the parquet to `../run_pyscenic_grn_regvelo.py --grn-parquet
GRN/<ID>.parquet ...`, which skips pySCENIC parquet generation and runs
RegVelo directly.
