# TSvelo GRN Priors

Long-format export of the TF-network prior TSvelo builds for each real dataset.
On real data TSvelo does **not** read an external GRN: `TSvelo_pp_utils.get_TFs()`
looks the TF-target pairs up in the bundled ENCODE / ChEA databases and stores
them inside the h5ad (`varm["TFs"]`, `varm["TFs_id"]`, `varm["TFs_correlation"]`,
`varm["TFs_times"]`, `var["n_TFs"]`, `uns["all_TFs"]`, `uns["all_TFs_used"]`).
This folder is that prior flattened to edges, so it can be inspected and reused
across samples.

## Files

```text
GRN/
├── <ID>_grn.csv                  single sample, long-format edge table
├── tsvelo_grn_edges_all.csv.gz   all samples merged (extra `sample` column)
└── README.md
```

`<ID>` is the numeric real-dataset ID (`Source_data/measurements_raw/scRNA/real_dataset_ids.csv`),
i.e. `4_grn.csv` belongs to `4_Mm_VisualCortex`. The same IDs are used by
`Benchmarked_tools/RNA/RegVelo/GRN/<ID>.parquet`.

Coverage: 39 samples, 97,781 prior edges (samples without a fitted
`*_velo.h5ad` are absent).

## Columns

| Column | Meaning |
|--------|---------|
| `sample` | numeric dataset ID |
| `target` / `target_idx` | regulated gene / its index in `var_names` |
| `tf` / `tf_idx` | regulator / its index; `var_names[tf_idx] == tf` (verified) |
| `correlation` | Spearman value computed by `get_TFs()` (prior, not fitted) |
| `n_databases` | `TFs_times`, how many TF databases contain the edge |
| `w_ini` | initial weight used by `init_W` (`corr / 3` if `corr > 0`, else `corr / 6`) |

Direction: `M[target_idx, tf_idx]`, i.e. `target <- tf`. Edges with
`correlation == 0` have `w_ini == 0` and are masked out during training
(`W_0_mask`); drop them when using the file as a binary topology.

## Usage

```python
import numpy as np
import pandas as pd

e = pd.read_csv("GRN/4_grn.csv")
topology = e[e.correlation != 0]

mask = np.zeros((n_genes, n_genes), dtype=bool)
mask[topology.target_idx, topology.tf_idx] = True
```

`varm["W"]` in the output `*_velo.h5ad` is the **fitted** weight matrix, not the
prior. `../verify_tsvelo_grn.py` re-derives the mask from these CSVs and checks
that no fitted weight falls outside it:

```bash
GRN_DIR=GRN RES_DIR=./output python ../verify_tsvelo_grn.py --save check.csv
```

A missing `<ID>_grn.csv` means that dataset has no fitted result yet; re-run
`TSvelo.py` for it.
