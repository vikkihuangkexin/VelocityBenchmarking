# Integration rules for the multi-omic branch

## Where the code lives

`Benchmarked_tools/` is grouped into three branches: `RNA/`, `Multiomics/` and
`Spatial/`. The multi-omic branch is **self-contained** — its preprocessing, its
compatibility patches and these notes all live inside it:

```text
Benchmarked_tools/
├── RNA/                          # 30 RNA-velocity tools
├── Spatial/                      # 7 spatial tools
└── Multiomics/                   # this branch
    ├── common.py                 # canonical shared loader (a copy sits in each method)
    ├── README.md                 # nine-method overview
    ├── <Method>/                 # 9 wrappers + GraphVelo multi entry + Chromatin_Velocity
    ├── ATAC_preprocessing/       # RNA/ATAC -> LSI, cisTopic, chromVAR, DynaVelo TF
    ├── patches/                  # DynaVelo / CRAK-Velo / InterVelo patches + licences
    └── _integration_notes/       # this folder
```

The multi-omic code was built in `newmethod/result_atac/` and then moved here; the
`Batch_run` drivers and the eight images stayed there because they also serve the
other branches. A dated backup of both the pre-grouping repository code and the
moved code lives in `newmethod/ATAC_multiomics_backup_20261213/`.

## Source-to-delivery mapping

| Source under `newmethod/ATAC_code/` | Delivery |
|---|---|
| `pre-processing/preprocess_atac.py` | `ATAC_preprocessing/preprocess_atac.py` |
| `pre-processing/cistopic_r3.py` | `ATAC_preprocessing/cistopic_r3.py` |
| `pre-processing/chromvar.R` | `ATAC_preprocessing/chromvar.R` |
| `pre-processing/datasets.tsv` | `ATAC_preprocessing/datasets.tsv` |
| `pre-processing/requirements.txt` | `ATAC_preprocessing/requirements.txt` |
| `pre-processing/README.md` | rewritten as `ATAC_preprocessing/README.md` |
| `ATAC_benchmark/common.py` | `Multiomics/common.py` (canonical) + one identical copy per method folder |
| `ATAC_benchmark/run_<method>.py` | `Multiomics/<Method>/<Method>.py` |
| `ATAC_benchmark/crakvelo.json` | `Multiomics/CRAK-Velo/crakvelo.json` |
| `ATAC_benchmark/patches/*` | `Multiomics/patches/*` |
| `ATAC_benchmark/README.md` | one README per method + `Multiomics/README.md` |

## Wrapper contract

Each `<Method>/<Method>.py`:

1. Puts its **own folder** first on `sys.path` and appends `Multiomics/` as a fallback, so
the copy of `common.py` shipped next to the script is the one imported and the folder
runs from any working directory.
2. Keeps the upstream fit body in `fit(...)` unchanged, returning
   `(result_adata, native_velocity_key, expression_key)`.
3. Exposes `run_<method>_analysis(dataset, data_root, output_root, threads,
   check_inputs, ...)`, which returns the written `velocity.h5ad`. This is the API the
   `Batch_run` drivers call.
4. Keeps `main()` for the CLI: `python <Method>.py <dataset> --data-root ... `.
5. Writes through `common.save_result(...)`, which restores `obs["cell_type"]` and
   `obsm["X_umap"]`, records `uns["benchmark_velocity_key"]` and adds
   `obsm["<key>_umap"]`.

`common.py` owns everything shared: the HDF5 fast paths for the newer datasets,
barcode alignment (`release_cells` drops the 89 RNA-only cells of `81_Hs_Cortex`),
`select_hvg` / `paired_hvg`, `prepare_moments`, `save_result` and `build_argv`.

`Multiomics/common.py` is the canonical copy, and **every method folder carries an
identical copy** so that a folder can be mounted into a container on its own. When the
shared code changes, update the canonical file and re-copy it to all nine method folders;
`03_verify.ps1` fails if any copy drifts.

## Conventions

- English only, no Chinese in code, comments or documentation.
- No host-specific paths. The only fixed path is the container mount `/data/simdata`;
  upstream checkouts are passed with `--source` or an environment variable
  (`DYNAVELO_SOURCE`, `INTERVELO_SOURCE`, `CRAKVELO_SOURCE`).
- README order per method: intro, `## Installation`, `## Input Requirements`,
  `## Output`, `## Parameters`, `## Usage`, `## Notes`.
- Result files keep the released labels and UMAP, the native velocity layer and the
  projection `obsm["<velocity layer>_umap"]`. `scKINETICS` writes its own file because it
  carries additional per-cell-type matrices and uses gzip compression.

## Deliberate deviations

1. **`--data-root` default.** The upstream examples default to `../../Data_upload`; the
   delivery defaults to `$DATA_ROOT`, then the container mount `/data/simdata`.
2. **`--output-root` layout.** Results go to `<output-root>/<method>/<dataset>/` instead
   of the upstream `<output-root>/<dataset>/`, so several methods can share one root.
3. **Python API added.** Upstream is CLI-only; `run_<method>_analysis(...)` is added on
   top of the same code path so `Batch_run` does not need to shell out.
4. **`--check-inputs` retained.** It inspects the files and barcode coverage without
   creating a result directory, as upstream.
5. **`build_argv` added to `common.py`.** It assembles the CLI arguments for the Python
   entry points; the argparse definitions themselves are unchanged.
