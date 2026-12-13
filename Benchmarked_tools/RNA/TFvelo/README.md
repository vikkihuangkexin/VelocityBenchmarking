# TFvelo

## Install

Use the [upstream Python 3.8 environment](https://github.com/xiaoyeye/TFvelo#environment) and clone the source. The real-data workflow uses the upstream ENCODE and ChEA priors.

```bash
git clone https://github.com/xiaoyeye/TFvelo.git TFvelo-source
git -C TFvelo-source checkout ec6cdb940af94f02fe32c8fcdb98494cdb4beb96
unzip TFvelo-source/ENCODE.zip -d TFvelo-source
```

## Input and run

Each H5AD requires count layers `spliced` and `unspliced`, the specified annotation column in `obs`, and existing finite 2D coordinates in `obsm`. Real-data gene symbols must match the TF databases after conversion to uppercase.

```csv
dataset_name,file_path,modality,cluster_key,dimred_key
sample,data/sample.h5ad,real,cell_type,X_umap
simulation,data/simulation.h5ad,sim,milestone,X_dimred
```

Paths may be absolute or relative to the CSV. A one-row CSV runs one dataset. Download [run_tfvelo.py](./run_tfvelo.py) and run:

```bash
python run_tfvelo.py \
  --metadata-file datasets.csv --output-dir results/tfvelo --tfvelo-root TFvelo-source
```

## Output

One final H5AD is written per dataset at `results/tfvelo/<dataset_name>/<dataset_name>_tfvelo.h5ad`.

| Field | Downstream use |
| --- | --- |
| `layers["velocity"]` | Gene-space RNA velocity |
| `var["velocity_genes"]` | Mask of fitted genes with finite velocities |
| `obsm["velocity_<basis>"]` | Velocity projected onto the input coordinates |
| `obs["velocity_pseudotime"]` | Velocity pseudotime |

`<basis>` is `dimred_key` with any leading `X_` removed. Existing results are skipped unless `--overwrite` is set.

<details>
<summary>Preprocessing, simulation TFs, and fitting options</summary>

Real data applies a minimum detection threshold of one fiftieth of the input cell count (rounded down), `min_shared_counts=20`, and a target of 2,000 highly variable genes. Simulated data uses zero count and detection thresholds and retains candidate TFs alongside the highly variable genes.

The simulation workflow uses TFvelo's all-candidate prior. Dyngen gene symbols ending in `_TF<number>` supply candidate TFs. `--sim-tf-list` optionally supplies one alternative TF symbol per line.

`--n-jobs` sets CPU workers (default 1). `--max-iter` and `--n-time-points` default to 20 and 1,000.

</details>
