# Prior GRN sources

[GRN_sources.xlsx](GRN_sources.xlsx) and [GRN_sources.csv](GRN_sources.csv) list the prior GRN sources and corresponding network files for 29 shared real datasets evaluated with TSvelo and RegVelo.

- **Dataset ID:** dataset identifier; the leading number is used in the network filename.
- **GRN source:** the database annotations or motif-based workflow used to construct the prior.
- **GRN file:** repository path to the corresponding network. The Excel entries link directly to these files on GitHub.

TSvelo files are named `<ID>_grn.csv` and contain exported prior TF-target connections and initial weights. RegVelo files are named `<ID>.parquet` and contain binary prior-network matrices. File-format details are provided in the [TSvelo](../../Benchmarked_tools/RNA/TSvelo/GRN/README.md) and [RegVelo](../../Benchmarked_tools/RNA/RegVelo/GRN/README.md) GRN folders.

## Source labels

**ENCODE + ChEA 2016 (ChIP-based)** identifies the TF-target annotations bundled with TSvelo (`ENCODE/processed/` and `ChEA/ChEA_2016.txt`), matched to the genes in each dataset.

**pySCENIC (motif-based; mm10/hg38)** identifies dataset-specific regulons refined by cisTarget motif analysis. The [RegVelo pipeline](../../Benchmarked_tools/RNA/RegVelo/pipeline.sh) specifies:

| Species | TF list | Ranking-file pattern | Motif annotation |
|---|---|---|---|
| Mouse | `allTFs_mm.txt` | `mm10*.feather` | `motifs-v9-nr.mgi-m0.001-o0.0.tbl` |
| Human | `allTFs_hg38.txt` | `hg38*.feather` | `motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl` |
