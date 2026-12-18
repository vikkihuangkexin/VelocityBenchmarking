# Multiome Datasets Preprocessing

Generate the peak-level and motif-level inputs used by the multiome velocity
methods from the RNA/ATAC pair released for each dataset. One dataset is processed per
invocation, and the four products are written into a per-dataset folder. The DE peak selection scripts for **scKINETICS** are under **/Benchmarked_tools/Multiomics/scKINETICS/real_peak_preprocessing/**.

| Product | Consumed by |
|---|---|
| `lsi.h5ad` | GraphVelo |
| `cistopic.h5ad` | CRAK-Velo |
| `chromvar_z.h5ad` | downstream motif analysis |
| `chromvar_dynavelo.h5ad` | DynaVelo |

## Installation

```bash
python -m pip install -r requirements.txt
git clone https://github.com/Nour899/cisTopic.git ./cisTopic-source
git -C ./cisTopic-source checkout ffc19c07b95d52a5f5c74387237f04639f39c404
```

The cisTopic stage imports the pinned PyTorch implementation from that checkout. For
chromVAR, R and the Bioconductor packages are needed as well:

```r
if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager")
}
BiocManager::install(c(
  "chromVAR", "motifmatchr", "TFBSTools", "BiocParallel",
  "BSgenome", "GenomeInfoDb", "GenomicRanges", "IRanges",
  "SummarizedExperiment", "Matrix",
  "BSgenome.Hsapiens.UCSC.hg38",
  "BSgenome.Mmusculus.UCSC.mm10",
  "BSgenome.Mmusculus.UCSC.mm39"
))
```

The motif set is the Vierstra individual v1 RDS distributed through ArchR. The
SHA-256 below identifies the copy used for the benchmark:

```bash
curl -fLO https://jeffgranja.s3.amazonaws.com/ArchR/Annotations/Vierstra_Individual_Motifs.rds
printf '%s  %s\n' \
  62f62e88edb6e9998754df59407523d66a15ea6e9313d57608376b3442ce7f9f \
  Vierstra_Individual_Motifs.rds | sha256sum -c -
```

The benchmark environment recorded Python 3.11.15, AnnData 0.12.19, NumPy 2.4.6,
SciPy 1.17.1, scikit-learn 1.9.0, pandas 2.3.3, h5py 3.16.0 and PyTorch 2.13.0+cu126;
R 4.4.3 with chromVAR 1.30.1, motifmatchr 1.30.0, TFBSTools 1.44.0 and BiocParallel
1.40.0.

## Input Requirements

```text
Data/
└── 76_Mm_BrainE18/
    ├── 76_Mm_BrainE18_rna.h5ad
    └── 76_Mm_BrainE18_atac.h5ad
```

- The RNA H5AD supplies the cell barcodes, the expression matrix in `X` and the gene
  annotations in `var`.
- The ATAC H5AD supplies integer counts in `layers["counts"]` and zero-based, half-open
  peak coordinates in `var["chrom"]`, `var["chromStart"]`, `var["chromEnd"]`.
- Both files must have unique cell barcodes. Peaks are ordered by the RNA barcode and
  peaks with no counts in the retained cells are dropped.
- Sixteen datasets have complete ATAC coverage of the RNA cells; `81_Hs_Cortex` is
  expected to have 89 RNA-only cells and keeps the 39,592 common cells. The expected
  number is read from `datasets.tsv` (`expected_missing_atac_cells`).
- The assembly per dataset, and the transfer format of the chromVAR stage, are also
  read from `datasets.tsv`.

## Output

```text
atac_inputs/
└── 76_Mm_BrainE18/
    ├── lsi.h5ad                 # cell-by-component ATAC LSI embedding
    ├── cistopic.h5ad            # obsm["cell_topic"] + varm["peak_topic"]
    ├── chromvar_z.h5ad          # cell-by-motif deviation Z-scores
    └── chromvar_dynavelo.h5ad   # cell-by-TF features for DynaVelo
```

Each file records the preprocessing settings, the genome, the barcode provenance and
the excluded barcodes in `uns`.

## Parameters

- `dataset`: dataset directory name, e.g. `76_Mm_BrainE18`. Required
- `--data-root`: directory containing the dataset folders. Required
- `--output-root`: root of the per-dataset output folders. Required
- `--stages`: subset of `lsi cistopic chromvar`. Default: all three
- `--genome`: `hg38`, `mm10` or `mm39`; required only for a dataset absent from `datasets.tsv`
- `--expected-missing-atac-cells`: number of RNA barcodes expected to be missing from the peak matrix
- `--cistopic-source`: the pinned cisTopic checkout. Required for the `cistopic` stage
- `--motifs`: path to `Vierstra_Individual_Motifs.rds`. Required for the `chromvar` stage
- `--rscript`: Rscript executable. Default: `Rscript`
- `--device`: PyTorch device for cisTopic. Default: `cpu`
- `--threads`: CPU threads for cisTopic, capped at four. Default: 4
- `--chromvar-workers`: BiocParallel workers for chromVAR. Default: 1
- `--topics`: cisTopic topics. Default: 30
- `--iterations`: Gibbs iterations. Default: 3000
- `--sample-interval`: iterations between retained draws. Default: 10
- `--cell-batch`: cells per Gibbs batch. Default: 64

## Usage

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python preprocess_atac.py 76_Mm_BrainE18 \
  --data-root /data/simdata \
  --output-root ./atac_inputs \
  --cistopic-source ./cisTopic-source \
  --motifs ./Vierstra_Individual_Motifs.rds \
  --device cuda:0
```

```bash
# one stage at a time
python preprocess_atac.py 76_Mm_BrainE18 --data-root /data/simdata \
  --output-root ./atac_inputs --stages lsi
```

```bash
# CPU cisTopic and a separate R installation
python preprocess_atac.py 76_Mm_BrainE18 --data-root /data/simdata \
  --output-root ./atac_inputs --cistopic-source ./cisTopic-source \
  --motifs ./Vierstra_Individual_Motifs.rds --device cpu \
  --rscript /opt/R/4.4.3/bin/Rscript
```

## Notes

- **LSI.** Signac TF-IDF method 1: divide a cell's count by its total peak count,
  multiply by the number of cells divided by the peak's total count, apply `log1p` after
  multiplying by 10,000, compute 51 components with truncated SVD and seed 42, keep
  components 2-51. Smaller matrices use the available rank.
- **cisTopic.** Peak counts are binarized for Gibbs sampling; 30 topics, 3,000
  iterations, cell batches of 64, seed 42, priors alpha = 50/30 and beta = 0.1. One draw
  per 10 iterations is retained, the first is discarded and the remaining 299 are
  averaged. The H5AD stores the factors and a sparse placeholder for cell-by-peak.
- **chromVAR.** Peak coordinates are checked against the genome from `datasets.tsv`, GC
  bias is computed, the Vierstra individual v1 motifs are matched with motifmatchr and
  50 GC- and accessibility-matched background sets are drawn with seed 42. Motifs with
  non-finite deviation scores are dropped.
- **DynaVelo TF features.** Each motif's Z-scores are averaged over 15 neighbours in
  ATAC LSI space; TFs detected in at least 500 RNA cells are kept, RNA is normalized to
  10,000 counts and `log1p`, and for each eligible TF the matched motif with the highest
  finite Pearson correlation to the TF expression is chosen.
- The `chromvar` stage also computes LSI, because the DynaVelo features are smoothed in
  that space.
- The compact exchange format (`datasets.tsv`, `chromvar_exchange`) writes the CSR
  arrays directly for the datasets whose peak matrices are large; the rest use Matrix
  Market. Both are read by `chromvar.R`.
- GPU and package versions can affect the numerical reproducibility of the cisTopic and
  chromVAR stages.
