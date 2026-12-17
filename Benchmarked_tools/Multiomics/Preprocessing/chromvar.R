# Rscript chromvar.R CHROMVAR_INPUT_DIRECTORY VIERSTRA_MOTIFS_RDS
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
input <- args[1]
assembly <- readLines(file.path(input, "genome.txt"), n = 1)
genome_package <- switch(assembly,
  mm10 = "BSgenome.Mmusculus.UCSC.mm10",
  mm39 = "BSgenome.Mmusculus.UCSC.mm39",
  hg38 = "BSgenome.Hsapiens.UCSC.hg38",
  stop("Unknown assembly: ", assembly)
)
suppressPackageStartupMessages({
  library(chromVAR)
  library(motifmatchr)
  library(TFBSTools)
})
set.seed(42)
workers <- as.integer(Sys.getenv("CHROMVAR_WORKERS", "1"))
if (workers > 1L) {
  BiocParallel::register(BiocParallel::MulticoreParam(workers = workers, progressbar = FALSE))
} else {
  BiocParallel::register(BiocParallel::SerialParam())
}
genome <- BSgenome::getBSgenome(genome_package)
coords <- read.delim(file.path(input, "peaks.tsv"), check.names = FALSE)
cells <- readLines(file.path(input, "cells.txt"))
compact <- file.path(input, "counts.bin")
if (file.exists(compact)) {
  pointer <- readBin(file.path(input, "column_ptr.bin"), integer(), length(cells) + 1L,
                     size = 4L, endian = "little")
  stopifnot(length(pointer) == length(cells) + 1L)
  nnz <- tail(pointer, 1L)
  index <- readBin(file.path(input, "row_index.bin"), integer(), nnz, size = 4L, endian = "little")
  values <- readBin(compact, numeric(), nnz, size = 8L, endian = "little")
  stopifnot(length(index) == nnz, length(values) == nnz)
  counts <- methods::new("dgCMatrix", p = pointer, i = index, x = values,
                         Dim = as.integer(c(nrow(coords), length(cells))))
  rm(pointer, index, values)
} else {
  counts <- Matrix::readMM(file.path(input, "counts.mtx"))
}
stopifnot(nrow(counts) == nrow(coords), ncol(counts) == length(cells))
chrom <- ifelse(startsWith(coords$chrom, "chr"), coords$chrom, paste0("chr", coords$chrom))
chrom <- ifelse(chrom == "chrMT", "chrM", chrom)
widths <- GenomeInfoDb::seqlengths(genome)
bound <- unname(widths[chrom])
keep <- !is.na(bound) & coords$chromStart >= 0 & coords$chromEnd > coords$chromStart &
  coords$chromEnd <= bound
if (!any(keep)) stop("All peak coordinates failed assembly validation")
coords <- coords[keep, , drop = FALSE]
ranges <- GenomicRanges::GRanges(chrom[keep],
  IRanges::IRanges(start = coords$chromStart + 1L, end = coords$chromEnd))
if (!all(keep)) counts <- counts[keep, , drop = FALSE]
counts <- methods::as(counts, "CsparseMatrix")
if (any(Matrix::colSums(counts) == 0)) stop("A cell has no valid assembly-matched peak counts")
exp <- SummarizedExperiment::SummarizedExperiment(
  assays = list(counts = counts), rowRanges = ranges)
rownames(exp) <- coords$peak
colnames(exp) <- cells
cat("Peaks in reference", nrow(exp), "of", length(keep), "on", assembly, "\n")
exp <- chromVAR::addGCBias(exp, genome = genome)
motifs <- readRDS(args[2])
stopifnot(length(motifs) > 0)
matches <- motifmatchr::matchMotifs(motifs, exp, genome = genome)
present <- Matrix::colSums(motifmatchr::motifMatches(matches)) > 0L
if (!any(present)) stop("No reference motif matched the retained peaks")
matches <- matches[, present]
motifs <- motifs[present]
ids <- names(motifs)
if (is.null(ids)) ids <- vapply(motifs, TFBSTools::ID, character(1))
tf <- vapply(motifs, TFBSTools::name, character(1))
metadata <- data.frame(id = ids, tf = tf, row.names = NULL)
cat("Motifs with matches", nrow(metadata), "\n")
cat("Computing GC- and accessibility-matched background peaks\n")
bg <- chromVAR::getBackgroundPeaks(exp, niterations = 50)
cat("Computing chromVAR deviation z-scores\n")
values <- chromVAR::deviationScores(chromVAR::computeDeviations(exp, matches, background_peaks = bg))
write.table(metadata, file.path(input, "motifs.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
con <- file(file.path(input, "scores.f32.tmp"), "wb")
writeBin(as.vector(values), con, size = 4L, endian = "little")
close(con)
stopifnot(file.rename(file.path(input, "scores.f32.tmp"), file.path(input, "scores.f32")))
