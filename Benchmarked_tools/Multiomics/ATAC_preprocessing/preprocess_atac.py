"""Generate the ATAC preprocessing inputs used in the R3 velocity benchmark."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import types

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from scipy import io, sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
GENOMES = ("hg38", "mm10", "mm39")
STAGES = ("lsi", "cistopic", "chromvar")
CISTOPIC_COMMIT = "ffc19c07b95d52a5f5c74387237f04639f39c404"


def read_barcodes(handle):
    obs = handle["obs"]
    cells = pd.Index(obs[obs.attrs["_index"]].asstr()[:])
    if not cells.is_unique:
        raise ValueError(f"Cell barcodes must be unique in {handle.filename}")
    return cells


def load_peak_counts(rna_path, atac_path, dataset, genome, expected_missing):
    """Align peak counts to the RNA barcode order and remove empty peaks."""
    with h5py.File(rna_path, "r") as rna_file:
        rna_cells = read_barcodes(rna_file)
    with h5py.File(atac_path, "r") as atac_file:
        peak_cells = read_barcodes(atac_file)
        positions = peak_cells.get_indexer(rna_cells)
        retained = positions >= 0
        missing = rna_cells[~retained]
        if len(missing) != expected_missing:
            raise ValueError(
                f"{dataset}: expected {expected_missing} RNA-only cells, found "
                f"{len(missing)} (examples: {missing[:5].tolist()})"
            )
        cells = rna_cells[retained]
        if len(cells) < 3:
            raise ValueError("At least three matched cells are required")
        peaks = read_elem(atac_file["var"])[["chrom", "chromStart", "chromEnd"]]
        matrix = sparse.csr_matrix(read_elem(atac_file["layers/counts"]))

    if matrix.shape != (len(peak_cells), len(peaks)) or not peaks.index.is_unique:
        raise ValueError("The counts layer must match unique peak and cell identifiers")
    if not cells.equals(peak_cells):
        matrix = matrix[positions[retained]]
    matrix.eliminate_zeros()
    matrix.sort_indices()
    for start in range(0, matrix.nnz, 1_000_000):
        values = matrix.data[start:start + 1_000_000]
        if not (np.isfinite(values).all() and (values >= 0).all()
                and (values == np.floor(values)).all()):
            raise ValueError("The counts layer must contain nonnegative integers")
    expressed_peaks = np.asarray(matrix.getnnz(axis=0)) > 0
    if not expressed_peaks.all():
        matrix = matrix[:, expressed_peaks]
        peaks = peaks.iloc[expressed_peaks].copy()
        matrix.sort_indices()
    if (matrix.getnnz(axis=1) == 0).any():
        raise ValueError("A retained cell has no peak counts")
    metadata = {
        "raw_peak_input": f"{dataset}/{atac_path.name}",
        "genome": genome,
        "r3_cell_count": len(rna_cells),
        "excluded_r3_barcodes": missing.to_numpy(dtype=str),
        "barcode_order_sha256": hashlib.sha256("\n".join(cells).encode()).hexdigest(),
    }
    return matrix, cells, peaks, metadata


def peak_lsi(matrix, cells, metadata):
    # Signac TF-IDF method 1: log1p(10000 * within-cell frequency * inverse frequency).
    data = normalize(matrix.astype(np.float32), norm="l1")
    idf = matrix.shape[0] / np.asarray(matrix.sum(axis=0)).ravel()
    data = data.multiply(idf).tocsr()
    data.data = np.log1p(data.data * 10000)
    svd = TruncatedSVD(n_components=min(51, min(matrix.shape) - 1), random_state=42)
    coords = svd.fit_transform(data)[:, 1:].astype(np.float32)
    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite LSI coordinates")
    lsi = ad.AnnData(coords, obs=pd.DataFrame(index=cells),
                     var=pd.DataFrame(index=[f"LSI_{i}" for i in range(2, coords.shape[1] + 2)]))
    lsi.uns.update(metadata, method="Signac TF-IDF method 1 + truncated SVD",
                   discarded_component=1, seed=42)
    return lsi


def fit_topic(matrix, cells, peaks, metadata, args):
    import torch

    torch.set_num_threads(min(args.threads, 4))
    torch.manual_seed(42)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    try:
        import torch_scatter
    except ImportError:
        # The published sampler only uses scatter(..., dim=0, reduce="sum").
        # PyTorch's index_add implements the same reduction without a CUDA extension.
        def scatter(values, index, dim, reduce):
            if dim != 0 or reduce != "sum":
                raise ValueError("Unsupported cisTopic reduction")
            shape = (int(index.max()) + 1,) + values.shape[1:]
            return values.new_zeros(shape).index_add_(0, index, values)
        sys.modules["torch_scatter"] = types.SimpleNamespace(scatter=scatter)
    sys.path.insert(0, str(args.cistopic_source))
    from cisTopic import cisTopic

    from Benchmarked_tools.Multiomics.ATAC_preprocessing.cistopic_r3 import count_based_sampler

    model = count_based_sampler(cisTopic, matrix, args.topics, 50 / args.topics, 0.1)
    batch_size = min(args.cell_batch, len(cells) - 1)
    while matrix.shape[0] % batch_size == 0:
        batch_size += 1
    theta, phi = model.fit(batch_size=batch_size, n_samples=args.iterations,
                           n_burnin=args.sample_interval, dev=args.device, save_data=False)
    theta = theta[1:].mean(0).cpu().numpy().astype(np.float32)
    phi = phi[1:].mean(0).cpu().numpy().astype(np.float32)
    if not np.isfinite(theta).all() or not np.isfinite(phi).all():
        raise ValueError("Nonfinite cisTopic factors")
    result = ad.AnnData(sparse.csr_matrix(matrix.shape, dtype=np.float32),
                        obs=pd.DataFrame(index=cells), var=peaks)
    result.obsm["cell_topic"] = theta
    result.varm["peak_topic"] = phi.T
    result.uns.update(metadata, method="CRAK-Velo cisTopic Gibbs sampler",
                      reconstruction="cell_topic @ peak_topic.T", seed=42,
                      iterations=args.iterations, topics=args.topics,
                      posterior_sample_interval=args.sample_interval, cell_batch=batch_size,
                      posterior_draws_discarded=1)
    return result


def export_counts(matrix, cells, peaks, metadata, directory, compact):
    if compact:
        if matrix.nnz > np.iinfo(np.int32).max:
            raise ValueError("The sparse count exchange requires a 32-bit column pointer")
        # The peak-by-cell transpose is CSC with the same indices as this CSR.
        # Read it directly in R to avoid a large Matrix Market triplet allocation.
        for name, vector, dtype in (
            ("row_index.bin", matrix.indices, "<i4"),
            ("column_ptr.bin", matrix.indptr, "<i4"),
            ("counts.bin", matrix.data, "<f8"),
        ):
            temporary = directory / (name + ".tmp")
            with temporary.open("wb") as stream:
                for start in range(0, len(vector), 1_000_000):
                    vector[start:start + 1_000_000].astype(dtype, copy=False).tofile(stream)
            temporary.replace(directory / name)
    else:
        temporary = directory / "counts.tmp.mtx"
        try:
            with threadpool_limits(limits=4):
                io.mmwrite(temporary, matrix.T, field="integer")
            temporary.replace(directory / "counts.mtx")
        finally:
            temporary.unlink(missing_ok=True)
    peaks.to_csv(directory / "peaks.tsv", sep="\t", index_label="peak")
    if any("\n" in cell or "\r" in cell for cell in cells):
        raise ValueError("Cell barcodes must each occupy one line")
    (directory / "cells.txt").write_text("\n".join(cells) + "\n")
    (directory / "genome.txt").write_text(metadata["genome"] + "\n")


def smooth_scores(scores, lsi):
    graph = NearestNeighbors(n_neighbors=15, n_jobs=2).fit(lsi)
    indices = graph.kneighbors(return_distance=False)
    rows = np.repeat(np.arange(len(indices)), indices.shape[1])
    weights = sparse.csr_matrix(
        (np.full(len(rows), 1 / indices.shape[1], dtype=np.float32),
         (rows, indices.ravel())), shape=(len(indices), len(indices)))
    return weights @ scores


def motif_tf_genes(motif_id, label):
    # Vierstra names look like Ahr+Arnt_3#AHR|bHLH|284|0.
    label = re.sub(r"_\d+#.*$", "", motif_id) if "#" in motif_id else label
    return [name.strip() for name in re.split(r"::|\+", re.sub(r"\(.*?\)", "", label).upper())
            if name.strip()]


def tf_selection(scores, metadata, rna):
    symbols = rna.var.get("gene_symbol", rna.var_names.to_series()).astype(str).str.upper()
    x = sparse.csc_matrix(rna.X, dtype=np.float32)
    x.eliminate_zeros()
    detected = np.diff(x.indptr)
    depths = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(10000, depths, out=np.zeros_like(depths), where=depths > 0)
    eligible = {}
    for idx in np.flatnonzero(detected >= 500):
        eligible.setdefault(symbols.iloc[idx], idx)
    best = {}
    for motif_idx, (motif_id, label) in enumerate(zip(metadata["id"], metadata["tf"])):
        for token in motif_tf_genes(motif_id, label):
            if token not in eligible:
                continue
            expression = np.log1p(x[:, eligible[token]].toarray().ravel() * scale)
            accessibility = scores[:, motif_idx]
            if np.std(accessibility) == 0 or np.std(expression) == 0:
                continue
            corr = float(np.corrcoef(expression, accessibility)[0, 1])
            if np.isfinite(corr) and (token not in best or corr > best[token][0]):
                best[token] = (corr, motif_idx)
    if not best:
        raise ValueError("No TF expressed in at least 500 cells has a matched motif")
    tfs = list(best)
    corr, indices = zip(*best.values())
    variables = metadata.iloc[list(indices)].copy()
    variables.index = pd.Index(tfs)
    variables["TF"] = tfs
    variables["pearson_r"] = corr
    return scores[:, list(indices)], variables


def prepare_chromvar(inputs, rna_path, lsi, dataset):
    """Convert chromVAR scores to AnnData and derive the DynaVelo TF matrix."""
    motif = pd.read_csv(inputs / "motifs.tsv", sep="\t", dtype=str)
    cells = pd.Index((inputs / "cells.txt").read_text().splitlines())
    if not cells.equals(lsi.obs_names):
        raise ValueError("Peak LSI and chromVAR cell order differ")
    scores = np.fromfile(inputs / "scores.f32", dtype="<f4").reshape(len(cells), len(motif))
    finite = np.isfinite(scores).all(axis=0)
    scores = scores[:, finite]
    motif = motif.loc[finite].set_index("id", drop=False)
    if not scores.shape[1]:
        raise ValueError("No motif has finite chromVAR scores across all cells")
    raw = ad.AnnData(scores, obs=pd.DataFrame(index=cells), var=motif)
    raw.var_names_make_unique()
    catalog = sorted({tf for motif_id, label in zip(motif["id"], motif["tf"])
                      for tf in motif_tf_genes(motif_id, label)})
    raw.uns.update(lsi.uns, motif_set="Vierstra individual v1",
                   background_iterations=50, tf_catalog=catalog)
    with h5py.File(rna_path, "r") as handle:
        rna = ad.AnnData(read_elem(handle["X"]),
                         obs=pd.DataFrame(index=read_barcodes(handle)),
                         var=read_elem(handle["var"]))
    missing = set(rna.obs_names) - set(cells)
    if missing != set(lsi.uns["excluded_r3_barcodes"]) or not set(cells).issubset(rna.obs_names):
        raise ValueError("RNA and chromVAR barcodes differ from the recorded common subset")
    if not rna.obs_names.equals(cells):
        rna = rna[cells]
    values, variables = tf_selection(smooth_scores(scores, lsi.X), motif, rna)
    dynavelo = ad.AnnData(values, obs=pd.DataFrame(index=cells), var=variables)
    dynavelo.uns.update(raw.uns, tf_min_detected_cells=500, smoothing_neighbors=15,
                        tf_expression_source=f"{dataset}/{rna_path.name}")
    return raw, dynavelo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Dataset directory name, e.g. 76_Mm_BrainE18")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing the dataset folders")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Write H5AD results under this directory, grouped by dataset")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--genome", choices=GENOMES, help="Required for a dataset absent from datasets.tsv")
    parser.add_argument("--expected-missing-atac-cells", type=int,
                        help="Number of RNA barcodes expected to be absent from the peak matrix")
    parser.add_argument("--cistopic-source", type=Path,
                        help="Checkout of the pinned PyTorch cisTopic repository")
    parser.add_argument("--motifs", type=Path, help="Vierstra_Individual_Motifs.rds")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--device", default="cpu", help="PyTorch device for cisTopic")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for cisTopic, capped at four")
    parser.add_argument("--chromvar-workers", type=int, default=1)
    parser.add_argument("--topics", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument("--cell-batch", type=int, default=64)
    args = parser.parse_args()
    if Path(args.dataset).name != args.dataset or args.dataset in {"", ".", ".."}:
        parser.error("dataset must be a single directory name")
    with (HERE / "datasets.tsv").open(newline="", encoding="utf-8") as stream:
        settings = {row["dataset"]: row for row in csv.DictReader(stream, delimiter="\t")}
    configured = settings.get(args.dataset, {})
    args.genome = args.genome or configured.get("genome")
    if args.genome is None:
        parser.error("--genome is required for this dataset")
    if args.expected_missing_atac_cells is None:
        args.expected_missing_atac_cells = int(configured.get("expected_missing_atac_cells", 0))
    if args.expected_missing_atac_cells < 0:
        parser.error("--expected-missing-atac-cells must be nonnegative")
    args.compact_counts = configured.get("chromvar_exchange", "compact") == "compact"
    if min(args.threads, args.chromvar_workers, args.topics, args.iterations,
           args.sample_interval, args.cell_batch) < 1:
        parser.error("Thread counts and cisTopic parameters must be positive")
    if "cistopic" in args.stages:
        if args.cistopic_source is None or not (args.cistopic_source / "cisTopic/__init__.py").is_file():
            parser.error("--cistopic-source must point to the cisTopic checkout")
        args.cistopic_source = args.cistopic_source.resolve()
        if args.topics > 255:
            parser.error("--topics cannot exceed 255 for this sampler")
        if args.iterations % args.sample_interval or args.iterations < 2 * args.sample_interval:
            parser.error("Choose a multiple of --sample-interval that retains at least two draws")
    if "chromvar" in args.stages:
        if args.motifs is None or not args.motifs.is_file():
            parser.error("--motifs must point to the Vierstra individual motif RDS")
        args.motifs = args.motifs.resolve()
    return args


def main():
    args = parse_args()
    input_dir = args.data_root / args.dataset
    rna_path = input_dir / f"{args.dataset}_rna.h5ad"
    atac_path = input_dir / f"{args.dataset}_atac.h5ad"
    output = args.output_root / args.dataset
    matrix, cells, peaks, metadata = load_peak_counts(
        rna_path, atac_path, args.dataset, args.genome, args.expected_missing_atac_cells
    )
    print(f"{args.dataset}: {matrix.shape[0]} cells, {matrix.shape[1]} peaks", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    needs_chromvar = "chromvar" in args.stages
    with TemporaryDirectory(prefix=".atac-preprocess-", dir=output) as temporary:
        stage = Path(temporary)
        if "lsi" in args.stages or needs_chromvar:
            lsi = peak_lsi(matrix, cells, metadata)
            lsi.write_h5ad(stage / "lsi.h5ad", compression="lzf")
        if "cistopic" in args.stages:
            topics = fit_topic(matrix, cells, peaks, metadata, args)
            topics.uns["sampler_reference_commit"] = CISTOPIC_COMMIT
            topics.write_h5ad(stage / "cistopic.h5ad", compression="lzf")
            del topics
        if needs_chromvar:
            inputs = stage / "chromvar_input"
            inputs.mkdir()
            export_counts(matrix, cells, peaks, metadata, inputs, args.compact_counts)
            del matrix
            subprocess.run(
                [args.rscript, "--vanilla", str(HERE / "chromvar.R"), str(inputs), str(args.motifs)],
                env={**os.environ, "CHROMVAR_WORKERS": str(args.chromvar_workers)},
                check=True,
            )
            raw, dynavelo = prepare_chromvar(inputs, rna_path, lsi, args.dataset)
            raw.write_h5ad(stage / "chromvar_z.h5ad", compression="lzf")
            dynavelo.write_h5ad(stage / "chromvar_dynavelo.h5ad", compression="lzf")
        for path in sorted(stage.glob("*.h5ad")):
            destination = path.replace(output / path.name)
            print(f"Wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
