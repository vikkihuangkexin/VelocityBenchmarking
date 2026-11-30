#!/usr/bin/env python3
"""Select cluster-enriched ATAC peaks and export a scKINETICS BED."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.sparse import coo_matrix, csr_matrix, issparse, vstack
from scipy.stats import hypergeom


FORMAT_INPUTS = {
    "10x": ("matrix_dir",),
    "10x-h5": ("atac_counts",),
    "h5ad": ("atac_counts",),
    "table": ("atac_counts",),
    "share-seq": ("atac_counts", "atac_barcodes", "atac_peaks", "barcode_map"),
}
FORMAT_OPTIONS = {
    "h5ad": ("counts_layer",),
    "table": ("atac_barcodes", "atac_peaks"),
    "share-seq": ("rna_id_kind", "matrix_id_kind"),
}
ID_KINDS = ("rna", "atac")
PATH_FIELDS = ("input_h5ad", "matrix_dir", "atac_counts", "atac_barcodes", "atac_peaks", "barcode_map")
COMMON_FIELDS = ("sample_name", "input_format", "genome", "cluster_key", "input_h5ad",
                 "rna_barcode_key", "chromosomes")
DATASET_FIELDS = (*COMMON_FIELDS, "counts_layer", "rna_id_kind", "matrix_id_kind", *PATH_FIELDS[1:])
PEAK_PATTERN = re.compile(r"([^:\s]+):(\d+)-(\d+)")
TENX_PATTERN = re.compile(r"(?:^|:)([ACGTN]{16})(?:-([1-9]\d*)|(x))?$", re.IGNORECASE)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-file", type=Path, help="CSV with one dataset per row.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the BED and TSV/JSON reports.")
    parser.add_argument("--sample-name", help="Prefix for the output filenames.")
    parser.add_argument("--input-format", choices=FORMAT_INPUTS)
    parser.add_argument("--input-h5ad", help="RNA H5AD with barcode index and cell labels in obs.")
    parser.add_argument("--genome", help="Assembly label for the supplied ATAC coordinates.")
    parser.add_argument("--cluster-key", help="RNA obs label column (default: celltype).")
    parser.add_argument("--rna-barcode-key", help="RNA obs column to use as the ATAC matching ID.")
    parser.add_argument("--chromosomes", help="Comma-separated chromosome names to test (default: all).")
    parser.add_argument("--matrix-dir", help="10x MEX directory containing features, barcodes and the count matrix.")
    parser.add_argument("--atac-counts", help="10x H5, peak-level H5AD, dense CSV/TSV, or SHARE-seq MTX.")
    parser.add_argument("--counts-layer", help="ATAC H5AD raw count layer (default: counts); use X for raw .X.")
    parser.add_argument("--atac-barcodes", help="Headerless matrix-column barcode file for SHARE-seq or a numeric table.")
    parser.add_argument("--atac-peaks", help="Headerless matrix-row peak BED for SHARE-seq or a numeric table.")
    parser.add_argument("--barcode-map", help="SHARE-seq TSV with atac.bc and rna.bc columns.")
    parser.add_argument("--rna-id-kind", choices=ID_KINDS, help="Modality of H5AD obs_names for SHARE-seq (default: rna).")
    parser.add_argument("--matrix-id-kind", choices=ID_KINDS, help="Modality of matrix barcodes for SHARE-seq (default: rna).")
    parser.add_argument("--allow-partial-overlap", action="store_true",
                        help="Use the matched intersection and report unmatched RNA cells.")
    parser.add_argument("--padj-cutoff", type=float, default=0.05)
    parser.add_argument("--log2fc-cutoff", type=float, default=1.0)
    parser.add_argument("--top-n-per-cluster", type=int, default=1000)
    parser.add_argument("--max-peak-width", type=int, default=2000, help="Exclusive width limit in bp.")
    parser.add_argument("--pseudocount", type=float, default=0.5, help="Used for effect-size estimates only.")
    args = parser.parse_args()
    if args.metadata_file and any(getattr(args, key) is not None for key in DATASET_FIELDS):
        parser.error("--metadata-file cannot be combined with per-dataset arguments")
    if not 0 <= args.padj_cutoff <= 1:
        parser.error("--padj-cutoff must be between 0 and 1")
    if not np.isfinite(args.log2fc_cutoff) or args.log2fc_cutoff < 0:
        parser.error("--log2fc-cutoff must be finite and nonnegative")
    if args.top_n_per_cluster < 1 or args.max_peak_width < 2:
        parser.error("--top-n-per-cluster must be positive and --max-peak-width must exceed 1")
    if not np.isfinite(args.pseudocount) or args.pseudocount <= 0:
        parser.error("--pseudocount must be finite and positive")
    return args


def dataset_options(row, base):
    options = {key: (row.get(key) or "").strip() for key in DATASET_FIELDS}
    sample = options["sample_name"]
    input_format = options["input_format"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sample):
        raise ValueError("sample_name must start with a letter or digit and contain only letters, digits, . _ or -")
    if input_format not in FORMAT_INPUTS:
        raise ValueError(f"{sample}: input_format must be one of {', '.join(FORMAT_INPUTS)}")
    if not options["genome"]:
        raise ValueError(f"{sample}: genome must name the assembly of the ATAC coordinates")
    options["cluster_key"] = options["cluster_key"] or "celltype"
    required = ("input_h5ad", *FORMAT_INPUTS[input_format])
    allowed = set(COMMON_FIELDS) | set(required) | set(FORMAT_OPTIONS.get(input_format, ()))
    if input_format == "share-seq":
        for field in ("rna_id_kind", "matrix_id_kind"):
            options[field] = options[field] or "rna"
            if options[field] not in ID_KINDS:
                raise ValueError(f"{sample}: {field} must be rna or atac")
    if input_format == "h5ad":
        options["counts_layer"] = options["counts_layer"] or "counts"
    if input_format == "table" and bool(options["atac_barcodes"]) != bool(options["atac_peaks"]):
        raise ValueError(f"{sample}: a headerless counts table requires both atac_barcodes and atac_peaks")
    if options["chromosomes"]:
        options["chromosomes"] = [name.strip() for name in options["chromosomes"].split(",")]
        if any(not name for name in options["chromosomes"]):
            raise ValueError(f"{sample}: chromosome names cannot be empty")
    if missing := [name for name in required if not options[name]]:
        raise ValueError(f"{sample}: missing required inputs: {', '.join(missing)}")
    if unused := [name for name in DATASET_FIELDS if name not in allowed and options[name]]:
        raise ValueError(f"{sample}: fields not used with {input_format}: {', '.join(unused)}")
    for field in (name for name in PATH_FIELDS if options[name]):
        path = (base / options[field]).resolve()
        valid = path.is_dir() if field == "matrix_dir" else path.is_file()
        if not valid:
            raise FileNotFoundError(f"{sample}: {field} not found: {path}")
        options[field] = path
    return options


def read_datasets(args):
    if args.metadata_file is None:
        return [dataset_options(vars(args), Path.cwd())]
    path = args.metadata_file.resolve()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or set(columns) - set(DATASET_FIELDS):
            raise ValueError("Metadata CSV contains duplicated or unrecognized column names")
        datasets = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: wrong number of CSV fields")
            try:
                datasets.append(dataset_options(row, path.parent))
            except ValueError as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    if not datasets:
        raise ValueError(f"{path}: no dataset rows")
    names = [d["sample_name"] for d in datasets]
    if len(set(names)) != len(names):
        raise ValueError("sample_name must be unique in the metadata CSV")
    return datasets


def read_rna_labels(path, key):
    with h5py.File(path, "r") as obj:
        obs = read_elem(obj["obs"])
        if key not in obs:
            raise ValueError(f"{path}: obs has no {key!r} column")
        labels = obs[key].copy()
    labels.index = unique_barcodes(labels.index, "RNA obs_names")
    if labels.isna().any() or (labels.astype(str).str.strip() == "").any():
        raise ValueError(f"{path}: obs[{key!r}] must label every RNA cell")
    return labels.astype(str)


def unique_barcodes(values, description):
    values = pd.Index(values, dtype=str)
    if len(values) == 0 or values.isna().any() or (values.str.strip() == "").any():
        raise ValueError(f"{description} contains no identifiers or contains empty identifiers")
    if not values.is_unique:
        duplicate = values[values.duplicated()][0]
        raise ValueError(f"{description} contains duplicate barcode {duplicate!r}")
    return values


def read_barcode_file(path):
    barcodes = pd.read_csv(path, sep="\t", header=None, usecols=[0], dtype=str, keep_default_na=False)[0]
    return unique_barcodes(barcodes, str(path))


def mex_file(directory, name):
    for filename in (name + ".gz", name):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing {name} or {name}.gz in {directory}")


def parse_coordinates(value):
    match = PEAK_PATTERN.fullmatch(value)
    if match is None:
        return None
    return match[1], int(match[2]), int(match[3])


def read_tenx_peaks(path):
    features = pd.read_csv(path, sep="\t", header=None, dtype=str, keep_default_na=False)
    if features.shape[1] not in (2, 3, 6):
        raise ValueError(f"{path}: expected 2, 3 or 6 feature columns")
    rows = []
    peak_features = features if features.shape[1] == 2 else features.loc[features[2].eq("Peaks")]
    for row in peak_features.itertuples(index=True, name=None):
        row_index, feature_id, feature_name, *_ = row
        coordinates = parse_coordinates(feature_name) or parse_coordinates(feature_id)
        if len(row) == 7 and any(row[-3:]):
            try:
                peak_fields = row[-3], int(row[-2]), int(row[-1])
            except ValueError as error:
                raise ValueError(f"{path}: invalid peak coordinates in feature row {row_index + 1}") from error
            if coordinates is not None and coordinates != peak_fields:
                raise ValueError(f"{path}: conflicting peak coordinates in feature row {row_index + 1}")
            coordinates = peak_fields
        if coordinates is None:
            raise ValueError(f"{path}: no chr:start-end coordinates in peak feature row {row_index + 1}")
        rows.append((row_index, *coordinates))
    return pd.DataFrame(rows, columns=["index", "chrom", "start", "end"]), len(features)


def read_share_peaks(path):
    coordinates = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], keep_default_na=False,
                              dtype={0: str, 1: np.int64, 2: np.int64})
    coordinates.columns = ["chrom", "start", "end"]
    coordinates.insert(0, "index", np.arange(len(coordinates)))
    return coordinates, len(coordinates)


def peaks_from_names(names, positions, description):
    rows = []
    for position, name in zip(positions, names):
        coordinates = parse_coordinates(str(name))
        if coordinates is None:
            raise ValueError(f"{description}: expected chr:start-end for peak {name!r}")
        rows.append((position, *coordinates))
    return pd.DataFrame(rows, columns=["index", "chrom", "start", "end"])


def read_10x_h5_axes(matrix):
    atac = unique_barcodes(matrix["barcodes"].asstr()[:], "10x H5 barcodes")
    features = matrix["features"]
    kinds = features["feature_type"].asstr()[:]
    n_features, n_cells = map(int, matrix["shape"][:])
    if (len(kinds), len(atac)) != (n_features, n_cells):
        raise ValueError("10x H5 shape disagrees with its features or barcodes")
    positions = np.flatnonzero(kinds == "Peaks")
    candidates = [features[key].asstr()[:][positions] for key in ("interval", "name", "id") if key in features]
    names = [next((name for name in row if parse_coordinates(name)), row[0]) for row in zip(*candidates)]
    if len(names) != len(positions):
        raise ValueError("10x H5 lacks peak coordinates in features/interval, name or id")
    return atac, peaks_from_names(names, positions, "10x H5"), n_features


def read_h5ad_peaks(var):
    feature_key = next((key for key in ("feature_types", "feature_type") if key in var), None)
    positions = np.flatnonzero(var[feature_key].eq("Peaks").fillna(False)) if feature_key else np.arange(len(var))
    peaks = var.iloc[positions]
    for fields in (("chrom", "chromStart", "chromEnd"), ("chrom", "start", "end")):
        if all(field in peaks for field in fields):
            result = peaks.loc[:, list(fields)].copy()
            result.columns = ["chrom", "start", "end"]
            if result["chrom"].isna().any():
                raise ValueError("ATAC H5AD has missing peak chromosomes")
            result["chrom"] = result["chrom"].astype(str)
            for key in ("start", "end"):
                values = pd.to_numeric(result[key]).to_numpy()
                if not np.all(np.isfinite(values) & (values == np.floor(values))):
                    raise ValueError("ATAC H5AD peak coordinates must be finite integers")
                result[key] = values.astype(np.int64)
            return result.reset_index(drop=True).assign(index=positions)
    return peaks_from_names(peaks.index, positions, "ATAC H5AD var_names")


def table_separator(path):
    extension = path.with_suffix("").suffix if path.suffix.lower() == ".gz" else path.suffix
    if extension.lower() not in (".csv", ".tsv"):
        raise ValueError(f"{path}: expected a .csv or .tsv count table, optionally gzip-compressed")
    return "," if extension.lower() == ".csv" else "\t"


def table_first_row(path, separator):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        row = next(csv.reader(handle, delimiter=separator), [])
    if not row:
        raise ValueError(f"{path}: empty count table")
    return row


def read_table_axes(path, separator, barcodes_path, peaks_path):
    first = table_first_row(path, separator)
    if barcodes_path:
        atac = read_barcode_file(barcodes_path)
        if len(first) != len(atac):
            raise ValueError(f"{path}: table width disagrees with its barcode file")
        peaks, _ = read_share_peaks(peaks_path)
    else:
        atac = unique_barcodes(first[1:], f"{path} column barcodes")
        names = pd.read_csv(path, sep=separator, header=None, skiprows=1, usecols=[0],
                            dtype=str, keep_default_na=False)[0]
        peaks = peaks_from_names(names, np.arange(len(names)), str(path))
    return atac, peaks


def eligible_peaks(peaks, width_max):
    if peaks.empty:
        raise ValueError("No ATAC peak features were found")
    if not peaks["chrom"].str.match(r"^[^:\s]+$").all():
        raise ValueError("Peak chromosomes must be nonempty names without spaces or colons")
    if (peaks["start"] < 0).any() or (peaks["end"] <= peaks["start"]).any():
        raise ValueError("Peak coordinates must satisfy 0 <= start < end")
    if peaks.duplicated(["chrom", "start", "end"]).any():
        raise ValueError("Duplicate ATAC peak coordinates")
    peaks = peaks.assign(width=peaks["end"] - peaks["start"])
    peaks = peaks.loc[peaks["width"] < width_max].reset_index(drop=True)
    if peaks.empty:
        raise ValueError(f"No peaks satisfy the width limit of < {width_max} bp")
    names = peaks["chrom"] + ":" + peaks["start"].astype(str) + "-" + peaks["end"].astype(str)
    return peaks.assign(feature_id=names)


def tenx_identity(value):
    match = TENX_PATTERN.search(value)
    if match is None:
        return None
    gem = int(match[2]) if match[2] else 1 if match[3] else None
    return match[1].upper(), gem


def align_tenx(rna, atac):
    by_identity = defaultdict(list)
    by_sequence = defaultdict(list)
    for index, barcode in enumerate(atac):
        if (identity := tenx_identity(barcode)) is not None:
            by_identity[identity].append(index)
            by_sequence[identity[0]].append(index)

    matched = atac.get_indexer(rna)
    for index in np.flatnonzero(matched < 0):
        identity = tenx_identity(rna[index])
        if identity is None:
            continue
        seq, gem = identity
        same_sequence = by_sequence[seq]
        candidates = same_sequence if gem is None else by_identity[identity]
        if gem is not None and not candidates and len(same_sequence) == 1:
            candidates = by_identity[(seq, None)]
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous 10x barcode {rna[index]!r}; supply unambiguous GEM suffixes")
        if candidates:
            matched[index] = candidates[0]
    return matched


def normalize_share_barcodes(barcodes):
    return pd.Index(barcodes).str.replace(r"\.(?=R[23]\.|P1\.)", ",", regex=True)


def align_share(rna, atac, map_path, rna_kind, matrix_kind):
    crosswalk = pd.read_csv(map_path, sep="\t", dtype=str, keep_default_na=False)
    for name in ("rna.bc", "atac.bc"):
        if name not in crosswalk:
            raise ValueError(f"{map_path}: required column {name!r} is missing")
        normalized = normalize_share_barcodes(crosswalk[name])
        crosswalk[name] = unique_barcodes(normalized, f"{map_path}: {name}")
    rna = unique_barcodes(normalize_share_barcodes(rna), "normalized SHARE-seq RNA obs_names")
    atac = unique_barcodes(normalize_share_barcodes(atac), "normalized SHARE-seq matrix barcodes")
    source_key, target_key = f"{rna_kind}.bc", f"{matrix_kind}.bc"
    translated = crosswalk.set_index(source_key, drop=False)[target_key].reindex(rna)
    return atac.get_indexer(translated)


def open_matrix(path):
    return gzip.open(path, "rt", encoding="ascii") if path.suffix == ".gz" else path.open(encoding="ascii")


def read_accessibility(path, n_features, n_barcodes, peak_indexes, cell_indexes):
    """Stream the feature-by-cell MEX, keeping positive counts in the selected axes."""
    row_lookup = np.full(n_features, -1, dtype=np.int32)
    col_lookup = np.full(n_barcodes, -1, dtype=np.int32)
    row_lookup[peak_indexes] = np.arange(len(peak_indexes), dtype=np.int32)
    col_lookup[cell_indexes] = np.arange(len(cell_indexes), dtype=np.int32)
    rows_kept, columns_kept = [], []
    read_entries = 0
    with open_matrix(path) as handle:
        header = handle.readline().strip().lower()
        if header != "%%matrixmarket matrix coordinate integer general":
            raise ValueError(f"{path}: expected a general coordinate Matrix Market file with integer counts")
        dimensions = next((line for line in handle if line.strip() and not line.lstrip().startswith("%")), "")
        dims = dimensions.split()
        if len(dims) != 3:
            raise ValueError(f"{path}: missing Matrix Market dimensions")
        rows, columns, entries = map(int, dims)
        if (rows, columns) != (n_features, n_barcodes) or entries < 0:
            raise ValueError(f"{path}: matrix dimensions must be {n_features} features × {n_barcodes} barcodes")
        if entries:
            chunks = pd.read_csv(handle, sep=r"\s+", comment="%", header=None,
                                 dtype=np.int64, chunksize=2_000_000, na_filter=False)
            for chunk in chunks:
                if chunk.shape[1] != 3:
                    raise ValueError(f"{path}: expected row, column and count in each matrix entry")
                row, column, count = chunk.to_numpy().T
                if (row < 1).any() or (row > rows).any() or (column < 1).any() or (column > columns).any():
                    raise ValueError(f"{path}: matrix index is out of bounds")
                if (count < 0).any():
                    raise ValueError(f"{path}: raw ATAC counts must be nonnegative")
                read_entries += len(count)
                peak, cell = row_lookup[row - 1], col_lookup[column - 1]
                keep = (peak >= 0) & (cell >= 0) & (count > 0)
                rows_kept.append(cell[keep])
                columns_kept.append(peak[keep])
        elif any(line.strip() and not line.lstrip().startswith("%") for line in handle):
            raise ValueError(f"{path}: matrix entries present despite a zero entry count")
    if read_entries != entries:
        raise ValueError(f"{path}: expected {entries} entries, read {read_entries}")
    row = np.concatenate(rows_kept) if rows_kept else np.empty(0, dtype=np.int32)
    column = np.concatenate(columns_kept) if columns_kept else np.empty(0, dtype=np.int32)
    shape = len(cell_indexes), len(peak_indexes)
    return coo_matrix((np.ones(len(row), dtype=bool), (row, column)), shape=shape).tocsr()


def binary_counts(matrix):
    values = matrix.data if issparse(matrix) else np.asarray(matrix)
    if (values.dtype.kind not in "biuf" or (values < 0).any()
            or (values.dtype.kind == "f" and not np.all(np.isfinite(values) & (values == np.floor(values))))):
        raise ValueError("ATAC counts must be finite nonnegative integers")
    result = csr_matrix(matrix, dtype=bool)
    result.sum_duplicates()
    result.eliminate_zeros()
    return result


def batches(indexes, size):
    for offset in range(0, len(indexes), size):
        yield indexes[offset:offset + size]


def read_sparse_h5_accessibility(matrix, shape, column_indexes, row_indexes):
    """Read compressed HDF5 blocks on the major axis and return a binary CSR."""
    n_rows, n_columns = shape
    pointers = matrix["indptr"][:]
    indices, data = matrix["indices"], matrix["data"]
    if (len(pointers) != n_rows + 1 or pointers[0] != 0 or pointers[-1] != len(indices)
            or len(indices) != len(data) or (pointers[1:] < pointers[:-1]).any()):
        raise ValueError("Invalid HDF5 sparse matrix pointers")
    order = np.argsort(row_indexes)
    ordered_rows = row_indexes[order]
    window_breaks = np.flatnonzero(np.diff(ordered_rows // 512)) + 1
    blocks = []
    for rows in np.split(ordered_rows, window_breaks):
        first, last = rows[0], rows[-1] + 1
        start, end = pointers[first], pointers[last]
        features = indices[start:end]
        if (features < 0).any() or (features >= n_columns).any():
            raise ValueError("HDF5 sparse matrix index out of bounds")
        block = csr_matrix((data[start:end], features, pointers[first:last + 1] - start),
                           shape=(last - first, n_columns))
        blocks.append(binary_counts(block[rows - first, :][:, column_indexes]))
    return vstack(blocks, format="csr")[np.argsort(order), :]


def read_h5ad_accessibility(counts, expected_shape, peak_indexes, cell_indexes):
    if isinstance(counts, h5py.Group):
        if tuple(counts.attrs["shape"]) != expected_shape:
            raise ValueError("ATAC H5AD count matrix shape disagrees with obs and var")
        encoding = counts.attrs.get("encoding-type")
        if encoding == "csr_matrix":
            return read_sparse_h5_accessibility(counts, expected_shape, peak_indexes, cell_indexes)
        if encoding == "csc_matrix":
            transposed = read_sparse_h5_accessibility(counts, expected_shape[::-1], cell_indexes, peak_indexes)
            return transposed.T.tocsr()
        raise ValueError(f"Unsupported sparse H5AD counts encoding {encoding!r}")
    if counts.shape != expected_shape:
        raise ValueError("ATAC H5AD count matrix shape disagrees with obs and var")
    order = np.argsort(cell_indexes)
    size = max(1, min(512, 2_000_000 // counts.shape[1]))
    blocks = [binary_counts(counts[rows, :][:, peak_indexes]) for rows in batches(cell_indexes[order], size)]
    return vstack(blocks, format="csr")[np.argsort(order), :]


def read_table_accessibility(path, separator, header, n_features, n_cells, peak_indexes, cell_indexes):
    n_columns = n_cells + int(header)
    peak_mask = np.zeros(n_features, dtype=bool)
    peak_mask[peak_indexes] = True
    dtype = defaultdict(lambda: np.int64, {0: str}) if header else np.int64
    chunk_size = max(1, min(2048, 8_000_000 // n_columns))
    blocks = []
    offset = 0
    with pd.read_csv(path, sep=separator, header=None, skiprows=int(header), dtype=dtype,
                     na_filter=False, chunksize=chunk_size) as chunks:
        for chunk in chunks:
            end = offset + len(chunk)
            if len(chunk.columns) != n_columns or end > n_features:
                raise ValueError(f"{path}: count table shape disagrees with peak and barcode axes")
            raw = chunk.iloc[:, int(header):].to_numpy()
            if raw.dtype.kind not in "iu" or (raw < 0).any():
                raise ValueError(f"{path}: count table must contain nonnegative integers")
            retain = peak_mask[offset:end]
            if retain.any():
                blocks.append(csr_matrix(raw[retain, :][:, cell_indexes] > 0))
            offset = end
    if offset != n_features:
        raise ValueError(f"{path}: count table has {offset} rows, expected {n_features}")
    return vstack(blocks, format="csr").T.tocsr()


def bh_adjust(pvalues):
    order = np.argsort(pvalues, kind="mergesort")
    adjusted = pvalues[order] * len(pvalues) / np.arange(1, len(pvalues) + 1, dtype=np.float64)
    reordered = np.empty_like(adjusted)
    reordered[order] = np.minimum(np.minimum.accumulate(adjusted[::-1])[::-1], 1.0)
    return reordered


def select_peaks(matrix, peaks, labels, args):
    labels = labels.to_numpy()
    groups = sorted(set(labels))
    if len(groups) < 2:
        raise ValueError("At least two cell types must remain after barcode alignment")
    total = matrix.getnnz(axis=0).astype(np.int64)
    tests = []
    summary = []
    for group in groups:
        in_group = labels == group
        n_group = int(in_group.sum())
        n_rest = len(labels) - n_group
        group_open = matrix[in_group, :].getnnz(axis=0).astype(np.int64)
        rest_open = total - group_open
        p = args.pseudocount
        log2fc = np.log2(((group_open + p) / (n_group + 2 * p)) / ((rest_open + p) / (n_rest + 2 * p)))
        odds = ((group_open + p) * (n_rest - rest_open + p)) / ((n_group - group_open + p) * (rest_open + p))
        pvalues = hypergeom.sf(group_open - 1, len(labels), total, n_group)
        pvalues = np.nan_to_num(pvalues, nan=1.0, posinf=1.0, neginf=1.0)
        padj = bh_adjust(pvalues)
        candidates = np.flatnonzero((padj <= args.padj_cutoff) & (log2fc >= args.log2fc_cutoff) & (group_open > 0))
        scores = -np.log10(np.maximum(padj[candidates], 1e-300)) * log2fc[candidates]
        order = np.lexsort((-log2fc[candidates], padj[candidates], -scores))[:args.top_n_per_cluster]
        kept = candidates[order]
        summary.append({"cluster": group, "n_cells": n_group, "candidate_peak_count": len(candidates),
                        "selected_peak_count": len(kept)})
        if len(kept):
            coords = peaks.iloc[kept][["feature_id", "chrom", "start", "end", "width"]].copy()
            coords.insert(0, "cluster", group)
            tests.append(coords.assign(group_open_cells=group_open[kept], rest_open_cells=rest_open[kept],
                                       group_open_fraction=group_open[kept] / n_group,
                                       rest_open_fraction=rest_open[kept] / n_rest,
                                       log2fc=log2fc[kept], odds_ratio=odds[kept], pvalue=pvalues[kept],
                                       padj=padj[kept], score=scores[order]))
        print(f"  {group}: {n_group:,} cells, {len(candidates):,} candidates, {len(kept):,} selected", flush=True)
    if not tests:
        raise ValueError("No peaks passed the differential accessibility thresholds")
    return pd.concat(tests, ignore_index=True), pd.DataFrame(summary)


def chrom_rank(chrom):
    name = re.sub(r"^chr", "", chrom, flags=re.IGNORECASE)
    if name.isdigit():
        return 0, int(name), chrom
    return 1, {"X": 1000, "Y": 1001, "M": 1002, "MT": 1002}.get(name.upper(), 2000), chrom


def write_outputs(output, prefix, selected, summary, alignment, audit):
    by_cluster = selected[["chrom", "start", "end", "cluster"]].drop_duplicates().copy()
    by_cluster["peak_name"] = by_cluster["chrom"] + ":" + by_cluster["start"].astype(str) + "-" + by_cluster["end"].astype(str)
    by_cluster = by_cluster.rename(columns={"start": "chromStart", "end": "chromEnd"})
    bed = selected[["chrom", "start", "end"]].drop_duplicates().copy()
    bed["_rank"] = bed["chrom"].map(chrom_rank)
    bed = bed.sort_values(["_rank", "start", "end"]).drop(columns="_rank")
    audit["selected_unique_peaks"] = len(bed)
    tables = {"peaks.bed": bed, "peaks_by_cluster.tsv": by_cluster, "peak_table.tsv": selected,
              "peak_summary.tsv": summary, "cell_alignment.tsv": alignment}
    input_paths = {Path(path).resolve() for path in audit["sources"].values()}
    for suffix in (*tables, "input_audit.json"):
        if (output / (prefix + suffix)).resolve() in input_paths:
            raise ValueError(f"Output {prefix + suffix} would replace an input file")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        for suffix, table in tables.items():
            table.to_csv(staging / (prefix + suffix), sep="\t", index=False, header=not suffix.endswith(".bed"))
        audit_path = staging / (prefix + "input_audit.json")
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for suffix in tables:
            path = staging / (prefix + suffix)
            path.replace(output / path.name)
        audit_path.replace(output / audit_path.name)
    print(f"  Wrote {len(bed):,} unique peaks to {output / (prefix + 'peaks.bed')}", flush=True)


def open_atac(dataset, stack):
    input_format = dataset["input_format"]
    matrix_path = dataset["atac_counts"]
    sources = {"input_h5ad": str(dataset["input_h5ad"])}
    if input_format == "10x":
        directory = dataset["matrix_dir"]
        matrix_path = mex_file(directory, "matrix.mtx")
        barcode_path = mex_file(directory, "barcodes.tsv")
        peak_path = mex_file(directory, "features.tsv")
        atac = read_barcode_file(barcode_path)
        peaks, n_features = read_tenx_peaks(peak_path)
        matrix_reader = partial(read_accessibility, matrix_path, n_features, len(atac))
        sources.update(atac_barcodes=str(barcode_path), atac_features_or_peaks=str(peak_path))
    elif input_format == "share-seq":
        barcode_path = dataset["atac_barcodes"]
        peak_path = dataset["atac_peaks"]
        atac = read_barcode_file(barcode_path)
        peaks, n_features = read_share_peaks(peak_path)
        matrix_reader = partial(read_accessibility, matrix_path, n_features, len(atac))
        sources.update(atac_barcodes=str(barcode_path), atac_features_or_peaks=str(peak_path),
                       barcode_map=str(dataset["barcode_map"]))
    elif input_format == "10x-h5":
        h5 = stack.enter_context(h5py.File(matrix_path, "r"))
        matrix = h5["matrix"]
        atac, peaks, n_features = read_10x_h5_axes(matrix)
        matrix_reader = partial(read_sparse_h5_accessibility, matrix, (len(atac), n_features))
    elif input_format == "h5ad":
        h5 = stack.enter_context(h5py.File(matrix_path, "r"))
        atac = unique_barcodes(read_elem(h5["obs"]).index, "ATAC H5AD obs_names")
        var = read_elem(h5["var"])
        peaks = read_h5ad_peaks(var)
        layer = dataset["counts_layer"]
        key = "X" if layer == "X" else f"layers/{layer}"
        if key not in h5:
            raise ValueError(f"{matrix_path}: no raw counts at {key}; check --counts-layer")
        matrix_reader = partial(read_h5ad_accessibility, h5[key], (len(atac), len(var)))
    else:
        barcode_path = dataset["atac_barcodes"]
        peak_path = dataset["atac_peaks"]
        separator = table_separator(matrix_path)
        atac, peaks = read_table_axes(matrix_path, separator, barcode_path, peak_path)
        matrix_reader = partial(read_table_accessibility, matrix_path, separator, not barcode_path,
                                len(peaks), len(atac))
        if barcode_path:
            sources.update(atac_barcodes=str(barcode_path), atac_features_or_peaks=str(peak_path))
    sources["atac_counts"] = str(matrix_path)
    return atac, peaks, matrix_reader, sources


def match_cells(dataset, labels, atac, allow_partial_overlap):
    rna = labels.index
    barcode_key = dataset["rna_barcode_key"]
    if barcode_key:
        with h5py.File(dataset["input_h5ad"], "r") as h5:
            if barcode_key not in h5["obs"]:
                raise ValueError(f"RNA H5AD obs has no {barcode_key!r} column")
            rna = unique_barcodes(read_elem(h5["obs"][barcode_key]), f"RNA obs[{barcode_key!r}]")
    if dataset["input_format"] == "share-seq":
        matched = align_share(rna, atac, dataset["barcode_map"], dataset["rna_id_kind"], dataset["matrix_id_kind"])
    elif dataset["input_format"] == "10x" and not barcode_key:
        matched = align_tenx(rna, atac)
    else:
        matched = atac.get_indexer(rna)

    keep = matched >= 0
    n_matched = int(keep.sum())
    if len(set(matched[keep])) != n_matched:
        raise ValueError("Multiple RNA cells resolve to the same ATAC column")
    if not n_matched:
        raise ValueError("No RNA cells matched ATAC barcodes")
    if not allow_partial_overlap and not keep.all():
        preview = ", ".join(labels.index[~keep][:5])
        raise ValueError(f"{len(labels) - n_matched} RNA cells did not match ATAC, e.g. {preview}; "
                         "check barcode identifiers or use --allow-partial-overlap")
    if labels.iloc[keep].nunique() < 2:
        raise ValueError("At least two cell types must remain after barcode alignment")
    print(f"  Matched {n_matched:,} of {len(labels):,} RNA cells to {len(atac):,} ATAC columns", flush=True)
    alignment = pd.DataFrame({"rna_barcode": labels.index,
                              "atac_matrix_barcode": [atac[pos] if pos >= 0 else "" for pos in matched],
                              "cluster": labels.to_numpy(), "status": np.where(keep, "matched", "unmatched")})
    if barcode_key:
        alignment.insert(1, "rna_match_id", rna)
    return matched, alignment


def run_dataset(dataset, args):
    sample = dataset["sample_name"]
    print(sample, flush=True)
    labels = read_rna_labels(dataset["input_h5ad"], dataset["cluster_key"])
    with ExitStack() as stack:
        atac, peaks, matrix_reader, sources = open_atac(dataset, stack)
        matched, alignment = match_cells(dataset, labels, atac, args.allow_partial_overlap)
        keep = matched >= 0
        n_source_peaks = len(peaks)
        if dataset["chromosomes"]:
            peaks = peaks[peaks["chrom"].isin(dataset["chromosomes"])]
        peaks = eligible_peaks(peaks, args.max_peak_width)
        print(f"  Testing {len(peaks):,} of {n_source_peaks:,} source peaks", flush=True)
        matrix = matrix_reader(peaks["index"].to_numpy(), matched[keep])
    selected, summary = select_peaks(matrix, peaks, labels.iloc[keep], args)
    n_matched = int(keep.sum())
    audit = {
        "sample_name": sample,
        "input_format": dataset["input_format"],
        "genome": dataset["genome"],
        "cluster_key": dataset["cluster_key"],
        "sources": sources,
        "rna_cells": len(labels),
        "atac_cells": len(atac),
        "matched_cells": n_matched,
        "unmatched_rna_cells": len(labels) - n_matched,
        "unused_atac_cells": len(atac) - n_matched,
        "allow_partial_overlap": args.allow_partial_overlap,
        "source_peak_count": n_source_peaks,
        "tested_peak_count": len(peaks),
        "method": "one-sided hypergeometric enrichment of nonzero accessibility, BH within each cell type",
        "parameters": {key: getattr(args, key) for key in ("padj_cutoff", "log2fc_cutoff", "top_n_per_cluster",
                                                           "max_peak_width", "pseudocount")},
    }
    for key in ("rna_barcode_key", "chromosomes", "counts_layer", "rna_id_kind", "matrix_id_kind"):
        if dataset[key]:
            audit[key] = dataset[key]
    write_outputs(args.output_dir, sample + "_sckinetics_da_", selected, summary, alignment, audit)


def main():
    args = parse_args()
    try:
        for dataset in read_datasets(args):
            try:
                run_dataset(dataset, args)
            except (KeyError, ValueError, OSError) as error:
                raise ValueError(f"{dataset['sample_name']}: {error}") from error
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
