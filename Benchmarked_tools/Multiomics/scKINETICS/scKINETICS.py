#!/usr/bin/env python
"""
scKINETICS benchmark pipeline using the maintained local fork and updated environment.
"""

import gc
import inspect
import os
import sys
import pickle
import subprocess
import warnings
from pathlib import Path

# Pin BLAS threads before importing NumPy, as in the released benchmark.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import matplotlib as mpl
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
MULTIOMICS_DIR = SCRIPT_DIR.parent
if str(MULTIOMICS_DIR) not in sys.path:
    sys.path.append(str(MULTIOMICS_DIR))

from common import (
    DEFAULT_DATA_ROOT,
    EXAMPLE_DATASET,
    ad,
    add_source,
    build_argv,
    example_parser,
    example_paths,
    h5py,
    read_elem,
    read_rna,
)

MM10_DATASETS = {76, 77, 82, 83, 84, 88, 89, 91}

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

PALETTE = [
    "#d73027", "#fc8d59", "#fee090", "#91bfdb", "#4575b4",
    "#66c2a5", "#3288bd", "#abdda4", "#e6f598", "#fee08b",
    "#f46d43", "#e7298a", "#a6cee3", "#1f78b4", "#b2df8a",
    "#33a02c", "#fb9a99", "#e31a1c", "#fdbf6f", "#ff7f00",
    "#cab2d6", "#6a3d9a", "#ffff99", "#b15928", "#8dd3c7",
    "#bc80bd", "#ccebc5", "#ffed6f", "#999999",
    "#8B0000", "#006400", "#FF69B4", "#00CED1", "#FFD700",
]


# Paired simulation input validation and TF-target annotations.

def resolve_annotations(dataset_name, simulated, obs_columns, cluster_key=None, embedding_basis=None):
    if cluster_key is None:
        if simulated:
            candidates = ("celltype", "true_cell_type", "cell_type")
            if "linear" in dataset_name.lower():
                candidates = ("pseudo_celltype", *candidates)
        else:
            candidates = ("celltype", "cell_type", "cluster")
        cluster_key = next((key for key in candidates if key in obs_columns), candidates[0])
    return cluster_key, embedding_basis or ("X_tsne" if simulated else "X_umap")


def read_simulated_atac(path):
    """Load cell identities and peak annotations without unused cell-by-peak matrices."""
    with h5py.File(path, "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])
        matrix_names = ("region_to_gene", "region_to_tf")
        annotation_names = (
            "region_to_gene_genes", "region_to_tf_names", "simulation",
            "sckinetics_tf_to_gene", "sckinetics_diff_peaks",
        )
        varm = {key: read_elem(handle["varm"][key]) for key in matrix_names if f"varm/{key}" in handle}
        uns = {key: read_elem(handle["uns"][key]) for key in annotation_names if f"uns/{key}" in handle}
    return ad.AnnData(obs=obs, var=var, varm=varm, uns=uns)


def align_modalities(rna, atac):
    key = "simulation_cell_id"
    if (key in rna.obs) != (key in atac.obs):
        raise ValueError(
            "simulation_cell_id must be present in both modalities or neither."
        )
    r = pd.Index(rna.obs[key] if key in rna.obs else rna.obs_names)
    a = pd.Index(atac.obs[key] if key in atac.obs else atac.obs_names)
    if r.hasnans or a.hasnans:
        raise ValueError("Cell identifiers must not contain missing values.")
    r, a = r.astype(str), a.astype(str)
    if not r.is_unique or not a.is_unique:
        raise ValueError("Cell identifiers must be unique within each modality.")
    if len(r) != len(a) or not r.isin(a).all():
        raise ValueError(
            "RNA/ATAC cell sets differ; explicitly subset them before running."
        )
    rna, atac = rna.copy(), atac[a.get_indexer(r)].copy()
    if not rna.obs_names.is_unique:
        raise ValueError("RNA obs_names must be unique.")
    atac.obs_names = rna.obs_names.copy()
    if not rna.var_names.is_unique or not rna.var_names.str.upper().is_unique:
        raise ValueError(
            "RNA gene identifiers must be unique, including after uppercasing."
        )
    if "spliced" not in rna.layers:
        raise KeyError(
            "scMultiSim RNA requires layers['spliced']; no implicit expression fallback."
        )
    rna.X = rna.layers["spliced"].copy()
    return rna, atac


def boolean_mask(values, size):
    values = np.asarray(values)
    if values.shape != (size,) or pd.isna(values).any():
        raise ValueError(
            "Peak selection must be a non-missing vector with one entry per peak."
        )
    if values.dtype.kind == "b":
        return values.copy()
    if values.dtype.kind in "iuf" and np.isin(values, [0, 1]).all():
        return values.astype(bool)
    strings = np.char.lower(values.astype(str))
    if not np.isin(strings, ["true", "false", "0", "1"]).all():
        raise ValueError("Peak selection accepts only booleans, true/false, or 0/1.")
    return np.isin(strings, ["true", "1"])


def select_peaks(atac, diff_peak_key, width_max, all_peaks=False):
    required = {"chrom", "chromStart", "chromEnd"}
    if not required.issubset(atac.var):
        raise KeyError(f"ATAC var must include {sorted(required)}.")
    start = pd.to_numeric(atac.var["chromStart"], errors="raise").to_numpy(dtype=float)
    end = pd.to_numeric(atac.var["chromEnd"], errors="raise").to_numpy(dtype=float)
    if (
        not np.isfinite(start).all()
        or not np.isfinite(end).all()
        or np.any(start != np.floor(start))
        or np.any(end != np.floor(end))
        or np.any(start < 0)
        or np.any(end <= start)
        or atac.var["chrom"].isna().any()
    ):
        raise ValueError("Invalid ATAC peak coordinates.")
    if all_peaks:
        mask = np.ones(atac.n_vars, dtype=bool)
    elif diff_peak_key in atac.var:
        mask = boolean_mask(atac.var[diff_peak_key], atac.n_vars)
    elif "selected" in atac.uns.get("sckinetics_diff_peaks", {}):
        diff_peaks = atac.uns["sckinetics_diff_peaks"]
        if "region" in diff_peaks:
            regions = np.asarray(diff_peaks["region"])
            if regions.ndim != 1 or pd.isna(regions).any():
                raise ValueError("Differential peak table must have valid region identifiers.")
            selected = boolean_mask(diff_peaks["selected"], len(regions))
            mask = atac.var_names.isin(regions[selected].astype(str))
        else:
            mask = boolean_mask(diff_peaks["selected"], atac.n_vars)
    else:
        raise KeyError(
            f"Missing ATAC differential peak mask {diff_peak_key!r}; use --all-peaks explicitly."
        )
    mask &= end - start < width_max
    if not mask.any():
        raise ValueError("No peaks remain after selection and peak-width filtering.")
    if not atac.var_names.is_unique:
        raise ValueError("ATAC peak identifiers must be unique.")
    return mask


def read_tf_map(path):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"tf", "gene"}.issubset(table.columns):
        raise ValueError("TF mapping CSV requires columns tf,gene.")
    if (
        table.empty
        or table[["tf", "gene"]].apply(lambda col: col.str.strip().eq("").any()).any()
    ):
        raise ValueError("TF mapping CSV must contain nonempty identifiers.")
    table = table.assign(
        tf=table.tf.str.strip().str.upper(), gene=table.gene.str.strip().str.upper()
    )
    if table.tf.duplicated().any():
        raise ValueError("TF mapping CSV must contain exactly one gene per TF.")
    return dict(zip(table.tf, table.gene))


def annotation_matrix(atac, key, names_key):
    if key not in atac.varm or names_key not in atac.uns:
        raise KeyError(f"ATAC requires varm[{key!r}] and uns[{names_key!r}].")
    names = np.asarray(atac.uns[names_key]).astype(str)
    matrix = sparse.csr_matrix(atac.varm[key], dtype=float)
    if names.ndim != 1 or matrix.shape != (atac.n_vars, len(names)):
        raise ValueError(f"{key} dimensions do not match regions and annotation names.")
    if pd.Index(names).str.upper().duplicated().any():
        raise ValueError(f"{names_key} must contain unique identifiers.")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError(f"{key} must contain finite nonnegative link weights.")
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix, np.char.upper(names)


def reference_tf_mapping(atac, tf_matrix, tf_names, gene_matrix, gene_names):
    """Recover the team's template identities only after full annotation agreement."""
    if atac.uns.get("simulation", {}).get("simulator") != "scMultiSim":
        raise ValueError(
            "Simulator TF labels have no RNA identity; supply an explicit mapping."
        )
    reference = pd.read_csv(Path(__file__).with_name("scmultisim_grn_params_100.csv"))
    regulators = sorted(reference.regulator.unique())
    expected_labels = np.asarray([f"TF_{i + 1:03d}" for i in range(len(regulators))])
    if not np.array_equal(tf_names, expected_labels):
        raise ValueError(
            "TF labels have no RNA identity: TF labels/order do not match the supported GRN_params_100 template."
        )
    gene_lookup = {name: i for i, name in enumerate(gene_names)}
    template_genes = {f"GENE_{i:05d}" for i in set(reference.target) | set(regulators)}
    if not template_genes.issubset(gene_lookup):
        raise ValueError(
            "TF labels have no RNA identity: region_to_gene gene names do not match GRN_params_100."
        )
    positive = reference[reference.effect > 0]
    reg_lookup = {reg: i for i, reg in enumerate(regulators)}
    effects = sparse.csr_matrix(
        (
            np.ones(len(positive)),
            (
                [gene_lookup[f"GENE_{i:05d}"] for i in positive.target],
                [reg_lookup[i] for i in positive.regulator],
            ),
        ),
        shape=(len(gene_names), len(regulators)),
    )
    predicted = (gene_matrix @ effects > 0).tocsr()
    actual = (tf_matrix > 0).tocsr()
    if (predicted != actual).nnz or np.any(np.asarray(actual.sum(axis=0)).ravel() == 0):
        raise ValueError(
            "TF labels have no RNA identity: full region_to_tf reconstruction disagrees with GRN_params_100; supply a verified mapping."
        )
    return {tf: f"GENE_{reg:05d}" for tf, reg in zip(tf_names, regulators)}


def build_tf_target_pairs(
    atac, mask, rna_genes, tf_map=None, original_rna_genes=None
):
    tf_matrix, tf_names = annotation_matrix(atac, "region_to_tf", "region_to_tf_names")
    gene_matrix, gene_names = annotation_matrix(
        atac, "region_to_gene", "region_to_gene_genes"
    )
    genes = set(pd.Index(rna_genes).str.upper())
    original_genes = (
        genes
        if original_rna_genes is None
        else set(pd.Index(original_rna_genes).str.upper())
    )
    mapping_source = (
        "csv"
        if tf_map is not None
        else "atac_uns"
        if "sckinetics_tf_to_gene" in atac.uns
        else "gene_names"
    )
    if tf_map is None:
        tf_map = atac.uns.get("sckinetics_tf_to_gene", {})
    if not isinstance(tf_map, dict):
        raise ValueError(
            "uns['sckinetics_tf_to_gene'] must be a TF-to-RNA-gene dictionary."
        )
    tf_map = {str(k).upper(): str(v).upper() for k, v in tf_map.items()}
    template_map = {}
    if (
        not tf_map
        and any(tf not in original_genes for tf in tf_names)
    ):
        template_map = reference_tf_mapping(
            atac, tf_matrix, tf_names, gene_matrix, gene_names
        )
        mapping_source = "GRN_params_100_full_annotation_match"
    if set(tf_map.values()) - original_genes:
        raise ValueError(
            "TF mapping references genes absent from the original RNA input."
        )
    unknown = set(tf_map) - set(tf_names)
    if unknown:
        raise ValueError(
            f"TF map contains labels absent from region_to_tf_names: {sorted(unknown)}"
        )
    mapping = {}
    for tf in tf_names:
        if tf in tf_map:
            mapping[tf] = tf_map[tf]
        elif tf in original_genes:
            mapping[tf] = tf
        elif tf in template_map:
            mapping[tf] = template_map[tf]
        else:
            raise ValueError(
                f"TF {tf!r} has no RNA identity. Supply ATAC uns['sckinetics_tf_to_gene'] or --tf-map; numbered labels are not gene IDs."
            )
    records = []
    for i in np.flatnonzero(mask):
        tfs = {
            mapping[tf_names[j]] for j in tf_matrix[i].indices if tf_names[j] in mapping
        }
        targets = set(gene_names[gene_matrix[i].indices]) & genes
        for tf in sorted(tfs & genes):
            for target in sorted(targets):
                records.append((str(atac.var_names[i]), tf, target))
    if not records:
        raise ValueError(
            "Selected, width-filtered peaks produced no RNA-compatible TF-target pairs. No all-peak retry was performed."
        )
    pairs = pd.DataFrame(records, columns=["peak_name", "TF", "target"])
    provenance = {
        "grn_source": "simulator_region_to_tf_region_to_gene",
        "tf_mapping_mode": "validated_reference_template"
        if template_map
        else "explicit_or_gene_names",
        "tf_mapping_source": mapping_source,
        "tf_mapping": mapping,
        "selected_peaks": int(np.sum(mask)),
        "paired_peaks": int(pairs.peak_name.nunique()),
        "tf_target_peak_pairs": len(pairs),
    }
    return pairs.drop_duplicates().set_index("peak_name"), provenance


def set_cluster_colors(adata, cluster_key, palette):
    if adata.obs[cluster_key].isna().any():
        raise ValueError(f"obs[{cluster_key!r}] contains missing labels.")
    adata.obs[cluster_key] = pd.Categorical(adata.obs[cluster_key].astype(str))
    adata.uns[f"{cluster_key}_colors"] = [
        palette[i % len(palette)]
        for i in range(len(adata.obs[cluster_key].cat.categories))
    ]


def drop_transient_data(adata, cluster_key):
    """Drop training DataFrames on the export copy; retain the runtime object."""
    adata.obsm.pop("X_transformed", None)
    for cluster in adata.obs[cluster_key].astype(str).unique():
        adata.uns.pop(f"X_{cluster}", None)

def make_parser():
    parser = example_parser(
        "Run scKINETICS on released real data or paired scMultiSim datasets.",
        source_help="scKINETICS checkout containing sckinetics/",
    )
    parser.set_defaults(dataset=None, threads=None)

    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--input-h5ad", help="Input AnnData file for single-dataset mode.")
    input_group.add_argument("--metadata-file", help="Metadata table for batch mode.")

    parser.add_argument("--peaks-bed", help="ATAC peaks BED file for single-dataset mode.")
    parser.add_argument("--atac-h5ad", help="Paired scMultiSim ATAC file; enables simulation mode.")
    parser.add_argument("--tf-map", help="CSV with explicit simulator tf,gene identities.")
    parser.add_argument("--diff-peak-key", default="sckinetics_diff_peak")
    parser.add_argument("--all-peaks", action="store_true", help="Explicitly use all width-filtered simulation peaks.")
    parser.add_argument("--sklearn-n-jobs", type=int, help="Jobs for fork kNN operations.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for explicit input or CSV mode.")
    parser.add_argument(
        "--fig-dir",
        default=None,
        help="Optional root directory for the fixed benchmark figures.",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional dataset name in single-dataset mode. Defaults to input file stem.",
    )
    parser.add_argument(
        "--cluster-key",
        default=None,
        help="Cell label column; automatic defaults depend on real or simulated input.",
    )
    parser.add_argument(
        "--embedding-basis",
        default=None,
        help="Default: X_tsne for simulation, X_umap for real data.",
    )
    parser.add_argument(
        "--genome",
        default=None,
        choices=["mm10", "mm39", "hg38"],
        help="Genome build for peak annotation.",
    )
    parser.add_argument("--peak-width-max", type=int, default=2000, help="Maximum allowed peak width.")
    parser.add_argument("--min-genes", type=int, default=0, help="Optional minimum expressed genes per cell; 0 disables filtering.")
    parser.add_argument("--min-cells", type=int, default=0, help="Optional minimum expressing cells per gene; 0 disables filtering.")
    parser.add_argument("--target-sum", type=float, default=1e4, help="Target sum for normalize_total.")
    parser.add_argument("--skip-normalize", action="store_true", help="Skip normalize_total.")
    parser.add_argument("--skip-log1p", action="store_true", help="Skip log1p.")
    parser.add_argument("--pca-n-comps", type=int, default=50, help="PCA dimensions if X_pca is missing.")
    parser.add_argument("--motif-pvalue", type=float, default=1e-10, help="Motif calling p-value.")
    parser.add_argument("--maxiter", type=int, default=20, help="Maximum EM iterations (15–30).")
    parser.add_argument("--tol", type=float, default=0.005, help="EM tolerance.")
    parser.add_argument("--model-knn", type=int, default=50, help="kNN used in the EM model.")
    parser.add_argument("--graph-knn", type=int, default=30, help="kNN used by VelocityGraph.")
    parser.add_argument("--sigma", type=float, default=5.0, help="EM sigma.")
    parser.add_argument("--sigma-prior", type=float, default=1.0, help="EM sigma prior.")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Parallel jobs for scVelo graph-related plotting calculations.",
    )
    return parser


def import_sckinetics():
    from sckinetics import EM, VelocityGraph, tf_targets

    if any("sklearn_n_jobs" not in inspect.signature(cls).parameters
           for cls in (EM.ExpectationMaximization, VelocityGraph)):
        raise RuntimeError("Use the fork revision pinned in README.md; the imported source lacks sklearn_n_jobs support.")
    return EM, VelocityGraph, tf_targets


def ensure_unique_names(adata):
    adata.obs_names_make_unique()
    adata.var_names_make_unique()


def load_bed_three_columns(peak_bed_path):
    first_row = pd.read_csv(peak_bed_path, sep="\t", nrows=1)
    header_names = {str(col) for col in first_row.columns}
    required_names = {"chrom", "chromStart", "chromEnd"}

    if required_names.issubset(header_names):
        peaks = pd.read_csv(peak_bed_path, sep="\t", usecols=["chrom", "chromStart", "chromEnd"])
    else:
        first_line = pd.read_csv(peak_bed_path, sep="\t", nrows=1, header=None)
        has_header = False
        try:
            int(first_line.iloc[0, 1])
            int(first_line.iloc[0, 2])
        except (ValueError, TypeError):
            has_header = True

        if has_header:
            peaks = pd.read_csv(peak_bed_path, sep="\t", header=0).iloc[:, :3].copy()
        else:
            peaks = pd.read_csv(peak_bed_path, sep="\t", header=None).iloc[:, :3].copy()
        peaks.columns = ["chrom", "chromStart", "chromEnd"]

    peaks["chromStart"] = pd.to_numeric(peaks["chromStart"])
    peaks["chromEnd"] = pd.to_numeric(peaks["chromEnd"])
    return peaks


def basic_preprocess(adata, cluster_key, embedding_basis, args):
    ensure_unique_names(adata)
    if not adata.var_names.str.upper().is_unique:
        raise ValueError("RNA gene identifiers must be unique after uppercasing for TF-target matching.")
    adata.var["gene_symbol_original"] = adata.var_names.astype(str)
    adata.var["gene_symbol_upper"] = adata.var_names.astype(str).str.upper()

    if cluster_key not in adata.obs:
        raise KeyError(f"{cluster_key!r} not found in adata.obs.")
    set_cluster_colors(adata, cluster_key, PALETTE)

    if args.min_genes:
        sc.pp.filter_cells(adata, min_genes=args.min_genes)
    if args.min_cells:
        sc.pp.filter_genes(adata, min_cells=args.min_cells)

    if sparse.issparse(adata.X):
        nonzero_columns = np.where(np.asarray(adata.X.sum(axis=0)).ravel() > 0)[0]
    else:
        nonzero_columns = np.where(np.sum(adata.X, axis=0) > 0)[0]
    adata = adata[:, nonzero_columns].copy()
    if min(adata.shape) <= 50:
        raise ValueError("The fork's prepare_data requires more than 50 cells and genes after filtering.")

    if not args.skip_normalize:
        sc.pp.normalize_total(adata, target_sum=args.target_sum)

    adata.layers["norm_counts"] = adata.X.copy()

    if "X_pca" not in adata.obsm:
        if "X_PCA" in adata.obsm:
            adata.obsm["X_pca"] = adata.obsm["X_PCA"].copy()
        else:
            n_comps = min(args.pca_n_comps, max(2, min(adata.n_obs - 1, adata.n_vars - 1)))
            sc.pp.pca(adata, n_comps=n_comps)

    if not args.skip_log1p:
        sc.pp.log1p(adata)

    if embedding_basis not in adata.obsm:
        if embedding_basis == "X_umap":
            sc.pp.neighbors(adata, use_rep="X_pca")
            sc.tl.umap(adata)
        else:
            raise KeyError(f"{embedding_basis!r} not found in adata.obsm.")

    return adata


def _clean_csr_float64(matrix, sign=1.0):
    matrix = sparse.csr_matrix(matrix).astype(np.float64)
    matrix.data = np.nan_to_num(matrix.data, nan=0.0, posinf=0.0, neginf=0.0) * sign
    matrix.eliminate_zeros()
    return matrix


def finalize_scvelo_graph_fields(adata_obj):
    if "velocity_graph" in adata_obj.uns:
        velocity_graph = _clean_csr_float64(adata_obj.uns["velocity_graph"])
        adata_obj.uns["velocity_graph"] = velocity_graph
        adata_obj.obsp["velocity_graph"] = velocity_graph

    if "velocity_graph_neg" in adata_obj.uns:
        velocity_graph_neg = _clean_csr_float64(adata_obj.uns["velocity_graph_neg"])
        adata_obj.uns["velocity_graph_neg"] = velocity_graph_neg
        adata_obj.obsp["velocity_graph_neg"] = velocity_graph_neg


def _serialize_matrix_dict(matrix_dict, adata_obj):
    serialized = {}
    for celltype, matrix in matrix_dict.items():
        celltype_key = str(celltype)
        uns_key = f"X_{celltype}"
        if isinstance(matrix, pd.DataFrame):
            matrix_values = matrix.to_numpy(dtype=np.float32)
            gene_names = np.asarray(matrix.columns.astype(str))
        else:
            matrix_values = np.asarray(matrix, dtype=np.float32)
            gene_names = np.asarray([], dtype=str)

        if uns_key in adata_obj.uns and hasattr(adata_obj.uns[uns_key], "columns"):
            gene_names = np.asarray(adata_obj.uns[uns_key].columns.astype(str))

        serialized[celltype_key] = {
            "genes": gene_names,
            "matrix": matrix_values,
        }
    return serialized


def _serialize_curve_dict(curve_dict):
    serialized = {}
    for celltype, target_curves in curve_dict.items():
        celltype_key = str(celltype)
        serialized[celltype_key] = {}
        for target, values in target_curves.items():
            serialized[celltype_key][str(target)] = np.asarray(
                [np.nan if value is None else float(value) for value in values],
                dtype=np.float32,
            )
    return serialized


def ensure_scvelo_graph(adata_obj, basis_name, n_jobs):
    import scvelo as scv

    if "neighbors" not in adata_obj.uns:
        if "X_pca" in adata_obj.obsm:
            sc.pp.neighbors(adata_obj, use_rep="X_pca")
        else:
            sc.pp.neighbors(adata_obj, use_rep=f"X_{basis_name}")

    if "Ms" not in adata_obj.layers and {"spliced", "unspliced"}.issubset(adata_obj.layers.keys()):
        scv.pp.moments(adata_obj, n_pcs=None, n_neighbors=None)

    if "velocity_graph" not in adata_obj.uns or "velocity_graph_neg" not in adata_obj.uns:
        if "Ms" in adata_obj.layers:
            xkey = "Ms"
        elif "spliced" in adata_obj.layers:
            xkey = "spliced"
        elif "norm_counts" in adata_obj.layers:
            xkey = "norm_counts"
        else:
            xkey = None

        if xkey is None:
            warnings.warn(
                "Skip scVelo velocity_graph because no suitable expression layer is available.",
                UserWarning,
            )
            return False
        else:
            try:
                scv.tl.velocity_graph(
                    adata_obj,
                    vkey="velocity",
                    xkey=xkey,
                    n_jobs=n_jobs,
                    show_progress_bar=False,
                )
            except Exception as exc:
                warnings.warn(
                    f"Skip scVelo velocity_graph because computation failed: {exc}",
                    UserWarning,
                )
                return False

    finalize_scvelo_graph_fields(adata_obj)
    return True


def export_result(adata, model, vg, velocity_embedding, cluster_key, embedding_basis, genome):
    velocity_genes_upper = model.velocities_.columns.tolist()
    available_genes = [gene for gene in velocity_genes_upper if gene in adata.var_names]
    if not available_genes:
        raise ValueError("No modeled velocity genes are available in processed AnnData.")
    adata_export = adata[:, available_genes].copy()

    velocity_df = model.velocities_.loc[adata_export.obs_names, adata_export.var_names].fillna(0.0)
    adata_export.layers["velocity"] = velocity_df.to_numpy(dtype=np.float32)
    adata_export.var["sckinetics_modeled"] = np.ones(adata_export.n_vars, dtype=bool)
    adata_export.uns["sckinetics_velocity_genes_upper"] = np.asarray(adata_export.var_names.astype(str))

    if not model.alpha_all.empty:
        alpha_df = model.alpha_all.loc[adata_export.obs_names, adata_export.var_names]
        adata_export.layers["sckinetics_alpha"] = alpha_df.to_numpy(dtype=np.float32)

    if not model.beta_all.empty:
        beta_df = model.beta_all.loc[adata_export.obs_names, adata_export.var_names]
        adata_export.layers["sckinetics_beta"] = beta_df.to_numpy(dtype=np.float32)

    basis_name = embedding_basis.replace("X_", "")
    adata_export.obsm[f"velocity_{basis_name}"] = np.nan_to_num(
        np.asarray(velocity_embedding, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0,
    )

    if vg.T is not None:
        adata_export.obsp["sckinetics_T"] = _clean_csr_float64(vg.T)

    if vg.backwards_T is not None:
        adata_export.obsp["sckinetics_T_backward"] = _clean_csr_float64(vg.backwards_T)

    if model.kNN_graph is not None:
        adata_export.obsp["sckinetics_knn_graph"] = sparse.csr_matrix(model.kNN_graph)

    if "gene_symbol_original" in adata_export.var:
        original_names = adata_export.var["gene_symbol_original"].astype(str).to_numpy()
        adata_export.uns["sckinetics_velocity_genes"] = original_names
        adata_export.var_names = original_names
        adata_export.var_names_make_unique()
    else:
        adata_export.uns["sckinetics_velocity_genes"] = np.asarray(adata_export.var_names.astype(str))

    adata_export.uns["sckinetics_params"] = {
        "tool": "scKINETICS",
        "cluster_key": cluster_key,
        "embedding_basis": embedding_basis,
        "velocity_key": "velocity",
        "genome": genome,
        "model_knn": int(model.knn),
        "graph_knn": int(vg.knn),
        "maxiter": int(model.maxiter),
        "tol": float(model.tol),
        "sigma": float(model.sigma),
        "sigma_prior": float(model.sigma_prior),
        "threads": int(model.threads),
        "n_obs": int(adata_export.n_obs),
        "n_vars": int(adata_export.n_vars),
        "has_alpha_layer": "sckinetics_alpha" in adata_export.layers,
        "has_beta_layer": "sckinetics_beta" in adata_export.layers,
    }
    adata_export.uns["sckinetics_celltypes"] = np.asarray(
        [str(x) for x in getattr(model, "celltypes_list", [])],
        dtype=str,
    )

    adata_export.uns["benchmark_velocity_key"] = "velocity"
    adata_export.uns["sckinetics_A"] = _serialize_matrix_dict(model.A_, adata)
    adata_export.uns["sckinetics_celltype_priors"] = _serialize_matrix_dict(model.celltype_priors, adata)
    adata_export.uns["sckinetics_curves"] = _serialize_curve_dict(model.curves)
    set_cluster_colors(adata_export, cluster_key, PALETTE)
    drop_transient_data(adata_export, cluster_key)
    return adata_export


def convert_svg_to_pdf(svg_path: Path, pdf_path: Path) -> bool:
    try:
        import cairosvg

        cairosvg.svg2pdf(url=str(svg_path), write_to=str(pdf_path))
        return True
    except ImportError:
        pass
    except Exception:
        pass

    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPDF

        drawing = svg2rlg(str(svg_path))
        renderPDF.drawToFile(drawing, str(pdf_path))
        return True
    except ImportError:
        pass
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["inkscape", "--export-filename", str(pdf_path), str(svg_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            return True
    except Exception:
        pass

    return False


def save_stream_plot_with_fallback(scv, plt, adata, save_path: Path, **plot_kwargs):
    # Save the figure directly: scVelo prepends its own filename prefix and may
    # swallow PDF errors, which prevents checking/converting the requested file.
    scv.pl.velocity_embedding_stream(adata, save=None, show=False, **plot_kwargs)
    figure = plt.gcf()
    try:
        try:
            figure.savefig(save_path, dpi=plot_kwargs.get("dpi", 400), bbox_inches="tight")
        except ValueError as exc:
            if save_path.suffix != ".pdf" or "finite" not in str(exc).lower():
                raise
            warnings.warn(f"PDF stream rendering failed; converting SVG instead: {exc}")
            svg_path = save_path.with_suffix(".svg")
            figure.savefig(svg_path, bbox_inches="tight")
            if not convert_svg_to_pdf(svg_path, save_path):
                if save_path.exists():
                    save_path.unlink()
                raise RuntimeError(f"Could not convert {svg_path} to PDF") from exc
            svg_path.unlink()
    finally:
        plt.close(figure)


def add_normalized_velocity_pseudotime(adata):
    import scvelo as scv

    scv.tl.velocity_pseudotime(adata, vkey="velocity")
    pseudotime = np.asarray(adata.obs["velocity_pseudotime"], dtype=float)
    if np.nanmax(pseudotime) != np.nanmin(pseudotime):
        pseudotime = (pseudotime - np.nanmin(pseudotime)) / (np.nanmax(pseudotime) - np.nanmin(pseudotime))
    else:
        pseudotime = np.zeros_like(pseudotime)
    adata.obs["velocity_pseudotime_normalized"] = pseudotime


def generate_standard_figures(adata_export, fig_dir, cluster_key, embedding_basis, n_jobs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scvelo as scv

    basis_name = embedding_basis.replace("X_", "")
    velocity_embed_key = f"velocity_{basis_name}"
    if velocity_embed_key not in adata_export.obsm:
        warnings.warn(
            f"Skip plotting because `{velocity_embed_key}` is missing in adata.obsm.",
            UserWarning,
        )
        return

    fig_dir = Path(fig_dir)
    png_dir = fig_dir / "png"
    pdf_dir = fig_dir / "pdf"
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    set_cluster_colors(adata_export, cluster_key, PALETTE)
    try:
        has_pseudotime = ensure_scvelo_graph(adata_export, basis_name, n_jobs)
        if has_pseudotime:
            add_normalized_velocity_pseudotime(adata_export)
    except Exception as exc:
        warnings.warn(f"Velocity pseudotime plotting skipped: {exc}", UserWarning)
        has_pseudotime = False

    output_basename = "scKINETICS"

    for fmt in ["png", "pdf"]:
        save_dir = png_dir if fmt == "png" else pdf_dir
        save_name = f"{output_basename}_{basis_name}.{fmt}"
        scv.settings.figdir = str(save_dir)
        scv.pl.scatter(
            adata_export,
            basis=basis_name,
            vkey="velocity",
            color=cluster_key,
            palette=PALETTE,
            size=100,
            alpha=0.6,
            legend_loc="right margin",
            legend_fontsize=9,
            fontsize=None,
            title="scKINETICS",
            dpi=400,
            show=False,
            save=save_name,
        )
        plt.close("all")

    for fmt in ["png", "pdf"]:
        save_dir = png_dir if fmt == "png" else pdf_dir
        save_path = save_dir / f"{output_basename}_{basis_name}_stream.{fmt}"
        save_stream_plot_with_fallback(
            scv,
            plt,
            adata_export,
            save_path,
            size=100,
            alpha=0.6,
            vkey="velocity",
            V=adata_export.obsm[velocity_embed_key],
            basis=basis_name,
            color=cluster_key,
            legend_fontsize=9,
            legend_loc="right margin",
            fontsize=None,
            density=2,
            dpi=400,
            arrow_size=1,
            linewidth=1,
            palette=PALETTE,
            title="scKINETICS",
        )

    for fmt in ["png", "pdf"]:
        save_dir = png_dir if fmt == "png" else pdf_dir
        save_name = f"{output_basename}_{basis_name}_grid.{fmt}"
        scv.settings.figdir = str(save_dir)
        scv.pl.velocity_embedding_grid(
            adata_export,
            vkey="velocity",
            size=100,
            alpha=0.6,
            V=adata_export.obsm[velocity_embed_key],
            basis=basis_name,
            color=cluster_key,
            legend_fontsize=9,
            legend_loc="right margin",
            fontsize=None,
            density=0.8,
            dpi=400,
            arrow_size=1,
            linewidth=0.3,
            palette=PALETTE,
            title="scKINETICS",
            save=save_name,
            show=False,
        )
        plt.close("all")

    if has_pseudotime:
        for fmt in ["png", "pdf"]:
            save_dir = png_dir if fmt == "png" else pdf_dir
            save_name = f"{output_basename}_{basis_name}_pseudotime.{fmt}"
            scv.settings.figdir = str(save_dir)
            scv.pl.scatter(
                adata_export,
                basis=basis_name,
                color="velocity_pseudotime_normalized",
                cmap="gnuplot",
                size=100,
                dpi=400,
                figsize=(8, 6),
                colorbar=True,
                title="scKINETICS",
                save=save_name,
                show=False,
            )
            plt.close("all")


def load_metadata_file(metadata_path: Path) -> pd.DataFrame:
    suffix = metadata_path.suffix.lower()
    if suffix == ".csv":
        sep = ","
    elif suffix in [".tsv", ".txt"]:
        sep = "\t"
    else:
        with open(metadata_path) as handle:
            first_line = handle.readline()
        sep = "\t" if "\t" in first_line else ","

    df = pd.read_csv(metadata_path, sep=sep, dtype=str)
    required_cols = ["dataset_name", "file_path"]
    missing_cols = [column for column in required_cols if column not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in metadata file: {missing_cols}")
    if df.empty:
        raise ValueError("The metadata file must contain at least one dataset.")
    if df[required_cols].isna().any().any():
        raise ValueError("dataset_name and file_path must not be missing.")
    if df.dataset_name.duplicated().any():
        raise ValueError("dataset_name must be unique in the metadata file.")
    if "dimred_key" in df.columns and "embedding_basis" in df.columns:
        raise ValueError("Use either 'dimred_key' or 'embedding_basis', not both")
    if "embedding_basis" in df.columns:
        df = df.rename(columns={"embedding_basis": "dimred_key"})

    for column in ("cluster_key", "dimred_key", "genome", "peaks_bed", "atac_h5ad", "tf_map"):
        if column not in df.columns:
            df[column] = None

    for _, row in df.iterrows():
        if pd.notna(row.peaks_bed) == pd.notna(row.atac_h5ad):
            raise ValueError(f"{row.dataset_name}: supply exactly one of peaks_bed or atac_h5ad.")

    return df


def fit_dataset(
    dataset_name,
    input_h5ad,
    peaks_bed,
    output_dir,
    fig_dir,
    cluster_key,
    embedding_basis,
    genome,
    args,
    atac_h5ad=None,
    tf_map_path=None,
    released=False,
):
    if not dataset_name.strip() or Path(dataset_name).name != dataset_name or dataset_name in (".", ".."):
        raise ValueError(f"Invalid dataset name: {dataset_name!r}. Use one directory name.")
    source = args.source.resolve() if args.source is not None else None
    add_source(source, "sckinetics")
    EM, VelocityGraph, tf_targets = import_sckinetics()

    input_h5ad = Path(input_h5ad).resolve()
    simulated = atac_h5ad is not None
    if simulated and peaks_bed is not None:
        raise ValueError("Supply either peaks_bed or atac_h5ad, not both.")
    if not simulated and genome not in {"mm10", "mm39", "hg38"}:
        raise ValueError(f"Unsupported genome assembly: {genome}")
    if not simulated and peaks_bed is None:
        raise ValueError("Real data requires --peaks-bed.")
    peaks_bed = Path(peaks_bed).resolve() if peaks_bed else None
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_h5ad = output_dir / ("velocity.h5ad" if released else f"scKINETICS_{dataset_name}.h5ad")
    fig_dir = Path(fig_dir).resolve() if fig_dir is not None else None

    print(f"\nProcessing dataset: {dataset_name}")
    print("  Input H5AD:", input_h5ad)
    print("  Peaks BED:", peaks_bed)
    print("  Output H5AD:", output_h5ad)
    print("  Threads:", args.threads)

    print("\n[1/6] Load peak inputs")
    if not simulated:
        peaks = load_bed_three_columns(peaks_bed)
        width = peaks["chromEnd"] - peaks["chromStart"]
        peaks = peaks.loc[(width > 0) & (width < args.peak_width_max)].reset_index(drop=True)
        if peaks.empty:
            raise ValueError("No valid peaks remain after width filtering.")
        print("  peaks_lt_width", peaks.shape)

    print("\n[2/6] Load and preprocess AnnData")
    adata = read_rna(input_h5ad, kinetics=True) if released else sc.read_h5ad(input_h5ad)
    cluster_key, embedding_basis = resolve_annotations(
        dataset_name, simulated, adata.obs.columns, cluster_key, embedding_basis,
    )
    print("  Cluster key:", cluster_key)
    print("  Embedding basis:", embedding_basis)
    original_rna_genes = adata.var_names.copy()
    if simulated:
        atac = read_simulated_atac(atac_h5ad)
        adata, atac = align_modalities(adata, atac)
        selected = select_peaks(atac, args.diff_peak_key, args.peak_width_max, args.all_peaks)
        tf_mapping = read_tf_map(tf_map_path) if tf_map_path else None
        if tf_mapping:
            unknown_genes = set(tf_mapping.values()) - set(adata.var_names.str.upper())
            if unknown_genes:
                raise ValueError(f"TF map references genes absent from input RNA: {sorted(unknown_genes)}")
    print("  loaded", adata)
    adata = basic_preprocess(adata, cluster_key, embedding_basis, args)
    print("  preprocessed", adata)

    print("\n[3/6] Build TF-target peak annotations")
    # The genome downloader caches sequences relative to the working directory.
    previous_directory = Path.cwd()
    if source is not None and not simulated:
        os.chdir(source)
    try:
        peak_annotation = tf_targets.PeakAnnotation(adata=adata, genome=None if simulated else genome)
        if not simulated:
            peak_annotation.call_motifs(peaks, pvalue=args.motif_pvalue)
    finally:
        os.chdir(previous_directory)
    if simulated:
        peak_annotation.pairs, provenance = build_tf_target_pairs(
            atac, selected, adata.var_names, tf_mapping,
            original_rna_genes=original_rna_genes,
        )
        if args.all_peaks:
            provenance["peak_selection"] = "all"
        elif args.diff_peak_key in atac.var:
            provenance["peak_selection"] = args.diff_peak_key
        else:
            provenance["peak_selection"] = "sckinetics_diff_peaks"
        provenance["tf_map_file"] = str(Path(tf_map_path).resolve()) if tf_map_path else ""
        adata.uns["sckinetics_simulation"] = provenance
        print("  simulation GRN", provenance)
    else:
        print("  targets", peak_annotation.targets.shape)
        print("  motifs", peak_annotation.motifs.shape)
    print("  pairs", peak_annotation.pairs.shape)

    print("\n[4/6] Prepare target annotations")
    cluster_values = pd.Series(adata.obs[cluster_key]).dropna().unique().tolist()
    G_clusters = {}
    for cluster in tqdm(cluster_values, desc="clusters", unit="cluster", dynamic_ncols=True):
        G_clusters[cluster] = peak_annotation.prepare_target_annotations(
            cluster_key=cluster_key,
            cluster=cluster,
        )
        if not G_clusters[cluster]:
            raise ValueError(f"No targets remain for cluster {cluster!r}.")
    print("  n_clusters", len(G_clusters))

    print("\n[5/6] EM fitting and velocity projection")
    model = EM.ExpectationMaximization(
        maxiter=args.maxiter,
        tol=args.tol,
        knn=args.model_knn,
        sigma=args.sigma,
        sigma_prior=args.sigma_prior,
        threads=args.threads,
        sklearn_n_jobs=args.sklearn_n_jobs,
    )
    adata_runtime = peak_annotation.adata
    del peak_annotation
    gc.collect()
    model.fit(adata_runtime, G_clusters, celltype_basis=cluster_key)
    del G_clusters
    if model.kNN_graph is not None:
        model.kNN_graph = sparse.csr_matrix(model.kNN_graph)

    embedding = adata_runtime.obsm[embedding_basis]
    vg = VelocityGraph(model, adata_runtime, knn=args.graph_knn, sklearn_n_jobs=args.sklearn_n_jobs)
    vg.create_velocity_graph()
    vg.compute_transitions()
    velocity_embedding = vg.embed_graph(embedding)
    vg.graph = None
    vg.velocity_graph = None
    vg.velocity_graph_neg = None
    gc.collect()
    print("  velocity_embedding", velocity_embedding.shape)

    print("\n[6/6] Export final h5ad")
    adata_export = export_result(
        adata_runtime,
        model,
        vg,
        velocity_embedding,
        cluster_key=cluster_key,
        embedding_basis=embedding_basis,
        genome="synthetic" if simulated else genome,
    )
    adata_export.uns["sckinetics_params"].update(
        dataset_id=dataset_name, input_h5ad=input_h5ad.name,
        peaks_bed=peaks_bed.name if peaks_bed is not None else "",
        atac_h5ad=Path(atac_h5ad).name if simulated else "",
        peak_mask_mode="global",
        has_spliced_unspliced={"spliced", "unspliced"}.issubset(adata_export.layers),
    )
    if released:
        try:
            if ensure_scvelo_graph(adata_export, "umap", n_jobs=args.n_jobs):
                add_normalized_velocity_pseudotime(adata_export)
                adata_export.obs["sckinetics_velocity_pseudotime"] = adata_export.obs["velocity_pseudotime"]
        except Exception as exc:
            warnings.warn(f"scVelo compatibility fields were only partially generated: {exc}", UserWarning)

    temporary = output_h5ad.with_suffix(".tmp.h5ad")
    adata_export.write_h5ad(temporary, compression="gzip")
    temporary.replace(output_h5ad)
    print("  saved", output_h5ad)
    print("  export_adata", adata_export)

    if not released:
        with open(output_dir / "sckinetics_model.pickle", "wb") as handle:
            pickle.dump(model, handle)
        with open(output_dir / "sckinetics_runtime_adata.pickle", "wb") as handle:
            pickle.dump(adata_runtime, handle)
        velocity_key = f"velocity_{embedding_basis.replace('X_', '')}"
        np.save(output_dir / f"{velocity_key}.npy", adata_export.obsm[velocity_key])

    if fig_dir is not None:
        print("\nGenerating fixed figures...")
        generate_standard_figures(
            adata_export,
            fig_dir=fig_dir,
            cluster_key=cluster_key,
            embedding_basis=embedding_basis,
            n_jobs=args.n_jobs,
        )
    return output_h5ad


def run_explicit_inputs(args):
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    fig_root = Path(args.fig_dir).resolve() if args.fig_dir else None
    if fig_root is not None:
        fig_root.mkdir(parents=True, exist_ok=True)

    if args.metadata_file:
        metadata_df = load_metadata_file(Path(args.metadata_file).resolve())
        print(f"Batch mode: {len(metadata_df)} datasets")

        for _, row in metadata_df.iterrows():
            dataset_name = str(row["dataset_name"])
            dataset_output_dir = output_root / dataset_name
            dataset_fig_dir = fig_root / dataset_name if fig_root is not None else None
            fit_dataset(
                dataset_name=dataset_name,
                input_h5ad=row["file_path"],
                peaks_bed=None if pd.isna(row["peaks_bed"]) else row["peaks_bed"],
                output_dir=dataset_output_dir,
                fig_dir=dataset_fig_dir,
                cluster_key=args.cluster_key if pd.isna(row["cluster_key"]) else str(row["cluster_key"]),
                embedding_basis=args.embedding_basis if pd.isna(row["dimred_key"]) else str(row["dimred_key"]),
                genome=(args.genome or "mm10") if pd.isna(row["genome"]) else str(row["genome"]),
                args=args,
                atac_h5ad=None if pd.isna(row["atac_h5ad"]) else row["atac_h5ad"],
                tf_map_path=args.tf_map if pd.isna(row["tf_map"]) else row["tf_map"],
            )
    else:
        if bool(args.peaks_bed) == bool(args.atac_h5ad):
            raise ValueError("Supply exactly one of --peaks-bed or --atac-h5ad.")

        dataset_name = args.dataset_name or Path(args.input_h5ad).stem
        dataset_fig_dir = fig_root / dataset_name if fig_root is not None else None
        fit_dataset(
            dataset_name=dataset_name,
            input_h5ad=args.input_h5ad,
            peaks_bed=args.peaks_bed,
            output_dir=output_root / dataset_name,
            fig_dir=dataset_fig_dir,
            cluster_key=args.cluster_key,
            embedding_basis=args.embedding_basis,
            genome=args.genome or "mm10",
            args=args,
            atac_h5ad=args.atac_h5ad,
            tf_map_path=args.tf_map,
        )

    print("\nDone!")


def run_released(args):
    dataset_number = int(args.dataset.split("_", 1)[0])
    genome = args.genome
    if genome is None:
        genome = "hg38" if "_Hs_" in args.dataset else "mm39"
        if dataset_number in MM10_DATASETS:
            genome = "mm10"
    return fit_dataset(
        dataset_name=args.dataset,
        input_h5ad=args.rna_path,
        peaks_bed=args.extra_path,
        output_dir=args.output,
        fig_dir=Path(args.fig_dir).resolve() / args.dataset if args.fig_dir else None,
        cluster_key=args.cluster_key or "cell_type",
        embedding_basis=args.embedding_basis or "X_umap",
        genome=genome,
        args=args,
        released=True,
    )


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    explicit = args.input_h5ad is not None or args.metadata_file is not None
    if not 15 <= args.maxiter <= 30:
        parser.error("--maxiter must be between 15 and 30")
    if args.min_genes < 0 or args.min_cells < 0:
        parser.error("filter thresholds must be nonnegative")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")

    if explicit:
        if args.dataset is not None or args.check_inputs:
            parser.error("explicit input or CSV mode cannot be combined with a released dataset or --check-inputs")
        if args.output_dir is None:
            parser.error("explicit input or CSV mode requires --output-dir")
        if args.metadata_file and (args.peaks_bed or args.atac_h5ad or args.dataset_name):
            parser.error("supply dataset names, peak and ATAC paths in the metadata file")
        args.threads = args.threads if args.threads is not None else 1
        args.sklearn_n_jobs = args.sklearn_n_jobs if args.sklearn_n_jobs is not None else 1
        args.n_jobs = args.n_jobs if args.n_jobs is not None else 1
        return run_explicit_inputs(args)

    if args.peaks_bed or args.atac_h5ad or args.tf_map or args.output_dir or args.dataset_name:
        parser.error("use --input-h5ad or --metadata-file for explicit inputs and --output-dir")
    parser.set_defaults(dataset=EXAMPLE_DATASET, threads=4)
    args = example_paths(
        parser, "sckinetics", suffix="_sckinetics_da_peaks.bed",
        kinetics=True, argv=argv,
    )
    if args is None:
        return None
    args.sklearn_n_jobs = args.sklearn_n_jobs if args.sklearn_n_jobs is not None else args.threads
    args.n_jobs = args.n_jobs if args.n_jobs is not None else args.threads
    return run_released(args)


def run_sckinetics_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                            output_root=Path("results"), threads=4, check_inputs=False,
                            source=None, genome=None):
    """Fit scKINETICS on one released dataset and return the result path."""
    argv = build_argv(dataset, data_root, output_root, threads, check_inputs, source)
    if genome is not None:
        argv += ["--genome", str(genome)]
    return main(argv)


if __name__ == "__main__":
    main()
