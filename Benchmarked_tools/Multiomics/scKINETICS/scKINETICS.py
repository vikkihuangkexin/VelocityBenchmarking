#!/usr/bin/env python3
"""
scKINETICS multi-omic RNA velocity analysis for VelocityBenchmarking.

scKINETICS fits a kinetic model with TF-target annotations derived from the
differential peak BED, then builds the velocity graph. The benchmark supplies the
released RNA object and one ``_sckinetics_da_peaks.bed`` file per dataset.

Installation:
    git clone https://github.com/sd68515/scKINETICS_py311_r441.git && \\
        git -C scKINETICS_py311_r441 checkout 980118e
    conda env create -f scKINETICS_py311_r441/environment.yml   # py311-r441-mm39
    (the method downloads genomes into ``<checkout>/genomes/`` on first use)

Usage:
    python scKINETICS.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/scKINETICS_py311_r441
    python scKINETICS.py 76_Mm_BrainE18 --data-root /data/simdata \\
        --source /opt/scKINETICS_py311_r441 --genome mm10
"""

import gc
import os
import sys
import warnings
from pathlib import Path

# Limit BLAS threads before importing NumPy and the model.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
MULTIOMICS_DIR = SCRIPT_DIR.parent
if str(MULTIOMICS_DIR) not in sys.path:
    sys.path.append(str(MULTIOMICS_DIR))

from common import (
    DEFAULT_DATA_ROOT,
    EXAMPLE_DATASET,
    add_source,
    build_argv,
    example_parser,
    example_paths,
    np,
    pd,
    read_rna,
    sc,
    sparse,
)


# Assemblies used for scKINETICS in the real-data benchmark.
MM10_DATASETS = {76, 77, 82, 83, 84, 88, 89, 91}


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


def _get_nonzero_columns(adata_obj):
    if sparse.issparse(adata_obj.X):
        return np.where(np.asarray(adata_obj.X.sum(axis=0)).ravel() > 0)[0]
    return np.where(np.sum(adata_obj.X, axis=0) > 0)[0]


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


def add_normalized_velocity_pseudotime(adata_obj):
    import scvelo as scv

    scv.tl.velocity_pseudotime(adata_obj, vkey="velocity")
    pseudotime = np.asarray(adata_obj.obs["velocity_pseudotime"], dtype=float)
    if np.nanmax(pseudotime) != np.nanmin(pseudotime):
        pseudotime = (pseudotime - np.nanmin(pseudotime)) / (np.nanmax(pseudotime) - np.nanmin(pseudotime))
    else:
        pseudotime = np.zeros_like(pseudotime)
    adata_obj.obs["velocity_pseudotime_normalized"] = pseudotime


def fit(args, genome):
    """Fit scKINETICS and write ``velocity.h5ad`` into ``args.output``."""
    from sckinetics import EM, VelocityGraph, tf_targets

    peaks = load_bed_three_columns(args.extra_path)
    widths = peaks["chromEnd"] - peaks["chromStart"]
    peaks = peaks.loc[(widths > 0) & (widths < 2000)].reset_index(drop=True)
    rna = read_rna(args.rna_path, kinetics=True)
    rna.var["gene_symbol_original"] = rna.var_names.astype(str)
    rna.var["gene_symbol_upper"] = rna.var_names.astype(str).str.upper()

    rna = rna[:, _get_nonzero_columns(rna)].copy()
    sc.pp.normalize_total(rna, target_sum=10_000)
    rna.layers["norm_counts"] = rna.X.copy()
    if "X_pca" not in rna.obsm and "X_PCA" in rna.obsm:
        rna.obsm["X_pca"] = rna.obsm["X_PCA"]
    if "X_pca" not in rna.obsm:
        sc.pp.pca(rna, n_comps=min(50, rna.n_obs - 1, rna.n_vars - 1))
    sc.pp.log1p(rna)

    annotation = tf_targets.PeakAnnotation(adata=rna, genome=genome)
    annotation.call_motifs(peaks, pvalue=1e-10)
    networks = {
        cluster: annotation.prepare_target_annotations(
            peaks=None, cluster_key="cell_type", cluster=cluster,
        )
        for cluster in sorted(set(rna.obs["cell_type"]))
    }
    adata = annotation.adata
    del annotation
    gc.collect()

    model = EM.ExpectationMaximization(
        threads=args.threads, maxiter=20, tol=0.005, knn=50,
        sigma=5.0, sigma_prior=1.0, sklearn_n_jobs=args.threads,
    )
    model.fit(adata, networks, celltype_basis="cell_type")
    del networks
    if model.kNN_graph is not None:
        model.kNN_graph = sparse.csr_matrix(model.kNN_graph)

    vg = VelocityGraph(model, adata, knn=30, sklearn_n_jobs=args.threads)
    vg.create_velocity_graph()
    vg.compute_transitions()
    velocity_embedding = vg.embed_graph(adata.obsm["X_umap"])
    vg.graph = None
    vg.velocity_graph = None
    vg.velocity_graph_neg = None
    gc.collect()

    velocity_genes = model.velocities_.columns.tolist()
    available_genes = [gene for gene in velocity_genes if gene in adata.var_names]
    if not available_genes:
        raise ValueError("No modeled velocity genes are available in processed AnnData.")
    adata_export = adata[:, available_genes].copy()

    velocity_df = model.velocities_.loc[adata_export.obs_names, adata_export.var_names]
    velocity_df = velocity_df.fillna(0.0)
    adata_export.layers["velocity"] = velocity_df.to_numpy(dtype=np.float32)
    adata_export.var["sckinetics_modeled"] = np.ones(adata_export.n_vars, dtype=bool)
    adata_export.uns["sckinetics_velocity_genes_upper"] = np.asarray(adata_export.var_names.astype(str))

    if not model.alpha_all.empty:
        alpha_df = model.alpha_all.loc[adata_export.obs_names, adata_export.var_names]
        adata_export.layers["sckinetics_alpha"] = alpha_df.to_numpy(dtype=np.float32)

    if not model.beta_all.empty:
        beta_df = model.beta_all.loc[adata_export.obs_names, adata_export.var_names]
        adata_export.layers["sckinetics_beta"] = beta_df.to_numpy(dtype=np.float32)

    velocity_embedding = np.nan_to_num(
        np.asarray(velocity_embedding, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    adata_export.obsm["velocity_umap"] = velocity_embedding

    if vg.T is not None:
        adata_export.obsp["sckinetics_T"] = _clean_csr_float64(vg.T)

    if vg.backwards_T is not None:
        adata_export.obsp["sckinetics_T_backward"] = _clean_csr_float64(vg.backwards_T)

    if model.kNN_graph is not None:
        adata_export.obsp["sckinetics_knn_graph"] = sparse.csr_matrix(model.kNN_graph)

    adata_export.uns["sckinetics_params"] = {
        "tool": "scKINETICS",
        "dataset_id": args.dataset,
        "input_h5ad": args.rna_path.name,
        "peaks_bed": args.extra_path.name,
        "peak_mask_mode": "global",
        "cluster_key": "cell_type",
        "genome": genome,
        "embedding_basis": "X_umap",
        "velocity_key": "velocity",
        "maxiter": int(model.maxiter),
        "tol": float(model.tol),
        "model_knn": int(model.knn),
        "graph_knn": int(vg.knn),
        "sigma": float(model.sigma),
        "sigma_prior": float(model.sigma_prior),
        "threads": int(model.threads),
        "n_obs": int(adata_export.n_obs),
        "n_vars": int(adata_export.n_vars),
        "has_spliced_unspliced": bool({"spliced", "unspliced"}.issubset(adata_export.layers.keys())),
    }
    adata_export.uns["sckinetics_celltypes"] = np.asarray([str(x) for x in model.celltypes_list], dtype=str)
    adata_export.uns["sckinetics_A"] = _serialize_matrix_dict(model.A_, adata)
    adata_export.uns["sckinetics_celltype_priors"] = _serialize_matrix_dict(model.celltype_priors, adata)
    adata_export.uns["sckinetics_curves"] = _serialize_curve_dict(model.curves)

    original_names = adata_export.var["gene_symbol_original"].astype(str).to_numpy()
    adata_export.uns["sckinetics_velocity_genes"] = original_names
    adata_export.var_names = original_names
    adata_export.var_names_make_unique()

    adata_export.uns["benchmark_velocity_key"] = "velocity"
    try:
        if ensure_scvelo_graph(adata_export, "umap", n_jobs=args.threads):
            add_normalized_velocity_pseudotime(adata_export)
            adata_export.obs["sckinetics_velocity_pseudotime"] = adata_export.obs["velocity_pseudotime"]
    except Exception as exc:
        warnings.warn(f"scVelo compatibility fields were only partially generated: {exc}", UserWarning)

    temporary = args.output / "velocity.tmp.h5ad"
    adata_export.write_h5ad(temporary, compression="gzip")
    temporary.replace(args.output / "velocity.h5ad")


def _execute(args):
    add_source(args.source, "sckinetics")
    os.environ["PATH"] = os.pathsep.join([os.path.dirname(sys.executable), os.environ["PATH"]])
    # The UCSC downloader uses a genomes/ cache in the working directory.
    os.chdir(args.source.resolve())
    dataset_number = int(args.dataset.split("_", 1)[0])
    genome = args.genome
    if genome is None:
        genome = "hg38" if "_Hs_" in args.dataset else "mm39"
        if dataset_number in MM10_DATASETS:
            genome = "mm10"
    fit(args, genome)
    return args.output / "velocity.h5ad"


def run_sckinetics_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                            output_root=Path("results"), threads=4, check_inputs=False,
                            source=None, genome=None):
    """Fit scKINETICS on one released dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run scKINETICS on released RNA and differential peak coordinates.",
                            source_help="scKINETICS checkout containing sckinetics/")
    parser.add_argument("--genome", choices=("mm10", "mm39", "hg38"),
                        help="Override the assembly used for this dataset in the benchmark")
    argv = build_argv(dataset, data_root, output_root, threads, check_inputs, source)
    if genome is not None:
        argv += ["--genome", str(genome)]
    args = example_paths(parser, "sckinetics", suffix="_sckinetics_da_peaks.bed",
                         kinetics=True, argv=argv)
    if args is None:
        return None
    if args.source is None:
        raise ValueError("set source to the scKINETICS checkout")
    return _execute(args)


def main():
    parser = example_parser(__doc__, source_help="scKINETICS checkout containing sckinetics/")
    parser.add_argument("--genome", choices=("mm10", "mm39", "hg38"),
                        help="Override the assembly used for this dataset in the benchmark")
    args = example_paths(parser, "sckinetics", suffix="_sckinetics_da_peaks.bed", kinetics=True)
    if args is None:
        return
    if args.source is None:
        parser.error("set --source to the scKINETICS checkout")
    _execute(args)


if __name__ == "__main__":
    main()
