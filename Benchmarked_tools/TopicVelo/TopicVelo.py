"""Run the TopicVelo burst model and project its integrated cell transitions."""

import argparse
import csv
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import config, njit, set_num_threads

def read_inputs(args):
    if args.input:
        if not all((args.modality, args.cluster_key, args.dimred_key)):
            raise ValueError("--input requires --modality, --cluster-key, and --dimred-key")
        return [(args.dataset_name or args.input.stem, args.input, args.modality,
                 args.cluster_key, args.dimred_key)]

    columns = ("dataset_name", "file_path", "modality", "cluster_key", "dimred_key")
    with args.metadata_file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"CSV requires columns: {', '.join(columns)}")
        rows = []
        for line, row in enumerate(reader, start=2):
            name, path, mode, cluster, dimred = ((row[key] or "").strip() for key in columns)
            if not all((name, path, mode, cluster, dimred)):
                raise ValueError(f"CSV row {line}: a required field is blank")
            rows.append((name, args.metadata_file.parent / Path(path).expanduser(), mode, cluster, dimred))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError("CSV must contain at least one dataset with unique names")
    return rows


FASTTOPICS = """
suppressPackageStartupMessages(library(fastTopics))
args <- commandArgs(trailingOnly = TRUE)
X <- as(Matrix::readMM(file.path(args[1], 'counts.mtx')), 'CsparseMatrix')
set.seed(as.integer(args[4]))
nc <- as.integer(args[3])
fit <- fit_topic_model(X, k = as.integer(args[2]),
                       control.main = list(numiter = 4, nc = nc),
                       control.refine = list(numiter = 4, extrapolate = TRUE, nc = nc),
                       verbose = 'detailed')
de <- de_analysis(fit, X, control = list(nc = nc))
for (name in c('weights', 'loadings', 'lfc', 'lfsr')) {
  values <- switch(name, weights = fit$L, loadings = fit$F,
                   lfc = de$postmean, lfsr = de$lfsr)
  write.table(values, file.path(args[1], paste0(name, '.csv')), sep = ',',
              row.names = FALSE, col.names = FALSE)
}
"""


def fit_fasttopics(spliced, unspliced, args):
    from scipy.io import mmwrite
    from scipy.sparse import hstack

    counts = hstack((spliced, unspliced), format="csr")
    rows = np.asarray(counts.getnnz(axis=1) > 0)
    columns = np.asarray(counts.getnnz(axis=0) > 0)
    if rows.sum() <= args.n_topics or columns.sum() <= args.n_topics:
        raise ValueError("Too few nonempty cells or spliced/unspliced features for fastTopics")

    with TemporaryDirectory(prefix="topicvelo-") as workdir:
        directory = Path(workdir)
        mmwrite(directory / "counts.mtx", counts[rows, :][:, columns])
        command = [
            str(args.rscript), "--vanilla", "-e", FASTTOPICS, workdir,
            str(args.n_topics), str(args.jobs), str(args.seed),
        ]
        # fastTopics manages its own workers. Limit nested numerical libraries.
        r_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run(command, check=True, env=r_env)
        weights = np.zeros((counts.shape[0], args.n_topics))
        weights[rows, :] = np.loadtxt(directory / "weights.csv", delimiter=",", ndmin=2)
        feature_results = []
        for name in ("loadings", "lfc", "lfsr"):
            values = np.full((counts.shape[1], args.n_topics), np.nan)
            values[columns, :] = np.genfromtxt(directory / f"{name}.csv", delimiter=",", ndmin=2)
            feature_results.append(values)
    return weights, *feature_results


def prepare_input(adata, min_shared_cells, n_top_genes, seed):
    import scanpy as sc
    from anndata import AnnData
    from scipy.sparse import csr_matrix

    if adata.n_obs < 3 or not {"spliced", "unspliced"}.issubset(adata.layers):
        raise ValueError("TopicVelo requires three cells and spliced and unspliced count layers")

    counts = []
    for name in ("spliced", "unspliced"):
        layer = csr_matrix(adata.layers[name], copy=True)
        layer.sum_duplicates()
        layer.eliminate_zeros()
        if not (np.isfinite(layer.data).all() and (layer.data >= 0).all()
                and np.allclose(layer.data, np.rint(layer.data), rtol=0, atol=1e-6)):
            raise ValueError(f"TopicVelo expects nonnegative raw RNA counts in layers[{name!r}]")
        layer.data = np.rint(layer.data).astype(np.int32)
        counts.append(layer)
    spliced, unspliced = counts
    shared = spliced.sign().multiply(unspliced.sign()).getnnz(axis=0)
    expressed = shared >= min_shared_cells
    if expressed.sum() < 3:
        raise ValueError("Fewer than three genes pass the shared expression filter")

    # Fit PCA on size-normalized and log-transformed spliced counts.
    expression = AnnData(X=spliced[:, expressed].astype(np.float32))
    sc.pp.normalize_total(expression)
    sc.pp.log1p(expression)
    if 0 < n_top_genes < expression.n_vars:
        sc.pp.highly_variable_genes(expression, n_top_genes=n_top_genes, flavor="seurat")
        expressed_indices = np.flatnonzero(expressed)[expression.var["highly_variable"].to_numpy()]
        expression = expression[:, expression.var["highly_variable"].to_numpy()].copy()
    else:
        expressed_indices = np.flatnonzero(expressed)

    adata = adata[:, expressed_indices].copy()
    spliced = spliced[:, expressed_indices]
    unspliced = unspliced[:, expressed_indices]
    adata.layers["spliced"] = spliced
    adata.layers["unspliced"] = unspliced
    n_pcs = min(30, expression.n_vars - 1, adata.n_obs - 1)
    sc.pp.pca(expression, n_comps=n_pcs, random_state=seed)
    adata.obsm["X_pca"] = expression.obsm["X_pca"]
    adata.varm["PCs"] = expression.varm["PCs"]
    adata.uns["pca"] = expression.uns["pca"]
    sc.pp.neighbors(adata, n_neighbors=min(30, adata.n_obs - 1), use_rep="X_pca", random_state=seed)
    return adata, spliced, unspliced


def fit_burst_gene(spliced, unspliced, reactions, seed):
    from topicvelo.inference_tools import Burst_Inference_Obj, JointDistributionAnalysis_exp

    mean_s, mean_u = spliced.mean(), unspliced.mean()
    variance_u = unspliced.var()
    if mean_s == 0 or mean_u == 0 or variance_u == 0:
        return np.full(4, np.nan)
    seed_simulation(seed)
    distribution = JointDistributionAnalysis_exp(unspliced, spliced)
    fit = Burst_Inference_Obj(
        mean_u, mean_s, variance_u, distribution,
        burnin=min(50_000, reactions // 10), num_reactions=reactions, mf=50,
    )
    return np.r_[fit.x, fit.fun] if np.isfinite(fit.fun) else np.full(4, np.nan)


@njit
def seed_simulation(seed):
    # The simulator uses Numba's random state, which is separate from NumPy's.
    np.random.seed(seed)


def normalize_rows(matrix):
    from scipy.sparse import diags

    totals = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1, totals, out=np.zeros_like(totals), where=totals > 0)
    return (diags(inverse) @ matrix).tocsr()


def fit_transition_matrix(adata, spliced, unspliced, weights, lfc, lfsr, args):
    import scanpy as sc
    import scvelo as scv
    from anndata import AnnData
    from joblib import Parallel, delayed, parallel_config
    from scipy.sparse import coo_matrix, csr_matrix, diags

    expressed_in_topic = (np.abs(lfc) >= args.min_lfc) & (lfsr <= args.max_lfsr)
    topic_genes = expressed_in_topic[:adata.n_vars] | expressed_in_topic[adata.n_vars:]
    raw_spliced, raw_unspliced = spliced.tocsc(), unspliced.tocsc()
    global_neighbors = scv.utils.get_connectivities(adata, n_neighbors=min(30, adata.n_obs - 1))
    normalized = [sc.pp.normalize_total(adata, layer=name, inplace=False)["X"]
                  for name in ("spliced", "unspliced")]
    # The paper smooths counts on the global graph and restricts cell transitions
    # to neighbors within each topic, computed in the global principal components.
    moments = [csr_matrix(global_neighbors @ layer, dtype=np.float32) for layer in normalized]
    transitions = csr_matrix((adata.n_obs, adata.n_obs), dtype=np.float32)
    topic_weights = np.zeros(weights.shape, dtype=np.float32)
    parameters = np.full((adata.n_vars, args.n_topics, 4), np.nan)

    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=args.jobs) as parallel:
        for topic in range(args.n_topics):
            weight = weights[:, topic]
            eligible = weight > 0
            if not eligible.any():
                print(f"Topic {topic}: no cells with positive weights", flush=True)
                continue
            cells = np.flatnonzero(eligible & (weight >= np.percentile(weight[eligible], 35)))
            steady = np.flatnonzero(eligible & (weight >= np.percentile(weight[eligible], 95)))
            genes = np.flatnonzero(topic_genes[:, topic])
            if len(cells) < 3 or len(genes) < 2:
                print(f"Topic {topic}: skipped ({len(cells)} cells, {len(genes)} genes)", flush=True)
                continue
            print(f"Topic {topic}: fitting {len(genes)} genes on {len(steady)} steady-state cells", flush=True)

            steady_s = raw_spliced[steady, :][:, genes].tocsc()
            steady_u = raw_unspliced[steady, :][:, genes].tocsc()
            fits = np.asarray(parallel(
                delayed(fit_burst_gene)(
                    steady_s[:, i].toarray().ravel().astype(np.uint64),
                    steady_u[:, i].toarray().ravel().astype(np.uint64),
                    args.burst_reactions, (args.seed + topic * adata.n_vars + int(gene)) % 2**32,
                )
                for i, gene in enumerate(genes)
            ))
            parameters[genes, topic] = fits
            fitted = np.isfinite(fits).all(axis=1)
            if fitted.sum() < 2:
                print(f"Topic {topic}: skipped ({fitted.sum()} successfully fitted genes)", flush=True)
                continue

            genes = genes[fitted]
            topic_data = AnnData(X=moments[0][:, genes][cells, :].toarray())
            topic_data.obsm["X_pca"] = adata.obsm["X_pca"][cells]
            topic_data.layers["Ms"] = topic_data.X
            topic_data.layers["Mu"] = moments[1][:, genes][cells, :].toarray()
            topic_data.layers["burst_velocity"] = (
                topic_data.layers["Mu"] - topic_data.layers["Ms"] * fits[fitted, 2].astype(np.float32)
            )
            sc.pp.neighbors(topic_data, n_neighbors=min(30, len(cells) - 1), use_rep="X_pca",
                            random_state=args.seed)
            scv.tl.velocity_graph(topic_data, vkey="burst_velocity", xkey="Ms", n_jobs=args.jobs,
                                 backend="threading", show_progress_bar=False)
            local = scv.utils.get_transition_matrix(topic_data, vkey="burst_velocity").tocoo()
            transitions += coo_matrix(
                (local.data * weight[cells[local.row]], (cells[local.row], cells[local.col])),
                shape=transitions.shape, dtype=np.float32,
            ).tocsr()
            topic_weights[cells, topic] = weight[cells]

    if not topic_weights.any():
        raise ValueError("No fastTopics topic had enough cells and successfully fitted burst genes")
    adata.obsm["topicVelo_transition_weights"] = normalize_rows(csr_matrix(topic_weights)).toarray()
    for index, name in enumerate(("kon", "burst_size", "gamma", "KLdiv")):
        adata.varm[f"topicVelo_{name}"] = parameters[:, :, index].copy()
    # The reference rounds the integrated probabilities, then renormalizes them.
    transitions = normalize_rows(transitions)
    transitions.data = np.round(transitions.data, 6)
    transitions.eliminate_zeros()
    empty = transitions.getnnz(axis=1) == 0
    if empty.any():
        neighbors = adata.obsp["connectivities"].sign().tocsr()
        isolated = neighbors.getnnz(axis=1) == 0
        neighbors += diags(isolated.astype(np.float32))
        transitions += diags(empty.astype(np.float32)) @ normalize_rows(neighbors)
    return normalize_rows(transitions)


def project_and_order(adata, transitions, seed, dimred):
    import scanpy as sc
    import scvelo as scv
    from anndata import AnnData
    from scipy.sparse.csgraph import connected_components
    from scvelo.tools.velocity_embedding import quiver_autoscale

    # scVelo reads the velocity layer even with T supplied. The scratch
    # object only supplies that API requirement; the projection uses T and the input coordinates.
    projection = AnnData(X=np.zeros((adata.n_obs, 1), dtype=np.float32))
    projection.layers["velocity"] = projection.X
    basis = dimred[2:] if dimred.startswith("X_") else dimred
    coordinates = adata.obsm[dimred]
    projection.obsm[f"X_{basis}"] = coordinates
    # scVelo ignores self-transitions and takes a mean over the remaining edges.
    projected_transitions = transitions.copy()
    projected_transitions.setdiag(0)
    projected_transitions.eliminate_zeros()
    no_neighbors = projected_transitions.getnnz(axis=1) == 0
    scv.tl.velocity_embedding(projection, basis=basis, T=projected_transitions, autoscale=False)
    velocity_key = f"velocity_{basis}"
    vectors = projection.obsm[velocity_key]
    vectors[no_neighbors] = 0
    if not np.isfinite(vectors).all():
        raise ValueError(f"TopicVelo produced nonfinite {basis!r} velocity vectors")
    # scVelo's quiver scale is zero for a field with no directional signal.
    if vectors.any():
        scale = 3 * quiver_autoscale(coordinates, vectors)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid quiver scale for TopicVelo's {basis!r} velocity projection")
        vectors /= scale
    if not np.isfinite(vectors).all():
        raise ValueError(f"TopicVelo produced nonfinite {basis!r} velocity vectors after scaling")
    adata.obsm[velocity_key] = vectors
    if dimred != f"X_{basis}":
        adata.obsm[f"X_{basis}"] = adata.obsm[dimred].copy()

    # Diffusion pseudotime on the symmetric transition graph. Infer each root
    # from the largest outgoing minus incoming probability in that component.
    symmetric = (transitions + transitions.T).tocsr()
    _, labels = connected_components(symmetric, directed=False)
    flow = np.asarray(transitions.sum(axis=1)).ravel() - np.asarray(transitions.sum(axis=0)).ravel()
    pseudotime = np.empty(adata.n_obs)
    roots = np.zeros(adata.n_obs, dtype=bool)
    for component in np.unique(labels):
        cells = np.flatnonzero(labels == component)
        root = int(np.argmax(flow[cells]))
        roots[cells[root]] = True
        if len(cells) <= 2:
            pseudotime[cells] = 1
            pseudotime[cells[root]] = 0
            continue
        graph = AnnData(X=np.empty((len(cells), 0)))
        connectivities = symmetric[cells, :][:, cells]
        graph.obsp["connectivities"] = connectivities
        graph.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "params": {"n_neighbors": int(np.diff(connectivities.indptr).max())},
        }
        graph.uns["iroot"] = root
        n_components = min(10, len(cells) - 1)
        sc.tl.diffmap(graph, n_comps=n_components, random_state=seed)
        sc.tl.dpt(graph, n_dcs=n_components)
        pseudotime[cells] = graph.obs["dpt_pseudotime"].to_numpy()
    adata.obs["pseudotime"] = pseudotime
    adata.obs["topicVelo_pseudotime_component"] = labels
    adata.obs["topicVelo_pseudotime_root"] = roots


def fit(adata, mode, cluster, dimred, args):
    if mode not in {"real", "sim"}:
        raise ValueError(f"Unsupported modality: {mode!r}")
    if cluster not in adata.obs:
        raise ValueError(f"Missing obs[{cluster!r}]")
    coordinates = np.asarray(adata.obsm[dimred]).copy()
    if coordinates.shape != (adata.n_obs, 2) or not np.isfinite(coordinates).all():
        raise ValueError(f"obsm[{dimred!r}] must contain finite 2D coordinates")
    min_shared_cells = args.min_shared_cells if mode == "real" else 0
    n_top_genes = args.n_top_genes if mode == "real" else 0
    adata, spliced, unspliced = prepare_input(adata, min_shared_cells, n_top_genes, args.seed)
    # Remove the scVelo velocity and graph left by the legacy TopicVelo workflow.
    adata.layers.pop("velocity", None)
    adata.uns.pop("velocity_graph", None)
    weights, loadings, lfc, lfsr = fit_fasttopics(spliced, unspliced, args)
    adata.obsm["topicVelo_topic_weights"] = weights
    for name, matrix in (("loadings", loadings), ("lfc", lfc), ("lfsr", lfsr)):
        adata.varm[f"topicVelo_spliced_{name}"] = matrix[:adata.n_vars].copy()
        adata.varm[f"topicVelo_unspliced_{name}"] = matrix[adata.n_vars:].copy()
    transitions = fit_transition_matrix(adata, spliced, unspliced, weights, lfc, lfsr, args)
    adata.obsp["topicVelo_T"] = transitions
    adata.obsm[dimred] = coordinates
    project_and_order(adata, transitions, args.seed, dimred)
    adata.uns["topicVelo_params"] = {
        "topics": np.flatnonzero(adata.obsm["topicVelo_transition_weights"].any(axis=0)),
        "n_topics": args.n_topics,
        "n_top_genes": n_top_genes,
        "min_shared_cells": min_shared_cells,
        "min_abs_lfc": args.min_lfc,
        "max_lfsr": args.max_lfsr,
        "topic_weights_th_percentile": 35,
        "steady_state_perc": 95,
        "kinetics_counts": "raw spliced and unspliced",
        "burst_reactions": args.burst_reactions,
        "seed": args.seed,
        "pseudotime": "diffusion pseudotime on the symmetrized transition matrix",
    }
    return adata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--metadata-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name")
    parser.add_argument("--modality", choices=("real", "sim"))
    parser.add_argument("--cluster-key")
    parser.add_argument("--dimred-key")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--n-topics", type=int, default=8)
    parser.add_argument("--n-top-genes", type=int, default=2000)
    parser.add_argument("--min-shared-cells", type=int, default=20)
    parser.add_argument("--min-lfc", type=float, default=0.5)
    parser.add_argument("--max-lfsr", type=float, default=0.001)
    parser.add_argument("--burst-reactions", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable with fastTopics installed")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.n_topics < 2 or args.n_top_genes < 3 or args.min_shared_cells < 0:
        parser.error("Use positive job count, at least two topics, and valid real-data filters")
    if not (args.min_lfc >= 0 and 0 <= args.max_lfsr <= 1 and args.burst_reactions >= 100 and 0 <= args.seed < 2**31):
        parser.error("Invalid topic-gene cutoff, reaction count, or random seed")

    import scanpy as sc
    from threadpoolctl import threadpool_limits

    set_num_threads(min(args.jobs, config.NUMBA_NUM_THREADS))
    with threadpool_limits(limits=1):
        for name, path, mode, cluster, dimred in read_inputs(args):
            if name in {".", ".."} or "/" in name or "\\" in name:
                raise ValueError(f"Invalid dataset name: {name!r}")
            destination = args.output_dir / name / "adata.h5ad"
            if destination.exists() and not args.overwrite:
                raise FileExistsError(f"Output already exists: {destination}")
            result = fit(sc.read_h5ad(path), mode, cluster, dimred, args)
            destination.parent.mkdir(parents=True, exist_ok=True)
            result.write_h5ad(destination)
            print(destination, flush=True)


if __name__ == "__main__":
    main()
