"""Run kappa-velo kinetic fitting on real or simulated RNA counts."""

import argparse
import csv
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

LAYERS = ("spliced", "unspliced")
RANDOM_STATE = 0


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


def pearson_hvgs(adata, n_genes, theta):
    """Rank clipped Pearson residual variance using the original count margins."""
    import numpy as np
    import pandas as pd
    from scipy.sparse import issparse

    counts = adata.layers["spliced"]
    sparse = issparse(counts)
    if sparse:
        counts = counts.tocsc()
    totals = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    gene_totals = np.asarray(counts.sum(axis=0, dtype=np.float64)).ravel()
    if totals.sum() <= 0:
        raise ValueError("κ-velo requires positive spliced counts")
    cell_fraction = totals / totals.sum()
    scores = np.full(adata.n_vars, np.nan)
    expressed = np.flatnonzero(gene_totals > 0)
    clip = np.sqrt(adata.n_obs)

    for start in range(0, len(expressed), 128):
        indices = expressed[start:start + 128]
        block = counts[:, indices]
        if sparse:
            block = block.toarray()
        mean = np.multiply.outer(cell_fraction, gene_totals[indices])
        denominator = np.sqrt(mean + mean**2 / theta)
        residuals = np.divide(block - mean, denominator, out=np.zeros_like(mean), where=mean > 0)
        np.clip(residuals, -clip, clip, out=residuals)
        scores[indices] = residuals.var(axis=0)

    return pd.Series(scores, index=adata.var_names).dropna().sort_values(ascending=False).index[:n_genes]


def filter_us(adata, genes, threshold):
    import numpy as np
    from scipy.sparse import issparse

    subset = adata[:, genes]
    selected = np.ones(len(genes), dtype=bool)
    for layer in LAYERS:
        maximum = subset.layers[layer].max(axis=0)
        if issparse(maximum):
            maximum = maximum.toarray()
        selected &= np.asarray(maximum).ravel() > threshold
    return genes[selected]


def normalize_counts(adata):
    """Apply the upstream combined L1 normalization with the integer mean target."""
    import numpy as np
    from scipy.sparse import issparse

    totals = sum(np.asarray(adata.layers[layer].sum(axis=1, dtype=np.float64)).ravel() for layer in LAYERS)
    scale = np.divide(int(totals.mean()), totals, out=np.zeros_like(totals), where=totals > 0)
    for layer in LAYERS:
        values = adata.layers[layer].astype(np.float64, copy=False)
        dense = values.toarray() if issparse(values) else values.copy()
        dense *= scale[:, None]
        adata.layers[layer] = dense


def impute_counts(adata, args):
    """Fit the spliced PCA and apply the upstream KNN means as a sparse product."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    pca = PCA(n_components=min(args.impute_n_pcs, adata.n_obs, adata.n_vars), random_state=RANDOM_STATE)
    scaled = StandardScaler().fit_transform(adata.layers["unspliced"])
    embedding = pca.fit(scaled).transform(scaled)
    adata.obsm["X_kvelo_pca"] = embedding
    n_neighbors = min(args.impute_n_neighbours, adata.n_obs)
    distances, indices = cKDTree(embedding).query(embedding, k=n_neighbors, workers=args.jobs)
    means = csr_matrix(
        (np.full(indices.size, 1 / n_neighbors), indices.ravel(), np.arange(adata.n_obs + 1) * n_neighbors),
        shape=(adata.n_obs, adata.n_obs),
    )
    adata.layers["Mu"] = means @ adata.layers["unspliced"]
    adata.layers["Ms"] = means @ adata.layers["spliced"]
    return distances, indices


def project_velocity(adata, distances, indices, coordinates, dimred, jobs):
    import numpy as np
    import scvelo as scv
    from scvelo.preprocessing.neighbors import compute_connectivities_umap

    # Put self first for UMAP and retain zero-distance edges between distinct cells.
    cells = np.arange(adata.n_obs)
    self_matches = indices == cells[:, None]
    positions = np.where(self_matches.any(axis=1), self_matches.argmax(axis=1), indices.shape[1] - 1)
    indices[cells, positions] = indices[:, 0]
    distances[cells, positions] = distances[:, 0]
    indices[:, 0] = cells
    distances[:, 0] = 0
    distances[:, 1:] = np.maximum(distances[:, 1:], np.finfo(np.float32).eps)
    adata.obsp["distances"], adata.obsp["connectivities"] = compute_connectivities_umap(
        indices, distances, adata.n_obs, indices.shape[1],
    )
    adata.uns["neighbors"] = {
        "distances_key": "distances",
        "connectivities_key": "connectivities",
        "params": {"n_neighbors": indices.shape[1], "use_rep": "X_kvelo_pca", "method": "umap"},
    }

    # scVelo 0.2.5 stacks variable-length worker results before flattening them.
    graph = import_module("scvelo.tools.velocity_graph")
    as_lists = partial(graph.parallelize, as_array=False, show_progress_bar=False)
    if scv.__version__ == "0.2.5":
        with patch.object(graph, "parallelize", as_lists):
            scv.tl.velocity_graph(adata, xkey="Ms", n_jobs=jobs, backend="threading")
    else:
        scv.tl.velocity_graph(adata, xkey="Ms", n_jobs=jobs, backend="threading")
    basis = dimred[2:] if dimred.startswith("X_") else dimred
    adata.obsm[dimred] = coordinates
    adata.obsm[f"X_{basis}"] = coordinates
    scv.tl.velocity_embedding(adata, basis=basis)
    # The embedding averages an empty transition row to NaN in scVelo 0.2.5.
    outgoing = np.diff(adata.uns["velocity_graph"].indptr) + np.diff(adata.uns["velocity_graph_neg"].indptr)
    adata.obsm[f"velocity_{basis}"][outgoing == 0] = 0
    scv.tl.velocity_pseudotime(adata)
    adata.obs["pseudotime"] = adata.obs["velocity_pseudotime"]
    if not np.isfinite(adata.obsm[f"velocity_{basis}"]).all():
        raise RuntimeError("scVelo produced non-finite projected velocity")
    if not np.isfinite(adata.obs["pseudotime"]).any():
        raise RuntimeError("scVelo produced no finite velocity pseudotime")


def fit(adata, mode, cluster, dimred, args):
    import numpy as np
    from joblib import Parallel, delayed, parallel_config
    from scipy.sparse import issparse
    from threadpoolctl import threadpool_limits
    from velocity.tools.fit import fit as fit_gene
    from velocity.tools.fit import get_velocity

    if mode not in {"real", "sim"}:
        raise ValueError(f"Unsupported modality: {mode!r}")
    if cluster not in adata.obs:
        raise ValueError(f"Missing obs[{cluster!r}]")
    coordinates = np.asarray(adata.obsm[dimred]).copy()
    if coordinates.shape != (adata.n_obs, 2) or not np.isfinite(coordinates).all():
        raise ValueError(f"obsm[{dimred!r}] must contain finite 2D coordinates")
    if adata.n_obs <= 100:
        raise ValueError("Kappa-velo requires more than 100 cells for kinetic fitting")
    if not set(LAYERS).issubset(adata.layers):
        raise ValueError("Both spliced and unspliced count layers are required")
    for layer in LAYERS:
        counts = adata.layers[layer]
        values = counts.data if issparse(counts) else counts
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"layers[{layer!r}] must contain finite nonnegative counts")
    if not adata.var_names.is_unique:
        raise ValueError("Gene names must be unique")

    # A zero threshold only excludes genes with no signal in one of the two layers.
    genes = pearson_hvgs(adata, args.hvgs_n, args.hvgs_theta) if mode == "real" else adata.var_names
    genes = filter_us(adata, genes, args.minlim if mode == "real" else 0)
    if len(genes) < 2:
        raise ValueError("Fewer than two genes have the required spliced and unspliced signal")
    adata = adata[:, genes].copy()
    normalize_counts(adata)
    with threadpool_limits(limits=args.jobs):
        distances, indices = impute_counts(adata, args)

    # A constant imputed marginal makes the upstream scaling estimate undefined.
    variable = (adata.layers["Mu"].std(axis=0) > 0) & (adata.layers["Ms"].std(axis=0) > 0)
    if variable.sum() < 2:
        raise ValueError("Fewer than two genes vary in both imputed layers")
    adata = adata[:, variable].copy()
    mu, ms = adata.layers["Mu"], adata.layers["Ms"]
    jobs = min(args.jobs, adata.n_vars)
    # Call the published per-gene optimizer directly. Its bundled parallel
    # wrapper hard-codes the worker count and packs scalar and array results.
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        estimates = Parallel(n_jobs=jobs)(
            delayed(fit_gene)(mu[:, col], ms[:, col], n=100, fit_scaling=True, fit_kappa=True)
            for col in range(adata.n_vars)
        )
    for name, estimates_for_gene in zip(
        ("alpha", "beta", "gamma", "U_switch", "scaling", "likelihood"),
        zip(*estimates),
    ):
        adata.var[f"fit_{name}"] = np.asarray(estimates_for_gene, dtype=float)
    adata.layers["fit_Pi"] = np.column_stack([estimate[6] for estimate in estimates])
    parameters = adata.var[["fit_alpha", "fit_beta", "fit_gamma", "fit_scaling", "fit_U_switch"]]
    usable = np.isfinite(parameters).all(axis=1) & (parameters["fit_beta"] > 0)
    if usable.sum() < 2:
        raise ValueError("Fewer than two genes have usable kinetic estimates")
    adata = adata[:, usable].copy()
    get_velocity(adata, use_raw=False)
    with threadpool_limits(limits=1):
        project_velocity(adata, distances, indices, coordinates, dimred, jobs)
    return adata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", "--data_path", type=Path)
    inputs.add_argument("--metadata-file", type=Path)
    parser.add_argument("--output-dir", "--save_dir", type=Path, required=True)
    parser.add_argument("--dataset-name")
    parser.add_argument("--modality", choices=("real", "sim"))
    parser.add_argument("--cluster-key", "--celltype_key")
    parser.add_argument("--dimred-key")
    parser.add_argument("--hvgs-n", "--hvgs_n", type=int, default=1000)
    parser.add_argument("--hvgs-theta", "--hvgs_theta", type=float, default=100)
    parser.add_argument("--minlim", type=int, default=3)
    parser.add_argument("--impute-n-neighbours", "--impute_n_neighbours", type=int, default=30)
    parser.add_argument("--impute-n-pcs", "--impute_n_pcs", type=int, default=15)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.jobs, args.impute_n_pcs) < 1 or min(args.hvgs_n, args.impute_n_neighbours) < 2:
        parser.error("Use positive job and PC counts, and at least two HVGs and neighbors")
    if not args.hvgs_theta > 0 or args.minlim < 0:
        parser.error("Theta must be positive and the count cutoff must be nonnegative")

    import scanpy as sc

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
