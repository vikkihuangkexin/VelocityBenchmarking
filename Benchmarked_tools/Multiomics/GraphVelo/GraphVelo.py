#!/usr/bin/env python3
"""
GraphVelo multi-omic RNA velocity analysis for VelocityBenchmarking.

GraphVelo builds a coupled RNA/ATAC graph, uses the ATAC LSI embedding for the
joint neighbourhood graph, and fits the velocity on the MacK-ranked core genes.
The benchmark supplies the LSI embedding produced by ``ATAC_preprocessing/`` and
the chromatin layer of the RNA object.

Installation:
    conda create -n graphvelo python=3.8
    pip install anndata==0.9.2 scanpy==1.9.8 scvelo==0.2.5 torch
    git clone https://github.com/xing-lab-pitt/GraphVelo.git && git -C GraphVelo checkout 0d2bb4e

Usage:
    python GraphVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/GraphVelo
    python GraphVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/GraphVelo --check-inputs
"""

import sys
from pathlib import Path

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
    align_cells,
    build_argv,
    dense,
    example_parser,
    example_paths,
    prepare_outputs,
    read_rna,
    restore_outputs,
    save_result,
    sc,
    scv,
    select_hvg,
)


def fit(rna, lsi_path, threads):
    """Fit GraphVelo and return the result object, its native velocity key and xkey."""
    from graphvelo.graph_velocity import GraphVelo
    from graphvelo.mo import gen_wnn
    from graphvelo.utils import mack_score

    selected = select_hvg(rna)
    rna = rna[:, rna.var_names.isin(selected)].copy()
    lsi = align_cells(ad.read_h5ad(lsi_path), rna.obs_names, lsi_path)
    rna.obsm["X_lsi"] = dense(lsi.X)
    sc.pp.pca(rna, n_comps=min(30, rna.n_vars - 1))
    rna = gen_wnn(rna, copy=True, k=50)
    rna.uns["neighbors"] = rna.uns["WNN"].copy()
    rna.obsp["connectivities"] = rna.obsp["WNN"].copy()
    rna.obsp["distances"] = rna.obsp["WNN_distance"].copy()
    rna.uns["neighbors"].update(connectivities_key="connectivities", distances_key="distances")
    rna.layers["Mc"] = rna.obsp["WNN"] @ rna.layers["Mc"]
    scv.pp.moments(rna, n_pcs=None, n_neighbors=None)
    scv.tl.recover_dynamics(rna, n_jobs=threads)
    scv.tl.velocity(rna, mode="dynamical")
    scv.tl.velocity_graph(rna, n_jobs=threads)
    scv.tl.latent_time(rna)
    mack_score(rna, ekey="Ms", vkey="velocity", tkey="latent_time", n_jobs=threads)
    ranked = rna.var.loc[rna.var["velocity_genes"], "mack_score"].dropna()
    genes = ranked.nlargest(100).index.tolist()
    if not genes:
        raise ValueError("No velocity genes with finite MacK scores")
    print("GraphVelo core genes:", len(genes), flush=True)
    graph = GraphVelo(rna, gene_subset=genes)
    graph.train(n_jobs=threads)
    graph.write_to_adata(rna)
    rna.layers["velocity_gv"] = graph.project_velocity(rna.layers["Ms"])
    rna.layers["velocity_c"] = graph.project_velocity(dense(rna.layers["Mc"]))
    rna.obsm["velocity_gv_umap"] = graph.project_velocity(rna.obsm["X_umap"])
    return rna, "velocity_gv", "Ms"


def _execute(args):
    add_source(args.source, "graphvelo")
    rna, source = prepare_outputs(args)
    result, vkey, expression = fit(rna, args.extra_path, args.threads)
    restore_outputs(result, source)
    return save_result(result, vkey, args.output, args.threads, expression)


def run_graphvelo_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                           output_root=Path("results"), threads=4, check_inputs=False,
                           source=None):
    """Fit the multi-omic GraphVelo on one released dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run GraphVelo on one released multiome dataset.",
                            source_help="GraphVelo checkout containing graphvelo/")
    args = example_paths(parser, "graphvelo", extra_file="lsi.h5ad", graphvelo=True,
                         argv=build_argv(dataset, data_root, output_root, threads,
                                         check_inputs, source))
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__, source_help="GraphVelo checkout containing graphvelo/")
    args = example_paths(parser, "graphvelo", extra_file="lsi.h5ad", graphvelo=True)
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
