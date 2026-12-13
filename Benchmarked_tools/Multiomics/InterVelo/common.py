#!/usr/bin/env python3
"""
Shared loader and preprocessing for the multi-omic velocity examples.

The nine multi-omic methods in ``Benchmarked_tools/Multiomics/`` fit the same
released RNA/ATAC pair, so reading, barcode alignment, HVG selection, moments and
result writing live here instead of being duplicated in every method script.

Installation:
    pip install anndata h5py numpy pandas scanpy scvelo scipy
    (see ``ATAC_preprocessing/requirements.txt`` for the preprocessing stack)

Usage:
    Imported by ``<Method>.py``; not run directly. The data root defaults to the
    ``DATA_ROOT`` environment variable, or ``/data/simdata`` when unset.
"""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

# MoFlow was benchmarked with Python 3.7.
if sys.version_info < (3, 8):
    import importlib_metadata

    sys.modules.setdefault("importlib.metadata", importlib_metadata)

import anndata as ad
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
from scipy import sparse


# The container mounts the benchmark data at /data/simdata; override with DATA_ROOT.
DEFAULT_DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data/simdata"))
EXAMPLE_DATASET = "76_Mm_BrainE18"
N_HVG = 2000


def example_parser(description, source_help=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("dataset", nargs="?", default=EXAMPLE_DATASET)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="Directory containing one folder per dataset")
    parser.add_argument("--output-root", type=Path, default=Path("results"),
                        help="Results are written to OUTPUT_ROOT/method/dataset")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-inputs", action="store_true",
                        help="Inspect input files and barcode coverage without fitting")
    if source_help:
        parser.add_argument("--source", type=Path, help=source_help)
    return parser


def example_paths(parser, method, extra_file=None, suffix=None,
                  graphvelo=False, kinetics=False, extra_fields=(), argv=None):
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if Path(args.dataset).name != args.dataset or args.dataset.startswith("."):
        parser.error("dataset must be a dataset directory name")
    args.data_dir = args.data_root.resolve() / args.dataset
    args.rna_path = args.data_dir / (args.dataset + "_rna.h5ad")
    args.output = args.output_root.resolve() / method / args.dataset
    filename = extra_file if suffix is None else args.dataset + suffix
    args.extra_path = args.data_dir / filename if filename else None

    if args.check_inputs:
        barcodes = h5ad_barcodes(args.rna_path)
        with h5py.File(args.rna_path, "r") as handle:
            fields = ["obs/cell_type", "obsm/X_umap"]
            if not kinetics:
                fields += ["layers/spliced", "layers/unspliced"]
            if graphvelo:
                fields += ["layers/Mc"]
            for field in fields:
                if field not in handle:
                    raise ValueError(f"{args.rna_path} is missing {field}")
        cells = release_cells(args.data_dir, barcodes)
        print(f"{args.rna_path.name}: {len(barcodes):,} cells, {len(cells):,} used")
        if args.extra_path:
            if args.extra_path.suffix == ".h5ad":
                require_barcodes(h5ad_barcodes(args.extra_path), cells, barcodes, args.extra_path)
                with h5py.File(args.extra_path, "r") as handle:
                    for field in extra_fields:
                        if field not in handle:
                            raise ValueError(f"{args.extra_path} is missing {field}")
                print(f"{args.extra_path.name}: compatible barcodes")
            else:
                with args.extra_path.open() as handle:
                    if not handle.readline().strip():
                        raise ValueError(f"Empty input: {args.extra_path}")
                print(args.extra_path.name)
        return None
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def build_argv(dataset, data_root=None, output_root=None, threads=None,
               check_inputs=False, source=None):
    """Assemble the CLI arguments of one example so it can be called from Python."""
    argv = [str(dataset)]
    if data_root is not None:
        argv += ["--data-root", str(data_root)]
    if output_root is not None:
        argv += ["--output-root", str(output_root)]
    if threads is not None:
        argv += ["--threads", str(threads)]
    if check_inputs:
        argv.append("--check-inputs")
    if source is not None:
        argv += ["--source", str(source)]
    return argv


def h5ad_barcodes(path):
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        barcodes = pd.Index(obs[obs.attrs["_index"]].asstr()[:])
    if not barcodes.is_unique:
        raise ValueError(f"{path} has duplicate cell barcodes")
    return barcodes


def release_cells(data_dir, rna_barcodes):
    # Dataset 81 has 89 RNA cells absent from the released peak matrix.
    if data_dir.name != "81_Hs_Cortex":
        return rna_barcodes
    peak_path = data_dir / (data_dir.name + "_atac.h5ad")
    peak_barcodes = h5ad_barcodes(peak_path)
    cells = rna_barcodes[rna_barcodes.isin(peak_barcodes)]
    if not len(cells):
        raise ValueError(f"No RNA barcodes matched {peak_path}")
    return cells


def require_barcodes(other, cells, rna_barcodes, path):
    if not other.is_unique:
        raise ValueError(f"{path} has duplicate cell barcodes")
    kept = other[other.isin(rna_barcodes)]
    if len(kept) != len(other) or not cells.isin(other).all():
        raise ValueError(f"RNA and {path.name} do not have matching cell barcodes")


def align_cells(other, cells, path):
    if not other.obs_names.is_unique or not cells.isin(other.obs_names).all():
        raise ValueError(f"{path.name} does not cover the selected RNA barcodes")
    return other[cells].copy()


def read_rna(path, kinetics=False):
    dataset_number = int(path.parent.name.split("_", 1)[0])
    if dataset_number >= 82:
        # Load relevant fields only. Newer RNA objects also store large, unused matrices.
        with h5py.File(path, "r") as handle:
            obs = handle["obs"]
            barcodes = obs[obs.attrs["_index"]].asstr()[:]
            layers = {name: read_elem(handle["layers"][name])
                      for name in ("spliced", "unspliced", "Mc")
                      if name in handle["layers"]}
            obsm = {"X_umap": read_elem(handle["obsm/X_umap"])}
            if kinetics and "obsm/X_pca" in handle:
                obsm["X_pca"] = read_elem(handle["obsm/X_pca"])
            expression = read_elem(handle["X"]) if kinetics else layers["spliced"].copy()
            rna = ad.AnnData(expression,
                            obs=pd.DataFrame({"cell_type": read_elem(obs["cell_type"])}, index=barcodes),
                            var=read_elem(handle["var"]), layers=layers, obsm=obsm)
    else:
        rna = ad.read_h5ad(path)
        if not kinetics:
            rna.X = rna.layers["spliced"].copy()

    if not rna.obs_names.is_unique or not rna.var_names.is_unique:
        raise ValueError(f"{path} must have unique cell and gene identifiers")
    if rna.obsm["X_umap"].shape != (rna.n_obs, 2):
        raise ValueError("Expected two UMAP coordinates per cell")
    cells = release_cells(path.parent, rna.obs_names)
    if len(cells) != rna.n_obs:
        rna = rna[cells].copy()
    rna.obs["cell_type"] = rna.obs["cell_type"].astype("category")
    return rna


def load_gene_atac(rna, path):
    atac = ad.read_h5ad(path)
    if not atac.var_names.is_unique:
        raise ValueError(f"{path} must have unique gene identifiers")
    return align_cells(atac, rna.obs_names, path)


def add_source(path, package):
    if path is not None:
        path = path.resolve()
        if not (path / package).is_dir():
            raise ValueError(f"Expected {package}/ under {path}")
        sys.path.insert(0, str(path))


def dense(matrix):
    return np.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=np.float32)


def select_hvg(rna):
    sc.pp.filter_genes(rna, min_cells=3)
    scv.pp.filter_and_normalize(rna, min_shared_counts=20)
    if "log1p" not in rna.uns:
        # scVelo <=0.2 logs expression itself; newer versions leave X normalized.
        if tuple(int(value) for value in scv.__version__.split(".")[:2]) >= (0, 3):
            sc.pp.log1p(rna)
    scores = sc.pp.highly_variable_genes(rna, n_top_genes=min(N_HVG, rna.n_vars),
                                        inplace=False)
    eligible = pd.Series(scores["dispersions_norm"].to_numpy(), index=rna.var_names)
    eligible = eligible.replace([np.inf, -np.inf], np.nan).dropna()
    selected = eligible.nlargest(N_HVG, keep="first").index
    rna.var["highly_variable"] = rna.var_names.isin(selected)
    print("HVG selected: {} / {}".format(len(selected), N_HVG), flush=True)
    return selected


def paired_hvg(rna, atac):
    selected = select_hvg(rna)
    genes = rna.var_names[rna.var_names.isin(selected) & rna.var_names.isin(atac.var_names)]
    if len(genes) < 3:
        raise ValueError("Fewer than three selected HVGs have matched ATAC")
    print("HVG retained after ATAC match:", len(genes), flush=True)
    rna = rna[:, genes].copy()
    chromatin = atac[:, genes].X.copy()
    rna.layers["Mc"] = chromatin
    paired = ad.AnnData(chromatin, obs=rna.obs.copy(), var=rna.var.copy())
    paired.layers["Mc"] = chromatin.copy()
    return rna, paired


def prepare_moments(rna, n_neighbors=30):
    n_pcs = min(30, rna.n_obs - 1, rna.n_vars - 1)
    sc.pp.pca(rna, n_comps=n_pcs)
    sc.pp.neighbors(rna, n_pcs=n_pcs, n_neighbors=n_neighbors)
    scv.pp.moments(rna, n_pcs=None, n_neighbors=None)


def save_result(result, vkey, output, threads, expression=None):
    if vkey not in result.layers:
        raise ValueError("Missing native velocity layer " + vkey)
    if "cell_type" not in result.obs or "X_umap" not in result.obsm:
        raise ValueError("Missing original cell type labels or UMAP coordinates")
    result.obs["cell_type"] = result.obs["cell_type"].astype("category")
    result.uns["benchmark_velocity_key"] = vkey
    filename = output / "velocity.h5ad"
    temporary = output / "velocity.tmp.h5ad"
    key = vkey + "_umap"
    if key not in result.obsm:
        if vkey + "_graph" not in result.uns:
            if "neighbors" not in result.uns:
                prepare_moments(result)
            graph_options = {"vkey": vkey, "n_jobs": threads}
            if expression:
                graph_options["xkey"] = expression
            if vkey == "vae_velocity":
                distances = result.obsp.get("distances")
                if sparse.issparse(distances) and not np.asarray((distances > 0).sum(axis=1)).all():
                    # scVelo's precheck rejects rows whose stored neighbor distances are all zero.
                    # Keep the fitted neighbors, including tied cells at identical coordinates.
                    distances = distances.tocsr(copy=True)
                    distances.data[distances.data == 0] = np.finfo(distances.dtype).tiny
                    result.obsp["distances"] = distances
                values = result.layers[vkey]
                finite = np.isfinite(values).all(axis=0)
                mask = result.var.get(f"{vkey}_genes")
                if mask is not None and not np.any(finite & mask.to_numpy(dtype=bool)):
                    usable = finite & (values != 0).any(axis=0)
                    if not usable.any():
                        raise ValueError("MultiVeloVAE produced no finite nonzero velocity genes")
                    graph_options["gene_subset"] = result.var_names[usable].tolist()
                    result.uns["benchmark_projection_genes"] = int(usable.sum())
                    print(f"Empty VAE velocity mask; projecting {usable.sum()} finite, nonzero genes", flush=True)
            scv.tl.velocity_graph(result, **graph_options)
        scv.tl.velocity_embedding(result, basis="umap", vkey=vkey)
        if vkey == "vae_velocity":
            projection = result.obsm[key]
            invalid = ~np.isfinite(projection).all(axis=1)
            if invalid.any():
                from scvelo.tools.transition_matrix import transition_matrix

                transitions = transition_matrix(result, vkey=vkey, scale=10,
                                                self_transitions=True, use_negative_cosines=True)
                transitions.setdiag(0)
                transitions.eliminate_zeros()
                isolated = invalid & (np.diff(transitions.indptr) == 0)
                if isolated.any():
                    # With no outgoing transitions, there is no displacement to project.
                    projection[isolated] = 0
                    print(f"Zero UMAP displacement for {isolated.sum()} cells without outgoing transitions",
                          flush=True)
    result.write_h5ad(temporary, compression="lzf")
    temporary.replace(filename)
    return filename


def prepare_outputs(args):
    """Read the RNA object and snapshot the labels/embedding that must survive fitting."""
    rna = read_rna(args.rna_path)
    source = {
        "cells": rna.obs_names.copy(),
        "types": rna.obs["cell_type"].copy(),
        "umap": rna.obsm["X_umap"].copy(),
    }
    return rna, source


def restore_outputs(result, source):
    """Put the released cell-type labels and UMAP back on the fitted result."""
    result.obs["cell_type"] = source["types"].loc[result.obs_names]
    order = source["cells"].get_indexer(result.obs_names)
    result.obsm["X_umap"] = source["umap"][order]
    return result
