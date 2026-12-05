#!/usr/bin/env python3
"""Run five independent NeuroVelo fits per dataset with shared preprocessing."""

import argparse
import os
import random
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_DATASETS = (
    ("real", "7", "Real-data/7_mouse_PancreaticE15.5_GSE132188.h5ad"),
    ("sim", "bifurcating_cell1000_gene500", "Simulation-data/bifurcating_cell1000_gene500_dataset.h5ad"),
)
EMBEDDING_KEYS = {"real": "X_umap", "sim": "X_dimred"}
N_TOP_GENES = 2000
VKEY = "spliced_velocity"
SIM_THRESHOLDS = dict(
    min_counts=0, min_counts_u=0, min_cells=0, min_cells_u=0,
    min_shared_counts=0, min_shared_cells=0,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Install neurovelo==1.2.0 and its dependencies, or use an upstream checkout on PYTHONPATH.",
    )
    parser.add_argument("--input-dir", type=Path, default=os.getenv("INPUT_DIR", "./example"),
                        help="Base directory for the default pancreas and bifurcating inputs")
    parser.add_argument("--output-dir", type=Path, default=os.getenv("OUTPUT_DIR", "./example/output/NeuroVelo"))
    parser.add_argument("--real", type=Path, action="append", default=[], metavar="H5AD", help="Real input. Repeatable.")
    parser.add_argument("--sim", type=Path, action="append", default=[], metavar="H5AD", help="Simulated input. Repeatable.")
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--base-seed", type=int, default=20260, help="Training seed is this value plus the run number")
    parser.add_argument("--preprocess-seed", type=int, default=0)
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--batch-size", type=positive_int, default=100)
    parser.add_argument("--n-jobs", type=positive_int, default=1, help="Workers for the velocity graph")
    parser.add_argument("--use-gpu", action="store_true", help="Pass use_gpu=True to NeuroVelo. CUDA is required.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs, including after changing seeds")
    args = parser.parse_args()
    if not 0 <= args.base_seed < 2**32 - args.runs or not 0 <= args.preprocess_seed < 2**32:
        parser.error("Seeds must produce values between 0 and 2**32 - 1 for all runs")
    return args


def dataset_inputs(args):
    if not (args.real or args.sim):
        return [(kind, name, args.input_dir / filename) for kind, name, filename in DEFAULT_DATASETS]
    datasets = []
    for kind, paths in (("real", args.real), ("sim", args.sim)):
        for path in paths:
            stem = path.stem
            name = stem[:-len("_dataset")] if stem.endswith("_dataset") else stem
            datasets.append((kind, name, path))
    if len({(kind, name) for kind, name, _ in datasets}) != len(datasets):
        raise ValueError("Input filenames must give unique dataset names within each modality")
    return datasets


def seed_all(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare(source, kind, seed):
    import anndata as ad
    import numpy as np
    import scanpy as sc
    import scvelo as scv
    if __package__:
        from .unit import find_cluster_column
    else:
        from unit import find_cluster_column

    seed_all(seed)
    adata = ad.read_h5ad(source)
    missing = {"spliced", "unspliced"} - set(adata.layers)
    if missing:
        raise ValueError(f"Missing count layers: {', '.join(sorted(missing))}")
    keys = ("milestone", "vis_annotation") if kind == "sim" else ("vis_annotation", "cell_type")
    cluster_key = next((key for key in keys if key in adata.obs), None) or find_cluster_column(adata)
    if cluster_key is None:
        raise ValueError("No cell annotation column found in obs")
    embedding = EMBEDDING_KEYS[kind]
    if embedding not in adata.obsm:
        raise ValueError(f"Missing coordinates obsm[{embedding!r}]")
    coordinates = np.asarray(adata.obsm[embedding])
    if coordinates.shape != (adata.n_obs, 2) or not np.isfinite(coordinates).all():
        raise ValueError(f"Expected finite two-dimensional coordinates in obsm[{embedding!r}]")

    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    thresholds = SIM_THRESHOLDS if kind == "sim" else {"min_shared_counts": 20}
    scv.pp.filter_and_normalize(adata, n_top_genes=N_TOP_GENES, **thresholds)
    if kind == "sim" and adata.n_vars > N_TOP_GENES:
        rank = adata.var["dispersions_norm"].rank(method="first", ascending=False)
        adata = adata[:, rank <= N_TOP_GENES].copy()
    for layer in ("spliced", "unspliced"):
        sc.pp.log1p(adata, layer=layer)
    scv.pp.neighbors(adata, n_neighbors=30, n_pcs=20, random_state=seed)
    scv.pp.neighbors(adata, random_state=seed)
    adata.obs["sample"] = 0
    return adata, cluster_key


def train_once(adata, seed, args):
    import numpy as np
    import torch
    from neurovelo.train import Trainer
    from neurovelo.utils import decode_gene_velocity

    seed_all(seed)
    trainer = Trainer(
        adata, layer="spliced", odesample_obs="sample", n_sample=1, percent=0.8,
        nepoch=args.epochs, n_ode_hidden=100, n_vae_hidden=100, n_latent=50,
        batch_size=args.batch_size, reconstruct_xt=True, random_state=seed, use_gpu=args.use_gpu,
    )
    trainer.train()
    with TemporaryDirectory(prefix="neurovelo-") as temporary:
        checkpoint = Path(temporary) / "trained.pth"
        # The upstream decoder constructs a CPU model and reads these two fields.
        torch.save(dict(model_state_dict=trainer.model.cpu().state_dict(), model_kwargs=trainer.model_kwargs), checkpoint)
        del trainer
        with torch.no_grad():
            velocity = decode_gene_velocity(adata, str(checkpoint), layer="spliced")
    if velocity.shape != adata.shape or not np.isfinite(velocity).all() or not np.any(velocity):
        raise ValueError("NeuroVelo returned an invalid spliced velocity matrix")
    adata.layers[VKEY] = velocity


def project(adata, basis, jobs):
    import scvelo as scv

    # Older scVelo versions return graph batches that NumPy cannot stack.
    graph_module = import_module(scv.tl.velocity_graph.__module__)
    parallelize = graph_module.parallelize
    graph_module.parallelize = partial(parallelize, as_array=False, show_progress_bar=False)
    try:
        scv.tl.velocity_graph(adata, vkey=VKEY, xkey="spliced", n_jobs=jobs, backend="threading")
    finally:
        graph_module.parallelize = parallelize
    scv.tl.velocity_embedding(adata, vkey=VKEY, basis=basis)
    scv.tl.velocity_pseudotime(adata, vkey=VKEY)
    adata.obsm[f"velocity_{basis}"] = adata.obsm[f"{VKEY}_{basis}"]
    adata.obs["pseudotime"] = adata.obs[f"{VKEY}_pseudotime"]


def run_dataset(kind, name, source, args):
    output_dir = args.output_dir / kind / name
    pending = []
    for index in range(1, args.runs + 1):
        output = output_dir / f"NeuroVelo_{name}_r{index}.h5ad"
        if output.exists() and not args.overwrite:
            print(f"Skipping {output}", flush=True)
        else:
            pending.append((index, output))
    if not pending:
        return

    prepared, cluster_key = prepare(source, kind, args.preprocess_seed)
    embedding = EMBEDDING_KEYS[kind]
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, output in pending:
        seed = args.base_seed + index
        print(f"{kind}/{name} r{index}: seed={seed}, annotation={cluster_key}", flush=True)
        adata = prepared.copy()
        train_once(adata, seed, args)
        project(adata, embedding[2:], args.n_jobs)
        adata.uns["neurovelo_batchrun"] = dict(
            dataset_id=name, kind=kind, run_index=index, preprocess_seed=args.preprocess_seed,
            train_seed=seed, vkey=VKEY, cluster_key=cluster_key, dimred_key=embedding,
            training_device="cuda" if args.use_gpu else "cpu",
        )
        with TemporaryDirectory(dir=output_dir) as temporary:
            staged = Path(temporary) / output.name
            adata.write_h5ad(staged, compression="lzf")
            staged.replace(output)
        print(f"Saved {output}", flush=True)
        del adata


def main():
    args = parse_args()
    if args.use_gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("--use-gpu requires CUDA-enabled PyTorch and an available GPU")
    failed = False
    for kind, name, source in dataset_inputs(args):
        try:
            run_dataset(kind, name, source, args)
        except Exception as error:
            print(f"{kind}/{name}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
