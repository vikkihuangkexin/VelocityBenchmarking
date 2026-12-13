"""Fit NeuroVelo once per dataset and project velocity onto the supplied coordinates."""

import argparse
import csv
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


N_TOP_GENES = 2000
VKEY = "spliced_velocity"


def fit(adata, dataset, args):
    import numpy as np
    import scanpy as sc
    import scvelo as scv
    import torch
    from neurovelo.train import Trainer
    from neurovelo.utils import decode_gene_velocity

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    thresholds = ZERO_THRESHOLDS if dataset.modality == "sim" else {"min_shared_counts": 20}
    scv.pp.filter_and_normalize(adata, n_top_genes=N_TOP_GENES, **thresholds)
    if dataset.modality == "sim" and adata.n_vars > N_TOP_GENES:
        rank = adata.var["dispersions_norm"].rank(method="first", ascending=False)
        adata = adata[:, rank <= N_TOP_GENES].copy()
    sc.pp.log1p(adata, layer="spliced")
    sc.pp.log1p(adata, layer="unspliced")
    scv.pp.neighbors(adata, n_neighbors=30, n_pcs=20, random_state=args.seed)
    adata.obs["sample"] = 0

    if args.use_gpu and not torch.cuda.is_available():
        raise RuntimeError("--use-gpu requires a CUDA-enabled PyTorch installation and an available GPU")
    model = Trainer(
        adata, layer="spliced", odesample_obs="sample", n_sample=1, percent=0.8,
        nepoch=args.epochs, n_ode_hidden=args.n_ode_hidden, n_vae_hidden=args.n_vae_hidden,
        n_latent=args.n_latent, batch_size=args.batch_size, reconstruct_xt=True,
        random_state=args.seed, use_gpu=args.use_gpu,
    )
    model.train()
    with tempfile.TemporaryDirectory(prefix="neurovelo-") as temporary:
        checkpoint = Path(temporary) / "trained.pth"
        # The upstream decoder constructs a CPU model and reads only these two fields.
        torch.save(dict(model_state_dict=model.model.cpu().state_dict(), model_kwargs=model.model_kwargs), checkpoint)
        with torch.no_grad():
            velocity = decode_gene_velocity(adata, str(checkpoint), layer="spliced")
    if not np.isfinite(velocity).all():
        raise ValueError("NeuroVelo returned non-finite velocities")
    adata.layers[VKEY] = velocity
    scv.pp.neighbors(adata, random_state=args.seed)
    build_velocity_graph(
        scv.tl.velocity_graph, adata, vkey=VKEY, xkey="spliced", n_jobs=args.n_jobs,
        backend="threading",
    )
    project_velocity(scv.tl.velocity_embedding, adata, dataset, VKEY)
    scv.tl.velocity_pseudotime(adata, vkey=VKEY)
    return adata


ZERO_THRESHOLDS = dict(
    min_counts=0, min_counts_u=0, min_cells=0, min_cells_u=0,
    min_shared_counts=0, min_shared_cells=0,
)


COLUMNS = ("dataset_name", "file_path", "modality", "cluster_key", "dimred_key")


INPUT_PCA = "_rna_runner_input_pca"


@dataclass(frozen=True)
class Dataset:
    name: str
    path: Path
    modality: str
    cluster_key: str
    dimred_key: str

    @property
    def basis(self):
        return self.dimred_key[2:] if self.dimred_key.startswith("X_") else self.dimred_key


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--metadata-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results")
    return parser


def datasets_from_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        datasets = []
        names = set()
        for row in reader:
            values = [(row[key] or "").strip() for key in COLUMNS]
            if not all(values):
                raise ValueError(f"{path}:{reader.line_num}: all five fields are required")
            name, source, modality, cluster_key, dimred_key = values
            if name in {".", ".."} or "/" in name or chr(92) in name or name in names:
                raise ValueError(f"{path}:{reader.line_num}: invalid or duplicate dataset name {name!r}")
            if modality not in {"real", "sim"}:
                raise ValueError(f"{path}:{reader.line_num}: modality must be real or sim")
            datasets.append(Dataset(name, (path.parent / source).resolve(), modality, cluster_key, dimred_key))
            names.add(name)
    if not datasets:
        raise ValueError(f"{path}: no datasets")
    return datasets


def read_input(dataset):
    import anndata as ad
    import numpy as np

    adata = ad.read_h5ad(dataset.path)
    missing = {"spliced", "unspliced"} - set(adata.layers)
    if missing:
        raise ValueError(f"Missing count layers: {', '.join(sorted(missing))}")
    if dataset.cluster_key not in adata.obs:
        raise ValueError(f"Missing annotation column obs[{dataset.cluster_key!r}]")
    if dataset.dimred_key not in adata.obsm:
        raise ValueError(f"Missing coordinates obsm[{dataset.dimred_key!r}]")
    coordinates = np.asarray(adata.obsm[dataset.dimred_key])
    if coordinates.shape != (adata.n_obs, 2) or not np.isfinite(coordinates).all():
        raise ValueError("Expected finite, two-dimensional coordinates")
    projection_key = f"X_{dataset.basis}"
    if projection_key != dataset.dimred_key:
        if projection_key in adata.obsm and not np.array_equal(adata.obsm[projection_key], coordinates):
            raise ValueError(f"Conflicting coordinates in obsm[{projection_key!r}]")
        adata.obsm[projection_key] = coordinates.copy()
    # Neighbors and moments can recompute PCA before velocity is projected.
    if projection_key == "X_pca":
        if INPUT_PCA in adata.obsm:
            raise ValueError(f"Reserved coordinate key obsm[{INPUT_PCA!r}] is already present")
        adata.obsm[INPUT_PCA] = coordinates.copy()
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


def build_velocity_graph(velocity_graph, adata, **kwargs):
    from functools import partial
    from importlib import import_module

    # Older scVelo and TFvelo graph workers return ragged batches.
    module = import_module(velocity_graph.__module__)
    parallelize = module.parallelize
    module.parallelize = partial(parallelize, as_array=False, show_progress_bar=False)
    try:
        velocity_graph(adata, **kwargs)
    finally:
        module.parallelize = parallelize


def project_velocity(velocity_embedding, adata, dataset, vkey):
    if dataset.basis == "pca":
        adata.obsm["X_pca"] = adata.obsm.pop(INPUT_PCA)
    velocity_embedding(adata, vkey=vkey, basis=dataset.basis)


def run_datasets(args, tool, fit):
    datasets = datasets_from_csv(args.metadata_file)
    failed = False
    for dataset in datasets:
        output = args.output_dir / dataset.name / f"{dataset.name}_{tool}.h5ad"
        try:
            if output.resolve() == dataset.path:
                raise ValueError("The output path matches the input file")
            if output.exists() and not args.overwrite:
                print(f"Skipping {output}", flush=True)
                continue
            print(f"{tool}: {dataset.name} ({dataset.modality})", flush=True)
            adata = fit(read_input(dataset), dataset, args)
            adata.uns[f"{tool.lower()}_run"] = dict(
                modality=dataset.modality, cluster_key=dataset.cluster_key, dimred_key=dataset.dimred_key,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
                staged = Path(temporary) / output.name
                adata.write_h5ad(staged, compression="lzf")
                staged.replace(output)
            print(f"Saved {output}", flush=True)
        except Exception as error:
            print(f"{tool}: {dataset.name}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--batch-size", type=positive_int, default=100)
    parser.add_argument("--n-ode-hidden", type=positive_int, default=100)
    parser.add_argument("--n-vae-hidden", type=positive_int, default=100)
    parser.add_argument("--n-latent", type=positive_int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=positive_int, default=1)
    parser.add_argument("--use-gpu", action="store_true", help="Pass use_gpu=True to the NeuroVelo trainer")
    return run_datasets(parser.parse_args(), "neurovelo", fit)


if __name__ == "__main__":
    sys.exit(main())
