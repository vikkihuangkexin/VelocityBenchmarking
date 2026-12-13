"""Fit cell2fate once per dataset and save posterior-mean RNA velocity."""

import argparse
import csv
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


def posterior_velocity_graph(adata, n_neighbours, full_posterior, spliced_key, velocity_key):
    """Evaluate the upstream posterior-mean transition weights one row at a time."""
    import numpy as np
    import scvelo as scv
    from scipy.sparse import csr_matrix

    if full_posterior:
        raise ValueError("Expected posterior-mean velocity")
    scv.pp.neighbors(adata, n_neighbors=n_neighbours or max(2, round(adata.n_obs * 0.05)))
    neighbors = (adata.obsp["connectivities"] != 0).tocsr()
    adata.obsp["binary"] = neighbors
    spliced = np.asarray(adata.layers[spliced_key])
    velocity = np.asarray(adata.layers[velocity_key])
    probabilities = np.empty(neighbors.nnz, dtype=spliced.dtype)
    for cell in range(adata.n_obs):
        start, stop = neighbors.indptr[cell:cell + 2]
        if start == stop:
            continue
        differences = spliced[neighbors.indices[start:stop]] - spliced[cell]
        norm = np.linalg.norm(differences) * np.linalg.norm(velocity[cell])
        weights = np.exp(differences @ velocity[cell] * (2 / norm)) if norm > 0 else np.ones(stop - start)
        probabilities[start:stop] = weights / weights.sum()
    return csr_matrix((probabilities, neighbors.indices, neighbors.indptr), shape=neighbors.shape)


def fit(adata, dataset, args):
    import cell2fate as c2f
    import numpy as np
    import pyro
    import scvelo as scv
    import torch

    pyro.set_rng_seed(args.seed)
    if args.use_gpu and not torch.cuda.is_available():
        raise RuntimeError("--use-gpu requires a CUDA-enabled PyTorch installation and an available GPU")
    simulate = dataset.modality == "sim"
    adata = c2f.utils.get_training_data(
        adata, remove_clusters=[], cells_per_cluster=adata.n_obs if simulate else args.cells_per_cluster,
        cluster_column=dataset.cluster_key, min_shared_counts=0 if simulate else 20,
        n_var_genes=adata.n_vars if simulate else 2000,
    )
    c2f.Cell2fate_DynamicalModel.setup_anndata(adata, spliced_label="spliced", unspliced_label="unspliced")
    model = c2f.Cell2fate_DynamicalModel(adata, n_modules=c2f.utils.get_max_modules(adata))
    model.train(max_epochs=args.epochs, batch_size=args.batch_size, use_gpu=args.use_gpu)
    adata = model.export_posterior(
        adata, sample_kwargs=dict(num_samples=30, batch_size=args.batch_size, use_gpu=args.use_gpu,
                                  return_samples=False),
    )
    model.compute_velocity_graph_Bergen2020 = posterior_velocity_graph
    model.compute_and_plot_total_velocity(adata, delete=False, plot=False)
    velocity = adata.layers["Velocity"]
    adata.layers["Velocity"] = velocity.detach().cpu().numpy() if torch.is_tensor(velocity) else np.asarray(velocity)
    project_velocity(scv.tl.velocity_embedding, adata, dataset, "Velocity")
    return adata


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
    parser.add_argument("--epochs", type=positive_int, default=1000)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--cells-per-cluster", type=positive_int, default=100000, help="Cap for real data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-gpu", action="store_true", help="Run training and posterior sampling on CUDA")
    return run_datasets(parser.parse_args(), "cell2fate", fit)


if __name__ == "__main__":
    sys.exit(main())
