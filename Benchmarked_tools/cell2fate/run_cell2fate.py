"""Fit cell2fate once per dataset and save posterior-mean RNA velocity."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _rna_inputs import parser_for, positive_int, project_velocity, run_datasets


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
