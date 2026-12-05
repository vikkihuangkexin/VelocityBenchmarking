"""Fit NeuroVelo once per dataset and project velocity onto the supplied coordinates."""

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _rna_inputs import ZERO_THRESHOLDS, build_velocity_graph, parser_for, positive_int, project_velocity, run_datasets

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
