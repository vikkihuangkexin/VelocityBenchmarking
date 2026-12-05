"""Fit TFvelo once per dataset with real or simulated RNA preprocessing."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _rna_inputs import ZERO_THRESHOLDS, build_velocity_graph, parser_for, positive_int, project_velocity, run_datasets


def load_tf_candidates(tfv, adata, database_root, databases):
    # Upstream TFvelo resolves database filenames relative to its working directory.
    previous = Path.cwd()
    try:
        os.chdir(database_root)
        tfv.pp.get_TFs(adata, databases=databases)
    finally:
        os.chdir(previous)


def fit(adata, dataset, args):
    import numpy as np
    import scanpy as sc
    import TFvelo as tfv

    simulate = dataset.modality == "sim"
    tf_names = []
    if simulate:
        if args.sim_tf_list:
            tf_names = [name.strip().upper() for name in args.sim_tf_list.read_text().splitlines() if name.strip()]
            tf_names = list(dict.fromkeys(tf_names))
        else:
            # Dyngen marks transcription factors with the _TF<number> suffix.
            genes = adata.var_names.str.upper()
            tf_names = genes[genes.str.contains(r"_TF[0-9]+$")].tolist()
        if not adata.var_names.str.upper().isin(tf_names).any():
            raise ValueError("No simulation TF symbols match the input; supply --sim-tf-list")

    adata.layers["total"] = adata.layers["spliced"] + adata.layers["unspliced"]
    adata.layers["total_raw"] = adata.layers["total"].copy()
    if not simulate:
        sc.pp.filter_genes(adata, min_cells=adata.n_obs // 50)
    thresholds = ZERO_THRESHOLDS if simulate else {"min_shared_counts": 20}
    tfv.pp.filter_and_normalize(
        adata, n_top_genes=2000, log=True,
        retain_genes=adata.var_names[adata.var_names.str.upper().isin(tf_names)].tolist() if simulate else None,
        **thresholds,
    )
    adata.X = adata.layers["total"].copy()

    original_names = adata.var_names.copy()
    adata.var_names = adata.var_names.str.upper()
    adata.var_names_make_unique()
    tfv.pp.moments(adata, n_pcs=30, n_neighbors=30)
    if simulate:
        with tempfile.TemporaryDirectory(prefix="tfvelo-prior-") as temporary:
            listing = Path(temporary) / "data" / "TF_names_v_1.01.txt"
            listing.parent.mkdir()
            listing.write_text("\n".join(tf_names) + "\n", encoding="utf-8")
            load_tf_candidates(tfv, adata, temporary, "all")
    else:
        load_tf_candidates(tfv, adata, args.tfvelo_root, ["ENCODE", "ChEA"])

    targets = adata.var_names[adata.var["n_TFs"] > 0].tolist()
    if not targets:
        raise ValueError("No genes have candidate regulators; check gene symbols and the TF prior")
    fitted = tfv.tl.recover_dynamics(
        adata, var_names=targets, n_jobs=args.n_jobs, backend="threading", max_iter=args.max_iter,
        WX_method="lsq_linear", WX_thres=20, max_n_TF=99, n_top_genes=2000,
        fit_scaling=True, use_raw=False, init_weight_method="correlation",
        n_time_points=args.n_time_points, return_model=False,
    )
    if fitted is False or "fit_scaling_y" not in adata.var:
        raise RuntimeError("TFvelo could not fit any targets")
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = adata.layers["velo_hat"] / adata.var["fit_scaling_y"].to_numpy()
    valid = np.isfinite(velocity).all(axis=0)
    if not valid.any():
        raise RuntimeError("No fitted targets have finite velocity")

    adata.layers["velocity"] = velocity
    adata.var["velocity_genes"] = valid
    build_velocity_graph(
        tfv.tl.velocity_graph, adata, vkey="velocity", xkey="M_total", n_jobs=args.n_jobs, backend="threading",
    )
    project_velocity(tfv.tl.velocity_embedding, adata, dataset, "velocity")
    tfv.tl.velocity_pseudotime(adata, vkey="velocity", modality="M_total")
    adata.var["tfvelo_symbol"] = adata.var_names.to_numpy()
    adata.var_names = original_names
    return adata


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--tfvelo-root", type=Path, required=True, help="Upstream TFvelo checkout")
    parser.add_argument("--sim-tf-list", type=Path, help="Optional file with one simulation TF symbol per line")
    parser.add_argument("--n-jobs", type=positive_int, default=1)
    parser.add_argument("--max-iter", type=positive_int, default=20)
    parser.add_argument("--n-time-points", type=positive_int, default=1000)
    args = parser.parse_args()
    args.tfvelo_root = args.tfvelo_root.resolve()
    if not (args.tfvelo_root / "TFvelo" / "__init__.py").is_file():
        parser.error("--tfvelo-root must point to the upstream TFvelo checkout")
    sys.path.insert(0, str(args.tfvelo_root))
    return run_datasets(args, "tfvelo", fit)


if __name__ == "__main__":
    sys.exit(main())
