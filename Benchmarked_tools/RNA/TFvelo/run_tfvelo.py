"""Fit TFvelo once per dataset with real or simulated RNA preprocessing."""

import argparse
import csv
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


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
