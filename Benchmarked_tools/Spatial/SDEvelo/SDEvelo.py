"""Run SDEvelo on real or simulated RNA counts."""

import argparse
import csv
from pathlib import Path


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


def fit(adata, mode, cluster, dimred, args):
    import numpy as np
    import scanpy as sc
    import scvelo as scv
    import sdevelo as sv

    if mode not in {"real", "sim"}:
        raise ValueError(f"Unsupported modality: {mode!r}")
    if not {"spliced", "unspliced"}.issubset(adata.layers):
        raise ValueError("Both spliced and unspliced count layers are required")
    if cluster not in adata.obs:
        raise ValueError(f"Missing obs[{cluster!r}]")
    labels = adata.obs[cluster].copy()
    coordinates = np.asarray(adata.obsm[dimred]).copy()
    if coordinates.shape != (adata.n_obs, 2) or not np.isfinite(coordinates).all():
        raise ValueError(f"obsm[{dimred!r}] must contain finite 2D coordinates")
    basis = dimred[2:] if dimred.startswith("X_") else dimred
    coordinate_alias = f"X_{basis}"

    config = sv.Config()
    config.process = False
    config.no_cuda = args.gpu == -1
    config.cuda_device = max(0, args.gpu)
    config.scv_n_jobs = args.jobs
    config.vis_key = coordinate_alias
    config.vis_type_col = cluster
    if args.n_epochs is not None:
        config.nEpochs = args.n_epochs

    # The native preprocessing hard-codes a positive count filter. Run its
    # steps explicitly so that simulation mode has no count filter or HVG cap.
    scv.pp.filter_and_normalize(adata, min_shared_counts=20 if mode == "real" else 0)
    sc.pp.log1p(adata)
    if mode == "real" and adata.n_vars > config.n_gene:
        sc.pp.highly_variable_genes(adata, n_top_genes=config.n_gene, flavor="seurat", subset=True)
    n_pcs = min(30, adata.n_obs - 1, adata.n_vars - 1)
    if n_pcs < 2:
        raise ValueError("SDEvelo needs at least three cells and three retained genes")
    sc.pp.pca(adata, n_comps=n_pcs, use_highly_variable=False)
    sc.pp.neighbors(adata, use_rep="X_pca", n_neighbors=min(30, adata.n_obs - 1))
    scv.pp.moments(adata, n_pcs=None, n_neighbors=None)

    result = sv.SDENN(config, adata).train(config.nEpochs)
    if not result.obs_names.equals(labels.index):
        raise ValueError("SDEvelo changed the input cell order")
    result.obs[cluster] = labels
    scv.tl.velocity_graph(result, vkey="sde_velocity", n_jobs=args.jobs)
    result.obsm[dimred] = coordinates
    result.obsm[coordinate_alias] = coordinates
    scv.tl.velocity_embedding(result, basis=basis, vkey="sde_velocity")
    result.obs["pseudotime"] = result.obs["latent_time"]
    return result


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
    parser.add_argument("--gpu", type=int, default=-1, help="CUDA device index; -1 uses CPU")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--n-epochs", "--n_epochs", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.gpu < -1 or args.jobs < 1 or (args.n_epochs is not None and args.n_epochs < 1):
        parser.error("Use --gpu >= -1 and positive worker and epoch counts")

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
