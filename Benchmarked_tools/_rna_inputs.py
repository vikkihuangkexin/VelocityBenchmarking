"""Shared CSV and input validation for the single-fit RNA velocity runners."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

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
    import sys
    import tempfile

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
