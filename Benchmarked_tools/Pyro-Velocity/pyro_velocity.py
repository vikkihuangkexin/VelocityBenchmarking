#!/usr/bin/env python3
"""Fit Pyro-Velocity model1 to a CSV of RNA velocity datasets."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple


class Dataset(NamedTuple):
    name: str
    path: Path
    modality: str
    cluster_key: str
    dimred_key: str

    @property
    def basis(self):
        return self.dimred_key[2:] if self.dimred_key.startswith('X_') else self.dimred_key


ZERO_QC = dict(min_counts=0, min_counts_u=0, min_cells=0, min_cells_u=0,
               min_shared_counts=0, min_shared_cells=0)


def load_datasets(metadata_file):
    metadata_file = metadata_file.resolve()
    columns = ('dataset_name', 'file_path', 'modality', 'cluster_key', 'dimred_key')
    datasets = []
    seen = set()
    with metadata_file.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f'CSV must contain {", ".join(columns)}')
        for line, row in enumerate(reader, 2):
            name, source, modality, cluster_key, dimred_key = ((row[col] or '').strip() for col in columns)
            if (not all((name, source, cluster_key, dimred_key)) or name in {'.', '..'}
                    or '/' in name or '\\' in name or name in seen or modality not in {'real', 'sim'}):
                raise ValueError(f'Invalid or duplicate dataset entry on CSV line {line}')
            dataset = Dataset(name, (metadata_file.parent / Path(source).expanduser()).resolve(),
                              modality, cluster_key, dimred_key)
            if not dataset.basis or not dataset.path.is_file():
                raise ValueError(f'Invalid coordinate key or missing H5AD on CSV line {line}: {dataset.path}')
            datasets.append(dataset)
            seen.add(name)
    if not datasets:
        raise ValueError('The dataset CSV is empty')
    return datasets


def make_parser(default_seed):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-file', type=Path, required=True, help='Dataset CSV with the InterVelo columns')
    parser.add_argument('--output-dir', type=Path, required=True, help='Parent directory for per-dataset H5AD files')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads or workers (default: 4)')
    parser.add_argument('--seed', type=int, default=default_seed)
    parser.add_argument('--overwrite', action='store_true', help='Refit datasets with an existing result')
    return parser


def load_input(dataset):
    import anndata as ad
    import numpy as np
    from scipy.sparse import issparse

    adata = ad.read_h5ad(dataset.path)
    if adata.n_obs < 3 or adata.n_vars < 2 or not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError('Expected at least three cells and two genes with unique cell and gene names')
    if adata.X is None or not {'spliced', 'unspliced'}.issubset(adata.layers):
        raise ValueError('H5AD must contain X and the spliced and unspliced layers')
    labels = adata.obs[dataset.cluster_key].copy()
    coordinates = adata.obsm[dataset.dimred_key]
    coordinates = coordinates.toarray() if issparse(coordinates) else np.asarray(coordinates).copy()
    if coordinates.ndim != 2 or coordinates.shape[1] < 2 or not np.isfinite(coordinates).all():
        raise ValueError(f'obsm[{dataset.dimred_key!r}] must have at least two finite coordinates per cell')
    if 'highly_variable' in adata.var:
        del adata.var['highly_variable']
    # Build the model graph from this run's inputs. The chosen coordinates were saved above.
    neighbors = adata.uns.pop('neighbors', {})
    for key in (neighbors.get('connectivities_key', 'connectivities'), neighbors.get('distances_key', 'distances')):
        adata.obsp.pop(key, None)
    adata.obsm.pop('X_pca', None)
    adata.varm.pop('PCs', None)
    adata.uns.pop('pca', None)
    projection_key = 'X_benchmark_projection'
    while projection_key in adata.obsm:
        projection_key += '_'
    adata.obsm[projection_key] = coordinates.copy()
    return adata, labels, coordinates, adata.var_names.copy(), projection_key


def finalize_result(result, dataset, labels, coordinates, input_genes, genes, projection_key, vkey):
    import numpy as np

    indices = labels.index.get_indexer(result.obs_names)
    if len(indices) != len(labels) or not result.obs_names.is_unique or (indices < 0).any():
        raise ValueError('The result lost, duplicated, or renamed input cells')
    if not genes.is_unique or not genes.isin(input_genes).all():
        raise ValueError('The model reported unknown or duplicate input genes')
    coords = coordinates[indices]
    if not np.array_equal(result.obsm.pop(projection_key), coords):
        raise ValueError('The coordinates used for projection changed during fitting')
    temporary_basis = projection_key[2:]
    embedding = result.obsm.pop(f'{vkey}_{temporary_basis}')
    if embedding.shape != coords.shape or not np.isfinite(embedding).all():
        raise ValueError('The projected velocity has an invalid shape or non-finite values')
    if result.layers[vkey].shape != result.shape:
        raise ValueError('The velocity layer does not match the result axes')
    if 'pseudotime' not in result.obs or not np.isfinite(result.obs['pseudotime']).any():
        raise ValueError('The run did not yield finite pseudotime for any cell')
    result.obsm[dataset.dimred_key] = coords
    result.obsm[f'{vkey}_{dataset.basis}'] = embedding
    result.obs[dataset.cluster_key] = labels.iloc[indices]
    params = result.uns.get(f'{vkey}_params', {})
    if 'embeddings' in params:
        params['embeddings'] = [dataset.basis if key == temporary_basis else key for key in params['embeddings']]
    result.uns['benchmark'] = dict(modality=dataset.modality, cluster_key=dataset.cluster_key,
                                   dimred_key=dataset.dimred_key, basis=dataset.basis, velocity_key=vkey)


def run_batch(args):
    if args.threads < 1:
        raise ValueError('--threads must be at least 1')
    os.environ['MPLBACKEND'] = 'Agg'
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    for dataset in load_datasets(args.metadata_file):
        output = args.output_dir / dataset.name / f'{dataset.name}_{METHOD}.h5ad'
        if output.is_file() and not args.overwrite:
            print(f'Skipping {output}', flush=True)
            continue
        print(f'{METHOD} | {dataset.name} | {dataset.modality}', flush=True)
        adata, labels, coordinates, input_genes, projection_key = load_input(dataset)
        result, genes = fit(adata, dataset, projection_key, args)
        finalize_result(result, dataset, labels, coordinates, input_genes, genes, projection_key, VKEY)
        result.uns['benchmark']['seed'] = args.seed
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            temporary = Path(staging) / output.name
            result.write_h5ad(temporary, compression='lzf')
            temporary.replace(output)
        print(f'Saved {output}', flush=True)


METHOD = 'pyro_velocity'
VKEY = 'velocity_pyro'
POSTERIOR_DRAWS = 30
PROJECTION_DRAWS = 4


def fit(adata, dataset, projection_key, args):
    import logging
    from unittest.mock import patch

    import matplotlib.pyplot as plt
    import mlflow
    import numpy as np
    import scvelo as scv
    import torch
    from pyrovelocity.analysis.analyze import compute_mean_vector_field
    from pyrovelocity.tasks.preprocess import preprocess_dataset
    from pyrovelocity.tasks.train import train_model
    from scipy.sparse import issparse

    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but PyTorch cannot see a GPU')
    logging.getLogger('pyrovelocity.utils').setLevel(logging.WARNING)
    simulated = dataset.modality == 'sim'
    basis = projection_key[2:]
    if simulated:
        # The simulator may export log-transformed X. Start preprocessing from counts.
        adata.X = adata.layers['spliced'] + adata.layers['unspliced']
        adata.uns.pop('log1p', None)
    added_umap = 'X_umap' not in adata.obsm
    if added_umap:
        # Pyro-Velocity's preprocessing checks for X_umap regardless of its projection basis.
        adata.obsm['X_umap'] = adata.obsm[projection_key].copy()
    for layer, prefix in (('spliced', 's'), ('unspliced', 'u')):
        counts = adata.layers[layer]
        values = counts.data if issparse(counts) else counts
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.rint(values)).all():
            raise ValueError(f'Pyro-Velocity model1 requires integer-valued non-negative {layer} counts')
        # Compute the same library sizes as copy_raw_counts without densifying raw counts.
        adata.layers[f'raw_{layer}'] = counts
        adata.obs[f'{prefix}_lib_size_raw'] = np.asarray(counts.sum(axis=1)).ravel()

    preprocess = scv.pp.filter_and_normalize
    recover = scv.tl.recover_dynamics
    velocity_graph = scv.tl.velocity_graph

    def filter_counts(data, **kwargs):
        if simulated:
            kwargs.update(ZERO_QC)
        return preprocess(data, **kwargs)

    def recover_dynamics(*pos, **kwargs):
        return recover(*pos, **{**kwargs, 'n_jobs': args.threads, 'show_progress_bar': False})

    def compute_graph(*pos, **kwargs):
        return velocity_graph(*pos, **{**kwargs, 'n_jobs': args.threads, 'show_progress_bar': False})

    workers = {key: '1' for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    with TemporaryDirectory(prefix='pyro-velocity-') as temp:
        work = Path(temp)
        with (patch.dict(os.environ, workers), patch.object(scv.pp, 'filter_and_normalize', filter_counts),
              patch.object(scv.tl, 'recover_dynamics', recover_dynamics),
              patch.object(scv.tl, 'velocity_graph', compute_graph)):
            adata, _, _ = preprocess_dataset(
                data_set_name=dataset.name, adata=adata, data_processed_path=work / 'processed',
                reports_processed_path=work / 'reports',
                n_top_genes=2000,
                min_shared_counts=0 if simulated else 30, count_threshold=0, use_obs_subset=False,
                use_vars_subset=True, n_vars_subset=200, process_cytotrace=False,
                vector_field_basis=basis, cell_state=dataset.cluster_key, random_seed=args.seed,
            )
        plt.close('all')
        training_cells = adata.obs_names.copy()
        training_genes = adata.var_names.copy()
        tracking_uri = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri((work / 'mlruns').as_uri())
        try:
            with mlflow.start_run(run_name=dataset.name):
                adata, _, posterior = train_model(
                    adata=adata, guide_type='auto_t0_constraint', offset=False,
                    use_gpu=args.device, batch_size=args.batch_size, max_epochs=args.epochs,
                    random_seed=args.seed, num_samples=POSTERIOR_DRAWS,
                    loss_plot_path=work / 'loss.png', loss_csv_path=work / 'loss.csv',
                )
        finally:
            mlflow.set_tracking_uri(tracking_uri)
            plt.close('all')
        if not adata.obs_names.equals(training_cells) or not adata.var_names.equals(training_genes):
            raise ValueError('Pyro-Velocity changed the axes used for posterior inference')
        sites = ('cell_time', 'ut', 'st', 'beta', 'gamma')
        if 'u_scale' in posterior:
            sites += ('u_scale',)
        posterior = {key: posterior[key][:PROJECTION_DRAWS].copy() for key in sites}
        with patch.dict(os.environ, workers), patch.object(scv.tl, 'velocity_graph', compute_graph):
            compute_mean_vector_field(posterior, adata, basis=basis, n_jobs=args.threads, random_seed=args.seed)
    adata.obs['pseudotime'] = posterior['cell_time'].mean(axis=0).reshape(adata.n_obs)
    adata.obsm.pop(f'velocity_{basis}', None)  # Internal scVelo QC projection.
    if 'velocity_params' in adata.uns:
        params = adata.uns['velocity_params']
        if 'embeddings' in params:
            params['embeddings'] = [key for key in params['embeddings'] if key != basis]
    if added_umap:
        adata.obsm.pop('X_umap', None)
    return adata, adata.var_names


def main():
    parser = make_parser(42)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=-1, help='Training batch size (-1 uses all cells)')
    args = parser.parse_args()
    if args.epochs < 1 or (args.batch_size != -1 and args.batch_size < 1):
        parser.error('Provide positive epochs and a positive batch size or -1')
    run_batch(args)


if __name__ == '__main__':
    main()
