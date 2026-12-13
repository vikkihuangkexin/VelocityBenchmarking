#!/usr/bin/env python3
"""Fit the annotated LatentVelo model to a CSV of RNA velocity datasets."""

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


METHOD = 'LatentVelo'
VKEY = 'spliced_velocity'


def fit(adata, dataset, projection_key, args):
    import random
    from contextlib import ExitStack
    from unittest.mock import patch

    import latentvelo as ltv
    import numpy as np
    import scanpy as sc
    import scvelo as scv
    import torch
    from scipy.sparse import csr_matrix

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    sc.settings.n_jobs = args.threads
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but PyTorch cannot see a GPU')

    simulated = dataset.modality == 'sim'
    scv.pp.filter_genes(adata, **(ZERO_QC if simulated else {'min_shared_counts': 20}))
    cluster = '_benchmark_cluster'
    while cluster in adata.obs:
        cluster += '_'
    adata.obs[cluster] = 'sim' if simulated else adata.obs[dataset.cluster_key].values
    if adata.obs[cluster].isna().any():
        raise ValueError('LatentVelo requires non-missing model labels')

    # Match anvi_clean_recipe's independent library normalization, retaining CSR
    # for subsequent gene slicing and avoiding division by zero in empty rows.
    for layer in ('spliced', 'unspliced'):
        counts = csr_matrix(adata.layers[layer])
        sizes = np.asarray(counts.sum(axis=1)).ravel()
        median = np.median(sizes)
        if median <= 0:
            raise ValueError(f'LatentVelo requires a positive median {layer} library size')
        factors = np.divide(median, sizes, out=np.ones_like(sizes, dtype=float), where=sizes > 0)
        adata.layers[layer] = counts.multiply(factors[:, None]).tocsr()
        adata.obs[f'{layer}_size_factor'] = sizes

    # Adapt the pinned upstream API at call time. Keep the installed package untouched.
    encoder = ltv.utils.OneHotEncoder
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
    load_checkpoint = torch.load

    def compatible_encoder(*pos, sparse=None, **kwargs):
        if sparse is not None:
            kwargs['sparse_output'] = sparse
        return encoder(*pos, **kwargs)

    def compatible_scheduler(*pos, **kwargs):
        kwargs.pop('verbose', None)
        return scheduler(*pos, **kwargs)

    def cpu_checkpoint(*pos, **kwargs):
        kwargs['map_location'] = 'cpu'
        return load_checkpoint(*pos, **kwargs)

    with ExitStack() as compatibility:
        compatibility.enter_context(patch.object(ltv.utils, 'OneHotEncoder', compatible_encoder))
        compatibility.enter_context(patch.object(torch.optim.lr_scheduler, 'ReduceLROnPlateau', compatible_scheduler))
        if device.type == 'cpu':
            # The pinned AnnotVAE workflow uses explicit .cuda() calls without CPU alternatives.
            compatibility.enter_context(patch.object(torch.Tensor, 'cuda', lambda tensor, *a, **kw: tensor))
            compatibility.enter_context(patch.object(torch.nn.Module, 'cuda', lambda module, *a, **kw: module))
            compatibility.enter_context(patch.object(torch, 'load', cpu_checkpoint))
        prepared = ltv.utils.anvi_clean_recipe(
            adata, normalize_library=False, n_top_genes=2000,
            celltype_key=cluster, umap=False,
        )
        genes = prepared.var_names.copy()
        model = ltv.models.AnnotVAE(observed=prepared.n_vars, celltypes=prepared.obsm['celltype'].shape[1]).to(device)
        previous = Path.cwd()
        with TemporaryDirectory(prefix='latentvelo-') as work:
            try:
                os.chdir(work)
                ltv.train_anvi(model, prepared, batch_size=args.batch_size, epochs=args.epochs,
                               name='parameters', grad_clip=100, random_seed=args.seed)
            finally:
                os.chdir(previous)
        latent = ltv.output_results(model, prepared, embedding=projection_key[2:])
    latent.obs.drop(columns=cluster, inplace=True)
    latent.uns['modeled_gene_names'] = genes.to_numpy(dtype=str)
    scv.tl.velocity_graph(latent, xkey='spliced', vkey=VKEY, n_jobs=args.threads,
                          backend='threading', show_progress_bar=False)
    scv.tl.velocity_embedding(latent, basis=projection_key[2:], vkey=VKEY)
    latent.obs['pseudotime'] = latent.obs['latent_time']
    return latent, genes


def main():
    parser = make_parser(521)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=1000)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error('--epochs and --batch-size must be positive')
    run_batch(args)


if __name__ == '__main__':
    main()
