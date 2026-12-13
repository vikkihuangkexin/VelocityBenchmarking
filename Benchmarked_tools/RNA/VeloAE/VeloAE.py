#!/usr/bin/env python3
"""Fit VeloAE to a CSV of RNA velocity datasets."""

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


METHOD = 'veloae'
VKEY = 'velocity'


def fit(adata, dataset, projection_key, args):
    import random
    from unittest.mock import patch

    import numpy as np
    import scanpy as sc
    import scvelo as scv
    import torch
    from matplotlib import pyplot as plt
    from scanpy.neighbors._common import _get_indices_distances_from_sparse_matrix
    from scipy.sparse import issparse
    from sklearn.decomposition import PCA
    from veloproj import estimate_ld_velocity, fit_model, get_parser, init_adata, init_model, new_adata
    from veloproj import util

    settings = get_parser().parse_args([])
    settings.seed = args.seed
    settings.n_epochs = args.epochs
    settings.nb_g_src = 'X'
    settings.gumbsoft_tau = 5.0
    settings.fit_offset_pred = True
    settings.vis_key = projection_key
    settings.vis_type_col = dataset.cluster_key
    settings.scv_n_jobs = args.threads

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but PyTorch cannot see a GPU')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    sc.settings.n_jobs = args.threads

    simulated = dataset.modality == 'sim'
    if simulated:
        adata.X = adata.layers['spliced'] + adata.layers['unspliced']
        adata.uns.pop('log1p', None)
    preprocess = scv.pp.filter_and_normalize
    construct_graph = util.construct_nb_graph_for_tgt

    def filter_counts(data, **kwargs):
        if simulated:
            kwargs.update(ZERO_QC)
        return preprocess(data, **kwargs)

    class BoundedPCA(PCA):
        def fit_transform(self, X, y=None):
            self.n_components = min(self.n_components, *X.shape)
            return super().fit_transform(X, y)

    def graph_with_indices(*pos, **kwargs):
        result = construct_graph(*pos, **kwargs)
        neighbors = result.uns['neighbors']
        if 'indices' not in neighbors:
            # Scanpy 1.10 keeps kNN indices in its sparse distance graph.
            neighbors['indices'], _ = _get_indices_distances_from_sparse_matrix(
                result.obsp[neighbors['distances_key']], neighbors['params']['n_neighbors'],
            )
        return result

    with patch.object(scv.pp, 'filter_and_normalize', filter_counts):
        adata = init_adata(settings, adata=adata)
    genes = adata.var_names.copy()
    with patch.object(util, 'construct_nb_graph_for_tgt', graph_with_indices), patch.object(util, 'PCA', BoundedPCA):
        model = init_model(adata, settings, device)
    s_input = torch.as_tensor(adata.layers['Ms'], dtype=torch.float32, device=device)
    u_input = torch.as_tensor(adata.layers['Mu'], dtype=torch.float32, device=device)
    initial_velocity = torch.as_tensor(adata.layers['stc_velocity'], dtype=torch.float32, device=device)
    with TemporaryDirectory(prefix='veloae-') as work:
        settings.output = work
        settings.model_name = str(Path(work) / 'model.cpt')
        model = fit_model(settings, adata, model, [s_input, u_input], initial_velocity,
                          [0, 1], device, is_half=settings.is_half)
        plt.close('all')
    model.eval()
    with torch.no_grad():
        expression = adata.X.toarray() if issparse(adata.X) else adata.X
        x = model.encoder(torch.as_tensor(expression, dtype=torch.float32, device=device))
        s = model.encoder(s_input)
        u = model.encoder(u_input)
        v = estimate_ld_velocity(s, u, device=device, perc=[5, 95], norm=settings.use_norm,
                                 fit_offset=settings.fit_offset_pred, use_offset=settings.use_offset_pred)
    with patch.object(util, 'PCA', BoundedPCA):
        result = new_adata(adata, x.cpu().numpy(), s.cpu().numpy(), u.cpu().numpy(), v.cpu().numpy(),
                           new_v_key=VKEY, X_emb_key=projection_key, g_basis=settings.ld_nb_g_src,
                           n_nb_newadata=settings.n_nb_newadata)
    result.uns['modeled_gene_names'] = genes.to_numpy(dtype=str)
    scv.tl.velocity_graph(result, vkey=VKEY, n_jobs=args.threads,
                          backend='threading', show_progress_bar=False)
    scv.tl.velocity_embedding(result, vkey=VKEY, basis=projection_key[2:])
    scv.tl.velocity_pseudotime(result, vkey=VKEY)
    result.obs['pseudotime'] = result.obs['velocity_pseudotime']
    return result, genes


def main():
    parser = make_parser(42)
    parser.add_argument('--epochs', type=int, default=10000, help='Training epochs (benchmark default: 10000)')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    run_batch(args)


if __name__ == '__main__':
    main()
