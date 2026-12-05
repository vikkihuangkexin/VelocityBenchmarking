#!/usr/bin/env python3
"""Fit scRNAKinetics to a CSV of RNA velocity datasets."""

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


METHOD = 'scRNAKinetics'
VKEY = 'spliced_velocity'
PT_KEY = 'ct_pseudotime'
N_NEIGHBORS = 30


def cytotrace(adata, qc):
    import numpy as np
    import scvelo as scv
    from cellrank.kernels import CytoTRACEKernel
    from scipy.sparse import csr_matrix
    from scvelo.preprocessing.neighbors import get_connectivities

    scv.pp.filter_and_normalize(adata, n_top_genes=None, **qc)
    scv.pp.neighbors(adata, n_neighbors=N_NEIGHBORS)
    # CytoTRACE only needs Ms. Keep the all-gene scVelo moment sparse.
    weights = get_connectivities(adata, 'connectivities', n_neighbors=N_NEIGHBORS)
    adata.layers['Ms'] = (weights @ csr_matrix(adata.layers['spliced'])).astype(np.float32)
    counts = csr_matrix(adata.X)
    variable = (counts.max(axis=0) != counts.min(axis=0)).toarray().ravel()
    if not variable.any():
        raise ValueError('CytoTRACE needs variable expression')
    # Constant genes have an undefined correlation. Omit them only from the prior.
    if not variable.all():
        adata = adata[:, variable].copy()
    CytoTRACEKernel(adata).compute_cytotrace(n_genes=min(200, adata.n_vars))
    return adata.obs[[PT_KEY, 'ct_score', 'ct_num_exp_genes']].copy()


def fit(adata, dataset, projection_key, args):
    import jax
    import numpy as np
    import scanpy as sc
    import scvelo as scv
    from rnakinetics import kinetics_inference

    np.random.seed(args.seed)
    sc.settings.n_jobs = args.threads
    print(f'JAX backend: {jax.default_backend()}', flush=True)
    simulated = dataset.modality == 'sim'
    prior = cytotrace(adata.copy(), ZERO_QC if simulated else {})
    if not np.isfinite(prior[PT_KEY]).all():
        raise ValueError('CytoTRACE returned non-finite pseudotime')
    adata.obs[prior.columns] = prior
    qc = ZERO_QC if simulated else {'min_shared_counts': 20}
    scv.pp.filter_and_normalize(adata, n_top_genes=2000, **qc)
    scv.pp.moments(adata, n_neighbors=N_NEIGHBORS)

    group_key = dataset.cluster_key
    if simulated:
        group_key = '_benchmark_group'
        while group_key in adata.obs:
            group_key += '_'
        adata.obs[group_key] = 'sim'
    groups = adata.obs[group_key]
    group_times = adata.obs.groupby(group_key, observed=True)[PT_KEY].nunique()
    if groups.isna().any() or (group_times < 2).any():
        raise ValueError('Each kinetic group needs non-missing labels and at least two distinct prior times')
    jobs = min(args.threads, len(group_times)) if args.device == 'cpu' else 1
    fitted = kinetics_inference(adata, mode='coarse-grained', pt_key=PT_KEY, group_key=group_key,
                                num_iter=args.iterations, n_jobs=jobs, optimizer='jax')
    if not fitted.var_names.equals(adata.var_names) or not fitted.obs_names.is_unique:
        raise ValueError('The kinetic fit changed the modeled gene axis or duplicated cells')
    positions = fitted.obs_names.get_indexer(adata.obs_names)
    if len(fitted.obs_names) != adata.n_obs or (positions < 0).any():
        raise ValueError('The kinetic fit changed the cell set')
    # Upstream concatenates sorted groups, then attaches the original graph.
    # Copy the fitted rows back by name before using the original graph.
    for key in ('alpha', 'beta', 'gamma', 'unspliced_velocity', VKEY):
        adata.layers[key] = fitted.layers.pop(key)[positions]
    del fitted
    if simulated:
        adata.obs.drop(columns=group_key, inplace=True)
    adata.obs['pseudotime'] = adata.obs[PT_KEY]
    scv.tl.velocity_graph(adata, vkey=VKEY, n_jobs=args.threads, show_progress_bar=False)
    scv.tl.velocity_embedding(adata, basis=projection_key[2:], vkey=VKEY)
    return adata, adata.var_names


def main():
    parser = make_parser(42)
    parser.add_argument('--iterations', type=int, default=2000)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('--iterations must be positive')
    os.environ['JAX_PLATFORMS'] = 'cpu' if args.device == 'cpu' else 'cuda,cpu'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    run_batch(args)


if __name__ == '__main__':
    main()
