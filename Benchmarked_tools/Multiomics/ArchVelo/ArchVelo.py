#!/usr/bin/env python3
"""
ArchVelo multi-omic RNA velocity analysis for VelocityBenchmarking.

ArchVelo first denoises the chromatin layer with an archetypal analysis pass,
then fits the coupled RNA/chromatin kinetics on the denoised accessibility.
The benchmark runs it on one released multiome dataset.

Installation:
    conda create -n archvelo python=3.11
    pip install anndata==0.9.2 scanpy==1.9.8 scvelo==0.3.2
    git clone https://github.com/pritykinlab/ArchVelo.git && git -C ArchVelo checkout e4eb4f5
    git clone https://github.com/MariaAvdeeva/MultiVelo-for-ArchVelo.git && git -C MultiVelo-for-ArchVelo checkout b55b026

Usage:
    python ArchVelo.py 76_Mm_BrainE18 --data-root /data/simdata --output-root results
    python ArchVelo.py 76_Mm_BrainE18 --data-root /data/simdata --check-inputs
"""

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
MULTIOMICS_DIR = SCRIPT_DIR.parent
if str(MULTIOMICS_DIR) not in sys.path:
    sys.path.append(str(MULTIOMICS_DIR))

from common import (
    DEFAULT_DATA_ROOT,
    EXAMPLE_DATASET,
    ad,
    build_argv,
    dense,
    example_parser,
    example_paths,
    load_gene_atac,
    paired_hvg,
    pd,
    prepare_moments,
    prepare_outputs,
    restore_outputs,
    save_result,
)


def read_archvelo_archetypes(directory, cells):
    scores = pd.read_csv(directory / "cell_on_peaks_10_comps.csv", index_col=0).loc[cells]
    weights = pd.read_csv(directory / "peak_on_peaks_10_comps.csv", index_col=0)
    archetypes = ad.AnnData(scores.to_numpy(), obs=pd.DataFrame(index=scores.index),
                           var=pd.DataFrame(index=scores.columns))
    archetypes.layers["Mc"] = archetypes.X.copy()
    archetypes.layers["spliced"] = archetypes.X.copy()
    return archetypes, weights


def fit(rna, atac, output, threads):
    """Fit ArchVelo and return the result object, its native velocity key and xkey."""
    import ArchVelo as av

    rna, chromatin = paired_hvg(rna, atac)
    prepare_moments(rna, n_neighbors=50)
    intermediates = output / "archetypes"
    intermediates.mkdir(exist_ok=True)
    model_dir = output / "model"
    model_dir.mkdir(exist_ok=True)
    checkpoint = model_dir / "multivelo_result_denoised_chrom.h5ad"
    if not checkpoint.is_file():
        chromatin.X = dense(chromatin.X)
        chromatin.layers["pearson"] = chromatin.X.copy()
        av.apply_AA_no_test(chromatin, k=10, outdir=str(intermediates) + "/")
    archetypes, weights = read_archvelo_archetypes(intermediates, rna.obs_names)
    if checkpoint.is_file():
        prior = ad.read_h5ad(checkpoint)
        if not prior.obs_names.equals(rna.obs_names) or not prior.var_names.isin(rna.var_names).all():
            raise ValueError("ArchVelo first-stage checkpoint does not match the RNA axes")
        print("Reusing ArchVelo denoised chromatin checkpoint:", checkpoint, flush=True)
        result = av.apply_ArchVelo(rna, prior, archetypes, weights,
                                  str(model_dir) + "/", n_jobs=threads)
    else:
        result = av.apply_ArchVelo_full(rna, chromatin, archetypes, weights,
                                       str(model_dir) + "/", n_jobs=threads,
                                       n_neighbors=50, n_pcs=30)
    return result, "velo_s", "Ms"


def _execute(args):
    rna, source = prepare_outputs(args)
    atac = load_gene_atac(rna, args.extra_path)
    result, vkey, expression = fit(rna, atac, args.output, args.threads)
    restore_outputs(result, source)
    return save_result(result, vkey, args.output, args.threads, expression)


def run_archvelo_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                          output_root=Path("results"), threads=4, check_inputs=False):
    """Fit ArchVelo on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run ArchVelo on one released multiome dataset.")
    args = example_paths(parser, "archvelo", suffix="_atac_preprocessed.h5ad",
                         argv=build_argv(dataset, data_root, output_root, threads, check_inputs))
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__)
    args = example_paths(parser, "archvelo", suffix="_atac_preprocessed.h5ad")
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
