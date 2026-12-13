#!/usr/bin/env python3
"""
MultiVeloVAE multi-omic RNA velocity analysis for VelocityBenchmarking.

MultiVeloVAE fits a variational autoencoder over the spliced, unspliced and
chromatin layers. The benchmark runs it on one released multiome dataset and
writes the fitted velocity.

Installation:
    conda create -n MultiVeloVAE python=3.11
    pip install anndata==0.12.19 scanpy==1.11.5 scvelo==0.3.4
    pip install MultiVeloVAE==0.1.0

Usage:
    python MultiVeloVAE.py 76_Mm_BrainE18 --data-root /data/simdata --output-root results
    python MultiVeloVAE.py 76_Mm_BrainE18 --data-root /data/simdata --check-inputs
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
    example_parser,
    example_paths,
    load_gene_atac,
    np,
    paired_hvg,
    prepare_moments,
    prepare_outputs,
    restore_outputs,
    save_result,
)


def fit(rna, atac, output, figures, threads):
    """Fit MultiVeloVAE and return the result object, its native velocity key and xkey."""
    import multivelovae as vv
    import torch

    figures.mkdir(exist_ok=True)
    checkpoint = output / "model_velocity.h5ad"
    if checkpoint.is_file():
        stored = ad.read_h5ad(checkpoint)
        if not stored.obs_names.equals(rna.obs_names) or "vae_velocity" not in stored.layers:
            raise ValueError("MultiVeloVAE checkpoint does not match the input RNA")
        print("Using existing MultiVeloVAE fit:", checkpoint, flush=True)
        return stored, "vae_velocity", "Ms"
    torch.manual_seed(2022)
    np.random.seed(2022)
    rna, chromatin = paired_hvg(rna, atac)
    prepare_moments(rna)
    model = vv.VAEChrom(rna, chromatin, device="cuda:0" if torch.cuda.is_available() else "cpu",
                        plot_init=False, gene_plot=[], cluster_key="cell_type",
                        figure_path=str(figures), embed="umap")
    model.train(plot=False, gene_plot=[], figure_path=str(figures), embed="umap")
    model.save_model(str(output / "model"))
    model.save_anndata(str(output), file_name="model_velocity.h5ad")
    return ad.read_h5ad(output / "model_velocity.h5ad"), "vae_velocity", "Ms"


def _execute(args):
    rna, source = prepare_outputs(args)
    atac = load_gene_atac(rna, args.extra_path)
    result, vkey, expression = fit(rna, atac, args.output, args.output / "model_diagnostics",
                                   args.threads)
    restore_outputs(result, source)
    return save_result(result, vkey, args.output, args.threads, expression)


def run_multivelovae_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                              output_root=Path("results"), threads=4, check_inputs=False):
    """Fit MultiVeloVAE on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run MultiVeloVAE on one released multiome dataset.")
    args = example_paths(parser, "multivelovae", suffix="_atac_preprocessed.h5ad",
                         argv=build_argv(dataset, data_root, output_root, threads, check_inputs))
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__)
    args = example_paths(parser, "multivelovae", suffix="_atac_preprocessed.h5ad")
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
