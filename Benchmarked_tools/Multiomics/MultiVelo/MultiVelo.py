#!/usr/bin/env python3
"""
MultiVelo multi-omic RNA velocity analysis for VelocityBenchmarking.

MultiVelo fits the coupled RNA/chromatin switch model with a shared latent time.
The benchmark starts from the prepared gene-level chromatin matrix and uses the
upstream dynamics fitter.

Installation:
    conda create -n multivelo_handover python=3.9
    pip install anndata==0.8.0 scanpy==1.9.8 scvelo==0.2.5
    pip install MultiVelo==0.1.5

Usage:
    python MultiVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/multivelo
    python MultiVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/multivelo --check-inputs
"""

import os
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
    add_source,
    EXAMPLE_DATASET,
    build_argv,
    example_parser,
    example_paths,
    load_gene_atac,
    paired_hvg,
    prepare_moments,
    prepare_outputs,
    restore_outputs,
    save_result,
)


def fit(rna, atac, threads):
    """Fit MultiVelo and return the result object, its native velocity key and xkey."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_hex
    import multivelo as mv

    rna, chromatin = paired_hvg(rna, atac)
    prepare_moments(rna)
    colors = plt.get_cmap("tab20").colors
    rna.uns["cell_type_colors"] = [to_hex(colors[i % len(colors)])
                                   for i in range(len(rna.obs["cell_type"].cat.categories))]
    result = mv.recover_dynamics_chrom(
        rna, chromatin, max_iter=5, init_mode="invert", parallel=True, n_jobs=threads,
        n_anchors=500, extra_color_key="cell_type",
    )
    return result, "velo_s", "Ms"


def _execute(args):
    add_source(args.source, "multivelo")
    os.chdir(args.output)
    rna, source = prepare_outputs(args)
    atac = load_gene_atac(rna, args.extra_path)
    result, vkey, expression = fit(rna, atac, args.threads)
    restore_outputs(result, source)
    return save_result(result, vkey, args.output, args.threads, expression)


def run_multivelo_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                           output_root=Path("results"), threads=4, check_inputs=False,
                           source=None):
    """Fit MultiVelo on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run MultiVelo on one released multiome dataset.",
                            source_help="Directory containing the MultiVelo package")
    args = example_paths(parser, "multivelo", suffix="_atac_preprocessed.h5ad",
                         argv=build_argv(dataset, data_root, output_root, threads,
                                         check_inputs, source))
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__, source_help="Directory containing the MultiVelo package")
    args = example_paths(parser, "multivelo", suffix="_atac_preprocessed.h5ad")
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
