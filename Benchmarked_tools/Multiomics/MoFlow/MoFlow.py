#!/usr/bin/env python3
"""
MoFlow multi-omic RNA velocity analysis for VelocityBenchmarking.

MoFlow couples the spliced/unspliced RNA kinetics with gene-level chromatin
accessibility in a normalizing flow. The benchmark runs it on one released
multiome dataset and writes the fitted velocity.

Installation:
    conda create -n moflow python=3.7
    pip install MoFlow==0.1.1 importlib-metadata
    (the same-input wrapper needs ``Benchmarked_tools/Multiomics/common.py``)

Usage:
    python MoFlow.py 76_Mm_BrainE18 --data-root /data/simdata --output-root results
    python MoFlow.py 76_Mm_BrainE18 --data-root /data/simdata --check-inputs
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
    paired_hvg,
    prepare_moments,
    prepare_outputs,
    restore_outputs,
    save_result,
)


def fit(rna, atac, output, threads):
    """Fit MoFlow and return the result object, its native velocity key and xkey."""
    import MoFlow as mf

    rna, chromatin = paired_hvg(rna, atac)
    genes = rna.var_names.sort_values()
    rna, chromatin = rna[:, genes].copy(), chromatin[:, genes].copy()
    prepare_moments(rna, n_neighbors=40)
    model = mf.MOFlow(rna, chromatin, save_path=str(output))
    model.velocity(rna, n_jobs=threads, save_path=str(output), file_name="model_velocity.h5ad")
    result = ad.read_h5ad(output / "model_velocity.h5ad")
    return result, "velo_s", "s"


def _execute(args):
    rna, source = prepare_outputs(args)
    atac = load_gene_atac(rna, args.extra_path)
    result, vkey, expression = fit(rna, atac, args.output, args.threads)
    restore_outputs(result, source)
    return save_result(result, vkey, args.output, args.threads, expression)


def run_moflow_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                        output_root=Path("results"), threads=4, check_inputs=False):
    """Fit MoFlow on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run MoFlow on one released multiome dataset.")
    args = example_paths(parser, "moflow", suffix="_atac_preprocessed.h5ad",
                         argv=build_argv(dataset, data_root, output_root, threads, check_inputs))
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__)
    args = example_paths(parser, "moflow", suffix="_atac_preprocessed.h5ad")
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
