#!/usr/bin/env python3
"""
InterVelo multi-omic RNA velocity analysis for VelocityBenchmarking.

InterVelo fits a neural ODE over the spliced, unspliced and chromatin layers.
The benchmark runs it on one released multiome dataset and writes the fitted
velocity.

Installation:
    conda create -n intervelo python=3.11
    pip install anndata==0.12.10 scanpy==1.11.5 scvelo==0.3.4 torch
    git clone https://github.com/yurouwang-rosie/InterVelo.git && git -C InterVelo checkout 305400c
    git -C InterVelo apply <this folder>/../patches/intervelo.patch

Usage:
    python InterVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/InterVelo
    python InterVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/InterVelo --check-inputs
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
    add_source,
    build_argv,
    dense,
    example_parser,
    example_paths,
    load_gene_atac,
    np,
    paired_hvg,
    prepare_moments,
    prepare_outputs,
    read_rna,
    restore_outputs,
    save_result,
)


def fit(rna, atac, output, threads):
    """Fit InterVelo and return the result object, its native velocity key and xkey."""
    import torch
    from InterVelo._utils import autoset_coeff_s, update_dict
    from InterVelo.data import preprocess_data
    from InterVelo.train import Constants, train

    torch.manual_seed(42)
    torch.set_num_threads(1)
    rna, _ = paired_hvg(rna, atac)
    prepare_moments(rna)
    rna = preprocess_data(rna, layers=["Ms", "Mu", "Mc"], filter_on_r2=False)
    data = torch.from_numpy(np.concatenate([dense(rna.layers[key])
                                            for key in ("Ms", "Mu", "Mc")], axis=1))
    configs = update_dict(Constants.default_configs, {
        "name": "InterVelo_R3", "n_gpu": int(torch.cuda.is_available()),
        "loss_pearson": {"coeff_s": autoset_coeff_s(rna)},
        "arch": {"args": {"n_latent": 20, "pred_unspliced": False}},
        "data_loader": {"args": {"batch_size": min(1024, rna.n_obs),
                                 "num_workers": 0, "validation_split": 0.1}},
        "trainer": {"tensorboard": False, "verbosity": 1,
                    "save_dir": str(output / "model"),
                    "velocity_graph_n_jobs": threads,
                    "velocity_graph_backend": "threading"},
    })
    train(rna, data, configs)
    return rna, "velocity", "Ms"


def _execute(args):
    add_source(args.source, "InterVelo")
    rna, source = prepare_outputs(args)
    atac = load_gene_atac(rna, args.extra_path)
    result, vkey, expression = fit(rna, atac, args.output, args.threads)
    restore_outputs(result, source)
    return save_result(result, vkey, args.output, args.threads, expression)


def run_intervelo_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                           output_root=Path("results"), threads=4, check_inputs=False,
                           source=None):
    """Fit InterVelo on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run InterVelo on one released multiome dataset.",
                            source_help="Directory containing the InterVelo package")
    args = example_paths(parser, "intervelo", suffix="_atac_preprocessed.h5ad",
                         argv=build_argv(dataset, data_root, output_root, threads,
                                         check_inputs, source))
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__, source_help="Directory containing the InterVelo package")
    args = example_paths(parser, "intervelo", suffix="_atac_preprocessed.h5ad")
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
