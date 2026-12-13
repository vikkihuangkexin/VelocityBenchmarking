#!/usr/bin/env python3
"""
DynaVelo multi-omic RNA velocity analysis for VelocityBenchmarking.

DynaVelo fits a coupled RNA/TF-accessibility model. The benchmark supplies scVelo
dynamics for the RNA side and the TF-level chromVAR matrix produced by
``ATAC_preprocessing/`` for the accessibility side.

Installation:
    conda create -n dynavelo python=3.9
    pip install anndata==0.10.2 scanpy==1.9.5 scvelo==0.2.4 torch
    git clone https://github.com/karbalayghareh/DynaVelo.git && git -C DynaVelo checkout 0503dc0
    git -C DynaVelo apply <this folder>/../../ATAC_preprocessing/patches/dynavelo.patch
    (the patch files are kept under ``Benchmarked_tools/Multiomics/patches/``)

Usage:
    python DynaVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/DynaVelo
    python DynaVelo.py 76_Mm_BrainE18 --data-root /data/simdata --source /opt/DynaVelo \\
        --genes-of-interest genes.txt
"""

import fcntl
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
    EXAMPLE_DATASET,
    ad,
    add_source,
    align_cells,
    build_argv,
    example_parser,
    example_paths,
    np,
    prepare_moments,
    read_rna,
    save_result,
    scv,
    select_hvg,
)


def write_checkpoint(rna, path):
    temporary = path.with_suffix(".tmp.h5ad")
    try:
        rna.write_h5ad(temporary, compression="lzf")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_scvelo(rna_path, output, threads):
    checkpoint = output / "rna_scvelo.h5ad"
    fit_checkpoint = output / "rna_scvelo_fit.h5ad"
    if checkpoint.is_file():
        return ad.read_h5ad(checkpoint)
    if fit_checkpoint.is_file():
        rna = ad.read_h5ad(fit_checkpoint)
        print("Using saved scVelo dynamics:", fit_checkpoint, flush=True)
    else:
        rna = read_rna(rna_path)
        rna.obs["celltype"] = rna.obs["cell_type"].copy()
        hvg = select_hvg(rna)
        rna.var["benchmark_hvg"] = rna.var_names.isin(hvg)
        prepare_moments(rna)
        scv.tl.recover_dynamics(rna, var_names="all", n_jobs=threads)
        write_checkpoint(rna, fit_checkpoint)
        print("Saved scVelo dynamics:", fit_checkpoint, flush=True)
    scv.tl.velocity(rna, mode="dynamical", use_highly_variable=False)
    scv.tl.velocity_graph(rna, n_jobs=threads)
    scv.tl.latent_time(rna)
    write_checkpoint(rna, checkpoint)
    fit_checkpoint.unlink(missing_ok=True)
    return rna


def fit(args):
    """Fit DynaVelo; the result keeps the released labels and UMAP from scVelo."""
    import torch
    from dynavelo.models import DynaVelo, MultiomeDataset
    from torch.utils.data import DataLoader

    rna = prepare_scvelo(args.rna_path, args.output, args.threads)
    motifs = align_cells(ad.read_h5ad(args.extra_path), rna.obs_names, args.extra_path)
    motif_names = motifs.var["TF"].astype(str).to_numpy()
    print("ChromVAR source:", args.extra_path, motifs.shape, flush=True)
    motifs.obs = rna.obs.copy()
    rna.obs["celltype"] = rna.obs["cell_type"].copy()
    motifs.obs["celltype"] = motifs.obs["cell_type"].copy()
    if not np.isfinite(motifs.X).all():
        raise ValueError("ChromVAR deviation matrix has nonfinite entries")

    hvg = rna.var["benchmark_hvg"].to_numpy()
    velocity_genes = rna.var_names[rna.var["velocity_genes"].fillna(False)]
    tfs = {name.upper() for name in motifs.uns.get("tf_catalog", motif_names)}
    symbols = rna.var.get("gene_symbol", rna.var_names.to_series()).astype(str).str.upper()
    expressed_tfs = rna.var_names[symbols.isin(tfs)]
    genes_of_interest = args.genes_of_interest.read_text().splitlines() if args.genes_of_interest else []
    targets = rna.var_names.isin(genes_of_interest) | symbols.isin(
        [name.upper() for name in genes_of_interest])
    rna.var["benchmark_expressed_tf"] = rna.var_names.isin(expressed_tfs)
    rna.var["benchmark_interest_gene"] = targets
    keep = hvg | rna.var_names.isin(velocity_genes) | rna.var_names.isin(expressed_tfs) | targets
    rna = rna[:, keep].copy()
    print("DynaVelo model genes:", rna.n_vars, "scVelo genes:", len(velocity_genes),
          "expressed TFs:", len(expressed_tfs), "specified genes of interest:", int(targets.sum()), flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    indices = rng.permutation(rna.n_obs)
    n_test = max(1, int(0.1 * rna.n_obs))
    train_idx, test_idx = indices[n_test:], indices[:n_test]
    train = DataLoader(MultiomeDataset(rna[train_idx], motifs[train_idx]),
                       batch_size=128, shuffle=True, drop_last=True)
    test = DataLoader(MultiomeDataset(rna[test_idx], motifs[test_idx]), batch_size=128)
    all_cells = DataLoader(MultiomeDataset(rna, motifs), batch_size=128)
    model = DynaVelo(rna.n_vars, motifs.n_vars, device=device,
                     dataset_name="R3", sample_name=args.dataset).to(device)
    model.ckpt_path = str(args.output / "model.pth")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.fit(train, test, optimizer, max_epoch=200)
    model.load(optimizer)
    model.mode = "evaluation-sample"
    result, motif_result = model.evaluate(rna, motifs, all_cells, n_samples=20)
    result.uns["benchmark_chromvar"] = args.extra_path.name
    motif_result.write_h5ad(args.output / "motif_velocity.h5ad", compression="lzf")
    return save_result(result, "vx_pred_mean", args.output, args.threads, "x_pred_mean")


def _execute(args):
    add_source(args.source, "dynavelo")
    if args.genes_of_interest:
        args.genes_of_interest = args.genes_of_interest.resolve()
    with (args.output / ".fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Upstream DynaVelo writes to ../log and ../checkpoints.
        (args.output / "log").mkdir(exist_ok=True)
        work_dir = args.output / "work"
        work_dir.mkdir(exist_ok=True)
        os.chdir(work_dir)
        return fit(args)


def run_dynavelo_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                          output_root=Path("results"), threads=4, check_inputs=False,
                          source=None, genes_of_interest=None):
    """Fit DynaVelo on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run DynaVelo on one released multiome dataset.",
                            source_help="DynaVelo checkout containing dynavelo/")
    parser.add_argument("--genes-of-interest", type=Path,
                        help="Optional text file with one gene symbol or identifier per line")
    argv = build_argv(dataset, data_root, output_root, threads, check_inputs, source)
    if genes_of_interest is not None:
        argv += ["--genes-of-interest", str(genes_of_interest)]
    args = example_paths(parser, "dynavelo", extra_file="chromvar_dynavelo.h5ad",
                         extra_fields=("var/TF",), argv=argv)
    return None if args is None else _execute(args)


def main():
    parser = example_parser(__doc__, source_help="DynaVelo checkout containing dynavelo/")
    parser.add_argument("--genes-of-interest", type=Path,
                        help="Optional text file with one gene symbol or identifier per line")
    args = example_paths(parser, "dynavelo", extra_file="chromvar_dynavelo.h5ad",
                         extra_fields=("var/TF",))
    if args is not None:
        _execute(args)


if __name__ == "__main__":
    main()
