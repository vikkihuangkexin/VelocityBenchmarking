#!/usr/bin/env python3
"""
CRAK-Velo multi-omic RNA velocity analysis for VelocityBenchmarking.

CRAK-Velo couples the RNA kinetics with peak-level cisTopic factors through
peak-to-gene links. The benchmark supplies the cisTopic factors produced by
``ATAC_preprocessing/`` and the method's own configuration file.

Installation:
    conda create -n crakvelo python=3.8
    pip install anndata==0.8.0 scanpy==1.8.2 scvelo==0.2.5 tensorflow==2.13.1
    git clone https://github.com/StatBiomed/CRAK-Velo.git && git -C CRAK-Velo checkout 938ba27
    git -C CRAK-Velo apply <this folder>/../patches/crakvelo.patch
    apt-get install bedtools

Usage:
    python CRAK-Velo.py 76_Mm_BrainE18 --data-root /data/simdata \\
        --source /opt/CRAK-Velo/crak-velo
    python CRAK-Velo.py 76_Mm_BrainE18 --data-root /data/simdata \\
        --source /opt/CRAK-Velo/crak-velo --check-inputs
"""

import json
import logging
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
    h5py,
    np,
    pd,
    prepare_moments,
    read_elem,
    read_rna,
    save_result,
    select_hvg,
)


CONFIG_PATH = Path(__file__).resolve().with_name("crakvelo.json")


def annotate_gene_coordinates(rna, data_dir):
    coordinate_columns = {"chrom": "Chromosome", "chromStart": "Start", "chromEnd": "End"}
    reference = None
    if data_dir.name == "78_Hs_Brain" and not all(
        target in rna.var or source in rna.var for target, source in coordinate_columns.items()
    ):
        # The project hg38 reference in 75 covers the same gene symbols as 78.
        reference = data_dir.parent / "75_Hs_Blood" / "75_Hs_Blood_rna.h5ad"
        with h5py.File(reference, "r") as handle:
            columns = ["gene_symbol", *coordinate_columns.values()]
            annotation = read_elem(handle["var"])[columns].dropna().drop_duplicates()
        annotation = annotation.set_index("gene_symbol")
        annotation = annotation.loc[~annotation.index.duplicated(keep=False)]
        matched = annotation.reindex(rna.var["gene_symbol"])
        for source in coordinate_columns.values():
            rna.var[source] = matched[source].to_numpy()
    for target, source in coordinate_columns.items():
        if target not in rna.var:
            rna.var[target] = rna.var[source]
    return reference


def normalize_coordinates(frame):
    chrom = frame["chrom"]
    labels = chrom.astype(str).str.replace(r"^(?!chr)", "chr", regex=True)
    frame["chrom"] = pd.Categorical(labels.where(chrom.notna())) if chrom.hasnans else labels
    for key in ("chromStart", "chromEnd"):
        positions = pd.to_numeric(frame[key], errors="raise")
        frame[key] = positions if positions.hasnans else positions.astype(np.int64)


def fit(args):
    """Fit CRAK-Velo and return the result object, its native velocity key and xkey."""
    source = args.source.resolve()
    if not (source / "model").is_dir():
        raise ValueError(f"Expected model/ under {source}")
    add_source(source, "model")
    from model import genes_regions_interesctions, init_config
    from utils import set_seed
    from velocity import Velocity

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logger = logging.getLogger("CRAK-Velo")
    rna = read_rna(args.rna_path)
    peaks = align_cells(ad.read_h5ad(args.extra_path), rna.obs_names, args.extra_path)
    settings = json.loads(CONFIG_PATH.read_text())
    settings.update(
        logger_config_path=str(source / "config/config_logger.json"),
        adata_path=str(args.rna_path),
        adata_atac_path=str(args.extra_path),
        save_dir=str(args.output),
    )
    settings["base_trainer"]["save_dir"] = str(args.output)
    set_seed(settings["system"]["seed"])
    config = init_config(settings)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    os.chdir(args.output)
    hvg = select_hvg(rna)
    rna = rna[:, rna.var_names.isin(hvg)].copy()
    prepare_moments(rna)
    reference = annotate_gene_coordinates(rna, args.data_dir)
    for frame in (rna.var, peaks.var):
        normalize_coordinates(frame)
    annotated = int(rna.var[["chrom", "chromStart", "chromEnd"]].notna().all(axis=1).sum())
    if reference is not None:
        rna.var["Chromosome"] = pd.Categorical(rna.var["Chromosome"])
        print(f"hg38 gene coordinates from {reference}: {annotated}/{rna.n_vars} HVGs", flush=True)
    intersections = genes_regions_interesctions(rna, peaks, config)
    if intersections.empty:
        raise ValueError("No peak/gene coordinate intersections")
    pairs = intersections[["region_number", "gene_number"]].drop_duplicates()
    keep = pairs.groupby("region_number").size()
    regions = np.asarray(keep.index[keep == config["preprocessing"]["reg_threshold"]], dtype=int)
    if not len(regions):
        raise ValueError("No gene/peak pairs passed CRAK-Velo filtering")
    pairs = pairs[pairs["region_number"].isin(regions)]
    links = np.zeros((len(regions), rna.n_vars), dtype=np.int8)
    links[np.searchsorted(regions, pairs["region_number"]), pairs["gene_number"]] = 1
    peaks = peaks[:, regions].copy()
    peaks.obsm["cisTopic"] = peaks.obsm["cell_topic"] @ peaks.varm["peak_topic"].T
    print("Retained peak-gene links:", links.shape, flush=True)
    model = Velocity(rna, peaks, links, logger, config=config)
    model.get_velo_genes()
    result = model.fit_velo_genes()
    result.uns["benchmark_cistopic"] = args.extra_path.name
    if reference is not None:
        result.uns["benchmark_gene_coordinate_source"] = str(reference)
        result.uns["benchmark_genes_with_coordinates"] = annotated
    result.uns["basis"] = "umap"
    np.savez_compressed(args.output / "peak_gene_links.npz", links=links,
                        peaks=np.asarray(peaks.var_names, dtype=str),
                        genes=np.asarray(rna.var_names, dtype=str))
    return save_result(result, "velocity", args.output, args.threads, "Ms")


def run_crakvelo_analysis(dataset=EXAMPLE_DATASET, data_root=DEFAULT_DATA_ROOT,
                          output_root=Path("results"), threads=4, check_inputs=False,
                          source=None):
    """Fit CRAK-Velo on one released multiome dataset; returns ``velocity.h5ad``."""
    parser = example_parser("Run CRAK-Velo using RNA and peak-level cisTopic factors.",
                            source_help="Path to CRAK-Velo's crak-velo directory")
    args = example_paths(parser, "crakvelo", extra_file="cistopic.h5ad",
                         extra_fields=("obsm/cell_topic", "varm/peak_topic",
                                       "var/chrom", "var/chromStart", "var/chromEnd"),
                         argv=build_argv(dataset, data_root, output_root, threads,
                                         check_inputs, source))
    if args is None:
        return None
    if args.source is None:
        raise ValueError("set source to the CRAK-Velo checkout's crak-velo subdirectory")
    return fit(args)


def main():
    parser = example_parser(__doc__, source_help="Path to CRAK-Velo's crak-velo directory")
    args = example_paths(parser, "crakvelo", extra_file="cistopic.h5ad",
                         extra_fields=("obsm/cell_topic", "varm/peak_topic",
                                       "var/chrom", "var/chromStart", "var/chromEnd"))
    if args is None:
        return
    if args.source is None:
        parser.error("set --source to the CRAK-Velo checkout's crak-velo subdirectory")
    fit(args)


if __name__ == "__main__":
    main()
