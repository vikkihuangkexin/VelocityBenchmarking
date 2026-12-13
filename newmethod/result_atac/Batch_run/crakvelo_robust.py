#!/usr/bin/env python3
"""
Multi-run CRAK-Velo analysis script for multi-omic RNA velocity prediction.

Requirements:
- The CRAK-Velo checkout must be available (see Benchmarked_tools/Multiomics/CRAK-Velo/README.md)
- Set CRAKVELO_SOURCE to the checkout's crak-velo subdirectory
- Each dataset folder under INPUT_DIR supplies the RNA object and cistopic.h5ad
- Results are written to OUTPUT_DIR/<dataset>_r<run>/

Configuration:
- Set INPUT_DIR, OUTPUT_DIR and CRAKVELO_SOURCE via environment variables
"""

import datetime
import gc
import logging
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np

# The multi-omic wrappers live in the sibling Benchmarked_tools directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
MULTIOMICS_DIR = os.path.join(REPO_ROOT, "Benchmarked_tools", "Multiomics")
if MULTIOMICS_DIR not in sys.path:
    sys.path.insert(0, MULTIOMICS_DIR)

import common
import importlib.util

# The wrapper file name contains a hyphen, so it is loaded by path.
_SPEC = importlib.util.spec_from_file_location(
    "CRAK_Velo_wrapper", os.path.join(MULTIOMICS_DIR, "CRAK-Velo", "CRAK-Velo.py")
)
CRAKVELO = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CRAKVELO)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Configuration: modify these paths or set them via environment variables
INPUT_DIR = os.getenv("INPUT_DIR", "/data/simdata")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output/CRAK-Velo")
THREADS = int(os.getenv("THREADS", "4"))
SOURCE = os.getenv("CRAKVELO_SOURCE") or None

# The benchmark dataset list is the one the preprocessing step is configured for.
DATASETS_TSV = os.path.join(REPO_ROOT, "Benchmarked_tools", "ATAC_preprocessing", "datasets.tsv")


def read_datasets(path):
    """Return the dataset folder names listed in the preprocessing table."""
    names = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if fields and fields[0] != "dataset":
                names.append(fields[0])
    return names


def set_random_seeds():
    """Set random seeds using the current timestamp so every run differs."""
    seed = int(datetime.datetime.now().timestamp() * 1000000) % (2**32) + os.getpid()

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        pass

    return seed


def save_preprocessed(dataset, result_path):
    """Write pp.h5ad: the released RNA object as the shared loader reads it."""
    rna = common.read_rna(Path(INPUT_DIR) / dataset / f"{dataset}_rna.h5ad")
    rna.write(os.path.join(result_path, "pp.h5ad"))
    return rna


def main_batch():
    if SOURCE is None:
        raise SystemExit("set CRAKVELO_SOURCE to the CRAK-Velo checkout's crak-velo subdirectory")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(OUTPUT_DIR, f"error_log_{timestamp}.txt")
    logging.basicConfig(filename=log_file, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    data_files = [
        {"dataset": dataset, "id_pre_base": f"CRAK-Velo_{dataset}"}
        for dataset in read_datasets(DATASETS_TSV)
    ]

    n_runs = 5

    for run_idx in range(1, n_runs + 1):
        # Set a different random seed for each run
        seed = set_random_seeds()
        print(f"\n[Run {run_idx}/{n_runs}] Seed: {seed}")

        for entry in data_files:
            dataset = entry["dataset"]
            id_pre_base = entry["id_pre_base"]
            result_path = os.path.join(OUTPUT_DIR, f"{id_pre_base}_r{run_idx}")

            try:
                print(f"  Processing: {dataset}")
                os.makedirs(result_path, exist_ok=True)

                save_preprocessed(dataset, result_path)

                velocity = CRAKVELO.run_crakvelo_analysis(
                    dataset=dataset,
                    data_root=INPUT_DIR,
                    output_root=result_path,
                    threads=THREADS,
                    source=SOURCE,
                )
                shutil.copyfile(velocity, os.path.join(result_path, "rc.h5ad"))

                print(f"  Saved: {id_pre_base}_r{run_idx}")
                logging.info(f"Success: {dataset} run {run_idx}")

                gc.collect()

            except Exception as e:
                logging.error(f"Error processing {dataset} run {run_idx}: {str(e)}", exc_info=True)


if __name__ == "__main__":
    try:
        main_batch()
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        logging.error(f"Batch failed: {str(e)}", exc_info=True)
        print(f"Batch failed: {str(e)}")
