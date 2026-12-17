"""Reproduce the multiome runtime and CPU RAM panels from Tables S4 and S5."""
import argparse
from pathlib import Path
import shutil
import subprocess

import pandas as pd


def summarize(source):
    panels = []
    for filename, metric, divisor, unit in (
        ("ATAC_runtime.csv", "runtime_seconds", 60, "min"),
        ("ATAC_cpu_ram.csv", "cpu_ram_gb", 1, "GB"),
    ):
        frame = pd.read_csv(source / filename, float_precision="round_trip")
        frame["topology"] = frame.dataset_id.str.extract(r"^\d+_(.+)_cell\d+_gene\d+$")[0]
        frame["value"] = frame.clean_value / divisor
        for axis, variable, fixed, sizes in (
            ("cell", "cells", "genes", [1000, 5000, 10000]),
            ("gene", "genes", "cells", [1000, 5000, 10000, 20000]),
        ):
            selected = frame[frame[fixed].eq(1000) & frame[variable].isin(sizes)]
            tasks = selected.groupby(["method", "cells", "genes"], as_index=False)
            if any(set(g.topology) != {"linear", "bifurcation3", "bifurcation5"} or len(g) != 3 for _, g in tasks):
                raise ValueError(f"Unmatched topology group in {filename} for the {axis} scan")
            table = tasks.agg(
                median_value=("value", "median"), n_valid=("value", "count"),
                n_expected=("value", "size"), source_cells=("source_locator", " | ".join),
                source_task_ids=("dataset_id", " | ".join), source_statuses=("value_status", " | ".join),
            )
            if len(table) != 9 * len(sizes):
                raise ValueError(f"Unexpected number of method and workload groups in {filename}")
            table["x_label"] = table[variable].map(lambda n: f"{n // 1000}K")
            table["metric"], table["scan_axis"], table["unit"] = metric, axis, unit
            panels.append(table.rename(columns={"cells": "cell_count", "genes": "gene_count"}))
    return pd.concat(panels, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(repo / d) for d in ("Figure_code", "Source_data")):
        parser.error("Use a new output directory outside Source_data and Figure_code")
    if not args.analysis_only and shutil.which("Rscript") is None:
        parser.error("Rscript is required to apply the original color scale. Use --analysis-only for tables.")
    output.mkdir(parents=True)
    for folder in ("tables", "figures", "audit"):
        (output / folder).mkdir()
    summarize(repo / "Source_data/scalability").to_csv(output / "tables/display_values.csv", index=False)
    if not args.analysis_only:
        from plot_resources import main as render
        shutil.copytree(here / "config", output / "config")
        subprocess.run(["Rscript", str(here / "apply_frozen_colors.R"), str(output)], check=True)
        render(output)


if __name__ == "__main__":
    main()
