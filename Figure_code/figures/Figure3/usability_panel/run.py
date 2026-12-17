"""Reproduce the Figure 3b usability panel using the published S7/S8 inputs."""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd


CATEGORIES = ("Installability", "Code quality", "Usage guidance", "Maintenance", "Publication quality")


def prepare(source, palette):
    rules = pd.read_csv(source / "usability_rules.csv")
    items = pd.read_csv(source / "scRNA_usability_items.csv")
    keys = ["category", "subcategory"]
    weights = rules.groupby("category").category_weight.first().reindex(CATEGORIES)
    if weights.isna().any() or not np.isclose(weights.sum(), 1):
        raise ValueError("The five usability category weights must sum to one")
    methods = palette.sort_values("method_order").method
    if set(items.method) != set(methods) or items.duplicated(["method", *keys]).any():
        raise ValueError("Unexpected RNA methods or duplicated usability items")
    if len(items) != len(methods) * len(rules):
        raise ValueError("Incomplete usability item roster")
    matched = items.merge(rules[keys + ["subcategory_weight"]], on=keys, how="left",
                          validate="many_to_one", suffixes=("_item", ""))
    if not np.allclose(matched.subcategory_weight_item, matched.subcategory_weight, rtol=0, atol=1e-12):
        raise ValueError("Table S7 and Table S8 subcategory weights differ")
    matched["weighted"] = matched.subscore * matched.subcategory_weight
    groups = matched.groupby(["method", "category"])
    totals = groups.weighted.sum()
    if not np.allclose(totals, groups.reported_category_score.first(), rtol=0, atol=1e-12):
        raise ValueError("A reported category score differs from its weighted items")
    table = totals.unstack("category").reindex(index=methods, columns=CATEGORIES)
    table.insert(0, "Weighted usability", table.mul(weights, axis="columns").sum(axis=1, skipna=False))
    return table.rename_axis("Method").sort_values("Weighted usability", ascending=False, kind="stable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(repo / d) for d in ("Source_data", "Figure_code")):
        parser.error("Use a new output directory outside Source_data and Figure_code")
    if not args.analysis_only and shutil.which("Rscript") is None:
        parser.error("Rscript is required to render the figure. Use --analysis-only for tables.")
    (output / "inputs").mkdir(parents=True)
    palette = here.parent / "config/method_colors.csv"
    table = prepare(repo / "Source_data/usability", pd.read_csv(palette))
    table.to_csv(output / "inputs/usability_S8_1216.csv", float_format="%.12g")
    shutil.copyfile(palette, output / "inputs/method_colors.csv")
    if not args.analysis_only:
        subprocess.run(["Rscript", str(here / "render.R"), str(output), str(output)], check=True)


if __name__ == "__main__":
    main()
