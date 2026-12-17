"""Recompute Figure 4a–c and the corresponding scMultiSim panels."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from prepare_plot_data import main as prepare_plot_data


def calculate(output, source):
    config = json.loads((output / "config/analysis.json").read_text())
    records = []
    groups = {"real": ("real", 17, 5), "sim": ("ordinary_sim", 25, 6)}
    for prefix, (group, datasets, metrics) in groups.items():
        suffix = "real" if prefix == "real" else "simulation"
        paths = sorted(source.glob(f"*_ATAC_{suffix}_02_summary.csv"))
        if len(paths) != metrics:
            raise ValueError(f"Expected {metrics} {suffix} metric matrices")
        for path in paths:
            metric = path.name.split("_ATAC_")[0]
            if metric == "TransitionScore":
                metric = "TransitionScoreV1"
            matrix = pd.read_csv(path, dtype=str, keep_default_na=False)
            methods = matrix.iloc[:, 0].str.strip().tolist()
            if sorted(methods) != sorted(config["methods"]) or matrix.shape[1] != datasets + 1:
                raise ValueError(f"Unexpected method or dataset roster in {path.name}")
            long = matrix.rename(columns={matrix.columns[0]: "method"}).melt(
                id_vars="method", var_name="task_id", value_name="raw_value"
            )
            long["value"] = pd.to_numeric(long.raw_value, errors="coerce").where(np.isfinite)
            long["metric"] = metric
            long["data_type"] = group
            long["source_member"] = path.name
            records.append(long)
    values = pd.concat(records, ignore_index=True)
    grouped = values.groupby(["data_type", "task_id", "metric"]).value
    count, sd = grouped.transform("count"), grouped.transform("std")
    values["z"] = ((values.value - grouped.transform("mean")) / sd).where(count.ge(2))
    values.loc[count.ge(2) & sd.eq(0) & values.value.notna(), "z"] = 0
    values.to_csv(output / "tables/task_zscores.csv", index=False)
    summary = values.groupby(["data_type", "method", "metric"], as_index=False).agg(
        n_eligible=("value", "size"), n_valid=("value", "count"), n_z_valid=("z", "count"),
        raw_mean=("value", "mean"), raw_q1=("value", lambda value: value.quantile(.25)),
        raw_median=("value", "median"), raw_q3=("value", lambda value: value.quantile(.75)),
        standardized_mean=("z", "mean"),
    )
    summary.to_csv(output / "tables/metric_raw_and_standardized_summary.csv", index=False)
    for prefix, (group, _, _) in groups.items():
        required = config["accuracy_metrics"][group]
        data = summary[summary.data_type.eq(group) & summary.metric.isin(required)]
        scores = data.pivot(index="method", columns="metric", values="standardized_mean")
        scores = scores.reindex(index=config["methods"], columns=required)
        scores["Accuracy_score"] = scores.mean(axis=1, skipna=False)
        scores["Accuracy_rank"] = scores.Accuracy_score.rank(ascending=False, method="average")
        scores = scores.join(data.groupby("method")[["n_eligible", "n_valid", "n_z_valid"]].sum())
        scores["coverage"] = scores.n_valid / scores.n_eligible
        scores["data_type"] = group
        scores = scores.sort_values("Accuracy_rank", kind="stable").reset_index()
        scores["plot_order"] = np.arange(1, len(scores) + 1)
        scores.to_csv(output / f"tables/{prefix}_accuracy_scores_ranks.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(repo / name) for name in ("Source_data", "Figure_code")):
        parser.error("Choose a new output directory outside Source_data and Figure_code")
    output.mkdir(parents=True)
    for folder in ("tables", "plot_data", "figures", "audit"):
        (output / folder).mkdir()
    shutil.copytree(here / "config", output / "config")
    shutil.copytree(here / "inputs", output / "inputs")
    calculate(output, repo / "Source_data/measurements_raw/ATAC/measurement/summary")
    prepare_plot_data(output)
    if not args.analysis_only:
        from plot_ABC import main as render
        render(output)


if __name__ == "__main__":
    main()
