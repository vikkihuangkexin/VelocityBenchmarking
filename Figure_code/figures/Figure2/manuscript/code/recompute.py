"""Recompute only the approved metrics using frozen scientific source code."""
from __future__ import annotations
import csv
from decimal import Decimal
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

PAIR = ["TSvelo", "RegVelo"]
BASE_EXCLUSIONS = ["Region Velocity", "PhyloVelo"]
METRIC_MAP = {
    "AngleConsistency": "Angle consistency", "CBDir": "CBDir",
    "TransitionScore": "Transition V1", "ConsistencyScore": "Consistency score",
    "ICCoh": "ICCoh", "GroundTruthCorrelation": "Ground-truth correlation",
}
SHARED = ["Angle consistency", "CBDir", "Transition V1", "Consistency score", "ICCoh"]
DOWN = "Performance under downsampling"
MISSING = {"", "na", "nan", "n/a", "none", "null", "error"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.17g")


def key(value):
    value = str(value).strip().replace("κ", "k").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", value).casefold()


def alias_map(methods):
    aliases = {key(m): m for m in methods + PAIR + BASE_EXCLUSIONS}
    for source, target in {
        "Region-Velocity": "Region Velocity", "Tsvelo": "TSvelo",
        "scVelo stochastic": "scVelo-stochastic", "scVelo dynamical": "scVelo-dynamical",
        "Pyro Velocity": "Pyro-Velocity", "kappa-velo": "k-velo",
    }.items():
        aliases[key(source)] = target
    return aliases


def parse_inputs(root):
    root = Path(root)
    methods = pd.read_csv(root / "inputs/methods_26.csv").sort_values("method_order").method.tolist()
    aliases = alias_map(methods)
    dictionary = pd.read_csv(root / "inputs/real_dataset_dictionary.csv", dtype=str)
    real_ids = dict(zip(dictionary["No."], dictionary.FINAL_ID))
    records, excluded, inventory = [], [], []
    for path in sorted((root / "inputs/scRNA_measurements").rglob("*.csv")):
        match = re.fullmatch(
            r"(\w+)_scRNA_(real|simulation)_(02_summary|03_batchrun_std)\.csv", path.name
        )
        assert match, path
        token, typ, kind = match.groups()
        metric = DOWN if path.parent.name == "downsampling" else METRIC_MAP[token]
        source_kind = "sd" if kind == "03_batchrun_std" else "summary"
        matrix = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
        header = matrix[0]
        assert len(header) == len(set(header)), (path, "duplicate headers")
        raw_datasets = header[1:]
        datasets = [real_ids[d.strip()] if typ == "real" else d.strip() for d in raw_datasets]
        assert len(datasets) == len(set(datasets))
        seen = set()
        for ri, row in enumerate(matrix[1:], 2):
            assert len(row) == len(header), (path, ri, "unequal width")
            raw_method = row[0].strip()
            method = aliases.get(key(raw_method))
            assert method is not None, (path, raw_method, "unknown method")
            assert method not in seen, (path, method, "duplicate method")
            seen.add(method)
            assert not (typ == "simulation" and method in PAIR), (path, method)
            for ci, (dataset, raw_dataset, text) in enumerate(zip(datasets, raw_datasets, row[1:]), 2):
                token_text = text.strip()
                if token_text.casefold() in MISSING:
                    value, status = math.nan, "missing_marker"
                else:
                    value = float(token_text)
                    assert math.isfinite(value), (path, ri, ci, text)
                    assert source_kind != "sd" or value >= 0, (path, ri, ci, "negative SD")
                    status = "valid_zero" if value == 0 else "valid_negative" if value < 0 else "valid_positive"
                record = dict(
                    method=method, method_raw=raw_method, metric=metric, data_type=typ,
                    dataset_id=dataset, dataset_raw=raw_dataset, raw_token=text,
                    clean_value=value, value_status=status,
                    missing_reason="source_missing" if not math.isfinite(value) else "",
                    source_kind=source_kind, source_path=str(path.relative_to(root)),
                    source_locator=f"row={ri};column={ci};header={raw_dataset}",
                    source_sha256=sha(path), method_present=True,
                )
                records.append(record)
                if method not in methods:
                    excluded.append({
                        **record, "exclusion_stage": "before_main26_standardization",
                        "reason": "independent_paired_real" if method in PAIR else "baseline_excluded",
                    })
        inventory.append(dict(
            file=str(path.relative_to(root)), metric=metric, data_type=typ,
            source_kind=source_kind, rows=len(matrix)-1, dataset_columns=len(datasets),
            methods=";".join(sorted(seen)), bytes=path.stat().st_size, sha256=sha(path),
        ))
    all_rows = pd.DataFrame(records)
    assert len(inventory) == 24
    keys = ["source_kind", "method", "metric", "data_type", "dataset_id"]
    assert not all_rows.duplicated(keys).any()
    save(all_rows, root / "tables/all_measurement_cells_long.csv")
    save(pd.DataFrame(excluded), root / "tables/main26_exclusion_audit.csv")
    save(pd.DataFrame(inventory), root / "tables/input_inventory.csv")
    primary = all_rows[all_rows.source_kind.eq("summary") & all_rows.method.isin(methods)].copy()
    sd = all_rows[all_rows.source_kind.eq("sd") & all_rows.method.isin(methods)].copy()
    assert not primary.method.isin(PAIR).any() and not sd.method.isin(PAIR).any()
    save(primary, root / "tables/primary_clean_long.csv")
    save(sd, root / "tables/batch_sd_clean_long_all_inputs.csv")
    # Explicit coverage, including absent source-method rows, is not zero-imputation.
    coverage = []
    for item in inventory:
        data = all_rows[all_rows.source_path.eq(item["file"])]
        for method in methods:
            q = data[data.method.eq(method)]
            coverage.append(dict(
                method=method, metric=item["metric"], data_type=item["data_type"],
                source_kind=item["source_kind"], source_path=item["file"],
                method_present=bool(len(q)), n_valid=int(q.clean_value.notna().sum()),
                n_true_zero=int(q.clean_value.eq(0).sum()),
                n_missing=int(q.clean_value.isna().sum()),
                n_expected=item["dataset_columns"],
                missing_reason="" if len(q) else "method_row_not_in_source",
            ))
    save(pd.DataFrame(coverage), root / "tables/measurement_coverage_status.csv")
    return methods, primary, sd, all_rows


def main26(root, runtime, primary, sd):
    root, runtime = Path(root), Path(runtime)
    for name in ["data", "tables", "validation", "config", "code"]:
        (runtime / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "inputs/methods_26.csv", runtime / "data/methods.csv")
    shutil.copyfile(root / "inputs/config/analysis_version.json", runtime / "config/analysis_version.json")
    save(primary, runtime / "data/primary_clean_long.csv")
    save(sd, runtime / "data/batch_sd_clean_long.csv")
    for name in ["io_atomic.py", "prepare_accuracy.py", "rank_by_view.py", "prepare_normalized_sd.py"]:
        shutil.copyfile(root / "code/original" / name, runtime / "code" / name)
    for name in ["prepare_accuracy.py", "rank_by_view.py", "prepare_normalized_sd.py"]:
        # The original composite SD definition has six metrics, not downsampling SD.
        if name == "prepare_normalized_sd.py":
            save(sd[sd.metric.ne(DOWN)], runtime / "data/batch_sd_clean_long.csv")
        result = subprocess.run(
            [sys.executable, str(runtime / "code" / name)],
            capture_output=True, text=True, check=False,
        )
        (root / "logs").mkdir(exist_ok=True)
        (root / "logs" / f"{name}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
    save(sd, runtime / "data/batch_sd_clean_long.csv")
    for path in sorted((runtime / "tables").glob("*.csv")):
        shutil.copyfile(path, root / "tables" / path.name)
    for path in sorted((runtime / "validation").glob("*")):
        shutil.copyfile(path, root / "validation" / path.name)


def paired_real(root, all_rows):
    root = Path(root)
    spec = importlib.util.spec_from_file_location("frozen_pair_analysis", root / "code/original/analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Keep the scientific block byte-identical. Only the input adapter and
    # legacy fixed-count/old-archive assertions are replaced for the new tables.
    source = (root / "code/original/analysis.py").read_text()
    scientific_block = source[
        source.index('    stats = raw.groupby(["metric", "data_type", "dataset_id"])'):
        source.index("    # Independent stdlib implementation rereads the five matrices.")
    ]
    chosen, scope = [], []
    for metric in SHARED:
        q = all_rows[
            all_rows.source_kind.eq("summary") & all_rows.data_type.eq("real")
            & all_rows.method.isin(PAIR) & all_rows.metric.eq(metric)
        ].copy()
        assert set(q.method) == set(PAIR), metric
        wide = q.pivot(index="dataset_id", columns="method", values="clean_value")
        common = wide.dropna(subset=PAIR).index.tolist()
        assert common, (metric, "no paired valid real data")
        for dataset, values in wide.iterrows():
            good = all(pd.notna(values[m]) for m in PAIR)
            scope.append(dict(
                metric=metric, dataset_id=dataset, included=good,
                TSvelo_valid=bool(pd.notna(values["TSvelo"])),
                RegVelo_valid=bool(pd.notna(values["RegVelo"])),
                reason="both_valid" if good else "not_both_methods_valid",
            ))
        q = q[q.dataset_id.isin(common)]
        for row in q.itertuples():
            chosen.append(dict(
                method=row.method, metric=metric,
                input_metric=next(k for k, v in module.METRICS.items() if v == metric),
                dataset_id=row.dataset_id, data_type="real", value=row.clean_value,
                original_value_string=row.raw_token,
                source_path=row.source_path, source_locator=row.source_locator,
            ))
    raw = pd.DataFrame(chosen)
    namespace = dict(
        raw=raw, np=np, pd=pd, math=math, METHODS=module.METHODS,
        CATEGORIES=module.CATEGORIES,
    )
    exec(compile("if True:\n" + scientific_block, "<original paired scientific block>", "exec"), namespace)
    tasks, summary, ranks = [namespace[n] for n in ["tasks", "summary", "ranks"]]
    target = root / "tables/paired_real"
    for name, table in [
        ("paired_raw_long", raw), ("common_dataset_scope", pd.DataFrame(scope)),
        ("task_z", tasks), ("metric_summary", summary),
        ("category_scores_ranks", ranks), ("paired_win_counts", namespace["wins"]),
    ]:
        save(table, target / f"{name}.csv")
    rsummary = summary.assign(
        real_raw_mean=summary.raw_mean, real_raw_se=summary.raw_se,
        real_score=summary.standardized_metric_score,
    )
    save(rsummary, target / "metric_summary_for_R.csv")
    rank = ranks[ranks.category.eq("Accuracy")].rename(columns={
        "score": "Accuracy", "rank": "Accuracy_rank", "reversed_rank": "Accuracy_reversed_rank",
    })
    save(rank, target / "accuracy_scores_ranks_Real.csv")
    (root / "validation/paired_scientific_block_sha256.txt").write_text(
        hashlib.sha256(scientific_block.encode()).hexdigest() + "\n"
    )
    return raw, summary, rank


def correlation(root, methods):
    root = Path(root)
    base = root / "inputs/correlation"
    all_csv = pd.read_csv(base / "multirun_pairwise_revision3_summary.csv", dtype=str)
    real = pd.read_csv(base / "multirun_pairwise_revision3_summary_real.csv", dtype=str)
    sim = pd.read_csv(base / "multirun_pairwise_revision3_summary_sim.csv", dtype=str)
    keys = ["tool_name", "dataset_name"]
    assert not all_csv.duplicated(keys).any()
    pd.testing.assert_frame_equal(
        all_csv.sort_values(keys).reset_index(drop=True),
        pd.concat([real, sim], ignore_index=True).sort_values(keys).reset_index(drop=True),
    )
    assert set(real.dataset_name) == {"7_Mm_PancreasE15.5"}
    assert set(sim.dataset_name) == {"bifurcating_cell1000_gene10000"}
    assert set(real.tool_name) == set(sim.tool_name) and len(real) == len(sim) == 12
    assert set(real.tool_name).issubset(methods)
    aliases = alias_map(methods)
    mapping = {}
    for typ, table in [("Real", real), ("Simulation", sim)]:
        for row in table.to_dict("records"):
            value = Decimal(row["mean_pairwise_rescaled_cosine"])
            assert Decimal(0) <= value <= Decimal(1) and int(row["n_run_pairs"]) == 10
            method = aliases[key(row["tool_name"])]
            mapping[method, typ] = (value, row["dataset_name"], row["n_run_pairs"])
    rows = []
    for method in methods + PAIR:
        for view in ["Combined", "Real", "Simulation"]:
            r, s = mapping.get((method, "Real")), mapping.get((method, "Simulation"))
            if view == "Combined":
                value = (r[0] + s[0]) / 2 if r and s else None
                source_scope = "0.5 Real + 0.5 Simulation; one dataset per type"
            else:
                rec = r if view == "Real" else s
                value = rec[0] if rec else None
                source_scope = rec[1] if rec else ""
            rows.append(dict(
                method=method, view=view,
                mean_pairwise_rescaled_cosine=str(value) if value is not None else "",
                label=f"{value:.6f}" if value is not None else "NA",
                real_value=str(r[0]) if r else "", simulation_value=str(s[0]) if s else "",
                real_dataset=r[1] if r else "", simulation_dataset=s[1] if s else "",
                n_run_pairs_per_type=10 if value is not None else 0,
                scope=source_scope, source_version="revision3",
                status="provided" if value is not None else "not_provided",
                reference_group="paired2_real" if method in PAIR else "main26",
                missing_reason="" if value is not None else "method_not_in_correlation_source",
            ))
    save(pd.DataFrame(rows), root / "tables/correlation_display_values.csv")
    return rows


def axis_gate(root, pair_summary):
    root = Path(root)
    override_path = root / "inputs/authorized_overrides.json"
    overrides = json.loads(override_path.read_text()) if override_path.exists() else {}
    baseline = pd.read_csv(root / "inputs/baseline/plotting_all_views.csv")
    summary = pd.read_csv(root / "tables/metric_summary_5050.csv")
    rows, failures = [], []
    for view, prefix in [("Combined", "combined"), ("Real", "real"), ("Simulation", "simulation")]:
        b = baseline[baseline.baseline_view.eq(view)]
        limits = b[b.metric.notna() & b.scale_min.notna()].groupby("metric").agg(
            axis_min=("scale_min", "min"), axis_max=("scale_max", "max")
        )
        for metric, lim in limits.iterrows():
            q = summary[summary.metric.eq(metric)]
            values = list(zip(q.method, q[f"{prefix}_raw_mean"], q[f"{prefix}_raw_se"], ["main26"] * len(q)))
            if view != "Simulation" and metric in SHARED:
                p = pair_summary[pair_summary.metric.eq(metric)]
                values += list(zip(p.method, p.raw_mean, p.raw_se, ["paired2_real"] * len(p)))
            for method, value, se, group in values:
                if not np.isfinite(value):
                    continue
                lower, upper = (value - se, value + se) if np.isfinite(se) else (value, value)
                frozen_passed = lower >= lim.axis_min and upper <= lim.axis_max
                effective_min = (overrides.get("Real_CBDir_lower", lim.axis_min)
                                 if view == "Real" and metric == "CBDir" else lim.axis_min)
                passed = lower >= effective_min and upper <= lim.axis_max
                row = dict(
                    view=view, metric=metric, method=method, reference_group=group,
                    mean=value, se=se, lower=lower, upper=upper,
                    baseline_axis_min=lim.axis_min, baseline_axis_max=lim.axis_max,
                    inside_frozen_axis=bool(frozen_passed),
                    effective_axis_min=effective_min, effective_axis_max=lim.axis_max,
                    inside_authorized_axis=bool(passed),
                )
                rows.append(row)
                if not passed:
                    failures.append(row)
    save(pd.DataFrame(rows), root / "validation/axis_range_gate.csv")
    save(pd.DataFrame(failures, columns=list(rows[0])), root / "validation/axis_range_exceedances.csv")
    result = {
        "status": "PASS" if not failures else "STOP_REQUIRES_USER_DECISION",
        "checked_method_metric_intervals": len(rows), "exceedances": len(failures),
        "original_axis_exceedances": sum(not row["inside_frozen_axis"] for row in rows),
        "authorized_axis_changes": int("Real_CBDir_lower" in overrides),
        "failures": failures,
    }
    (root / "validation/axis_range_gate.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result


def run(root, runtime):
    root = Path(root)
    for name in ["tables", "validation", "logs"]:
        (root / name).mkdir(exist_ok=True)
    methods, primary, sd, all_rows = parse_inputs(root)
    main26(root, runtime, primary, sd)
    paired_raw, paired_summary, paired_rank = paired_real(root, all_rows)
    corr = correlation(root, methods)
    gate = axis_gate(root, paired_summary)
    report = dict(
        main_methods=len(methods), measurement_files=24,
        parsed_measurement_cells=len(all_rows), main_primary_cells=len(primary),
        main_sd_cells=len(sd), actual_sd_methods=sorted(sd.method.unique()),
        paired_real_dataset_counts=paired_raw.groupby("metric").dataset_id.nunique().to_dict(),
        paired_ranks=paired_rank[["method", "Accuracy", "Accuracy_rank"]].to_dict("records"),
        correlation_methods_per_type=12, correlation_raw_rows=24,
        correlation_combined_rule="0.5 Real + 0.5 Simulation from provided column; no pairwise recomputation",
        axis_gate=gate,
    )
    (root / "validation/recomputation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    args = ap.parse_args()
    run(args.root, args.runtime)
