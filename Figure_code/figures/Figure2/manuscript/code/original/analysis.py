#!/usr/bin/env python3
"""Paired real-data analysis; final-template scores, no GRN processing."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
import zipfile
import numpy as np
import pandas as pd

METHODS = ["TSvelo", "RegVelo"]
METRICS = {
    "AngleConsistency": "Angle consistency",
    "CBDir": "CBDir",
    "TransitionScore": "Transition V1",
    "ConsistencyScore": "Consistency score",
    "ICCoh": "ICCoh",
}
CATEGORIES = {
    "Accuracy": ["Angle consistency", "CBDir", "Transition V1"],
    "Consistency": ["Consistency score", "ICCoh"],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_and_compute(project):
    p = Path(project)
    src = p / "input"
    audit = json.loads((src / "AUDIT.json").read_text())
    rows, checks = [], []
    for token, label in METRICS.items():
        spec = audit["metrics"][token]
        f = src / spec["input_file"]
        with f.open(encoding="utf-8-sig", newline="") as h:
            matrix = list(csv.reader(h))
        assert len(matrix) == 3 and len(set(matrix[0][1:])) == len(matrix[0]) - 1
        assert matrix[0][1:] == spec["dataset_ids"]
        assert [r[0] for r in matrix[1:]] == METHODS
        assert len(matrix[0]) - 1 == spec["n_pairs"]
        for r in matrix[1:]:
            assert len(r) == len(matrix[0])
            for ds, text in zip(matrix[0][1:], r[1:]):
                value = float(text)
                assert math.isfinite(value)
                rows.append(dict(method=r[0], metric=label, input_metric=token,
                                 dataset_id=ds, data_type="real", value=value,
                                 original_value_string=text))
        checks.append(dict(metric=label, n_pairs=spec["n_pairs"],
                           dataset_ids=";".join(spec["dataset_ids"]),
                           input_sha256=sha(f), rows=2, finite_values=2*spec["n_pairs"]))
    raw = pd.DataFrame(rows)
    assert len(raw) == 272 and len(raw) // 2 == 136
    assert set(raw.method) == set(METHODS) and raw.data_type.eq("real").all()
    assert not raw.duplicated(["method", "metric", "dataset_id"]).any()
    assert raw.dataset_id.nunique() == 29
    # Cross-check the independent long-format copy supplied by the user.
    supplied = pd.read_csv(src / "paired_metrics_long.csv", dtype=str)
    # Column names are explicitly checked before extracting values.
    print("Supplied long-format columns:", supplied.columns.tolist())
    col = {c.lower(): c for c in supplied.columns}
    method_col = col["method"]
    metric_col = col["metric"]
    ds_col = col.get("dataset_id", col.get("dataset"))
    value_col = col.get("value", col.get("score", col.get("raw_value")))
    assert ds_col and value_col
    a = raw.set_index(["method", "input_metric", "dataset_id"]).value.sort_index()
    b = supplied.rename(columns={method_col: "method", metric_col: "input_metric",
                                 ds_col: "dataset_id", value_col: "value"})
    b["value"] = pd.to_numeric(b["value"])
    b = b.set_index(["method", "input_metric", "dataset_id"]).value.sort_index()
    # Supplied metrics may use the display labels rather than archive tokens.
    if not a.index.equals(b.index):
        aliases = {**{k: k for k in METRICS}, **{v: k for k, v in METRICS.items()}}
        bb = b.reset_index()
        bb["input_metric"] = bb.input_metric.map(aliases)
        b = bb.set_index(["method", "input_metric", "dataset_id"]).value.sort_index()
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-14, atol=1e-14)
    stats = raw.groupby(["metric", "data_type", "dataset_id"]).value.agg(
        task_n="count", task_mean="mean", task_sample_sd="std")
    tasks = raw.join(stats, on=["metric", "data_type", "dataset_id"])
    assert tasks.task_n.eq(2).all()
    valid = tasks.task_sample_sd.gt(0)
    tasks["z_direct_float"] = ((tasks.value - tasks.task_mean) / tasks.task_sample_sd).where(valid)
    # Algebraically identical two-sample z: each non-tied pair is +/-1/sqrt(2).
    # This is not a tolerance-based tie rule or a replacement scoring algorithm.
    # Exact raw ties still have SD=0 and therefore NA, as in the final baseline.
    other = tasks.merge(raw[["metric", "dataset_id", "method", "value"]],
                        on=["metric", "dataset_id"], suffixes=("", "_other"))
    other = other[other.method != other.method_other]
    other = other.set_index(["method", "metric", "dataset_id"]).value_other
    other = other.reindex(pd.MultiIndex.from_frame(tasks[["method", "metric", "dataset_id"]]))
    tasks["z"] = np.where(valid, np.sign(tasks.value.to_numpy()-other.to_numpy())/math.sqrt(2), np.nan)
    tasks["z_missing_reason"] = np.where(valid, "", "zero_task_sample_sd")
    tasks["reference_methods"] = "TSvelo;RegVelo"
    tasks["reference_population_size"] = 2
    summaries = []
    for (method, metric), q in tasks.groupby(["method", "metric"], sort=False):
        v = q.value
        summaries.append(dict(
            method=method, metric=metric, data_type="real",
            raw_mean=v.mean(), raw_sd=v.std(ddof=1),
            raw_se=v.std(ddof=1)/np.sqrt(len(v)), n_raw_valid=len(v),
            standardized_metric_score=math.fsum(q.z.dropna())/q.z.notna().sum()
            if q.z.notna().any() else np.nan, n_z_valid=int(q.z.notna().sum()),
            n_z_missing=int(q.z.isna().sum()), higher_is_better=True,
            category=next(k for k, components in CATEGORIES.items() if metric in components),
            reference_methods="TSvelo;RegVelo"))
    summary = pd.DataFrame(summaries)
    summary["metric_rank"] = summary.groupby("metric").standardized_metric_score.rank(
        ascending=False, method="average")
    summary["raw_mean_rank"] = summary.groupby("metric").raw_mean.rank(
        ascending=False, method="average")
    ranks = []
    for cat, components in CATEGORIES.items():
        for method in METHODS:
            q = summary[(summary.method == method) & summary.metric.isin(components)]
            row = dict(method=method, category=cat, score=q.standardized_metric_score.mean(),
                       n_components=int(q.standardized_metric_score.notna().sum()),
                       expected_components=len(components), ranking_population_size=2,
                       data_type="real", fixed_method_order=METHODS.index(method))
            for c in components:
                val = q.set_index("metric").loc[c, "standardized_metric_score"]
                row["component_" + c.replace(" ", "_")] = val
                row["effective_weight_" + c.replace(" ", "_")] = (
                    1 / row["n_components"] if np.isfinite(val) else 0)
            ranks.append(row)
    ranks = pd.DataFrame(ranks)
    ranks["rank"] = ranks.groupby("category").score.rank(ascending=False, method="average")
    ranks["reversed_rank"] = 3 - ranks["rank"]
    ranks = ranks.sort_values(["category", "rank", "fixed_method_order"], kind="stable")
    # Paired wins are explanatory audits, not an alternative ranking formula.
    pair = raw.pivot(index=["metric", "dataset_id"], columns="method", values="value")
    wins = []
    for metric, q in pair.groupby(level="metric", sort=False):
        d = q.TSvelo - q.RegVelo
        wins.append(dict(metric=metric, n_pairs=len(q), TSvelo_wins=int((d > 0).sum()),
                         RegVelo_wins=int((d < 0).sum()), exact_ties=int((d == 0).sum()),
                         raw_mean_difference_TSvelo_minus_RegVelo=d.mean()))
    wins = pd.DataFrame(wins)
    # Independent stdlib implementation rereads the five matrices.
    independent, differences = {}, []
    for token, label in METRICS.items():
        f = src / audit["metrics"][token]["input_file"]
        with f.open(encoding="utf-8-sig", newline="") as h:
            mat = list(csv.reader(h))
        zz = {m: [] for m in METHODS}
        for j in range(1, len(mat[0])):
            vv = [float(mat[1][j]), float(mat[2][j])]
            mu, sd = statistics.mean(vv), statistics.stdev(vv)
            for m, x in zip(METHODS, vv):
                if sd > 0:
                    zz[m].append((x-mu)/sd)
        for i, m in enumerate(METHODS, 1):
            v = [float(t) for t in mat[i][1:]]
            ref = dict(raw_mean=statistics.mean(v), raw_sd=statistics.stdev(v),
                       raw_se=statistics.stdev(v)/math.sqrt(len(v)),
                       standardized_metric_score=statistics.mean(zz[m]) if zz[m] else math.nan)
            independent[m, label] = ref
            actual = summary[(summary.method == m) & (summary.metric == label)].iloc[0]
            for k, expected in ref.items():
                np.testing.assert_allclose(actual[k], expected, rtol=1e-11, atol=1e-12)
                differences.append(abs(actual[k] - expected))
    for _, r in ranks.iterrows():
        expected = statistics.mean(independent[r.method, c]["standardized_metric_score"]
                                   for c in CATEGORIES[r.category])
        np.testing.assert_allclose(r.score, expected, rtol=1e-11, atol=1e-12)
        differences.append(abs(r.score - expected))
    out = p / "tables"
    out.mkdir(exist_ok=True)
    for name, df in [
        ("paired_raw_long", raw), ("input_audit", pd.DataFrame(checks)),
        ("task_z", tasks), ("metric_summary", summary),
        ("category_scores_ranks", ranks), ("paired_win_counts", wins),
    ]:
        df.to_csv(out / (name + ".csv"), index=False, float_format="%.17g")
    # A Real-only table for the inherited R metric_data() function.
    rsummary = summary.assign(real_raw_mean=summary.raw_mean, real_raw_se=summary.raw_se,
                              real_score=summary.standardized_metric_score)
    rsummary.to_csv(out / "metric_summary_for_R.csv", index=False, float_format="%.17g")
    ar = ranks[ranks.category.eq("Accuracy")].copy()
    ar = ar.rename(columns={"score": "Accuracy", "rank": "Accuracy_rank",
                            "reversed_rank": "Accuracy_reversed_rank"})
    ar.to_csv(out / "accuracy_scores_ranks_Real.csv", index=False, float_format="%.17g")
    status = dict(
        status="PASS", methods=METHODS, real_only=True, datasets=29,
        paired_observations=136, numeric_scores=272,
        duplicate_cells=0, nonfinite_scores=0,
        negative_values=int((raw.value < 0).sum()), exact_zeros=int((raw.value == 0).sum()),
        zero_SD_tasks=int((stats.task_sample_sd == 0).sum()),
        stdlib_independent_values_checked=len(differences),
        independent_max_absolute_difference=max(differences),
        two_method_z_evaluation="sign(x_A-x_B)/sqrt(2); algebraically identical sample z",
        z_direct_float_max_absolute_difference=float(
            (tasks.z-tasks.z_direct_float).abs().max()),
        exact_tie_policy="No approximate ties; exact equal raw pairs -> SD=0 -> NA. Exact equal final scores -> average rank.",
        Accuracy_components=CATEGORIES["Accuracy"], Consistency_components=CATEGORIES["Consistency"],
        no_GRN_reconstruction=True, no_GRN_unification_claim=True,
        no_runtime_memory_Sc_U_or_batch_SD_imputation=True,
        no_GT_or_simulation_input=True, audit_matches_user=True,
        input_files=checks,
    )
    (p / "validation").mkdir(exist_ok=True)
    (p / "validation/input_and_numeric_checks.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2))
    print(summary[["method", "metric", "raw_mean", "raw_se",
                   "standardized_metric_score", "metric_rank"]].to_string(index=False))
    print(ranks[["method", "category", "score", "rank"]].to_string(index=False))
    print(wins.to_string(index=False))
    return status


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    audit_and_compute(ap.parse_args().project)
