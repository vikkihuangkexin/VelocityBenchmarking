#!/usr/bin/env python3
"""Extend the latest baseline with explicit Real/Simulation/Combined ranks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from io_atomic import save_csv
P=Path(__file__).resolve().parents[1];T=P/"tables"
cfg=json.loads((P/"config/analysis_version.json").read_text())
ident=pd.read_csv(P/"data/methods.csv").sort_values("method_order")
ident=ident[~ident.method.isin(cfg["exclude_before_standardization"])]
methods=ident.method.tolist();N=len(methods)
summary=pd.read_csv(T/"metric_summary_5050.csv")
combined=pd.read_csv(T/"accuracy_scores_ranks.csv")
all_ranks=[]
for view in cfg["all_ranking_views"]:
    col={"Combined":"score","Real":"real_score","Simulation":"simulation_score"}[view]
    components=cfg["ranking_components"][view]
    wide=summary.pivot(index="method",columns="metric",values=col).reindex(methods)
    rank=pd.DataFrame({"method":methods,"fixed_method_order":ident.method_order.to_numpy()})
    rank["Accuracy"]=wide[components].mean(axis=1).to_numpy()
    rank["Accuracy_n_components"]=wide[components].notna().sum(axis=1).to_numpy()
    rank["Accuracy_expected_components"]=len(components)
    for component in components:
        slug=component.replace(" ","_").replace("-","_")
        v=wide[component].to_numpy();rank["component_"+slug]=v
        rank["effective_weight_"+slug]=np.where(np.isfinite(v),1/rank.Accuracy_n_components,np.nan)
    rank["Accuracy_missing_components"]=[";".join(c for c in components if not np.isfinite(wide.loc[m,c])) for m in methods]
    rank["Accuracy_rank"]=rank.Accuracy.rank(ascending=False,method="average")
    rank["Accuracy_reversed_rank"]=(N+1)-rank.Accuracy_rank
    rank=rank.sort_values(["Accuracy_rank","fixed_method_order"],na_position="last",kind="stable")
    rank["display_order"]=np.arange(1,N+1);rank["view"]=view;rank["version"]=cfg["version"]
    save_csv(rank,T/f"accuracy_scores_ranks_{view}.csv")
    all_ranks.append(rank)
    if view=="Combined":
        np.testing.assert_allclose(rank.Accuracy,combined.Accuracy,rtol=0,atol=1e-15,equal_nan=True)
        save_csv(rank,T/"accuracy_scores_ranks.csv")
    part=summary.copy();part["view"]=view;part["version"]=cfg["version"]
    prefix={"Combined":"combined","Real":"real","Simulation":"simulation"}[view]
    part["value"]=part[prefix+"_raw_mean"];part["se"]=part[prefix+"_raw_se"]
    part["standardized_metric_score"]=part[col]
    part["display_order"]=part.method.map(dict(zip(rank.method,rank.display_order)))
    if view=="Real":part=part[~part.metric.isin(["Ground-truth correlation","Performance under downsampling"])]
    save_csv(part.sort_values(["display_order","metric"]),T/f"metric_plot_data_{view}.csv")
save_csv(pd.concat(all_ranks,ignore_index=True),T/"accuracy_scores_ranks_all_views.csv")
raw=pd.read_csv(P/"data/primary_clean_long.csv");sd=pd.read_csv(P/"data/batch_sd_clean_long.csv")
for name,frame in [("primary_clean_long_eligible.csv",raw),("batch_sd_clean_long_eligible.csv",sd)]:
    save_csv(frame[frame.method.isin(methods)],T/name)
task=pd.read_csv(T/"task_z.csv")
groups=task.groupby(["metric","data_type","dataset_id"])
audit=groups.agg(task_n=("task_n","first"),task_mean=("task_mean","first"),task_sample_sd=("task_sample_sd","first"),
                eligible_rows=("method","size"),reference_methods=("method",lambda v:";".join(v)),
                valid_reference_methods=("method",lambda v:";".join(task.loc[v.index].loc[task.loc[v.index,"value"].notna(),"method"]))).reset_index()
save_csv(audit,T/"task_standardization_reference_audit.csv")
removed=raw[raw.method.isin(cfg["exclude_before_standardization"])].copy()
removed["exclusion_stage"]="before_task_standardization"
save_csv(removed,T/"additional_method_exclusion_audit.csv")
checks={"status":"PASS","version":cfg["version"],"methods":N,"ranking_views":cfg["all_ranking_views"],
        "figure_views":cfg["figure_views"],"excluded_before_standardization":cfg["exclude_before_standardization"],
        "task_rows":len(task),"Accuracy_components":cfg["ranking_components"],
        "missing_component_policy":"equal available components; shared Combined metric requires both types",
        "method_palette_not_reassigned":True}
(P/"validation/type_ranking_checks.json").write_text(json.dumps(checks,indent=2))
print(json.dumps(checks))
