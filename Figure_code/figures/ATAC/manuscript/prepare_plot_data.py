#!/usr/bin/env python3
"""Build numerical inputs for the multiome manuscript panels."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

METRICS=["AngleConsistency","CBDir","TransitionScoreV1","GroundTruthCorrelation",
         "ConsistencyScore","ICCoh"]


def read(path,**kw):
    return pd.read_csv(path,float_precision="round_trip",**kw)


def main(root):
    s=read(root/"tables/metric_raw_and_standardized_summary.csv")
    req=read(root/"inputs/style/tables/method_requirements.csv",keep_default_na=False)
    color_df=read(root/"inputs/style/config/method_colors.csv")
    colors=dict(zip(color_df.iloc[:,0],color_df.iloc[:,1]))
    shutil.copyfile(root / "config/shared_raw_metric_axes.csv", root / "plot_data/shared_raw_metric_axes.csv")
    for prefix,scope in [("real","real"),("sim","ordinary_sim")]:
        score_file=root/f"tables/{prefix}_accuracy_scores_ranks.csv"
        scores=read(score_file).sort_values("plot_order")
        shutil.copyfile(score_file,root/f"plot_data/{prefix}_a_accuracy.csv")
        scores.merge(req,on="method",validate="one_to_one").to_csv(
            root/f"plot_data/{prefix}_a_requirements_accuracy.csv",index=False)
        part=s[s.data_type.eq(scope)].merge(
            scores[["method","Accuracy_rank","plot_order"]],on="method",validate="many_to_one")
        part["metric_order"]=part.metric.map(dict(zip(METRICS,range(6))))
        part["applicability"]="applicable"
        if prefix=="real":
            part=pd.concat([part,pd.DataFrame({
                "method":scores.method,"metric":"GroundTruthCorrelation","data_type":scope,
                "metric_order":3,"Accuracy_rank":scores.Accuracy_rank,
                "plot_order":scores.plot_order,"applicability":"not_applicable"})],ignore_index=True)
        part.sort_values(["metric_order","plot_order"]).to_csv(
            root/f"plot_data/{prefix}_b_raw_median_iqr.csv",index=False)
        cmeans=s[s.data_type.eq(scope)&s.metric.isin(["ConsistencyScore","ICCoh"])].pivot(
            index="method",columns="metric",values="standardized_mean")
        cov=s[s.data_type.eq(scope)].groupby("method").agg(
            coverage_numerator=("n_valid","sum"),coverage_denominator=("n_eligible","sum"))
        c=scores.merge(cmeans,left_on="method",right_index=True,validate="one_to_one")
        c["Consistency_score"]=c.method.map(cmeans.mean(axis=1,skipna=False))
        c=c.merge(cov,left_on="method",right_index=True,validate="one_to_one")
        c["coverage"]=c.coverage_numerator/c.coverage_denominator
        c["marker_area_pt2"]=504*c.coverage
        c["label"]=c.method
        c["method_color"]=c.method.map(colors)
        c.to_csv(root/f"plot_data/{prefix}_c_coordinates_coverage.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    main(p.parse_args().root)
