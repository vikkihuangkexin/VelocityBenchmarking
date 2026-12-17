"""Independent numeric and actual-render checks for the three requested figures."""
from pathlib import Path
import csv
from decimal import Decimal
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image
import fitz


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                               rtol=2e-11, atol=2e-12, equal_nan=True)


def validate(root):
    root = Path(root)
    read = lambda name: pd.read_csv(root / name)
    checks = []
    provenance = json.loads((root / "inputs/source_provenance.json").read_text())
    for item in provenance["files"]:
        p = root / item["package_path"]
        assert p.stat().st_size == item["bytes"] and sha(p) == item["sha256"], p
    checks.append(f'{len(provenance["files"])} frozen source files match byte counts and SHA256')
    methods = read("inputs/methods_26.csv").sort_values("method_order").method.tolist()
    assert len(methods) == 26 and not set(methods) & {"TSvelo", "RegVelo"}
    cells = read("tables/all_measurement_cells_long.csv")
    for source, frame in cells.groupby("source_path"):
        matrix = list(csv.reader(io.StringIO((root / source).read_text(encoding="utf-8-sig"))))
        for row in frame.itertuples():
            loc = re.fullmatch(r"row=(\d+);column=(\d+);header=(.*)", row.source_locator)
            ri, ci = int(loc[1])-1, int(loc[2])-1
            assert matrix[0][ci] == loc[3]
            token = matrix[ri][ci].strip()
            if token.casefold() in {"", "na", "nan", "n/a", "none", "null", "error"}:
                assert pd.isna(row.clean_value)
            else:
                assert float(token) == row.clean_value or math.isclose(
                    float(token), row.clean_value, rel_tol=2e-15, abs_tol=1e-15)
    assert not cells[cells.data_type.eq("simulation")].method.isin(["TSvelo", "RegVelo"]).any()
    checks.append(f"{len(cells)} parsed cells trace back to exact source row, column and value")
    primary = read("tables/task_z.csv")
    assert set(primary.method) == set(methods)
    for _, frame in primary.groupby(["metric", "data_type", "dataset_id"]):
        vals = frame.value.dropna().tolist()
        n = len(vals)
        mean = math.fsum(vals)/n if n else math.nan
        sd = math.sqrt(math.fsum((v-mean)**2 for v in vals)/(n-1)) if n > 1 else math.nan
        expected = [(v-mean)/sd if pd.notna(v) and sd > 0 else math.nan for v in frame.value]
        close(expected, frame.z)
        close([mean]*len(frame), frame.task_mean)
        close([sd]*len(frame), frame.task_sample_sd)
    checks.append("Main26 task z independently checked with sample SD (ddof=1)")
    summary = read("tables/metric_summary_5050.csv")
    shared = {"Angle consistency", "CBDir", "Transition V1", "Consistency score", "ICCoh"}
    for row in summary.itertuples():
        q = primary[primary.method.eq(row.method) & primary.metric.eq(row.metric)]
        for typ in ["real", "simulation"]:
            x = q[q.data_type.eq(typ)]
            vals = x.value.dropna()
            close(getattr(row, typ+"_raw_mean"), vals.mean())
            close(getattr(row, typ+"_raw_se"), vals.std(ddof=1)/math.sqrt(len(vals)) if len(vals)>1 else math.nan)
            close(getattr(row, typ+"_score"), x.z.mean())
        close(row.score, .5*row.real_score+.5*row.simulation_score if row.metric in shared else row.simulation_score)
        close(row.combined_raw_mean, .5*row.real_raw_mean+.5*row.simulation_raw_mean if row.metric in shared else row.simulation_raw_mean)
        close(row.combined_raw_se, math.hypot(row.real_raw_se,row.simulation_raw_se)/2 if row.metric in shared else row.simulation_raw_se)
    for view, field in [("Real", "real_score"), ("Simulation", "simulation_score"), ("Combined", "score")]:
        components = ["Angle consistency", "CBDir", "Transition V1"]
        if view != "Real":
            components += ["Ground-truth correlation"]
        rank = read(f"tables/accuracy_scores_ranks_{view}.csv")
        for row in rank.itertuples():
            q = summary[summary.method.eq(row.method) & summary.metric.isin(components)]
            close(row.Accuracy, q[field].mean())
            assert row.Accuracy_n_components == q[field].notna().sum()
            saved=rank[rank.method.eq(row.method)].iloc[0]
            for component in components:
                slug=component.replace(" ","_").replace("-","_")
                value=q[q.metric.eq(component)][field].iloc[0]
                close(saved["component_"+slug],value)
                close(saved["effective_weight_"+slug],
                      1/q[field].notna().sum() if pd.notna(value) else math.nan)
        close(rank.Accuracy_rank, rank.Accuracy.rank(ascending=False, method="average"))
        close(rank.Accuracy_reversed_rank, 27-rank.Accuracy_rank)
        assert len(rank) == 26
    checks.append("All raw means/SE, 50:50 composites, Accuracy components, weights and average-tie ranks checked")
    sd = read("tables/batch_SD_task_normalized.csv")
    assert "Performance under downsampling" not in set(sd.metric)
    assert sd.metric.nunique() == 6 and sd.method.nunique() == 9
    for _, frame in sd.groupby(["metric", "data_type", "dataset_id"]):
        close(frame.normalized_SD_z, (frame.raw_sd-frame.raw_sd.mean())/frame.raw_sd.std(ddof=1))
    ds = sd.groupby(["method", "data_type", "dataset_id"]).normalized_SD_z.mean()
    type_sd = ds.groupby(["method", "data_type"]).mean()
    composite = read("tables/batch_SD_normalized_method_summary.csv")
    for row in composite.itertuples():
        for typ in ["real", "simulation"]:
            close(getattr(row, typ+"_score"), type_sd.get((row.method,typ), math.nan))
        close(row.combined_score, .5*row.real_score+.5*row.simulation_score)
    checks.append("Relative SD: 9 measured methods, 6 components, dataset-first aggregation; downsampling SD excluded")
    pair = read("tables/paired_real/paired_raw_long.csv")
    pair_summary = read("tables/paired_real/metric_summary.csv")
    pair_tasks = read("tables/paired_real/task_z.csv")
    for metric in shared:
        raw = cells[cells.source_kind.eq("summary") & cells.data_type.eq("real") &
                    cells.metric.eq(metric) & cells.method.isin(["TSvelo","RegVelo"])]
        wide = raw.pivot(index="dataset_id",columns="method",values="clean_value").dropna()
        selected = pair[pair.metric.eq(metric)]
        assert set(selected.dataset_id) == set(wide.index)
        assert all(selected.groupby("dataset_id").method.nunique().eq(2))
        for method in ["TSvelo", "RegVelo"]:
            q = pair_summary[pair_summary.metric.eq(metric) & pair_summary.method.eq(method)].iloc[0]
            v = wide[method]
            close(q.raw_mean, v.mean())
            close(q.raw_se, v.std(ddof=1)/math.sqrt(len(v)))
        for row in pair_tasks[pair_tasks.metric.eq(metric)].itertuples():
            d = wide.loc[row.dataset_id,"TSvelo"]-wide.loc[row.dataset_id,"RegVelo"]
            z = (math.copysign(1,d)/math.sqrt(2) if d != 0 else math.nan)
            if row.method == "RegVelo":
                z = -z
            close(row.z, z)
    pair_rank = read("tables/paired_real/accuracy_scores_ranks_Real.csv")
    for row in pair_rank.itertuples():
        comp = pair_tasks[pair_tasks.method.eq(row.method) &
                          pair_tasks.metric.isin(["Angle consistency","CBDir","Transition V1"])]
        scores = comp.groupby("metric").z.apply(lambda s: math.fsum(s.dropna())/s.notna().sum())
        close(row.Accuracy, scores.mean())
    close(pair_rank.Accuracy_rank, pair_rank.Accuracy.rank(ascending=False,method="average"))
    checks.append("Paired2 common-valid real datasets, means/SE and stable pair z/ranks independently checked")
    corr = pd.read_csv(root/"tables/correlation_display_values.csv",dtype=str,keep_default_na=False)
    mappings = {}
    for view, suffix in [("Real","real"),("Simulation","sim")]:
        q = pd.read_csv(root/f"inputs/correlation/multirun_pairwise_revision3_summary_{suffix}.csv",dtype=str)
        mappings[view] = dict(zip(q.tool_name, q.mean_pairwise_rescaled_cosine))
    for row in corr.itertuples():
        r, s = mappings["Real"].get(row.method), mappings["Simulation"].get(row.method)
        val = ((Decimal(r)+Decimal(s))/2 if r and s else None) if row.view == "Combined" else (
            Decimal(mappings[row.view][row.method]) if row.method in mappings[row.view] else None)
        assert row.label == (f"{val:.6f}" if val is not None else "NA")
        if val is not None:
            assert Decimal(row.mean_pairwise_rescaled_cosine) == val
    baseline = read("inputs/baseline/plotting_all_views.csv")
    palette = read("inputs/config/method_colors.csv").set_index("method").hex.to_dict()
    index = read("figure_index.csv")
    geometry = []
    for rec in index.itertuples():
        view, stem = rec.view, rec.figure
        plot = read(f"figures/{stem}_plotting.csv")
        metric_rows = plot[plot.plot_role.isin(["metric","primary","secondary","paired_metric"])]
        # Some historical plotters use the general metric role for both groups.
        metric_rows = plot[plot.metric.isin(summary.metric.unique()) & plot.value.notna()]
        for row in metric_rows.itertuples():
            if row.method in methods:
                ref = summary[summary.method.eq(row.method)&summary.metric.eq(row.metric)].iloc[0]
                prefix = {"Real":"real","Simulation":"simulation","Combined":"combined"}[view]
                close(row.value, ref[prefix+"_raw_mean"])
                close(row.se, ref[prefix+"_raw_se"])
        limits = baseline[baseline.baseline_view.eq(view)&baseline.scale_min.notna()].groupby("metric")[["scale_min","scale_max"]].agg({"scale_min":"min","scale_max":"max"})
        old_geometry=baseline[baseline.baseline_view.eq(view)&baseline.scale_min.notna()]
        for metric in limits.index:
            before=old_geometry[old_geometry.metric.eq(metric)].iloc[0]
            after=plot[plot.metric.eq(metric)&plot.scale_min.notna()].iloc[0]
            close(after.panel_width_inches,before.panel_width_inches)
            close(after.panel_left_inches,before.panel_left_inches)
        override = json.loads((root/"inputs/authorized_overrides.json").read_text())
        for metric, lim in limits.iterrows():
            q = plot[plot.metric.eq(metric) & plot.scale_min.notna()]
            lo = override["Real_CBDir_lower"] if view=="Real" and metric=="CBDir" else lim.scale_min
            close(q.scale_min, [lo]*len(q)); close(q.scale_max,[lim.scale_max]*len(q))
        actual = read(f"validation/{view}_actual_main26_ggplot_bars.csv")
        errors = read(f"validation/{view}_actual_main26_ggplot_errorbars.csv")
        rank = read(f"tables/accuracy_scores_ranks_{view}.csv")
        pos = dict(zip(rank.method,27-rank.display_order))
        for row in actual.itertuples():
            ref = summary[summary.method.eq(row.method)&summary.metric.eq(row.metric)].iloc[0]
            prefix={"Combined":"combined","Real":"real","Simulation":"simulation"}[view]
            close(row.actual_mean, ref[prefix+"_raw_mean"])
            assert row.actual_fill.upper()==palette[row.method].upper()
            assert row.actual_factor_position==pos[row.method]
        for row in errors.itertuples():
            ref = summary[summary.method.eq(row.method)&summary.metric.eq(row.metric)].iloc[0]
            prefix={"Combined":"combined","Real":"real","Simulation":"simulation"}[view]
            close([row.lower,row.upper],[ref[prefix+"_raw_mean"]-ref[prefix+"_raw_se"],ref[prefix+"_raw_mean"]+ref[prefix+"_raw_se"]])
        if view != "Simulation":
            actual_pair = read(f"validation/{view}_actual_pair_ggplot_layers.csv")
            for row in actual_pair.itertuples():
                ref=pair_summary[pair_summary.method.eq(row.method)&pair_summary.metric.eq(row.metric)].iloc[0]
                close([row.actual_mean,row.lower,row.upper],[ref.raw_mean,ref.raw_mean-ref.raw_se,ref.raw_mean+ref.raw_se])
        svg = ET.parse(root/f"figures/{stem}.svg").getroot()
        assert not any(e.tag.endswith("image") for e in svg.iter())
        texts = [e for e in svg.iter() if e.tag.endswith("text")]
        text_values = ["".join(e.itertext()) for e in texts]
        assert texts and all(m in text_values for m in methods)
        if view=="Simulation":
            assert not any("TSvelo" in s or "RegVelo" in s for s in text_values)
        else:
            assert all(m in text_values for m in ["TSvelo","RegVelo"])
        q = corr[corr.view.eq(view) & corr.method.isin(methods if view=="Simulation" else methods+["TSvelo","RegVelo"])]
        plotted = plot[plot.plot_role.eq("batch_run_correlation")]
        assert len(plotted)==(26 if view=="Simulation" else 28)
        for row in q.itertuples():
            pr = plotted[plotted.method.eq(row.method)].iloc[0]
            # Verify literal six-decimal label in actual SVG at the saved coordinates.
            matches=[e for e in texts if "".join(e.itertext())==row.label and
                     abs(float(e.attrib.get("x",-999))-pr.PDF_x_center_points)<.02 and
                     abs(float(e.attrib.get("y",-999))-pr.PDF_y_center_points)<5]
            assert len(matches)==1,(view,row.method,row.label)
            assert "9.00px" in matches[0].attrib.get("style","")
            # All panels and new numeric column share one row centre per method.
            yy=plot[plot.method.eq(row.method)].y_inches.dropna().to_numpy()
            close(yy,[pr.y_inches]*len(yy))
        prefix={"Combined":"combined","Real":"real","Simulation":"simulation"}[view]
        for method in methods:
            sdrow=plot[plot.method.eq(method)&plot.plot_role.eq("normalized_SD")].iloc[0]
            value=composite[composite.method.eq(method)][prefix+"_score"].iloc[0]
            close(sdrow.value,value)
            label=("0" if value==0 else f"{value:.3g}") if np.isfinite(value) else "NA"
            matches=[e for e in texts if "".join(e.itertext())==label and
                     abs(float(e.attrib.get("x",-999))-sdrow.PDF_x_center_points)<.02 and
                     abs(float(e.attrib.get("y",-999))-sdrow.PDF_y_center_points)<5]
            assert len(matches)==1,(view,method,label)
        expected_width={"Real":17.56,"Combined":20.62,"Simulation":20.62}[view]
        close(rec.width_inches,expected_width)
        with Image.open(root/f"figures/{stem}.png") as im:
            assert abs(im.width-expected_width*300)<=1 and abs(im.height-rec.height_inches*300)<=1
            assert all(abs(d-300)<.001 for d in im.info["dpi"])
            dimensions=im.size
        with fitz.open(root/f"figures/{stem}.pdf") as pdf:
            assert len(pdf)==1
            page=pdf[0]
            np.testing.assert_allclose([page.rect.width,page.rect.height],
                                       [rec.width_inches*72,rec.height_inches*72],atol=1,rtol=0)
            assert len(page.get_images())==0 and len(page.get_drawings())>100
            assert all(pdf.extract_font(font[0])[3] for font in page.get_fonts())
        geometry.append(dict(view=view,dimensions=dimensions,width_inches=expected_width,
                             height_inches=rec.height_inches,svg_text_elements=len(texts)))
    checks.append("Actual ggplot bars/errors, palette, row centres and frozen axes match numeric tables")
    checks.append("Correlation values, literal 6-decimal SVG labels and 9-point font verified; missing entries remain NA")
    checks.append("Relative-SD numeric values and actual SVG text labels match the 03-input composite, including NA")
    checks.append("3 PNGs at 300 dpi; 3 vector PDFs with embedded fonts/no raster; 3 editable-text SVGs/no raster")
    gate=json.loads((root/"validation/axis_range_gate.json").read_text())
    assert gate["status"]=="PASS" and gate["authorized_axis_changes"]==1 and gate["exceedances"]==0
    result=dict(status="PASS",checks=checks,geometry=geometry,
                caveats=["Run similarity covers one dataset per type and is not used for Accuracy.",
                         "Relative SD covers nine measured methods, with available-case components.",
                         "Lower paired-real ranks cannot be compared numerically with upper26 ranks.",
                         "Frozen unverified method metadata remains unverified; SuppFig4 uses corrected TableS3 mapping."])
    (root/"validation/validation_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    validate(ap.parse_args().root)
