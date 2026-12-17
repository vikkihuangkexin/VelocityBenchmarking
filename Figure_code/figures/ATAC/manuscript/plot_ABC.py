#!/usr/bin/env python3
"""Render newly computed metrics with the accepted 20261207 ABC style."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


METRICS = ["AngleConsistency", "CBDir", "TransitionScoreV1", "GroundTruthCorrelation",
           "ConsistencyScore", "ICCoh"]
TITLES = ["Angle consistency", "CBDir", "Transition score", "Ground-truth corr.",
          "Consistency score", "ICCoh"]


def read_csv(path, **kw):
    return pd.read_csv(path, float_precision="round_trip", **kw)


def main(root):
    src = root / "inputs/style"
    config = json.loads((root / "config/plot_config.json").read_text())
    for font_path in (root / "inputs/fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(font_path))
    font = config["font"]
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    font = next(candidate for candidate in (font, "Arial", "Liberation Sans", "DejaVu Sans")
                if candidate in installed)
    colors_df = read_csv(src / "config/method_colors.csv")
    colors = dict(zip(colors_df.iloc[:, 0], colors_df.iloc[:, 1]))
    req = read_csv(src / "tables/method_requirements.csv", keep_default_na=False).set_index("method")
    scores = {p: read_csv(root / f"plot_data/{p}_a_accuracy.csv") for p in ["real", "sim"]}
    raw_axes = read_csv(root / "plot_data/shared_raw_metric_axes.csv").set_index("metric")
    coords = {p: read_csv(root / f"plot_data/{p}_c_coordinates_coverage.csv") for p in scores}
    rank_data = []
    for p, data in scores.items():
        r = data[["method", "Accuracy_rank", "plot_order"]].copy()
        r["rank_bar_length"] = 10 - r.Accuracy_rank
        r["bar_left"] = 0
        r["method_color"] = r.method.map(colors)
        r.to_csv(root / f"plot_data/{p}_a_rank_bars.csv", index=False)
        rank_data.append(r.assign(group=p))
    limits = config["scatter_shared_xylim"]
    labels = read_csv(root / "config/c_label_positions.csv")
    label_positions = {(r.group, r.method): (r.label_x, r.label_y) for r in labels.itertuples()}
    style = {
        "font": font, "base_style": "Fig4_real_sim_ABC_style_revision_20261207",
        "rank_bar_encoding": "N+1-Accuracy_rank; N=9; left=0; no numeric labels/ticks",
        "b_linewidth": 4.94, "b_capstyle": "round", "c_area": "504 pt^2 * coverage",
        "scatter_shared_xylim": limits, "d_e_f": "not modified or rendered",
        "performance_source": "Source_data/measurements_raw/ATAC/measurement/summary",
    }
    (root / "config/style_revision.json").write_text(json.dumps(style, indent=2))
    plt.rcParams.update({"font.family": font, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black",
                         "axes.spines.top": True, "axes.spines.right": True,
                         "axes.edgecolor": "#747980", "axes.linewidth": .85,
                         "axes.grid": False, "savefig.facecolor": "white"})
    artist_records, text_records, artifacts, axis_records = [], [], [], []
    c_text_sets = []

    def panel_a(fig, box, scope):
        data = scores[scope].sort_values("plot_order")
        ax = fig.add_axes(box)
        ax._panel = "a_table"
        widths = [1.50, .72, .42, .65, 1.55, 1.70, 1.95]
        edges = np.r_[0, np.cumsum(widths)]
        ax.set_xlim(0, edges[-1]); ax.set_ylim(11, 0); ax.axis("off")
        fs = 8.5 if box[2]*fig.get_figwidth() < 9 else 10
        ax.add_patch(Rectangle((0, 0), edges[-1], .6, color="#7B7B7B"))
        ax.text(.04, .30, "a.", color="white", fontsize=fs+1, va="center")
        ax.text(edges[6]/2, .30, "Methods", color="white", fontsize=fs+1,
                weight="bold", ha="center", va="center")
        ax.text((edges[6]+edges[-1])/2, .30, "Rank", color="white",
                fontsize=fs+1, weight="bold", ha="center", va="center")
        headings = ["Chromatin\nvelocity", "Platform", "DL?", "RNA\ninput",
                    "ATAC input", "Additional input", "Accuracy rank"]
        for j, text in enumerate(headings):
            ax.add_patch(Rectangle((edges[j], .65), widths[j], 1.10,
                                   facecolor="#EEEEEE", edgecolor="white", lw=.6))
            ax.text((edges[j]+edges[j+1])/2, 1.2, text, ha="center", va="center",
                    fontsize=fs, weight="bold")
        for i, row in enumerate(data.itertuples()):
            y = i+1.80
            ax.add_patch(Rectangle((0, y), edges[-1], .94, facecolor=
                                   "#EFEFEF" if i % 2 == 0 else "white", edgecolor="none"))
            rq = req.loc[row.method]
            texts = [row.method, rq.platform, rq.DL, rq.RNA_input, rq.ATAC_input,
                     rq.additional_input]
            for j, text in enumerate(texts):
                ax.text(edges[j]+.055 if j == 0 else (edges[j]+edges[j+1])/2, y+.47,
                        text, ha="left" if j == 0 else "center", va="center", fontsize=fs)
        # Separate transparent axes: Rectangle widths are literally 10-rank,
        # independent of Accuracy_score, which is never read for A geometry.
        left, bottom, width, height = box
        rx = left + width*(edges[6]+.08)/edges[-1]
        rw = width*(widths[-1]-.16)/edges[-1]
        rank_ax = fig.add_axes([rx, bottom, rw, height], facecolor="none")
        rank_ax._panel = "a_rank"
        rank_ax._records = []
        rank_ax.set_xlim(0, 9.7); rank_ax.set_ylim(11, 0); rank_ax.axis("off")
        for i, row in enumerate(data.itertuples()):
            bar = Rectangle((0, i+1.99), 10-row.Accuracy_rank, .55,
                            facecolor=colors[row.method], edgecolor="black", lw=.65)
            bar.set_gid(f"a_rank_bar_{scope}_{row.method}")
            rank_ax.add_patch(bar)
            rank_ax._records.append({"panel": "a", "group": scope, "method": row.method,
                                      "bar_left": bar.get_x(), "rank": row.Accuracy_rank,
                                      "bar_length": bar.get_width(), "row": i})

    def panel_b(fig, box, scope):
        data = read_csv(root / f"plot_data/{scope}_b_raw_median_iqr.csv")
        order = scores[scope].sort_values("plot_order").method.tolist()
        metrics = [m for m in METRICS if scope == "sim" or m != "GroundTruthCorrelation"]
        left, bottom, width, height = box
        gap = .010
        cell = (width-(len(metrics)-1)*gap)/len(metrics)
        fig.text(max(.008, left-.09), bottom+height+.014, "b.", fontsize=13)
        for j, metric in enumerate(metrics):
            ax = fig.add_axes([left+j*(cell+gap), bottom, cell, height])
            ax._panel = "b"; ax._scope = scope; ax._metric = metric
            ax._records = []
            d = data[data.metric.eq(metric)].set_index("method").loc[order]
            for pos, (method, row) in enumerate(d.iterrows()):
                line, = ax.plot([row.raw_q1, row.raw_q3], [pos, pos], color=colors[method],
                                lw=4.94, solid_capstyle="round", zorder=2)
                point, = ax.plot(row.raw_median, pos, "o", ms=6.8, mfc=colors[method],
                                mec=colors[method], mew=.4, zorder=3)
                ax._records.append({"panel": "b", "group": scope, "method": method,
                    "metric": metric, "q1": line.get_xdata()[0], "q3": line.get_xdata()[1],
                    "median": point.get_xdata()[0], "row": pos,
                    "linewidth": line.get_linewidth(), "capstyle": line.get_solid_capstyle()})
            ax.set_ylim(8.8, -.8)
            ax.set_yticks(np.arange(9), order if j == 0 else [""]*9, fontsize=10)
            ax.tick_params(axis="y", length=0, pad=5)
            lo, hi = raw_axes.loc[metric, ["x_min", "x_max"]].astype(float)
            ax.set_xlim(lo, hi)
            ticks = MaxNLocator(3).tick_values(lo, hi)
            ax.set_xticks(ticks[(ticks >= lo) & (ticks <= hi)])
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(axis="x", color="#E2E5E7", lw=.65)
            ax.set_title(TITLES[METRICS.index(metric)], fontsize=10.5, pad=8, loc="center")
        fig.text(left+width/2, bottom-.05, "Raw metric value", ha="center", fontsize=11)

    def panel_c(fig, box, scope):
        ax = fig.add_axes(box)
        ax._panel = "c"; ax._scope = scope; ax._records = []
        ax.set_xlim(limits); ax.set_ylim(limits); ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color="#B8BEC2", lw=.8); ax.axvline(0, color="#B8BEC2", lw=.8)
        ax.grid(color="#E5E7E9", lw=.65); ax.set_axisbelow(True)
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_xlabel("Directionality / Accuracy", fontsize=11, labelpad=8)
        ax.set_ylabel("Consistency score", fontsize=11, labelpad=7)
        ax.text(-.12, 1.03, "c.", transform=ax.transAxes, fontsize=13)
        texts = []
        for row in coords[scope].itertuples():
            point = ax.scatter(row.Accuracy_score, row.Consistency_score,
                s=row.marker_area_pt2, color=colors[row.method], alpha=.88,
                edgecolors=colors[row.method], lw=.7, zorder=3)
            ax._records.append({"panel": "c", "group": scope, "method": row.method,
                "x": point.get_offsets()[0, 0], "y": point.get_offsets()[0, 1],
                "marker_area_pt2": point.get_sizes()[0]})
            tx, ty = label_positions[(scope, row.method)]
            ax.annotate("", xy=(row.Accuracy_score, row.Consistency_score), xytext=(tx, ty),
                        arrowprops={"arrowstyle": "-", "color": "#7C858B", "lw": .65}, zorder=2)
            texts.append(ax.text(tx, ty, row.method, ha="center", va="center",
                fontsize=10 if box[2]*fig.get_figwidth() > 4.2 else 9.1, zorder=4))
        c_text_sets.append(texts)

    def export(fig, name):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            artist_records.extend({"figure": name, **r} for r in getattr(ax, "_records", []))
            if getattr(ax, "_panel", "") in ["b", "c"]:
                bb = ax.get_window_extent()
                axis_records.append({"figure": name, "panel": ax._panel, "group": ax._scope,
                    "metric": getattr(ax, "_metric", ""), "xmin": ax.get_xlim()[0],
                    "xmax": ax.get_xlim()[1], "ymin": ax.get_ylim()[0], "ymax": ax.get_ylim()[1],
                    "width_px": bb.width, "height_px": bb.height})
            if getattr(ax, "_panel", "") in ["a_table", "a_rank"]:
                assert not any(re.search(r"\d", t.get_text()) for t in ax.texts)
                assert not any(t.get_text() == "Score" for t in ax.texts)
                if ax._panel == "a_rank": assert not ax.axison and not ax.texts
        for txt in fig.findobj(match=Text):
            if not txt.get_visible() or not txt.get_text().strip(): continue
            bb = txt.get_window_extent(renderer)
            if txt.get_clip_on() and txt.get_clip_box() is not None:
                bb = bb.intersection(bb, txt.get_clip_box())
                if bb is None: continue
            outside = bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.x1+1 or bb.y1 > fig.bbox.y1+1
            text_records.append({"figure": name, "text": txt.get_text(), "outside_canvas": outside})
        for texts in c_text_sets:
            if texts and texts[0].figure is fig:
                for i, a in enumerate(texts):
                    for b in texts[i+1:]:
                        assert not a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)), (
                            name, a.get_text(), b.get_text())
        for ext in ["png", "pdf", "svg"]:
            path = root / f"figures/{name}.{ext}"; fig.savefig(path, dpi=300)
            artifacts.append({"figure": name, "format": ext, "bytes": path.stat().st_size})
        plt.close(fig)

    for scope, title in [("real", "Real multiome"), ("sim", "Ordinary scMultiSim")]:
        fig = plt.figure(figsize=(14, 14))
        fig.text(.035, .972, title, fontsize=17, weight="bold")
        panel_a(fig, [.035, .545, .595, .39], scope)
        panel_c(fig, [.705, .585, .275, .275], scope)
        panel_b(fig, [.135, .14, .845, .315], scope)
        export(fig, f"Fig4_{scope}_ABC")
        fig = plt.figure(figsize=(11.8, 5.6))
        panel_a(fig, [.025, .045, .95, .90], scope); export(fig, f"Fig4_{scope}_a")
        fig = plt.figure(figsize=(14, 5.8))
        panel_b(fig, [.135, .16, .845, .73], scope); export(fig, f"Fig4_{scope}_b")
        fig = plt.figure(figsize=(6.2, 6.2))
        panel_c(fig, [.17, .16, .75, .75], scope); export(fig, f"Fig4_{scope}_c")
    pd.DataFrame(artist_records).to_csv(root / "audit/style_artist_values.csv", index=False)
    pd.DataFrame(axis_records).to_csv(root / "audit/style_axis_geometry.csv", index=False)
    pd.DataFrame(text_records).to_csv(root / "audit/style_text_bounds.csv", index=False)
    pd.DataFrame(artifacts).to_csv(root / "audit/figure_artifacts.csv", index=False)
    assert not pd.DataFrame(text_records).outside_canvas.any()
    print(f"Exported {len(artifacts)} new-metric ABC files; d/e/f not rendered.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
