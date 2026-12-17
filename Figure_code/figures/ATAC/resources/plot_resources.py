"""Reference-compact d/e; fixed historical colors, no diagnostic layout/colorbar."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


def draw_row(fig, root, metric, bottom, height, figure_id, artists):
    cfg = json.loads((root / "config/frozen_style.json").read_text())
    layout = cfg["layout"]
    d = pd.read_csv(root / "tables/plot_values.csv", keep_default_na=False)
    d = d[d.metric == metric]
    methods = cfg["methods"]
    runtime = metric == "runtime_seconds"
    title = "Runtime (min)" if runtime else "CPU usage (GB)"
    fig.text(layout["title_x"], bottom + height * layout["title_y"], title,
             ha="center", va="center", fontsize=layout["title_fontsize"])
    fig.text(layout["panel_x"], bottom + height * layout["title_y"],
             "d." if runtime else "e.", ha="left", va="center",
             fontsize=layout["panel_fontsize"])
    for axis, x, width in [("cell", layout["cell_left"], layout["cell_width"]),
                           ("gene", layout["gene_left"], layout["gene_width"])]:
        labels = ["1K", "5K", "10K"] + (["20K"] if axis == "gene" else [])
        ax = fig.add_axes([x, bottom + height * layout["grid_bottom"],
                           width, height * layout["grid_height"]])
        ax.set_facecolor("white")
        for y, method in enumerate(methods):
            for j, label in enumerate(labels):
                r = d[(d.scan_axis == axis) & (d.method == method) &
                      (d.x_label == label)].iloc[0]
                tile = Rectangle((j + .5 - .48, y + .5 - .46), .96, .92,
                                 facecolor=r.fill_hex, edgecolor="white",
                                 linewidth=layout["tile_border_pt"])
                tile.set_gid(f"{figure_id}-{metric}-{axis}-{method}-{label}-tile")
                ax.add_patch(tile)
                text = ax.text(j + .5, y + .5, str(r.display_label),
                               ha="center", va="center", color="black",
                               fontsize=layout["value_fontsize"])
                text.set_gid(f"{figure_id}-{metric}-{axis}-{method}-{label}-value")
                artists.append(dict(figure=figure_id, metric=metric, scan_axis=axis,
                                    method=method, x_label=label, median_value=r.median_value,
                                    display_label=r.display_label, fill_hex=r.fill_hex,
                                    tile_width=.96, tile_height=.92,
                                    tile_border_pt=layout["tile_border_pt"]))
        ax.set_xlim(0, len(labels))
        ax.set_ylim(9, 0)
        ax.set_xticks([j + .5 for j in range(len(labels))], labels)
        ax.set_yticks([j + .5 for j in range(9)] if axis == "cell" else [],
                      methods if axis == "cell" else [])
        ax.tick_params(axis="both", length=0, pad=3, labelsize=layout["tick_fontsize"])
        for tick in ax.get_yticklabels():
            tick.set_fontsize(layout["method_fontsize"])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(layout["frame_color"])
            spine.set_linewidth(layout["frame_width_pt"])
        fig.text(x, bottom + height * layout["scaling_title_y"],
                 "Cell-number scaling" if axis == "cell" else "Gene-number scaling",
                 ha="left", va="center", fontsize=layout["scaling_fontsize"])


def main(root):
    cfg = json.loads((root / "config/frozen_style.json").read_text())
    plt.rcParams.update({"font.family": cfg["font"], "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.titleweight": "normal",
                         "font.weight": "normal", "text.color": "black",
                         "xtick.color": "black", "ytick.color": "black"})
    # Explicit geometry matches the compact reference intent; not the diagnostic figure.
    artists = []
    for name, metrics in [
        ("Fig4_d_runtime", ["runtime_seconds"]),
        ("Fig4_e_memory", ["cpu_ram_gb"]),
        ("Fig4_DE", ["runtime_seconds", "cpu_ram_gb"])]:
        fig = plt.figure(figsize=(cfg["width_inches"],
                                  cfg["row_height_inches"] * len(metrics)), facecolor="white")
        for i, metric in enumerate(metrics):
            draw_row(fig, root, metric, 1 - (i + 1) / len(metrics),
                     1 / len(metrics), name, artists)
        for ext in ["svg", "pdf", "png"]:
            fig.savefig(root / f"figures/{name}.{ext}", dpi=cfg["png_dpi"],
                        facecolor="white")
        plt.close(fig)
    pd.DataFrame(artists).to_csv(root / "audit/drawn_tiles.csv", index=False)
    print("Created 9 files: d, e and stacked DE; SVG text and PDF fonts editable.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
