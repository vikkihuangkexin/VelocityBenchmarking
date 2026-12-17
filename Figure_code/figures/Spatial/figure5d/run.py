"""Render the seven-method Figure 5d runtime panel from Table S4."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from matplotlib.colors import to_hex, to_rgb


SVG = "{http://www.w3.org/2000/svg}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(repo / d) for d in ("Source_data", "Figure_code")):
        parser.error("Use a new output directory outside Source_data and Figure_code")
    data = pd.read_csv(repo / "Source_data/scalability/Spatial_runtime.csv", float_precision="round_trip")
    data = data.set_index(["method", "cells", "genes"], verify_integrity=True)
    anchors = pd.read_csv(here / "runtime_colors.csv").set_index(["axis", "method", "size"])
    ET.register_namespace("", SVG[1:-1])
    image = ET.parse(here / "layout.svg")
    group = image.getroot().find(f'{SVG}g[@id="heatmap-cells"]')
    plotted = []
    for rect in group.findall(f"{SVG}rect"):
        _, axis, method, size = rect.get("id").split("-")
        size = int(size)
        cells, genes = (size, 9836) if axis == "cells" else (1967, size)
        row = data.loc[(method, cells, genes)]
        value = row.clean_value / 60
        x, y, width, height = (float(rect.get(k)) for k in ("x", "y", "width", "height"))
        key = (axis, method, size)
        if np.isfinite(value):
            if key in anchors.index and np.isclose(anchors.loc[key, "runtime_minutes"], value, rtol=1e-12, atol=1e-12):
                fill, foreground = anchors.loc[key, ["fill", "label_color"]]
            else:
                scale = anchors.loc[axis].sort_values("runtime_minutes")
                colors = np.array([to_rgb(color) for color in scale.fill])
                positions = np.log1p(scale.runtime_minutes)
                rgb = [np.interp(np.log1p(value), positions, channel) for channel in colors.T]
                fill = to_hex(rgb)
                foreground = "#ffffff" if np.dot(rgb, [.2126, .7152, .0722]) < .54 else "#000000"
            rect.set("fill", fill)
            label = ET.SubElement(group, f"{SVG}text", {
                "id": f"value-{axis}-{method}-{size}", "class": "number",
                "x": str(x + width / 2), "y": str(y + height / 2), "style": f"fill: {foreground}",
            })
            label.text = f"{value:.1f}"
        else:
            ET.SubElement(group, f"{SVG}line", {
                "id": f"failure-{axis}-{method}-{size}", "class": "failure-diagonal",
                "x1": str(x), "y1": str(y + height), "x2": str(x + width), "y2": str(y),
                "stroke": "#000000", "stroke-width": "0.70",
            })
        plotted.append({"axis": axis, "method": method, "cells": cells, "genes": genes,
                        "runtime_minutes": value, "value_status": row.value_status,
                        "source_locator": row.source_locator, "fill": rect.get("fill")})
    output.mkdir(parents=True)
    image.write(output / "Fig5d_runtime.svg", encoding="utf-8", xml_declaration=True)
    pd.DataFrame(plotted).to_csv(output / "Fig5d_runtime_plotting.csv", index=False)


if __name__ == "__main__":
    main()
