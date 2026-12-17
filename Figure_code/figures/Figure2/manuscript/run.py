"""Recompute Figure 2 and Supplementary Figures 2–4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--r-library")
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    output, work = args.output.resolve(), args.work.resolve()
    for path in (output, work):
        if path.exists() or any(path.is_relative_to(repo / prefix) for prefix in ("Source_data", "Figure_code")):
            parser.error("Choose new output and work directories outside Source_data and Figure_code")
    if output.is_relative_to(work) or work.is_relative_to(output):
        parser.error("Choose separate output and work directories")
    if not args.analysis_only and shutil.which("Rscript") is None:
        parser.error("Rscript is required to render the panels. Use --analysis-only for tables.")
    output.mkdir(parents=True)
    work.mkdir(parents=True)
    for folder in ("inputs", "code", "suppfig4"):
        shutil.copytree(here / folder, output / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    measurement = repo / "Source_data/measurements_raw/scRNA/measurement"
    stage = output / "inputs/scRNA_measurements"
    (stage / "downsampling").mkdir(parents=True)
    heatmap_inputs = output / "suppfig4/inputs"
    shutil.copyfile(output / "inputs/methods_26.csv", heatmap_inputs / "methods_26.csv")
    directionality = {"AngleConsistency", "CBDir", "TransitionScore", "GroundTruthCorrelation"}
    for group in ("summary", "std", "downsampling"):
        for source in sorted((measurement / group).glob("*.csv")):
            destination = (stage / "downsampling" if group == "downsampling" else stage) / source.name
            shutil.copyfile(source, destination)
            if group == "summary" and source.name.split("_", 1)[0] in directionality:
                shutil.copyfile(source, heatmap_inputs / source.name)
    provenance = {"files": [
        {"package_path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size,
         "sha256": sha256(path.read_bytes()).hexdigest()}
        for path in sorted(output.rglob("*")) if path.is_file()
    ]}
    (output / "inputs/source_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    subprocess.run([sys.executable, str(output / "code/recompute.py"), "--root", str(output),
                    "--runtime", str(work / "calculation")], check=True)
    gate = json.loads((output / "validation/axis_range_gate.json").read_text())
    if gate["status"] != "PASS":
        raise ValueError("A plotted interval exceeds the approved axis limits")
    if args.analysis_only:
        subprocess.run([sys.executable, str(output / "suppfig4/code/calculate_ranks.py"),
                        "--root", str(output / "suppfig4")], check=True)
        return
    sys.path.insert(0, str(output / "code"))
    from render import render
    from render_heatmap import run as render_heatmap
    from summarize import run as summarize
    from validate import validate
    from validate_heatmap import validate as validate_heatmap

    render(output, work / "render", args.r_library)
    render_heatmap(output, args.r_library)
    summarize(output)
    validate(output)
    validate_heatmap(output)


if __name__ == "__main__":
    main()
