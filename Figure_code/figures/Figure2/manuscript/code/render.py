"""Stage only finalized plotting inputs and run the three requested R renders."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import time

import pandas as pd


def render(root, work, r_library=None):
    root, work = Path(root), Path(work)
    source = root / "code/original/plot_main_figures.R"
    original = source.read_text()
    target = "scale_x_discrete(limits=rev(order),drop=FALSE)+coord_flip()+"
    replacement = (
        "scale_x_discrete(limits=rev(order),drop=FALSE)+"
        "scale_y_continuous(limits=limit_for(metric,view),expand=expansion(mult=0))+coord_flip()+"
    )
    assert original.count(target) == 1
    fixed = original.replace(target, replacement)
    env = os.environ.copy()
    if r_library:
        env["R_LIBS_USER"] = str(r_library)
    figures, runtime = [], {}
    for view in ["Combined", "Real", "Simulation"]:
        run = work / view
        assert not run.exists(), "Use a new render work directory"
        base = run / "reference/baseline26"
        for directory in [base / "tables", base / "code", base / "config",
                          run / "tables", run / "logs", run / "figures"]:
            directory.mkdir(parents=True, exist_ok=True)
        (base / "code/plot_main_figures.R").write_text(fixed)
        for path in (root / "inputs/config").glob("*"):
            shutil.copyfile(path, base / "config" / path.name)
        for name in ["accuracy_scores_ranks.csv", "accuracy_scores_ranks_Combined.csv",
                     "accuracy_scores_ranks_Real.csv", "accuracy_scores_ranks_Simulation.csv",
                     "metric_summary_5050.csv", "batch_sd_numeric_accuracy_order.csv",
                     "batch_SD_normalized_method_summary.csv"]:
            shutil.copyfile(root / "tables" / name, base / "tables" / name)
        shutil.copyfile(root / "inputs/method_information_verified.csv",
                        base / "tables/method_information_verified.csv")
        if view == "Simulation":
            for name in ["accuracy_scores_ranks_Simulation.csv"]:
                shutil.copyfile(root / "tables" / name, run / "tables" / name)
        else:
            for path in (root / "tables/paired_real").glob("*.csv"):
                shutil.copyfile(path, run / "tables" / path.name)
            shutil.copyfile(
                root / "inputs/original28_method_information_verified.csv",
                run / "reference/original28_method_information_verified.csv",
            )
        start = time.monotonic()
        result = subprocess.run(
            ["Rscript", "--vanilla", str(root / "code/render_updated.R"), str(run), str(root), view],
            env=env, capture_output=True, text=True,
        )
        (root / "logs" / f"{view}_render.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(view + ":\n" + result.stdout + result.stderr)
        runtime[view] = round(time.monotonic() - start, 3)
        index = pd.read_csv(run / "figure_index.csv")
        figures.append(index)
        for path in (run / "tables").glob("actual_*.csv"):
            shutil.copyfile(path, root / "validation" / f"{view}_{path.name}")
        for path in (run / "logs").glob("*"):
            shutil.copyfile(path, root / "logs" / f"{view}_{path.name}")
    pd.concat(figures, ignore_index=True).to_csv(root / "figure_index.csv", index=False)
    (root / "validation/render_times.json").write_text(json.dumps(runtime, indent=2) + "\n")
    return runtime
