"""Execute supplied finalized category calculation and R ComplexHeatmap renderer."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import pandas as pd


STEM="SuppFig4_category_ranks_updated_20261214"


def run(root,r_library=None):
    root=Path(root)
    env=os.environ.copy()
    if r_library:
        env["R_LIBS_USER"]=str(r_library)
    result=subprocess.run([sys.executable,str(root/"suppfig4/run.py"),"--renderer","r"],
                          env=env,capture_output=True,text=True)
    (root/"logs/SuppFig4_calculate_render.log").write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    src=root/"suppfig4/figures"
    for suffix in [".png",".pdf",".svg","_plotting.csv"]:
        shutil.copyfile(src/("Supplementary_Fig4"+suffix),root/"figures"/(STEM+suffix))
    for filename in ["R_sessionInfo.txt","renderer.json"]:
        shutil.copyfile(src/filename,root/"logs"/("SuppFig4_"+filename))
    main=pd.read_csv(root/"figure_index.csv")
    heat=pd.DataFrame([dict(figure=STEM,view="Six categories",width_inches=14,
                            height_inches=4.5,n_rows=6,n_columns=28)])
    pd.concat([main,heat],ignore_index=True).to_csv(root/"all_figure_index.csv",index=False)
    return json.loads((root/"suppfig4/tables/validation.json").read_text())
