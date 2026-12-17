from pathlib import Path
import argparse
import subprocess
import sys
import shutil

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--renderer',choices=['auto','r','python'],default='auto')
a=p.parse_args()
subprocess.run([sys.executable,str(root/'code/calculate_ranks.py'),'--root',str(root)],check=True)
if a.renderer=='r' or (a.renderer=='auto' and shutil.which('Rscript')):
    subprocess.run(['Rscript',str(root/'code/plot_reference_updated.R'),str(root)],check=True)
else:
    subprocess.run([sys.executable,str(root/'code/plot_compatible.py'),'--root',str(root)],check=True)
