# Figure 5d runtime

Run from the repository root:

```bash
python -m pip install -r Figure_code/figures/requirements.txt
python Figure_code/figures/Spatial/figure5d/run.py --output Results/Figure5d
```

The renderer converts Table S4 runtimes from seconds to minutes and exports an
editable SVG and a plotting CSV with workbook cell references. It shows all
seven spatial methods, including spaVelo and STT. The cell scan fixes the
gene count at 9,836. The gene scan fixes the cell count at 1,967. A diagonal
marks a missing runtime. CPU RAM measurements are available in the
[shared spatial resource workflow](../).
