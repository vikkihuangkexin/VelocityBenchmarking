# Figure 4d–e

Run from the repository root:

```bash
python -m pip install -r Figure_code/figures/requirements.txt
python Figure_code/figures/ATAC/resources/run.py --output Results/Figure4_DE
```

The renderer uses Python and base R. Add `--analysis-only` to export the
numerical tables without R. Runtime is converted from seconds to minutes.
Each tile shows the median of the available runs across the three simulated
topologies for that workload. The table records the originating workbook
cells and the number of valid measurements for each tile.
