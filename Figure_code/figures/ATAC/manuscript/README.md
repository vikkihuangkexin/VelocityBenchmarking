# Figure 4a–c and simulated multiome panels

Run from the repository root:

```bash
python -m pip install -r Figure_code/figures/requirements.txt
python Figure_code/figures/ATAC/manuscript/run.py --output Results/Figure4_ABC
```

The command renders the main real multiome panels and their corresponding
scMultiSim panels. Add `--analysis-only` for the numerical and plotting
tables. Each view computes its own Accuracy ranks from task-standardized
directional metrics. Real-data Accuracy uses angle consistency, CBDir, and
transition score. Simulated-data Accuracy also uses ground-truth correlation.
Panel b shows raw medians and interquartile ranges. Panel c shows Accuracy
versus Consistency, with area proportional to measurement coverage.

The simulation inputs retain all 25 datasets. DynaVelo has no reported
values for six metrics on datasets 13, 16, and 18. These entries are marked
`NA` in `Source_data/measurements_raw/ATAC/measurement/summary/`.
