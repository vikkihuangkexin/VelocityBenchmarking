# Figure 2 and Supplementary Figures 2–4

Run from the repository root:

```bash
python -m pip install -r Figure_code/figures/Figure2/manuscript/requirements.txt
python Figure_code/figures/Figure2/manuscript/run.py --output Results/Figure2_manuscript --work Results/Figure2_work
```

The full run requires R with ggplot2, jsonlite, circlize, ComplexHeatmap, png,
svglite, and systemfonts. Use `--r-library PATH` to select an R package library.
Add `--analysis-only` to generate numerical tables without R.

The main analysis ranks 26 methods. Figure 2 combines real and simulated
results with equal weight for metrics available in both groups. Supplementary
Figures 2 and 3 rank their respective groups independently. TSvelo and RegVelo
are compared separately on shared real datasets.

Directional Accuracy uses angle consistency, CBDir and transition score.
Simulations also use ground-truth correlation. Supplementary Figure 4
recalculates ranks within six dataset categories. Grey cells indicate
unavailable or inapplicable ranks. The RNA matrices come from
`Source_data/measurements_raw/scRNA/`. The pairwise run similarity inputs
provide mean rescaled cosine similarity for the selected datasets. Batch-run
SD is reported as an auxiliary measure of variability.
