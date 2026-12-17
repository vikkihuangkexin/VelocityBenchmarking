# Figure 3b usability

Run from the repository root:

```bash
python Figure_code/figures/Figure3/usability_panel/run.py --output Results/Figure3b
```

The renderer uses R with circlize and svglite. Add `--analysis-only` to
export the plotting inputs with Python and pandas. The panel uses RNA S8
observations and S7 scoring weights from `Source_data/usability/`.

The five category weights are 25% Installability, 25% Code quality, 20%
Usage guidance, 15% Maintenance, and 15% Publication quality. Each category
score is the weighted sum of its S8 subitems. Methods are ordered by their
weighted usability score.
