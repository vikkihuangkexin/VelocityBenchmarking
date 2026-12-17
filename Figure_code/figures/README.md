# Figure reproduction

| Manuscript figure | Reproduction workflow |
|---|---|
| Figure 2 and Supplementary Figures 2–4 | [RNA scientific metrics](Figure2/manuscript/) |
| Figure 3b | [RNA usability panel](Figure3/usability_panel/) |
| Figure 4a–c and corresponding scMultiSim panels | [Multiome scientific metrics](ATAC/manuscript/) |
| Figure 4d–e | [Multiome runtime and CPU RAM](ATAC/resources/) |
| Figure 5d | [Spatial runtime](Spatial/figure5d/) |

The updated multimodal workflows are:

```bash
python -m pip install -r Figure_code/figures/requirements.txt
python Figure_code/figures/ATAC/run.py
python Figure_code/figures/Spatial/run.py
```

Both use plot_benchmark.py and the current shared calculation engine. They read
Source_data and current independently verified Results, and export PDF, SVG,
300-dpi PNG, numerical figure tables, and validation metadata. Their local
READMEs document panels, methods, auxiliary data, and output options.
