# Spatial-velocity benchmark methods

Spatial RNA velocity methods. Each folder holds one entry script and its `README.md`.

| Method | Entry point |
|---|---|
| cell2fate | `cell2fate/run_cell2fate.py` |
| SDEvelo | `SDEvelo/SDEvelo.py` |
| spaVelo | `spaVelo/spaVelo.py` |
| STEER | `STEER/STEER.py` |
| STT | `STT/STT.py` |
| TopoVelo | `TopoVelo/topovelo.py` |
| veloAgent | `veloAgent/veloAgent.py` |

## Input

One h5ad with `layers["spliced"]`, `layers["unspliced"]` and `obsm["spatial"]`. STEER also
requires a cell-type column; the exact requirement of each method is in its README.

## Output

`<output-dir>/<dataset-name>/<stem>.h5ad` with the velocity in `layers["velocity"]`; the
native key of the method is preserved when it has one.

## Usage

```bash
python Spatial/<Tool>/<entry>.py --input spatial.h5ad --output-dir results
```

## Notes

- `spaVelo`, `STEER` and `veloAgent` need their upstream checkout; point `--repo-dir` or
  `SPAVELO_REPO_DIR` / `--protein-data-dir` / `VELOAGENT_PROTEIN_DIR` at it.
- `TopoVelo` installs as a package, so no checkout path is required.
- Batch drivers live in the repository `Batch_run/` folder.
