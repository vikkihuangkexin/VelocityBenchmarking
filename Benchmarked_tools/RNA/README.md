# RNA-velocity benchmark methods

Single-modality RNA velocity methods. Each folder holds one entry script and its
`README.md`, following the same interface as the rest of `Benchmarked_tools/`.

| Method | Entry point |
|---|---|
| cellDancer | `cellDancer/celldancer.py` |
| DeepCycle | `DeepCycle/DeepCycle.py` |
| DeepKINET | `DeepKINET/DeepKINET.py` |
| DeepVelo | `DeepVelo/DeepVelo.py` |
| Dynamo | `Dynamo/Dynamo.py` |
| GraphVelo | `GraphVelo/GraphVelo.py` |
| GRAVITY | `GRAVITY/GRAVITY.py` |
| InterVelo | `InterVelo/InterVelo.py` |
| k-velo | `k_velo/k_velo.py` |
| LatentVelo | `LatentVelo/LatentVelo.py` |
| LineageVAE | `LineageVAE/lineagevae.py` |
| NeuroVelo | `NeuroVelo/run_neurovelo.py` |
| PhyloVelo | `PhyloVelo/phylovelo.py` |
| Protaccel | `Protaccel/protaccel.py` |
| Pyro-Velocity | `Pyro-Velocity/pyro_velocity.py` |
| Region-Velocity | `Region-Velocity/run_regionvelocity_2.py` |
| RegVelo | `RegVelo/RegVelo.py` (+ `RegVelo_sim.py`, `grn_utils.py`) |
| scRNAKinetics | `scRNAKinetics/scRNAKinetics.py` |
| scVelo | `scVelo/scVelo.py` |
| SvelvetVAE | `SvelvetVAE/SvelvetVAE.py` |
| TFvelo | `TFvelo/run_tfvelo.py` |
| TIVelo | `TIVelo/TIVelo.py` |
| TopicVelo | `TopicVelo/TopicVelo.py` |
| TSvelo | `TSvelo/TSvelo.py` (+ `TSvelo_sim.py`) |
| UnitVelo | `UnitVelo/unit.py` |
| VeloAE | `VeloAE/VeloAE.py` |
| VeloCycle | `VeloCycle/velocycle.py` |
| velocyto | `velocyto/analysis_1.py` |
| VeloVAE | `VeloVAE/VeloVAE.py` |
| veloVI | `veloVI/unit.py` |

## Input

One h5ad with `layers["spliced"]`, `layers["unspliced"]`, `obs[cluster_key]` and a
two-column embedding. Methods that need extra priors document them in their own README.

## Output

Each method writes `<output-dir>/<dataset-name>/<stem>.h5ad` with the inferred velocity in
`layers["velocity"]`; the method-specific native layer is kept when it exists.

## Usage

```bash
python RNA/<Tool>/<entry>.py --input sample.h5ad --output-dir results
```

## Notes

- `GraphVelo` and `InterVelo` also appear in `../Multiomics/` with the multi-omic entry.
- `RegVelo` and `TSvelo` ship a separate simulated-data script; every other method takes
  `--simulate` on the single entry point.
- Batch drivers live in the repository `Batch_run/` folder.
