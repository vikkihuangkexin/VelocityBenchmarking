# Multi-omic benchmark methods

Nine multi-omic velocity methods share one released RNA/ATAC pair and one prepared
input layout, so their loaders, HVG selection, moments and result writer live in
`common.py` while each `run_*` body stays a faithful port of the benchmark example.

| Method | Entry point | Environment | Extra input | Native velocity layer |
|---|---|---|---|---|
| MoFlow | `MoFlow/MoFlow.py` | `moflow` (py3.7) | `<dataset>_atac_preprocessed.h5ad` | `velo_s` |
| ArchVelo | `ArchVelo/ArchVelo.py` | `archvelo` (py3.11) | `<dataset>_atac_preprocessed.h5ad` | `velo_s` |
| DynaVelo | `DynaVelo/DynaVelo.py` | `dynavelo` (py3.9) | `chromvar_dynavelo.h5ad` | `vx_pred_mean` |
| CRAK-Velo | `CRAK-Velo/CRAK-Velo.py` | `crakvelo` (py3.8) | `cistopic.h5ad` | `velocity` |
| MultiVeloVAE | `MultiVeloVAE/MultiVeloVAE.py` | `MultiVeloVAE` (py3.11) | `<dataset>_atac_preprocessed.h5ad` | `vae_velocity` |
| InterVelo | `InterVelo/InterVelo.py` | `intervelo` (py3.11) | `<dataset>_atac_preprocessed.h5ad` | `velocity` |
| MultiVelo | `MultiVelo/MultiVelo.py` | `multivelo_handover` (py3.9) | `<dataset>_atac_preprocessed.h5ad` | `velo_s` |
| scKINETICS | [`scKINETICS/scKINETICS.py`](scKINETICS/README.md) | `sckinetics` (py3.10) | Differential peak BED (real) or paired ATAC H5AD (scMultiSim) | `velocity` |
| GraphVelo | `GraphVelo/GraphVelo.py` | `graphvelo` (py3.8) | `lsi.h5ad` | `velocity_gv` |

## Shared input contract

`<data-root>/<dataset>/` must contain `<dataset>_rna.h5ad` with `obs["cell_type"]`, a
two-column `obsm["X_umap"]` and the spliced/unspliced layers (scKINETICS is the one
method that does not need them). The second file is the method-specific ATAC input from
`Preprocessing/`; CRAK-Velo and DynaVelo use the peak-level and TF-level products,
the paired methods use the gene-level matrix, GraphVelo uses the LSI embedding and
scKINETICS uses the differential peak BED for released real data, with its own
[peak preprocessing](scKINETICS/real_peak_preprocessing/README.md) and expression
preprocessing. For paired scMultiSim inputs, its explicit-input and CSV workflows
use the observed differential peak mask and regulatory annotations from the
simulation ATAC H5AD. See the [scKINETICS README](scKINETICS/README.md).

## Shared behaviour

- Barcode alignment: the ATAC object is reordered to the RNA barcodes and a mismatch
  raises instead of silently intersecting.
- Dataset `81_Hs_Cortex` uses the 39,592 RNA cells that also appear in the released peak
  matrix (89 RNA-only cells are dropped) for every method.
- HVG-based methods keep genes expressed in at least three cells, require 20 shared
  spliced/unspliced counts, and rank up to 2,000 genes by normalized dispersion before
  intersecting with the ATAC genes.
- Every entry writes `<output-root>/<method>/<dataset>/velocity.h5ad` with the native
  layer preserved, `uns["benchmark_velocity_key"]` recording which layer was used,
  the released `obs["cell_type"]` and `obsm["X_umap"]`, and the projected
  `obsm["<velocity layer>_umap"]`.
- `--check-inputs` inspects the files and barcode coverage without fitting or creating a
  result directory.

## Python API

Each released-data entry exposes `run_<method>_analysis(dataset, data_root, output_root, threads,
check_inputs, ...)` returning the written `velocity.h5ad`, so a batch driver can call the
methods without shelling out. The CLI (`python <Method>.py`) uses the same code path.

## `common.py` is shipped in every method folder

`common.py` holds the shared loader, HVG selection, moments and result writer. The copy
in `Multiomics/` is the canonical source, and **every method folder carries an identical
copy** so that folder can be dropped into a container on its own:

```text
Multiomics/
├── common.py                 # canonical
├── MoFlow/MoFlow.py + common.py
├── ArchVelo/ArchVelo.py + common.py
├── ...                       # one copy per method, byte-identical
```

Each wrapper puts its own folder first on `sys.path` and appends `Multiomics/` as a
fallback, so the local copy always wins:

```python
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
MULTIOMICS_DIR = SCRIPT_DIR.parent
sys.path.append(str(MULTIOMICS_DIR))

from common import ...
```

When you edit the shared code, update `Multiomics/common.py` and re-copy it to all method
folders; `_integration_notes/03_verify.ps1` fails if any copy differs.

## Patches

`patches/` keeps the three compatibility patches (DynaVelo, CRAK-Velo, InterVelo) with
their licence notices. Apply the patch to the pinned checkout before running the
example; each method README shows the command.
