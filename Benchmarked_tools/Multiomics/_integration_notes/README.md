# Integration notes for the multi-omic branch

This folder records the rules and the runnable checks used to build the multi-omic
branch of `Benchmarked_tools/`. The branch is self-contained: the nine method
wrappers, their shared `common.py`, `ATAC_preprocessing/`, `patches/` and these notes
all sit under `Benchmarked_tools/Multiomics/`. Nothing here is part of a method
delivery.

| File | Purpose |
|---|---|
| `01_integration_rules.md` | Layout, per-method contract and the source-to-delivery mapping. |
| `03_verify.ps1` | Static checker (grouping, Python parses, CJK, host paths, README sections, shared contract, entry points, `common.py` copies, dataset table, drivers, images). |

Run the checker from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\Benchmarked_tools\Multiomics\_integration_notes\03_verify.ps1
```

It exits 0 when every check passes. It does **not** build images, fit models or read any
H5AD file.
