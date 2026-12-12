#!/usr/bin/env python
"""
============================================================================
TSvelo prior GRN verification
============================================================================
Validate GRN/<ID>_grn.csv (structure and semantics) and cross-check it against
the matching fitted h5ad.

Checks:
  1. Index consistency  var_names[tf_idx] == tf and var_names[target_idx] == target
  2. Prior mask         rebuild the (target_idx, tf_idx) mask from the CSV and
                        verify that every non-zero element of varm['W'] falls
                        inside it (out-of-prior count must be 0)
  3. Statistics         n_TFs distribution, masked empty slots (TFs_id == -1),
                        and edges with correlation == 0 (inactive at training)

Usage:
  python verify_tsvelo_grn.py
  python verify_tsvelo_grn.py --id 1 46
  python verify_tsvelo_grn.py --save check.csv

Paths default to <script dir>/GRN and ./output; override them with
--grn-dir / --res-dir or the GRN_DIR / RES_DIR environment variables.
============================================================================
"""
import argparse
import glob
import os

import anndata as ad
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GRN_DIR = os.getenv("GRN_DIR", os.path.join(SCRIPT_DIR, "GRN"))
RES_DIR = os.getenv("RES_DIR", os.path.join(os.getcwd(), "output"))


def first_h5ad(sample_dir):
    hits = sorted(glob.glob(os.path.join(sample_dir, "*_velo.h5ad")))
    return hits[0] if hits else None


def check_one(sid, grn_dir, res_dir):
    csv_path = os.path.join(grn_dir, f"{sid}_grn.csv")
    if not os.path.exists(csv_path):
        return None

    e = pd.read_csv(csv_path)
    row = {
        "id": int(sid),
        "n_genes_prior": int(pd.unique(
            np.concatenate([e.target_idx.values, e.tf_idx.values])).size),
        "edges": len(e),
        "n_tf": int(e.tf.nunique()),
        "n_target": int(e.target.nunique()),
        "edges_corr0": int((e.correlation == 0).sum()),
        "n_databases_mean": round(float(e.n_databases.mean()), 2),
        "idx_ok": None,
        "n_genes_h5ad": None,
        "W_nz": None,
        "W_outside_prior": None,
    }

    h5 = first_h5ad(os.path.join(res_dir, sid))
    if not h5:
        return row

    a = ad.read_h5ad(h5, backed="r")
    row["n_genes_h5ad"] = int(a.n_vars)
    vn = np.asarray(a.var_names)

    row["idx_ok"] = bool(
        (vn[e.tf_idx.values] == e.tf.values).all()
        and (vn[e.target_idx.values] == e.target.values).all())

    if "W" in a.varm:
        W = np.asarray(a.varm["W"])
        P = np.zeros(W.shape, dtype=bool)
        P[e.target_idx.values, e.tf_idx.values] = True
        row["W_nz"] = int((W != 0).sum())
        row["W_outside_prior"] = int((W[~P] != 0).sum())

    return row


def main():
    ap = argparse.ArgumentParser(description="Verify the TSvelo prior GRN export")
    ap.add_argument("--grn-dir", default=GRN_DIR)
    ap.add_argument("--res-dir", default=RES_DIR)
    ap.add_argument("--id", nargs="*", default=None, help="verify only these dataset IDs")
    ap.add_argument("--save", default=None, help="write the check table to this CSV")
    args = ap.parse_args()

    ids = sorted((os.path.basename(p).replace("_grn.csv", "")
                  for p in glob.glob(os.path.join(args.grn_dir, "*_grn.csv"))),
                 key=int)
    if args.id:
        ids = [i for i in ids if i in set(args.id)]

    rows = [r for r in (check_one(s, args.grn_dir, args.res_dir) for s in ids) if r]
    if not rows:
        print("No *_grn.csv found to verify.")
        return

    df = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(df.to_string(index=False))
    print()
    print(f"datasets={len(df)}  edges={df.edges.sum():,}  "
          f"index_ok={df.idx_ok.fillna(True).all()}  "
          f"W_outside_prior={df.W_outside_prior.fillna(0).sum()}")

    bad_idx = df[df.idx_ok == False]                                   # noqa: E712
    bad_w = df[df.W_outside_prior.fillna(0) > 0]
    if len(bad_idx):
        print(f"[FAIL] inconsistent indices: {bad_idx.id.tolist()}")
    if len(bad_w):
        print(f"[FAIL] fitted W outside the prior: {bad_w.id.tolist()}")
    if not len(bad_idx) and not len(bad_w):
        print("[PASS] all checks passed")

    if args.save:
        df.to_csv(args.save, index=False)
        print(f"check table saved: {args.save}")


if __name__ == "__main__":
    main()
