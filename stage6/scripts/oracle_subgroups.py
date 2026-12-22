#!/usr/bin/env python
"""Freeze the pLDDT subgroups for the Stage 6 oracle-ceiling experiment, and check its headroom guard.

Section 4.4 of stage6/ORACLE_PREREGISTRATION.md fixes the subgroup rule as a median split on the mean pLDDT of the
five control samples, computed BEFORE any probe output exists and committed in a commit that precedes the first one.
This script is that step. It reads only the control rollouts and the experimental structures -- nothing from the
gradient probe -- so running it cannot be informed by the outcome it will later be used to partition.

It also evaluates the pre-specified guard in Section 7: if fewer than 15 of the 75 proteins have a baseline C-alpha
RMSD of at least 1.0 A, the primary endpoint is reported as UNINFORMATIVE (a dataset failure, not a negative result),
because a forward model cannot show a gain on structures that have no room to improve.

    python stage6/scripts/oracle_subgroups.py --out stage6/datasets/oracle_subgroups.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from compare_runs import kabsch_rmsd, model_ca, native_ca        # noqa: E402
from guide_diffusion import find_entry                           # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
HEADROOM_A = 1.0        # Section 7: baseline C-alpha RMSD a protein must exceed to count as having headroom
HEADROOM_N = 15         # ...and the number of such proteins the primary endpoint requires


def one(entry, row, truth, pool):
    """(mean pLDDT, mean baseline C-alpha RMSD, n samples) over the control rollouts of `entry`."""
    d = np.load(truth, allow_pickle=True)
    n_res = len(d["rel_1.4"])
    resolved = d["resolved"].astype(bool)
    nat, nat_ok = native_ca(CIF_CACHE / f"{entry.split('_')[0]}.cif.gz", row.label_chain_id, n_res)

    plddt, rmsd = [], []
    for cif in sorted((pool / entry).rglob("*_model.cif")):
        conf = cif.with_name(cif.name.replace("_model.cif", "_confidences_aggregated.json"))
        if not conf.exists():
            sys.exit(f"{entry}: no aggregated confidence file beside {cif.name}")
        plddt.append(float(json.load(open(conf))["avg_plddt"]))
        xyz, ok = model_ca(cif, n_res)
        m = ok & nat_ok & resolved
        rmsd.append(kabsch_rmsd(xyz["CA"][m], nat["CA"][m]))
    return (float(np.mean(plddt)), float(np.mean(rmsd)), len(plddt)) if plddt else (np.nan, np.nan, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "stage6" / "datasets" / "spares.csv")
    ap.add_argument("--truth-dir", type=Path, default=ROOT / "stage3" / "truth_accessibility" / "results_spares")
    ap.add_argument("--pool", type=Path,
                    default=Path("/home/mlee116/stage6-runs/oracle/pools/control/predictions"))
    ap.add_argument("--samples", type=int, default=5, help="samples each protein must have; fewer is an error")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meta = pd.read_csv(a.csv)
    rows = []
    for _, r in meta.iterrows():
        entry = f"{r.pdb_id}_{r.label_chain_id}"
        row, truth = find_entry(entry, a.csv, a.truth_dir)
        p, q, n = one(entry, row, truth, a.pool)
        # A protein with a short pool would get a mean over fewer samples than every other, which is a different
        # estimator; the split must not silently mix the two.
        if n != a.samples:
            sys.exit(f"FATAL: {entry} has {n} control structures, expected {a.samples}")
        rows.append(dict(entry=entry, length=int(r.length), n_samples=n, mean_plddt=p, mean_rmsd0=q))
        print(f"  {entry:>8}  {int(r.length):>4} res  pLDDT {p:6.2f}  rmsd0 {q:6.3f}", flush=True)

    df = pd.DataFrame(rows)
    cut = float(df.mean_plddt.median())
    # Strictly below the median is "low"; with 75 proteins the median is one protein's own value, which lands in
    # "high". The split is therefore 37/38, not 38/37, and is reproducible from this file alone.
    df["subgroup"] = np.where(df.mean_plddt < cut, "low_plddt", "high_plddt")
    df = df.sort_values("entry").reset_index(drop=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    headroom = int((df.mean_rmsd0 >= HEADROOM_A).sum())
    print(f"\nwrote {a.out}  ({len(df)} proteins)")
    print(f"pLDDT median {cut:.3f}  ->  low {int((df.subgroup == 'low_plddt').sum())}, "
          f"high {int((df.subgroup == 'high_plddt').sum())}")
    print(f"pLDDT range {df.mean_plddt.min():.2f} - {df.mean_plddt.max():.2f}")
    print(f"baseline rmsd0: min {df.mean_rmsd0.min():.3f}  median {df.mean_rmsd0.median():.3f}  "
          f"max {df.mean_rmsd0.max():.3f}")
    print(f"headroom (rmsd0 >= {HEADROOM_A} A): {headroom} of {len(df)}  "
          f"-> primary is {'INFORMATIVE' if headroom >= HEADROOM_N else 'UNINFORMATIVE (dataset failure)'}")
    for g, s in df.groupby("subgroup"):
        print(f"  {g:>11}: n={len(s)}  pLDDT {s.mean_plddt.mean():6.2f}  rmsd0 {s.mean_rmsd0.mean():6.3f}  "
              f"headroom {int((s.mean_rmsd0 >= HEADROOM_A).sum())}")


if __name__ == "__main__":
    main()
