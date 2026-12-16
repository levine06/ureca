#!/usr/bin/env python
"""Is the phi/psi null explained by a lack of headroom -- too few proteins that OpenFold3 predicts badly?

The campaign's 15 validation proteins split 5/10 on baseline accuracy, and SS 2.9's gradient probe found that even
the ORACLE gradient could only help structures that started wrong: on well-predicted proteins a 0.3 A push is pure
cost. So the obvious reading of the null is that the set was stacked against it.

This script tests that reading instead of asserting it. The split is on `rmsd0` from the gradient probe, which was
measured on a different structure set before this campaign ran, so it is not a split on this campaign's own outcome.

The decisive column is `shuffled`. If guidance genuinely exploits headroom, torsion should beat control on the
high-error subgroup AND beat shuffled there. If instead BOTH arms improve on that subgroup, the effect is best-of-N
diversity -- a wider pool wins more often when the pool is bad -- and has nothing to do with accessibility.

This is a post-hoc subgroup analysis at n=5. It is the weakest evidence in Stage 6 and is reported as a direction
to test, never as a result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyse_campaign import boot  # noqa: E402

TOL = 0.01


def report(df, cal, label, mask, threshold):
    sub = cal[mask]
    if not len(sub):
        return
    print(f"\n=== {label}: {len(sub)} proteins (baseline rmsd0 {'>=' if label.startswith('high') else '<'} "
          f"{threshold} A) ===")
    print("   " + ", ".join(f"{e} ({r.rmsd0:.2f})" for e, r in sub.iterrows()))
    d = df[df.entry.isin(sub.index)]
    best = d.groupby(["entry", "arm"]).rmsd.min().unstack()
    pool = d.groupby(["entry", "arm"]).rmsd.mean().unstack()
    for name, tab in (("best-of-25", best), ("pooled mean", pool)):
        print(f"  -- {name} --")
        for a, b in (("torsion", "control"), ("shuffled", "control"), ("torsion", "shuffled")):
            if not {a, b} <= set(tab.columns):
                continue
            v = (tab[a] - tab[b]).dropna()
            m, lo, hi = boot(v.values)
            print(f"     {a:8s} - {b:8s}  mean {m:+.5f} A  [95% CI {lo:+.5f}, {hi:+.5f}]  "
                  f"better/unchanged/worse {int((v < -TOL).sum())}/{int((v.abs() <= TOL).sum())}/{int((v > TOL).sum())}")
    print("  per protein, best-of-25 delta from control:")
    for e in sub.index:
        if e in best.index:
            print(f"     {e}  baseline {sub.loc[e].rmsd0:7.3f}   torsion {best.loc[e, 'torsion'] - best.loc[e, 'control']:+.4f}"
                  f"   shuffled {best.loc[e, 'shuffled'] - best.loc[e, 'control']:+.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-structure", type=Path, default=Path("stage6/results/campaign_torsion/per_structure.csv"))
    ap.add_argument("--calibration", type=Path, default=Path("stage6/results/pilot_displacement/calibration.csv"))
    ap.add_argument("--threshold", type=float, default=1.0, help="baseline rmsd0 in A separating the subgroups")
    a = ap.parse_args()

    df = pd.read_csv(a.per_structure)
    cal = pd.read_csv(a.calibration).set_index("entry").sort_values("rmsd0", ascending=False)
    hi = cal.rmsd0 >= a.threshold
    report(df, cal, "high-headroom", hi, a.threshold)
    report(df, cal, "low-headroom", ~hi, a.threshold)

    print("\n=== rank correlation of the torsion effect with baseline error (all 15) ===")
    best = df.groupby(["entry", "arm"]).rmsd.min().unstack()
    j = best.join(cal[["rmsd0"]]).dropna()
    for arm in ("torsion", "shuffled"):
        if arm in j.columns:
            r = (j[arm] - j["control"]).corr(j.rmsd0, method="spearman")
            print(f"  spearman(rmsd0, best-of-25 {arm} - control) = {r:+.3f}   "
                  f"(n={len(j)}, SE about {1/np.sqrt(len(j)-1):.2f} -- not resolvable)")


if __name__ == "__main__":
    main()
