#!/usr/bin/env python
"""Pool the per-protein gradient probes and answer the one question they were run to answer.

The oracle arm descends the TRUE accessibility objective, with no forward model in the way, on finished structures
where nothing competes with the step. If it cannot beat a random direction of the same magnitude under those
conditions, no schedule, dose or window makes it work inside a sampler, and no improvement to V2 rescues it.

Everything is paired on (protein, candidate, step) and then averaged within protein before bootstrapping, because
proteins differ in RMSD scale by more than two orders of magnitude here and absolute deltas cannot be pooled across
them -- the same constraint that governs every other comparison in this stage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold.controls import bootstrap_mean  # noqa: E402

d = Path(sys.argv[1] if len(sys.argv) > 1 else "stage6/results/gradient_probe")
df = pd.concat([pd.read_csv(f) for f in sorted(d.glob("probe_*.csv"))], ignore_index=True)
print(f"{df.entry.nunique()} proteins, {df.candidate.nunique()} candidates, {len(df)} rows\n")

wide = df.pivot_table(index=["entry", "candidate", "target"], columns="direction",
                      values=["d_rmsd", "loss0", "loss1", "rmsd0"]).reset_index()
wide.columns = [a if not b else f"{a}__{b}" for a, b in wide.columns]
wide["oracle_minus_random"] = wide["d_rmsd__oracle"] - wide["d_rmsd__random"]

print(f"{'step (A)':<10}{'oracle d RMSD':>15}{'random d RMSD':>15}{'oracle - random':>18}   {'95% CI':<24}{'prot better':>12}")
rows = []
for target, g in wide.groupby("target"):
    per = g.groupby("entry")[["d_rmsd__oracle", "d_rmsd__random", "oracle_minus_random"]].mean()
    v = per["oracle_minus_random"].dropna().values
    m, lo, hi = bootstrap_mean(v, 10000, np.random.default_rng(1))
    print(f"{target:<10.2f}{per['d_rmsd__oracle'].mean():>+15.4f}{per['d_rmsd__random'].mean():>+15.4f}"
          f"{m:>+18.4f}   [{lo:+.4f}, {hi:+.4f}]{f'{int((v < 0).sum())}/{len(v)}':>12}")
    rows.append(dict(step=target, oracle=per["d_rmsd__oracle"].mean(), random=per["d_rmsd__random"].mean(),
                     diff=m, diff_lo=lo, diff_hi=hi, n_proteins=len(v), n_better=int((v < 0).sum())))

# Does the objective at least go down? If the oracle step fails to reduce its OWN loss, the gradient or the step
# scaling is wrong, not the premise -- so this separates a broken probe from a real negative.
ok = wide[wide.target == 0.25]
print(f"\n   sanity: at the 0.25 A step the oracle arm changed its own objective by "
      f"{(ok['loss1__oracle'] - ok['loss0__oracle']).mean():+.3e} "
      f"({int((ok['loss1__oracle'] < ok['loss0__oracle']).sum())}/{len(ok)} candidates reduced it); "
      f"random changed it by {(ok['loss1__random'] - ok['loss0__random']).mean():+.3e}")

# Well-predicted structures can only get worse; the informative cases are the ones with room to improve.
base = wide.groupby("entry")["rmsd0__oracle"].mean().sort_values()
print(f"\n   by baseline accuracy, at the 0.25 A step (oracle - random, negative = gradient helps):")
for label, sel in (("rmsd0 < 1.0 A", base[base < 1.0].index), ("rmsd0 >= 1.0 A", base[base >= 1.0].index)):
    g = wide[(wide.target == 0.25) & (wide.entry.isin(sel))]
    if len(g):
        per = g.groupby("entry")["oracle_minus_random"].mean()
        print(f"     {label:<16}{len(sel):>3} proteins   mean {per.mean():+.4f}   "
              f"{int((per < 0).sum())}/{len(per)} better")

pd.DataFrame(rows).to_csv(d / "summary.csv", index=False)
wide.to_csv(d / "paired.csv", index=False)
print(f"\nNegative oracle-minus-random = descending the accessibility objective beats a random move. Wrote {d}")

# ---- V2 arm -------------------------------------------------------------------------------------------------------
# The oracle arm says the objective points the right way. This says whether the forward model that guidance actually
# has to use points the same way. The cosine is the direct form of the question and does not depend on step size:
# it is the agreement between V2's descent direction and the truth's, in the torsion space the lever moves.
if "d_rmsd__v2" in wide.columns:
    cos = (df[np.isfinite(df.cos_v2_oracle)].groupby(["entry", "candidate"]).cos_v2_oracle.first()
           .groupby(level=0).mean().sort_index())
    ndim = int(df.n_torsions.median())
    print(f"\n=== V2 arm ===\ncosine(V2 direction, oracle direction), per protein (chance ~0 +/- {1/np.sqrt(ndim):.3f} "
          f"at {ndim} torsions):")
    for e, v in cos.items():
        print(f"   {e:<10} baseline {base[e]:6.2f} A   cos {v:+.4f}")
    m, lo, hi = bootstrap_mean(cos.values, 10000, np.random.default_rng(2))
    print(f"   mean {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]   range [{cos.min():+.4f}, {cos.max():+.4f}]   "
          f"{int((cos > 0).sum())}/{len(cos)} positive")

    wide["v2_minus_random"] = wide["d_rmsd__v2"] - wide["d_rmsd__random"]
    high = base[base >= 1.0].index
    for label, sub in (("all proteins", wide), (f"baseline >= 1.0 A ({len(high)} proteins)",
                                                wide[wide.entry.isin(high)])):
        print(f"\n   {label}: V2 arm vs random, paired within protein")
        print(f"   {'step (A)':<10}{'v2 d RMSD':>12}{'v2 - random':>14}   {'95% CI':<24}{'prot better':>12}")
        for target, g in sub.groupby("target"):
            per = g.groupby("entry")[["d_rmsd__v2", "v2_minus_random"]].mean()
            v = per["v2_minus_random"].dropna().values
            if not len(v):
                continue
            mm, ll, hh = bootstrap_mean(v, 10000, np.random.default_rng(3))
            print(f"   {target:<10.2f}{per['d_rmsd__v2'].mean():>+12.4f}{mm:>+14.4f}   "
                  f"[{ll:+.4f}, {hh:+.4f}]{int((v < 0).sum()):>8}/{len(v)}")
