#!/usr/bin/env python
"""Leave-one-protein-out influence on the oracle probe's low-pLDDT mean -- the statistic behind 2.16.

No new SASA. Reads the committed per-protein table only. Asked for in review on 2026-12-27, to separate
two questions the torsion audit could not: whether -0.0075 A rests on a few influential proteins, and
whether numerical sensitivity and statistical influence fall on the same proteins.

The full-sample result stays primary throughout. Leave-one-out is diagnostic. A protein is NOT dropped for
being influential; exclusions are reported so their effect is visible, not to pick a better number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "stage6" / "results" / "oracle_probe" / "per_protein.csv"
N_BOOT, SEED = 10000, 0
TARGET = 0.10
SUBGROUP = "low_plddt"
AUDITED = ("7WCI_A", "7F1H_A", "9VOQ_A", "8QVO_A", "7AD5_A", "9DJ9_A", "7ZEE_A", "5CET_A")


def boot_ci(x, n_boot=N_BOOT, seed=SEED):
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = rng.choice(np.asarray(x), size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    d = pd.read_csv(SRC)
    g = d[(d.subgroup == SUBGROUP) & (np.isclose(d.target, TARGET))].copy()
    x = g.set_index("entry")["d_rmsd__oracle"].sort_index()
    n = len(x)
    full = x.mean()
    lo, hi = boot_ci(x.values)
    print(f"source: {SRC}")
    print(f"subgroup={SUBGROUP} target={TARGET}  n={n}")
    print(f"FULL-SAMPLE MEAN (primary): {full:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]")
    print(f"RESULTS.md 2.16 reports:    -0.00750  95% CI [-0.0122, -0.0029]")
    print(f"reproduced: {abs(full + 0.0075) < 5e-4}\n")

    loo = pd.DataFrame({
        "d_rmsd": x,
        "loo_mean": [(x.sum() - v) / (n - 1) for v in x],
    })
    loo["change"] = loo.loo_mean - full
    loo["audited"] = [e in AUDITED for e in loo.index]
    loo = loo.sort_values("change", key=abs, ascending=False)

    print("=== all leave-one-out means, ordered by |change| ===")
    print(f"{'entry':<10}{'d_rmsd':>11}{'loo_mean':>11}{'change':>11}  audited")
    for e, r in loo.iterrows():
        print(f"{e:<10}{r.d_rmsd:>11.5f}{r.loo_mean:>11.5f}{r.change:>+11.5f}  {'*' if r.audited else ''}")

    print(f"\nmax |change| from dropping any single protein: {loo.change.abs().max():.5f} A")
    print(f"sign of the mean survives every single exclusion: "
          f"{bool((np.sign(loo.loo_mean) == np.sign(full)).all())}")
    frac = loo.change.abs().max() / abs(full)
    print(f"largest single-protein influence as a fraction of the effect: {frac:.1%}")

    print(f"\n=== the eight audited proteins ===")
    a = loo[loo.audited]
    print(a[["d_rmsd", "loo_mean", "change"]].round(5).to_string())
    print(f"audited proteins in this subgroup: {len(a)} of {len(AUDITED)} "
          f"(the rest are high-pLDDT and not in this statistic)")

    print(f"\n=== uncertainty recomputed for highlighted exclusions (full sample stays primary) ===")
    rows = [("full sample (PRIMARY)", n, full, lo, hi)]
    for e in ["5CET_A"] + [q for q in a.index if q != "5CET_A"]:
        if e not in x.index:
            continue
        xe = x.drop(e)
        l2, h2 = boot_ci(xe.values)
        rows.append((f"excl {e}", len(xe), xe.mean(), l2, h2))
    print(f"{'set':<24}{'n':>4}{'mean':>11}{'CI low':>11}{'CI high':>11}  excludes 0?")
    for name, nn, m, l2, h2 in rows:
        print(f"{name:<24}{nn:>4}{m:>+11.5f}{l2:>+11.5f}{h2:>+11.5f}  {'no' if l2 <= 0 <= h2 else 'yes'}")


if __name__ == "__main__":
    main()
