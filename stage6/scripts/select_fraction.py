#!/usr/bin/env python
"""Choose the guidance fraction from the development run, by a rule fixed before the numbers exist.

The fraction is a free parameter of Stage 6 guidance and the only one still unchosen. Pilot 6 set it from two
VALIDATION proteins at two structures per arm, which would put a validation-chosen parameter inside the validation A-E
tables. This selects it on eight development proteins instead -- development was spent fitting the v2 forward model and
never appears in the A-E deliverable -- so the campaign's 15 validation proteins stay clean.

Endpoint, identical in form to the campaign's: paired delta = rmsd(chi<f>) - rmsd(control), paired on (protein, seed,
sample) within one job, averaged per protein, then bootstrapped over PROTEINS.

SELECTION RULE, fixed in advance:

  1. Take the fraction with the most negative mean per-protein paired delta.
  2. Ties within 0.001 A go to the SMALLER fraction, because a smaller step perturbs less for the same measured effect.
  3. If no fraction has a negative mean, report that and carry pilot 6's 1.0 forward unchanged, labelled as
     not-selected. A development run that finds nothing is not licence to pick the least bad arm; that would be
     choosing on noise, which is the exact failure this job exists to avoid.

This script does NOT decide whether guidance works. Development is seen data and the campaign is the test.

    python stage6/scripts/select_fraction.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from compare_runs import kabsch_rmsd, load_v2, model_ca, native_ca          # noqa: E402
from fraction_proteins import DEV_PROTEINS, FRACTIONS                        # noqa: E402
from guide_diffusion import find_entry, geometry                             # noqa: E402

sys.path.insert(0, str(ROOT / "stage5"))
from accessibility_v2 import residue_types                                   # noqa: E402
from fit_accessibility_v2 import predicted as all_atoms                      # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
TIE = 0.001          # angstrom; deltas this close are not distinguishable here, so prefer the smaller step


def arms():
    return ["control"] + [f"chi{f}" for f in FRACTIONS]


def per_structure(entry, runs_dir):
    row, truth = find_entry(entry)
    d = np.load(truth, allow_pickle=True)
    rel = d["rel_1.4"].astype(float)
    n_res = len(rel)
    ref = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float64)
    cmask = torch.tensor(d["resolved"].astype(bool))
    lmask = torch.tensor(d["mask"].astype(bool) & ~np.isnan(rel)) & cmask
    aa = residue_types(row.sequence)
    v2 = load_v2()
    nat, nat_ok = native_ca(CIF_CACHE / f"{entry.split('_')[0]}.cif.gz", row.label_chain_id, n_res)

    out = []
    for arm in arms():
        for cif in sorted((Path(runs_dir) / entry).rglob(f"{arm}/**/*_model.cif")):
            xyz, ok = model_ca(cif, n_res)
            both = ok & cmask.numpy()
            g = geometry(torch.tensor(np.nan_to_num(xyz["CA"])), torch.tensor(both),
                         bb_c=torch.tensor(np.nan_to_num(xyz["C"])), bb_n=torch.tensor(np.nan_to_num(xyz["N"])))
            m = both & nat_ok
            ca_np, sc_np = all_atoms(cif, n_res)
            est2 = v2(torch.tensor(np.nan_to_num(ca_np), dtype=torch.float64)[cmask],
                      torch.tensor(np.nan_to_num(sc_np), dtype=torch.float64)[cmask], aa[cmask])
            o2 = torch.zeros(n_res, dtype=est2.dtype).masked_scatter(cmask, est2)
            key = cif.name.replace(f"{entry}_", "").replace("_model.cif", "")   # seed_<s>_sample_<i>
            out.append(dict(entry=entry, arm=arm, structure=key,
                            rmsd=kabsch_rmsd(xyz["CA"][m], nat["CA"][m]),
                            L_access_v2=float(((o2[lmask] - ref.to(o2.dtype)[lmask]) ** 2).mean()), **g))
    return out


def boot(values, n=10000, seed=0):
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def contrast(df, arm, entries):
    means, kept = [], []
    for e in entries:
        sub = df[df.entry == e]
        pa = sub[sub.arm == arm].set_index("structure").rmsd
        pb = sub[sub.arm == "control"].set_index("structure").rmsd
        common = pa.index.intersection(pb.index)
        if len(common):
            means.append(float((pa[common] - pb[common]).mean()))
            kept.append(e)
    m, lo, hi = boot(means)
    return dict(arm=arm, n_proteins=len(kept), n_paired=len(common) if kept else 0,
                mean=m, lo=lo, hi=hi, per_protein=dict(zip(kept, means)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="/home/mlee116/stage6-runs/fraction_select")
    ap.add_argument("--out", default="/home/mlee116/stage6-runs/fraction_select/analysis")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    for e in DEV_PROTEINS:
        r = per_structure(e, a.runs)
        print(f"  {e}: {len(r)} structures across {len({x['arm'] for x in r})} arms", flush=True)
        rows += r
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no structures found; has the fraction-selection job run?")
    df.to_csv(out / "per_structure.csv", index=False)

    print(f"\n=== paired delta RMSD against control, {len(DEV_PROTEINS)} development proteins ===")
    results = [contrast(df, f"chi{f}", DEV_PROTEINS) for f in FRACTIONS]
    for r, f in zip(results, FRACTIONS):
        sub = df[df.arm == f"chi{f}"]
        print(f"  fraction {f:<4} n={r['n_proteins']:2d}  mean {r['mean']:+.5f} A  "
              f"[95% CI {r['lo']:+.5f}, {r['hi']:+.5f}]   L_access_v2 {sub.L_access_v2.mean():.5f}   "
              f"outliers {sub.n_peptide_outliers.sum():.0f}")
    print(f"  {'control':<13}            {'':>12}    {'':>26}   "
          f"L_access_v2 {df[df.arm == 'control'].L_access_v2.mean():.5f}")

    # ---- the rule, applied mechanically -------------------------------------------------------------------------
    best = min(results, key=lambda r: r["mean"])
    if not np.isfinite(best["mean"]) or best["mean"] >= 0:
        chosen, why = 1.0, ("no fraction improved on control in development; pilot 6's 1.0 is carried forward "
                            "UNSELECTED rather than taking the least bad arm, which would be choosing on noise")
    else:
        near = [f for r, f in zip(results, FRACTIONS) if r["mean"] <= best["mean"] + TIE]
        chosen = min(near)
        why = (f"most negative mean paired delta ({best['mean']:+.5f} A at {best['arm']}); "
               + (f"within {TIE} A of it: {near}, so the smallest is taken" if len(near) > 1 else "no tie"))
    print(f"\n=== selected --relative-fraction {chosen} ===\n  {why}")
    print("\nDevelopment is seen data: this fixes a step size, it does not show that guidance works.")

    json.dump(dict(chosen_fraction=chosen, rationale=why, proteins=DEV_PROTEINS,
                   fractions=FRACTIONS, results=results, n_structures=len(df)),
              open(out / "chosen_fraction.json", "w"), indent=2)
    print(f"\nwrote {out}/per_structure.csv and {out}/chosen_fraction.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
