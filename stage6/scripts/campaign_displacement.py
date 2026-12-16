#!/usr/bin/env python
"""Did the calibrated guidance strength actually deliver the displacement it was calibrated for?

The per-protein strengths in calibration.csv were fitted from a SINGLE seed in the pilot. The campaign ran five
seeds per protein, so the fit has to be checked against what the full run produced before any accuracy number from
these pools is interpretable. The check costs nothing: it is the same contrast the pilot measured,

    displacement = C-alpha RMSD(arm sample i, control sample i)      same entry, same seed, same sample index

and it uses no experimental structure, so it cannot leak accuracy information into the campaign comparison.

Two things are being asked. First, does `torsion` land near the 0.30 A target on the proteins whose strength was
NOT capped?  A capped protein was deliberately given less than the target asks for, so it should land low and that
is not a failure. Second, does `shuffled` move the structure about as far as `torsion`?  It is the same strength
with a permuted target, so it should displace comparably; if it does not, the two arms differ in dose as well as in
direction and the comparison between them is confounded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_displacement import ca_coords  # noqa: E402
from backbone_sensitivity import kabsch_rmsd  # noqa: E402


def samples(arm_dir):
    """{sample index: cif path} for one arm of one (entry, seed)."""
    out = {}
    for cif in arm_dir.rglob("*_model.cif"):
        parts = cif.stem.split("_")
        if "sample" in parts:
            out[int(parts[parts.index("sample") + 1])] = cif
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("/home/mlee116/stage6-runs/campaign_torsion"))
    ap.add_argument("--arms", nargs="+", default=["control2", "torsion", "shuffled"])
    ap.add_argument("--reference", default="control")
    ap.add_argument("--calibration", type=Path, default=Path("stage6/results/pilot_displacement/calibration.csv"))
    ap.add_argument("--out", type=Path, default=Path("stage6/results/campaign_torsion"))
    a = ap.parse_args()

    rows = []
    for seed_dir in sorted(a.runs.glob("*/seed_*")):
        entry, seed = seed_dir.parent.name, seed_dir.name.replace("seed_", "")
        ref = samples(seed_dir / a.reference)
        if not ref:
            print(f"WARN: no reference structures for {entry} seed {seed}", file=sys.stderr)
            continue
        for arm in a.arms:
            got = samples(seed_dir / arm)
            for i, cif in sorted(got.items()):
                if i not in ref:
                    continue
                x, y = ca_coords(cif), ca_coords(ref[i])
                if x.shape != y.shape:
                    print(f"WARN: shape mismatch {entry} {seed} {arm} sample {i}", file=sys.stderr)
                    continue
                rows.append(dict(entry=entry, seed=seed, arm=arm, sample=i,
                                 n_res=len(x), displacement=kabsch_rmsd(x, y)))

    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "displacement.csv", index=False)

    per = df.groupby(["entry", "arm"]).displacement.mean().unstack()
    if a.calibration.exists():
        cal = pd.read_csv(a.calibration).set_index("entry")
        per = per.join(cal[[c for c in ("k", "fraction", "capped", "n_res") if c in cal.columns]])
    per = per.sort_values("torsion" if "torsion" in per.columns else per.columns[0], ascending=False)
    pd.set_option("display.width", 200)
    print("\n=== mean C-alpha displacement from control, A (5 seeds x 5 samples per cell) ===")
    print(per.round(3).to_string())

    if "capped" in per.columns and "torsion" in per.columns:
        un = per[per.capped.isna() | (per.capped.astype(str).str.upper() != "CAPPED")]
        if len(un):
            print(f"\nuncapped proteins (n={len(un)}): torsion displacement "
                  f"median {un.torsion.median():.3f} A, range {un.torsion.min():.3f}-{un.torsion.max():.3f} A"
                  f"   [target 0.300 A]")
    if {"torsion", "shuffled"} <= set(per.columns):
        r = (per.shuffled / per.torsion).replace([np.inf, -np.inf], np.nan).dropna()
        print(f"shuffled/torsion displacement ratio: median {r.median():.3f}, "
              f"range {r.min():.3f}-{r.max():.3f}   [1.0 = matched dose]")
    if "control2" in per.columns:
        print(f"control2 vs control (seed noise floor): median {per.control2.median():.3f} A")
    print(f"\nwrote {a.out / 'displacement.csv'}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
