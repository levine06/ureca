#!/usr/bin/env python
"""Calibrate guidance strength by the only quantity the gradient probe actually pins down: net backbone displacement.

The probe measured a SINGLE step on a finished structure and found an optimum around 0.5 A of C-alpha displacement
for the oracle gradient, turning over by 1.0 A; driven by V2, whose direction agrees with the oracle's at cosine
+0.44, the optimum moves earlier (0.25-0.50 A) and the step is already harmful at 1.0 A. So the campaign target is
~0.3 A of NET displacement, with 1.0 A a hard ceiling.

Net displacement is not a parameter. It is what comes out of (--relative-fraction, --guide-fraction, lever, protein),
and the conversion is not transferable from the chi campaign, whose lever moved 1-8 atoms per torsion rather than an
entire downstream chain. This script therefore measures it directly:

    displacement = C-alpha RMSD(guided sample i, control sample i)      same entry, same seed, same sample index

That contrast needs no experimental structure, so calibrating on it leaks no accuracy information and cannot bias the
campaign's later comparison. The control pool from the chi campaign supplies the unguided side unchanged, which is
why the pilot only has to generate the guided arms.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbone_sensitivity import kabsch_rmsd  # noqa: E402

CONTROL = Path("/home/mlee116/stage6-runs/pools/control/predictions")
TARGET, CEILING = 0.30, 1.00     # angstrom of net C-alpha displacement; see the module docstring


def ca_coords(cif):
    """C-alpha coordinates in residue order, straight from the mmCIF atom_site loop.

    Deliberately not accessfold's loader: this contrast is between two PREDICTIONS of the same sequence, so there is
    no experimental chain to match against and no masking to apply. Both files come from the same sampler on the same
    sequence, so their atom_site records are in the same residue order and a positional comparison is well defined.
    """
    out = []
    with open(cif) as fh:
        cols, in_loop = [], False
        for line in fh:
            s = line.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1]); in_loop = True; continue
            if in_loop and (s.startswith("#") or s.startswith("loop_") or not s):
                if cols and out:
                    break
                continue
            if in_loop and cols and (s.startswith("ATOM") or s.startswith("HETATM")):
                f = s.split()
                rec = dict(zip(cols, f))
                if rec.get("label_atom_id") == "CA":
                    out.append((float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])))
    return np.asarray(out, dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot-dir", type=Path, required=True, nargs="+",
                   help="root(s) the pilot jobs wrote their arms under; several are pooled")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, default=Path("stage6/results/gradient_probe_v2"),
                   help="gradient probe output, for each protein's accessibility loss and baseline accuracy")
    a = ap.parse_args()

    rows = []
    for entry_dir in sorted(d for root in a.pilot_dir for d in root.iterdir()
                            if d.is_dir() and d.name != "logs"):
        entry = entry_dir.name
        for arm_dir in sorted(p for p in entry_dir.iterdir() if p.is_dir()):
            for cif in sorted(arm_dir.rglob("*_model.cif")):
                m = re.search(r"seed_(\d+)_sample_(\d+)_model\.cif$", cif.name)
                if not m:
                    continue
                seed, sample = m.group(1), m.group(2)
                ctrl = CONTROL / entry / f"seed_{seed}" / f"{entry}_seed_{seed}_sample_{sample}_model.cif"
                if not ctrl.exists():
                    print(f"  no control for {entry} {arm_dir.name} seed {seed} sample {sample}")
                    continue
                g, c = ca_coords(cif), ca_coords(ctrl)
                if g.shape != c.shape or not len(g):
                    print(f"  shape mismatch {entry} {arm_dir.name}: {g.shape} vs {c.shape}")
                    continue
                rows.append(dict(entry=entry, arm=arm_dir.name, seed=int(seed), sample=int(sample),
                                 n_res=len(g), displacement=kabsch_rmsd(g, c)))
    if not rows:
        sys.exit("no guided structures paired against the control pool")

    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "displacement.csv", index=False)

    print(f"\n{len(df)} guided structures paired against the control pool\n")
    print(f"{'arm':<16}{'mean disp':>11}{'median':>9}{'min':>8}{'max':>8}{'n':>5}   verdict")
    for arm, g in df.groupby("arm"):
        d = g.displacement
        v = ("UNDER target" if d.mean() < TARGET * 0.5 else
             "OVER ceiling" if d.mean() > CEILING else
             "in range" if TARGET * 0.5 <= d.mean() <= CEILING * 0.8 else "high")
        print(f"{arm:<16}{d.mean():>11.4f}{d.median():>9.4f}{d.min():>8.4f}{d.max():>8.4f}{len(d):>5}   {v}")

    print(f"\nper protein (mean displacement), target ~{TARGET} A, ceiling {CEILING} A:")
    piv = df.pivot_table(index="entry", columns="arm", values="displacement", aggfunc="mean")
    nres = df.groupby("entry").n_res.first()
    piv.insert(0, "n_res", nres)
    print(piv.round(4).to_string())

    # What sets the conversion? Chain length is the obvious candidate, because a phi/psi rotation swings the whole
    # downstream chain. Accessibility error is the other: the relative schedule scales the step by the sampler's own
    # motion, but the DIRECTION is the gradient, whose magnitude grows with how far the prediction's accessibility
    # sits from the measurement. These predict different campaign designs, so they are worth separating. With four
    # proteins no correlation here is significant; this is for seeing the pattern, not testing it.
    anchor = None
    if a.probe_dir and a.probe_dir.exists():
        probe = pd.concat([pd.read_csv(f) for f in sorted(a.probe_dir.glob("probe_*.csv"))], ignore_index=True)
        anchor = (probe[probe.direction == "oracle"].groupby("entry")
                  .agg(loss0=("loss0", "mean"), rmsd0=("rmsd0", "mean")))
        print("\nwhat sets the conversion (per protein, at each arm):")
        per = df.groupby("entry").agg(n_res=("n_res", "first"))
        for arm, g in df.groupby("arm"):
            per[arm] = g.groupby("entry").displacement.mean()
        per = per.join(anchor)
        print(per.round(4).to_string())
        print("\n   Spearman within arm (n=4, indicative only):")
        print(f"   {'arm':<16}{'vs n_res':>10}{'vs loss0':>10}{'vs rmsd0':>10}")
        for arm in sorted(df.arm.unique()):
            s = per[[arm, "n_res", "loss0", "rmsd0"]].dropna()
            if len(s) > 2:
                print(f"   {arm:<16}{s[arm].corr(s.n_res, method='spearman'):>+10.3f}"
                      f"{s[arm].corr(s.loss0, method='spearman'):>+10.3f}"
                      f"{s[arm].corr(s.rmsd0, method='spearman'):>+10.3f}")
    # The campaign's actual calibration constant. Displacement is linear in --relative-fraction below the instability
    # near 2.0 (checked across arms above), so one slope per protein sets that protein's own fraction:
    #     fraction = TARGET / k
    # Fitted through the origin on the arms at or below 0.5, where linearity holds; the 1.0 arm is excluded because
    # it already runs ~30% superlinear as the cliff approaches, and 2.0 because it destroys the structure.
    fit = df[df.arm.str.replace("tors", "").astype(float) <= 0.5].copy()
    fit["frac"] = fit.arm.str.replace("tors", "").astype(float)
    print(f"\ncalibration: displacement = k * fraction, fitted through the origin on arms <= 0.5")
    print(f"{'entry':<10}{'n_res':>7}{'rmsd0':>9}{'loss0':>9}{'k':>9}{'frac for ' + str(TARGET) + ' A':>16}{'arms':>6}")
    cal = []
    for entry, g in fit.groupby("entry"):
        per = g.groupby("frac").displacement.mean()
        x, y = per.index.to_numpy(dtype=float), per.to_numpy(dtype=float)
        k = float((x * y).sum() / (x ** 2).sum())                            # least squares through origin
        anchor_row = anchor.loc[entry] if anchor is not None and entry in anchor.index else None
        cal.append(dict(entry=entry, n_res=int(g.n_res.iloc[0]), k=k, fraction_for_target=TARGET / k,
                        rmsd0=float(anchor_row.rmsd0) if anchor_row is not None else float("nan"),
                        loss0=float(anchor_row.loss0) if anchor_row is not None else float("nan")))
        c = cal[-1]
        print(f"{entry:<10}{c['n_res']:>7}{c['rmsd0']:>9.3f}{c['loss0']:>9.4f}{k:>9.3f}{TARGET / k:>16.3f}{len(per):>6}")
    cdf = pd.DataFrame(cal)
    cdf.to_csv(a.out / "calibration.csv", index=False)
    if len(cdf) > 3:
        print(f"\n   k spans {cdf.k.min():.3f} to {cdf.k.max():.3f} ({cdf.k.max() / cdf.k.min():.1f}x) over "
              f"{len(cdf)} proteins -- one global fraction cannot serve them all.")
        print(f"   Spearman of k vs:  rmsd0 {cdf.k.corr(cdf.rmsd0, method='spearman'):+.3f}   "
              f"loss0 {cdf.k.corr(cdf.loss0, method='spearman'):+.3f}   "
              f"n_res {cdf.k.corr(cdf.n_res, method='spearman'):+.3f}")
    print(f"\nWrote {a.out / 'displacement.csv'} and {a.out / 'calibration.csv'}")


if __name__ == "__main__":
    main()
