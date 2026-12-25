#!/usr/bin/env python
"""The pre-registered analysis of the Stage 6 oracle-ceiling experiment.

Endpoints, predictions and the decision rule are fixed in stage6/ORACLE_PREREGISTRATION.md (committed 38bc616, before
any probe output existed) and this script implements them rather than leaving them to judgement now that the numbers
are here. The verdict is coded, not applied by eye.

Everything is paired within a protein: average over the protein's candidates first, then bootstrap over PROTEINS
(percentile, 10,000 resamples, seed 0). Baseline RMSD spans 0.31 to 15.8 A across this set, so absolute deltas cannot
be pooled across proteins -- the constraint that governs every comparison in this stage.

    python stage6/scripts/oracle_analysis.py --out stage6/results/oracle_probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

P_STEP = 0.50      # Section 5: the step at which P1, P2 and S1 are evaluated
S2_STEP = 0.25     # Section 5: the step at which S2 is evaluated
HEADROOM_A = 1.0
HEADROOM_N = 15
N_BOOT = 10000
SEED = 0
COS_PRIOR = 0.4405  # Section 5, S4: the in-distribution cosine this must come in below


def boot(v, rng):
    """Percentile bootstrap of the mean over proteins."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan")), float("nan"), float("nan"), len(v)
    bs = rng.choice(v, (N_BOOT, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def boot_diff(a, b, rng):
    """Percentile bootstrap of mean(a) - mean(b) for two INDEPENDENT groups of proteins (S1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan"), (len(a), len(b))
    bs = (rng.choice(a, (N_BOOT, len(a)), replace=True).mean(1)
          - rng.choice(b, (N_BOOT, len(b)), replace=True).mean(1))
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), (len(a), len(b))


def passes(lo, hi, direction):
    """Section 5: an endpoint passes when the whole 95% interval lies on the predicted side of zero."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return (hi < 0) if direction == "negative" else (lo > 0)


def fmt(name, m, lo, hi, n, predicted, extra=""):
    verdict = passes(lo, hi, predicted)
    mark = {True: "PASS", False: "fail", None: "n/a "}[verdict]
    return f"  {name:<46}{m:>+10.4f}  [{lo:+.4f}, {hi:+.4f}]  n={n!s:<9}{mark}  {extra}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, default=ROOT / "results" / "oracle_probe")
    ap.add_argument("--subgroups", type=Path, default=ROOT / "datasets" / "oracle_subgroups.csv")
    ap.add_argument("--out", type=Path, default=None, help="defaults to --probe")
    a = ap.parse_args()
    out = a.out or a.probe

    files = sorted(a.probe.glob("probe_*.csv"))
    if not files:
        sys.exit(f"no probe_*.csv in {a.probe}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    sub = pd.read_csv(a.subgroups).set_index("entry")

    missing = set(df.entry) - set(sub.index)
    if missing:
        sys.exit(f"FATAL: {len(missing)} probed proteins are not in the frozen split: {sorted(missing)[:5]}")

    wide = df.pivot_table(index=["entry", "candidate", "target"], columns="direction",
                          values=["d_rmsd", "loss0", "loss1", "rmsd0"]).reset_index()
    wide.columns = [x if not y else f"{x}__{y}" for x, y in wide.columns]
    # Paired on the candidate, not on group means: the two arms act on the SAME structure, so the difference is
    # within-structure and its variance is far smaller than the difference of two independently averaged arms.
    wide["omr"] = wide["d_rmsd__oracle"] - wide["d_rmsd__random"]
    wide["subgroup"] = wide.entry.map(sub.subgroup)

    per = (wide.groupby(["entry", "subgroup", "target"])[["d_rmsd__oracle", "d_rmsd__random", "omr"]]
               .mean().reset_index())

    def grab(step, col, group=None):
        g = per[np.isclose(per.target, step)]
        if group:
            g = g[g.subgroup == group]
        return g[col].values

    res, lines = {}, []
    print(f"{len(files)} proteins, {df.candidate.nunique()} candidates, {len(df)} rows")
    print(f"frozen split: {int((sub.subgroup == 'low_plddt').sum())} low / "
          f"{int((sub.subgroup == 'high_plddt').sum())} high pLDDT\n")

    # --- the guard decides whether anything below may be read as evidence at all -----------------------------------
    headroom = int((sub.mean_rmsd0 >= HEADROOM_A).sum())
    informative = headroom >= HEADROOM_N
    print(f"GUARD  headroom (baseline rmsd0 >= {HEADROOM_A} A): {headroom} of {len(sub)}, need {HEADROOM_N}"
          f"  ->  {'INFORMATIVE' if informative else 'UNINFORMATIVE (dataset failure)'}\n")
    res["guard"] = dict(headroom=headroom, n=len(sub), required=HEADROOM_N, informative=informative)

    print("PRIMARY  (both must pass; predicted negative)")
    rng = np.random.default_rng(SEED)
    p1 = boot(grab(P_STEP, "d_rmsd__oracle", "low_plddt"), rng)
    p2 = boot(grab(P_STEP, "omr", "low_plddt"), rng)
    v = grab(P_STEP, "d_rmsd__oracle", "low_plddt")
    print(fmt(f"P1  oracle d_rmsd, low pLDDT, {P_STEP} A", *p1, "negative",
              f"{int((v < 0).sum())}/{len(v)} better"))
    v = grab(P_STEP, "omr", "low_plddt")
    print(fmt(f"P2  oracle - random, low pLDDT, {P_STEP} A", *p2, "negative",
              f"{int((v < 0).sum())}/{len(v)} better"))
    res["P1"] = dict(zip(("mean", "lo", "hi", "n"), p1)) | {"passes": passes(p1[1], p1[2], "negative")}
    res["P2"] = dict(zip(("mean", "lo", "hi", "n"), p2)) | {"passes": passes(p2[1], p2[2], "negative")}

    print("\nSECONDARY")
    s1 = boot_diff(grab(P_STEP, "omr", "low_plddt"), grab(P_STEP, "omr", "high_plddt"), rng)
    print(fmt(f"S1  (oracle-random) low minus high, {P_STEP} A", *s1, "negative"))
    s2 = boot(grab(S2_STEP, "d_rmsd__oracle", "high_plddt"), rng)
    print(fmt(f"S2  oracle d_rmsd, high pLDDT, {S2_STEP} A", *s2, "positive"))
    res["S1"] = dict(zip(("mean", "lo", "hi", "n"), s1)) | {"passes": passes(s1[1], s1[2], "negative")}
    res["S2"] = dict(zip(("mean", "lo", "hi", "n"), s2)) | {"passes": passes(s2[1], s2[2], "positive")}

    # Section 5 says S3 is "P1 and P2 repeated at all six steps", so both get an interval at every step, on the
    # low-pLDDT group P1 and P2 are defined on. The all-protein columns are context, not the endpoint.
    print("\nS3  step response = P1 and P2 at all six steps (low pLDDT; negative = the gradient helps)")
    print(f"  {'step':<7}{'P1 oracle':>11}  {'95% CI':<22}{'P2 o-random':>12}  {'95% CI':<22}"
          f"{'all o':>9}{'all o-r':>9}{'high o-r':>10}")
    s3 = []
    for step in sorted(per.target.unique()):
        om, olo, ohi, on = boot(grab(step, "d_rmsd__oracle", "low_plddt"), rng)
        dm, dlo, dhi, dn = boot(grab(step, "omr", "low_plddt"), rng)
        am, alo, ahi, an = boot(grab(step, "omr"), rng)
        row = dict(step=float(step),
                   p1_oracle_low=om, p1_lo=olo, p1_hi=ohi, p1_passes=passes(olo, ohi, "negative"), n_low=on,
                   p2_omr_low=dm, p2_lo=dlo, p2_hi=dhi, p2_passes=passes(dlo, dhi, "negative"),
                   omr_all=am, omr_all_lo=alo, omr_all_hi=ahi, n_all=an,
                   oracle_all=float(np.mean(grab(step, "d_rmsd__oracle"))),
                   random_all=float(np.mean(grab(step, "d_rmsd__random"))),
                   omr_high=float(np.mean(grab(step, "omr", "high_plddt"))),
                   oracle_high=float(np.mean(grab(step, "d_rmsd__oracle", "high_plddt"))))
        s3.append(row)
        print(f"  {step:<7.2f}{om:>+11.4f}  [{olo:+.4f}, {ohi:+.4f}]{dm:>+12.4f}  [{dlo:+.4f}, {dhi:+.4f}]"
              f"{row['oracle_all']:>+9.4f}{am:>+9.4f}{row['omr_high']:>+10.4f}")
    res["S3"] = s3
    best = min(s3, key=lambda r: r["p1_oracle_low"])
    print(f"    P1 is most favourable at {best['step']:.2f} A: {best['p1_oracle_low']:+.4f} "
          f"[{best['p1_lo']:+.4f}, {best['p1_hi']:+.4f}]"
          f"  -> {'below zero' if best['p1_passes'] else 'interval includes zero'}")

    # Separates a broken probe from a real negative: if the oracle step fails to reduce its OWN objective, the
    # gradient or the step scaling is wrong and nothing above means anything.
    k = wide[np.isclose(wide.target, S2_STEP)]
    dl_o = float((k["loss1__oracle"] - k["loss0__oracle"]).mean())
    dl_r = float((k["loss1__random"] - k["loss0__random"]).mean())
    n_down = int((k["loss1__oracle"] < k["loss0__oracle"]).sum())
    print(f"\nSANITY  at {S2_STEP} A the oracle arm changed its own objective by {dl_o:+.3e} "
          f"({n_down}/{len(k)} candidates reduced it); random by {dl_r:+.3e}")
    res["sanity"] = dict(step=S2_STEP, d_loss_oracle=dl_o, d_loss_random=dl_r,
                         n_reduced=n_down, n_candidates=int(len(k)))

    if "cos_v2_oracle" in df.columns:
        cos = (df[np.isfinite(df.cos_v2_oracle)].groupby(["entry", "candidate"]).cos_v2_oracle.first()
                 .groupby(level=0).mean())
        m, lo, hi, n = boot(cos.values, rng)
        ndim = int(df.n_torsions.median())
        print(f"\nS4  cosine(V2, oracle) over {n} proteins: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"range [{cos.min():+.4f}, {cos.max():+.4f}]  {int((cos > 0).sum())}/{len(cos)} positive")
        print(f"    chance ~0 +/- {1/np.sqrt(ndim):.4f} at {ndim} torsions; "
              f"predicted positive and below the in-distribution {COS_PRIOR:+.4f} "
              f"-> {'as predicted' if 0 < m < COS_PRIOR else 'NOT as predicted'}")
        res["S4"] = dict(mean=m, lo=lo, hi=hi, n=n, min=float(cos.min()), max=float(cos.max()),
                         n_positive=int((cos > 0).sum()), chance_sd=float(1/np.sqrt(ndim)),
                         below_prior=bool(0 < m < COS_PRIOR))

    # --- Section 6, applied as written ----------------------------------------------------------------------------
    a1, a2 = res["P1"]["passes"], res["P2"]["passes"]
    if not informative:
        verdict = ("UNINFORMATIVE", "The set has no headroom. Report as a dataset failure; "
                                    "do not read it as evidence either way.")
    elif a1 and a2:
        verdict = ("P1 AND P2 PASS", "The objective carries real information about structure, confirmed out of "
                                     "sample. Forward-model work has a defined ceiling worth aiming at.")
    elif a2 and not a1:
        verdict = ("P2 PASSES, P1 FAILS", "The information exists; the lever cannot exploit it. The programme needs "
                                          "a different lever or a smaller dose, not a better forward model.")
    elif a1 and not a2:
        verdict = ("P1 PASSES, P2 FAILS", "Indistinguishable from regression to the mean. Treat as a null.")
    else:
        verdict = ("BOTH FAIL", "A perfect forward model does not help. No amount of Stage 5 work can rescue "
                                "accessibility-guided diffusion as formulated. Write up and stop.")
    print(f"\n=== DECISION (Section 6) ===\n{verdict[0]}: {verdict[1]}")
    print("A CI that merely touches zero is reported as the number it is, not rounded into a verdict.")
    res["verdict"] = dict(outcome=verdict[0], reading=verdict[1])

    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_protein.csv", index=False)
    pd.DataFrame(s3).to_csv(out / "step_response.csv", index=False)
    json.dump(res, open(out / "endpoints.json", "w"), indent=2, default=float)
    print(f"\nwrote {out}/endpoints.json, per_protein.csv, step_response.csv")


if __name__ == "__main__":
    main()
