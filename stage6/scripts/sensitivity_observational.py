#!/usr/bin/env python
"""Does accessibility error carry information about backbone accuracy, over the errors OpenFold3 actually makes?

Guidance can only improve a structure if the quantity it descends is coupled to the quantity we care about. Stage 6
showed accessibility error falling 5-7% with Ca RMSD unchanged, which is consistent either with a lever too weak to
matter or with the two quantities being close to independent. This is the cheap half of that question: within a
protein's own 25 candidates, does the candidate with lower accessibility error tend to have lower Ca RMSD?

Spearman is computed WITHIN each protein, because accessibility error and RMSD both vary far more between proteins than
within one, and a pooled correlation would mostly measure protein identity. The within-protein coefficient is exactly
what a reranking rule can exploit: it ranks a protein's own candidates against each other.

An oracle bound is reported alongside. Selecting the best of 25 by true accessibility error, and reporting the Ca RMSD
that selection achieves, is the most any accessibility-based selection rule could do with a perfect forward model.

    python stage6/scripts/sensitivity_observational.py --out stage6/results/sensitivity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold.controls import bootstrap_mean  # noqa: E402

ARMS = ("control", "chi", "shuffled")
ACC = ("ac_rel_mae_1.4", "ac_sc_rel_mae_1.4", "ac_error")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/pools"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    rows, summary = [], []
    for arm in ARMS:
        df = pd.read_csv(a.pools / arm / "scores" / "candidate_scores.csv")
        for entry, g in df.groupby("entry"):
            r = {"arm": arm, "entry": entry, "n": len(g),
                 "rmsd_mean": float(g.rmsd_ca.mean()), "rmsd_best": float(g.rmsd_ca.min()),
                 "rmsd_spread": float(g.rmsd_ca.max() - g.rmsd_ca.min())}
            for c in ACC:
                if c not in g:
                    continue
                r[f"spearman__{c}"] = float(stats.spearmanr(g[c], g.rmsd_ca).statistic)
                r[f"pearson__{c}"] = float(stats.pearsonr(g[c], g.rmsd_ca).statistic)
                # Oracle: pick the candidate with the lowest TRUE accessibility error, report the RMSD it gets.
                picked = g.loc[g[c].idxmin()]
                r[f"rmsd_if_picked_by__{c}"] = float(picked["rmsd_ca"])
                # Scale-free versions of the same pick. Absolute RMSD gain cannot be averaged across proteins: the
                # available gain here spans 244x (0.018 A to 4.445 A) because one protein is a failed fold at 12.4 A
                # mean RMSD, and it alone carries ~72% of the total. Averaging absolute gains measures that protein.
                #   percentile: where the picked candidate sits among its OWN 25 by true RMSD. 0 = best, 100 = worst,
                #               50 = no better than random. Depends on nothing but the within-protein ordering.
                #   norm_gain:  the share of ITS OWN available gain the pick captures, so each protein contributes
                #               a number in [0, 1] regardless of how wide its pool is.
                rank = float((g.rmsd_ca < picked["rmsd_ca"]).sum())
                r[f"pct_rank_if_picked_by__{c}"] = 100.0 * rank / max(len(g) - 1, 1)
                span = float(g.rmsd_ca.mean() - g.rmsd_ca.min())
                r[f"norm_gain_if_picked_by__{c}"] = (float(g.rmsd_ca.mean() - picked["rmsd_ca"]) / span
                                                     if span > 1e-9 else float("nan"))
            rows.append(r)

    pp = pd.DataFrame(rows)
    print(f"{pp.entry.nunique()} proteins x {len(ARMS)} arms, {int(pp.n.iloc[0])} candidates each\n")
    print(f"{'arm':<10}{'quantity':<34}{'mean':>9}   {'95% CI':<22}{'median':>9}  prot>0")
    for arm in ARMS:
        sub = pp[pp.arm == arm]
        for c in ACC:
            col = f"spearman__{c}"
            if col not in sub:
                continue
            v = sub[col].dropna().values
            m, lo, hi = bootstrap_mean(v, a.n_boot, np.random.default_rng(1))
            summary.append(dict(arm=arm, quantity=f"within-protein Spearman({c}, rmsd_ca)", mean=m,
                                mean_lo=lo, mean_hi=hi, median=float(np.median(v)),
                                n_positive=int((v > 0).sum()), n_proteins=len(v)))
            print(f"{arm:<10}{'Spearman vs rmsd_ca: ' + c:<34}{m:>+9.4f}   [{lo:+.4f}, {hi:+.4f}]"
                  f"  {np.median(v):>+9.4f}  {int((v > 0).sum())}/{len(v)}")

    print(f"\n{'arm':<10}{'selection rule':<34}{'mean Ca RMSD':>14}   vs confidence-free baselines")
    for arm in ARMS:
        sub = pp[pp.arm == arm]
        print(f"{arm:<10}{'random candidate (pool mean)':<34}{sub.rmsd_mean.mean():>14.4f}")
        for c in ACC:
            col = f"rmsd_if_picked_by__{c}"
            if col in sub:
                gain = sub[col].mean() - sub.rmsd_mean.mean()
                print(f"{arm:<10}{'oracle pick by ' + c:<34}{sub[col].mean():>14.4f}   {gain:+.4f} vs random")
                summary.append(dict(arm=arm, quantity=f"mean rmsd_ca when picking best-of-25 by {c}",
                                    mean=float(sub[col].mean()), mean_lo=None, mean_hi=None,
                                    median=float(sub[col].median()), n_positive=None, n_proteins=len(sub)))
        print(f"{arm:<10}{'oracle pick by true rmsd (best of 25)':<34}{sub.rmsd_best.mean():>14.4f}   "
              f"{sub.rmsd_best.mean() - sub.rmsd_mean.mean():+.4f} vs random")

    # The quantity that bounds the approach: of the RMSD a perfect selector could gain, what share does a perfect
    # ACCESSIBILITY selector capture? Bootstrapped over proteins, since both terms are per-protein quantities.
    print(f"\n{'arm':<10}{'metric':<24}{'gain (A)':>10}   {'95% CI':<22}{'% of oracle gain':>18}   {'95% CI':<20}")
    for arm in ARMS:
        sub = pp[pp.arm == arm]
        avail = (sub.rmsd_mean - sub.rmsd_best).values               # what a perfect RMSD selector gains
        for c in ACC:
            col = f"rmsd_if_picked_by__{c}"
            if col not in sub:
                continue
            got = (sub.rmsd_mean - sub[col]).values                  # what a perfect accessibility selector gains
            g, glo, ghi = bootstrap_mean(got, a.n_boot, np.random.default_rng(1))
            rng = np.random.default_rng(2)
            idx = rng.integers(0, len(got), size=(a.n_boot, len(got)))
            frac = 100.0 * got[idx].mean(1) / np.maximum(avail[idx].mean(1), 1e-12)
            flo, fhi = np.percentile(frac, [2.5, 97.5])
            print(f"{arm:<10}{c:<24}{g:>+10.4f}   [{glo:+.4f}, {ghi:+.4f}]  "
                  f"{100.0 * got.mean() / avail.mean():>17.1f}%   [{flo:.1f}%, {fhi:.1f}%]")
            summary.append(dict(arm=arm, quantity=f"RMSD gain from a perfect {c} selector", mean=g, mean_lo=glo,
                                mean_hi=ghi, median=float(np.median(got)), n_positive=int((got > 0).sum()),
                                n_proteins=len(got), pct_of_oracle=100.0 * got.mean() / avail.mean(),
                                pct_lo=float(flo), pct_hi=float(fhi)))

    # Why a metric can stop discriminating: a selection rule needs SPREAD among a protein's candidates, not just a low
    # mean. If guidance drives one accessibility metric towards a common floor, its within-protein variance collapses
    # and it can no longer rank, however accurate it is. Reported as the within-protein standard deviation, averaged
    # over proteins, plus how each metric agrees with ac_rel_mae_1.4 on the same structures.
    print(f"\n{'arm':<10}{'metric':<24}{'within-protein SD':>18}{'vs control':>12}"
          f"{'  rank agreement with ac_rel_mae_1.4':>36}")
    base = {}
    for arm in ARMS:
        df = pd.read_csv(a.pools / arm / "scores" / "candidate_scores.csv")
        for c in ACC:
            if c not in df:
                continue
            sd = float(df.groupby("entry")[c].std().mean())
            agree = float(np.mean([stats.spearmanr(g[c], g["ac_rel_mae_1.4"]).statistic
                                   for _, g in df.groupby("entry")])) if "ac_rel_mae_1.4" in df else float("nan")
            base.setdefault(c, sd)
            print(f"{arm:<10}{c:<24}{sd:>18.6f}{100.0 * sd / base[c] - 100.0:>11.1f}%{agree:>36.4f}")
            summary.append(dict(arm=arm, quantity=f"within-protein SD of {c}", mean=sd, mean_lo=None, mean_hi=None,
                                median=None, n_positive=None, n_proteins=int(df.entry.nunique()),
                                rank_agreement_with_ac_rel_mae=agree))

    # Scale-free selection quality. These are the headline numbers: the absolute-gain table above is reported only
    # for continuity and must not be averaged across proteins, for the reason given where it is computed.
    print(f"\n{'arm':<10}{'metric':<24}{'percentile of pick':>20}   {'95% CI':<22}"
          f"{'share of own gain':>19}   {'95% CI':<20}")
    print(f"   (50 = no better than random; 0 = always picks its protein's best candidate)")
    for arm in ARMS:
        sub = pp[pp.arm == arm]
        for c in ACC:
            pc, ng = f"pct_rank_if_picked_by__{c}", f"norm_gain_if_picked_by__{c}"
            if pc not in sub:
                continue
            v = sub[pc].dropna().values
            w = sub[ng].replace([np.inf, -np.inf], np.nan).dropna().values
            m, lo, hi = bootstrap_mean(v, a.n_boot, np.random.default_rng(1))
            gm, glo, ghi = bootstrap_mean(w, a.n_boot, np.random.default_rng(2))
            print(f"{arm:<10}{c:<24}{m:>20.1f}   [{lo:.1f}, {hi:.1f}]{'':<10}{gm:>19.3f}   [{glo:+.3f}, {ghi:+.3f}]")
            summary.append(dict(arm=arm, quantity=f"percentile rank of the {c} pick (50 = random)", mean=m,
                                mean_lo=lo, mean_hi=hi, median=float(np.median(v)), n_proteins=len(v)))
            summary.append(dict(arm=arm, quantity=f"share of own available gain captured by the {c} pick", mean=gm,
                                mean_lo=glo, mean_hi=ghi, median=float(np.median(w)), n_proteins=len(w)))

    # How much of the absolute-gain figure rests on a single protein.
    worst = pp[pp.arm == "control"].nlargest(1, "rmsd_mean")["entry"].iloc[0]
    print(f"\n   leave-one-out on {worst} (mean Ca RMSD "
          f"{float(pp[(pp.arm == 'control') & (pp.entry == worst)].rmsd_mean.iloc[0]):.2f} A):")
    for arm in ARMS:
        sub = pp[(pp.arm == arm) & (pp.entry != worst)]
        full = pp[pp.arm == arm]
        for c in ("ac_rel_mae_1.4",):
            col = f"rmsd_if_picked_by__{c}"
            if col not in sub:
                continue
            g_all = float(full.rmsd_mean.mean() - full[col].mean())
            g_loo = float(sub.rmsd_mean.mean() - sub[col].mean())
            a_all = float(full.rmsd_mean.mean() - full.rmsd_best.mean())
            a_loo = float(sub.rmsd_mean.mean() - sub.rmsd_best.mean())
            print(f"     {arm:<10}{c:<20} gain {g_all:+.4f} -> {g_loo:+.4f} A   "
                  f"share of oracle {100 * g_all / a_all:5.1f}% -> {100 * g_loo / a_loo:5.1f}%")
            summary.append(dict(arm=arm, quantity=f"absolute gain from {c} pick, excluding {worst}", mean=g_loo,
                                mean_lo=None, mean_hi=None, median=None, n_proteins=len(sub),
                                pct_of_oracle=100 * g_loo / a_loo))

    a.out.mkdir(parents=True, exist_ok=True)
    pp.to_csv(a.out / "per_protein_correlation.csv", index=False)
    pd.DataFrame(summary).to_csv(a.out / "correlation_summary.csv", index=False)
    (a.out / "correlation_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nA Spearman near zero means accessibility error cannot tell a protein's good candidates from its bad ones,\n"
          f"which would bound what ANY accessibility-based guidance or reranking can achieve. Wrote {a.out}")


if __name__ == "__main__":
    main()
