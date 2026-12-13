#!/usr/bin/env python
"""Stage 6 follow-up: two questions the campaign tables do not answer, from the scored pools alone.

1. Real accessibility agreement. Guidance lowered V2's loss by 10.7%. Did the guided structures also agree better with
   the reference when accessibility is computed by real SASA (Stage 3's scorer), or did guidance only satisfy V2?
   Paired per structure on (protein, seed, sample), averaged per protein, bootstrapped over proteins -- the same design
   as analyse_campaign.py's RMSD contrast.

2. Best of 25. The research plan's headline test: is the most accurate structure in the guided pool better than the most
   accurate one in the unguided pool? Per protein, min rmsd_ca (and max lDDT / TM-score) over each pool's 25 candidates.
   This is an oracle comparison: it uses the native structure to pick, so it measures what the pool CONTAINS, not what
   any selection rule would find.

Nothing is regenerated or rescored. The inputs are the three candidate_scores.csv files score_pools.py wrote, one per arm:

    <pools>/{control,chi,shuffled}/scores/candidate_scores.csv

    PYTHONPATH=stage3/truth_accessibility/src python stage6/scripts/followup_pools.py \
        --pools /home/mlee116/stage6-runs/pools --out <dir>

Writes accessibility_per_protein.csv, best_of_pool_per_protein.csv, summary.csv and summary.json in --out, and prints
the summary. Negative differences favour the first arm named (e.g. chi - control < 0: guidance is better) for every
metric where lower is better; for lDDT and TM-score the sign is flipped before reporting so negative still means better.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold.controls import bootstrap_mean, bootstrap_median  # noqa: E402

ARMS = ("control", "chi", "shuffled")
CONTRASTS = (("chi", "control"), ("chi", "shuffled"), ("shuffled", "control"))
KEY = re.compile(r"seed_(\d+)_sample_(\d+)")
TOL = 0.01          # angstrom: Stage 4's "unchanged" tolerance for RMSD

# Accessibility error columns from stage3/scoring/score_candidates.py, all against the experimental structure's own values.
# Lower is better.
ACCESS = {
    "ac_rel_mae_1.4": "relative SASA MAE, 1.4 A probe (the quantity guidance targets)",
    "ac_sc_rel_mae_1.4": "side-chain relative SASA MAE, 1.4 A probe",
    "ac_error": "headline accessibility error (Stage 4's reranking input)",
}
# Best-of-pool metrics: (column, True if lower is better).
BEST = (("rmsd_ca", True), ("lddt_ca", False), ("tm_score", False))


def load(pools, arm):
    path = pools / arm / "scores" / "candidate_scores.csv"
    if not path.exists():
        sys.exit(f"missing {path}: run score_pools.py for the {arm} arm first")
    df = pd.read_csv(path)
    keys = df["candidate"].astype(str).str.extract(KEY)
    if keys.isna().any().any():
        bad = df.loc[keys.isna().any(axis=1), "candidate"].head(3).tolist()
        sys.exit(f"{arm}: cannot read seed/sample from candidate names such as {bad}")
    df["seed"], df["sample"] = keys[0].astype(int), keys[1].astype(int)
    if df.duplicated(["entry", "seed", "sample"]).any():
        sys.exit(f"{arm}: duplicate (entry, seed, sample) rows")
    return df


def check(frames, expect_proteins, expect_pool):
    """The pools must hold the same structures, or a paired difference is not paired."""
    keysets = {arm: set(map(tuple, df[["entry", "seed", "sample"]].values)) for arm, df in frames.items()}
    ref = keysets["control"]
    for arm, ks in keysets.items():
        if ks != ref:
            sys.exit(f"{arm} and control hold different structures: {len(ks ^ ref)} (entry, seed, sample) keys differ")
    sizes = frames["control"].groupby("entry").size()
    if expect_proteins and len(sizes) != expect_proteins:
        sys.exit(f"expected {expect_proteins} proteins, found {len(sizes)}")
    if expect_pool and (sizes != expect_pool).any():
        sys.exit(f"expected {expect_pool} candidates per protein, found {sizes[sizes != expect_pool].to_dict()}")
    return sorted(sizes.index)


def summarise(values, label, metric, kind, n_boot):
    v = np.asarray(values, float)
    m, mlo, mhi = bootstrap_mean(v, n_boot, np.random.default_rng(1))
    md, dlo, dhi = bootstrap_median(v, n_boot, np.random.default_rng(2))
    row = dict(analysis=kind, metric=metric, contrast=label, n_proteins=int(np.isfinite(v).sum()),
               mean=m, mean_lo=mlo, mean_hi=mhi, median=md, median_lo=dlo, median_hi=dhi,
               n_better=int((v < 0).sum()), n_worse=int((v > 0).sum()))
    if metric == "rmsd_ca":
        row.update(n_better=int((v < -TOL).sum()), n_unchanged=int((np.abs(v) <= TOL).sum()), n_worse=int((v > TOL).sum()))
    return row


def accessibility(frames, entries, n_boot):
    """Paired per structure, then averaged per protein."""
    cols = [c for c in ACCESS if all(c in df for df in frames.values())]
    merged = None
    for arm, df in frames.items():
        part = df[["entry", "seed", "sample", *cols]].rename(columns={c: f"{c}__{arm}" for c in cols})
        merged = part if merged is None else merged.merge(part, on=["entry", "seed", "sample"])
    per_protein, summary = [], []
    for e in entries:
        g = merged[merged.entry == e]
        row = {"entry": e, "n_structures": len(g)}
        for c in cols:
            for arm in ARMS:
                row[f"{c}__{arm}"] = float(g[f"{c}__{arm}"].mean())
            for a, b in CONTRASTS:
                row[f"{c}__{a}_minus_{b}"] = float((g[f"{c}__{a}"] - g[f"{c}__{b}"]).mean())
        per_protein.append(row)
    pp = pd.DataFrame(per_protein)
    for c in cols:
        for a, b in CONTRASTS:
            s = summarise(pp[f"{c}__{a}_minus_{b}"], f"{a} - {b}", c, "accessibility (paired per structure)", n_boot)
            s.update({f"mean_{arm}": float(pp[f"{c}__{arm}"].mean()) for arm in ARMS})
            summary.append(s)
    return pp, summary


def best_of_pool(frames, entries, n_boot):
    per_protein, summary = [], []
    for e in entries:
        row = {"entry": e}
        for col, lower in BEST:
            for arm, df in frames.items():
                vals = df.loc[df.entry == e, col]
                row[f"best_{col}__{arm}"] = float(vals.min() if lower else vals.max())
            for a, b in CONTRASTS:
                d = row[f"best_{col}__{a}"] - row[f"best_{col}__{b}"]
                row[f"best_{col}__{a}_minus_{b}"] = d if lower else -d      # negative = first arm better, always
        per_protein.append(row)
    pp = pd.DataFrame(per_protein)
    for col, lower in BEST:
        if f"best_{col}__control" not in pp or pp[f"best_{col}__control"].isna().all():
            continue
        for a, b in CONTRASTS:
            s = summarise(pp[f"best_{col}__{a}_minus_{b}"], f"{a} - {b}", col,
                          "best of pool" + ("" if lower else " (sign flipped: negative = better)"), n_boot)
            s.update({f"mean_best_{arm}": float(pp[f"best_{col}__{arm}"].mean()) for arm in ARMS})
            summary.append(s)
    return pp, summary


def report(summary):
    for kind in dict.fromkeys(r["analysis"] for r in summary):
        print(f"\n== {kind}")
        print(f"   {'metric':<20}{'contrast':<20}{'mean':>10}   {'95% CI':<22}{'median':>10}   better/worse")
        for r in (r for r in summary if r["analysis"] == kind):
            counts = (f"{r['n_better']}/{r['n_unchanged']}/{r['n_worse']} (b/u/w)" if "n_unchanged" in r
                      else f"{r['n_better']}/{r['n_worse']}")
            print(f"   {r['metric']:<20}{r['contrast']:<20}{r['mean']:>+10.5f}   "
                  f"[{r['mean_lo']:+.5f}, {r['mean_hi']:+.5f}]  {r['median']:>+10.5f}   {counts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/pools"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-proteins", type=int, default=15, help="0 to skip the check")
    ap.add_argument("--expect-pool", type=int, default=25, help="candidates per protein per arm; 0 to skip the check")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    frames = {arm: load(a.pools, arm) for arm in ARMS}
    entries = check(frames, a.expect_proteins, a.expect_pool)
    print(f"{len(entries)} proteins, {len(frames['control'])} structures per arm, arms {', '.join(ARMS)}")

    acc_pp, acc_sum = accessibility(frames, entries, a.n_boot)
    best_pp, best_sum = best_of_pool(frames, entries, a.n_boot)
    summary = acc_sum + best_sum

    a.out.mkdir(parents=True, exist_ok=True)
    acc_pp.to_csv(a.out / "accessibility_per_protein.csv", index=False)
    best_pp.to_csv(a.out / "best_of_pool_per_protein.csv", index=False)
    pd.DataFrame(summary).to_csv(a.out / "summary.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(dict(pools=str(a.pools), n_proteins=len(entries),
                                                        columns=ACCESS, summary=summary), indent=1))
    report(summary)
    print(f"\nNegative = first arm better. Wrote {a.out}")


if __name__ == "__main__":
    main()
