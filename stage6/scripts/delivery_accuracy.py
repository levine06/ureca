#!/usr/bin/env python
"""Did better guidance delivery buy any accuracy?

The persistence diagnostic says only ~9 % of the loss reduction guidance applies survives to the final
structure. The two delivery arms move the same calibrated dose into the part of the rollout where
marginal retention is highest (`late_extend` adds steps 180-194 to the window; `late_shift` moves the
whole window to 165-194). This script asks the only question that matters afterwards: with more of the
objective actually delivered, does Calpha RMSD move?

Contrasts are paired on (entry, seed, sample), so the comparison against the campaign's `control` and
`torsion` arms uses seed 42 only -- the one seed the delivery arms ran. Geometry counters come along
because a correction that "sticks" late could be an unrepaired distortion rather than a better structure.

    qsub -v ARMS="late_extend late_shift" stage6/jobs/submit_delivery_accuracy.pbs
"""
import argparse, csv, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_campaign as ac

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="/home/mlee116/stage6-runs/campaign_torsion")
    ap.add_argument("--out", default="stage6/results/delivery")
    ap.add_argument("--arms", nargs="+", default=["late_extend", "late_shift"],
                    help="the new delivery arms to score")
    ap.add_argument("--reference", nargs="+", default=["control", "torsion"],
                    help="arms already on disk to compare against, paired per structure")
    a = ap.parse_args()

    ac.ARMS = tuple(dict.fromkeys(list(a.reference) + list(a.arms)))
    print(f"arms: {ac.ARMS}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "stage1" / "datasets" / "validation.csv") as fh:
        entries = [f"{r['pdb_id']}_{r['label_chain_id']}" for r in csv.DictReader(fh)]

    rows = []
    for e in entries:
        r = ac.per_structure(e, a.runs)
        print(f"  {e}: {len(r)} structures across {len({x['arm'] for x in r})} arms", flush=True)
        rows += r
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no structures found")
    df.to_csv(out / "delivery_per_structure.csv", index=False)

    results = {}
    print("\n=== paired Calpha RMSD, per-protein mean, bootstrapped over proteins (positive = worse) ===")
    for new in a.arms:
        for ref in a.reference:
            c = ac.contrast(df, new, ref, entries)
            results[c["contrast"]] = c
            pp = c["per_protein"]
            better = sum(v < -ac.TOL for v in pp.values())
            same = sum(abs(v) <= ac.TOL for v in pp.values())
            print(f"  {c['contrast']:28s} n={c['n_proteins']:2d}  mean {c['mean']:+.5f} A  "
                  f"[95% CI {c['lo']:+.5f}, {c['hi']:+.5f}]  "
                  f"better/unchanged/worse {better}/{same}/{len(pp) - better - same}")

    print("\n=== best-of-5 within seed 42 (what the pool contains, not what selection picks) ===")
    sub = df[df.structure.str.startswith("seed_42_")]
    best = sub.groupby(["entry", "arm"]).rmsd.min().unstack()
    for new in a.arms:
        for ref in a.reference:
            if new not in best or ref not in best:
                continue
            d = (best[new] - best[ref]).dropna()
            m, lo, hi = ac.boot(d.values)
            print(f"  best-of-5 {new} - {ref:9s} n={len(d):2d}  mean {m:+.5f} A  [95% CI {lo:+.5f}, {hi:+.5f}]  "
                  f"better/unchanged/worse {int((d < -ac.TOL).sum())}/{int((d.abs() <= ac.TOL).sum())}/"
                  f"{int((d > ac.TOL).sum())}")

    print("\n=== geometry and accessibility loss, mean over structures ===")
    cols = [c for c in df.columns if c not in ("entry", "arm", "structure")]
    print(df.groupby("arm")[cols].mean().to_string())

    with open(out / "delivery_accuracy.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {out / 'delivery_accuracy.json'} and {out / 'delivery_per_structure.csv'}")


if __name__ == "__main__":
    main()
