#!/usr/bin/env python
"""Does a guidance correction survive to the next diffusion step, or does the prior undo it?

SS 2.9's single-step probe predicted that a V2-driven push of 0.3-0.5 A should beat a random one by about
-0.031 A of C-alpha RMSD. SS 2.12's campaign, at a verified 0.3 A net displacement, measured `torsion - shuffled`
at +0.0004 A. The interval is wide enough to contain the prediction, so the two are not in contradiction -- but
there are two readings with opposite consequences:

  (a) the benefit is real and 15 proteins cannot resolve it      -> improving the forward model is worthwhile;
  (b) each correction is erased by the next denoising step       -> a better forward model changes nothing,
      because guidance fires ~60 times and the prior pulls back toward its own manifold after every one.

This script separates them from data already on disk. `guide_diffusion.py` logs `loss_before` and `loss_after` at
every guided step, and the control arm -- same seed, same sample, bit-identical sampler (SS 2.12) -- supplies the
trajectory the same rollout would have taken untouched. So for each (entry, seed, sample):

    applied_t  = loss_after(t) - loss_before(t)                       what guidance bought at step t
    C_t        = sum of applied_s for s <= t                          what it bought in total, if nothing were lost
    D_t        = loss_before_guided(t) - loss_before_control(t)       what actually survived to step t

Retention R = D_final / C_final.  R ~ 1 means corrections persist and compound; R ~ 0 means the prior erases each
one and the lever is fighting the sampler rather than steering it; R > 1 means guidance moved the rollout into a
different basin and the gain grew on its own.

Note what this does NOT measure: whether the accessibility gain is worth anything structurally. It measures only
whether the gain the forward model delivers reaches the final structure.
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


def load(seed_dir, arm, entry):
    f = seed_dir / arm / f"guided_steps_{entry}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d if len(d) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("/home/mlee116/stage6-runs/campaign_torsion"))
    ap.add_argument("--arm", default="torsion")
    ap.add_argument("--reference", default="control")
    ap.add_argument("--out", type=Path, default=Path("stage6/results/campaign_torsion"))
    a = ap.parse_args()

    rows, traces = [], []
    for seed_dir in sorted(a.runs.glob("*/seed_*")):
        entry, seed = seed_dir.parent.name, int(seed_dir.name.replace("seed_", ""))
        g, c = load(seed_dir, a.arm, entry), load(seed_dir, a.reference, entry)
        if g is None or c is None:
            continue
        for s in sorted(g["sample"].unique()):
            gs = g[g["sample"] == s].sort_values("step")
            cs = c[c["sample"] == s].sort_values("step").set_index("step").loss_before
            gi = gs.set_index("step")
            applied = gi.loc[gi.applied == True, ["loss_before", "loss_after"]]          # noqa: E712
            if applied.empty:
                continue
            gain = (applied.loss_after - applied.loss_before)                             # negative = improvement
            steps = list(applied.index)
            # D is read one step AFTER the last guided step where possible, so the sampler has had its say.
            last = steps[-1]
            probe_step = last + 1 if (last + 1) in gi.index and (last + 1) in cs.index else last
            D_final = float(gi.loc[probe_step, "loss_before"] - cs.loc[probe_step])
            C_final = float(gain.sum())
            rows.append(dict(entry=entry, seed=seed, sample=int(s), n_guided=len(steps),
                             applied_total=C_final, realised=D_final,
                             retention=D_final / C_final if C_final else np.nan,
                             loss_start=float(gi.loc[steps[0], "loss_before"]),
                             loss_end=float(gi.loc[probe_step, "loss_before"])))
            if entry == sorted({p.parent.name for p in a.runs.glob("*/seed_*")})[0] and seed == 42 and s == 0:
                cum = gain.cumsum()
                for t in steps:
                    if t in cs.index:
                        traces.append(dict(step=t, cumulative_applied=float(cum.loc[t]),
                                           realised=float(gi.loc[t, "loss_before"] - cs.loc[t])))

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no guided-step logs found")
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "persistence.csv", index=False)

    per = df.groupby("entry")[["applied_total", "realised", "retention"]].mean()
    per["n_guided"] = df.groupby("entry").n_guided.mean()
    print(f"\n=== guidance persistence, {a.arm} vs {a.reference} "
          f"({len(df)} rollouts, {df.n_guided.mean():.0f} guided steps each) ===")
    print("applied_total = sum of per-step loss reductions; realised = loss gap to the matched control at the end")
    print(per.sort_values("retention").round(6).to_string())

    m, lo, hi = boot(per.retention.dropna().values)
    print(f"\nretention over {len(per)} proteins: mean {m:+.3f}  [95% CI {lo:+.3f}, {hi:+.3f}]")
    print(f"  per-step equivalent: {m / per.n_guided.mean():.5f} of one step's gain survives per remaining step")
    ma, la, ha = boot(per.applied_total.values)
    mr, lr, hr = boot(per.realised.values)
    print(f"applied_total  mean {ma:+.6f}  [{la:+.6f}, {ha:+.6f}]")
    print(f"realised       mean {mr:+.6f}  [{lr:+.6f}, {hr:+.6f}]")

    if traces:
        t = pd.DataFrame(traces)
        t.to_csv(a.out / "persistence_trace.csv", index=False)
        print(f"\nexample rollout ({len(t)} guided steps), cumulative applied vs realised:")
        print(t.iloc[::max(1, len(t) // 12)].round(6).to_string(index=False))
    print(f"\nwrote {a.out / 'persistence.csv'}")


if __name__ == "__main__":
    main()
