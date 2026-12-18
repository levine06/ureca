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

Besides the totals, the step-by-step trace (C_t and D_t at every step of the guided window) is written for every
rollout and averaged, first within each protein and then over proteins, so the time course does not rest on one
example rollout:

    persistence_trace_by_protein.csv   per protein and step: mean C_t, mean D_t, number of rollouts
    persistence_trace_mean.csv         per step: mean over proteins of C_t and D_t with 95% bootstrap intervals, and
                                       each as a fraction of its own value at the last guided step
    persistence_trace.csv              the single example rollout, unchanged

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


def write_mean_trace(tr, out):
    """Average the per-rollout traces within each protein, then over proteins, and report how the realised gain
    accumulates through the window compared with the applied gain."""
    by = (tr.groupby(["entry", "step"])
            .agg(cumulative_applied=("cumulative_applied", "mean"), realised=("realised", "mean"),
                 n_rollouts=("realised", "size"))
            .reset_index())
    by.to_csv(out / "persistence_trace_by_protein.csv", index=False)

    rows = []
    for step, g in by.groupby("step"):
        ca, ca_lo, ca_hi = boot(g.cumulative_applied.values)
        re, re_lo, re_hi = boot(g.realised.values)
        rows.append(dict(step=int(step), n_proteins=len(g), cumulative_applied=ca, applied_lo=ca_lo, applied_hi=ca_hi,
                         realised=re, realised_lo=re_lo, realised_hi=re_hi))
    m = pd.DataFrame(rows).sort_values("step")
    # Only steps every protein contributes to, so the curve is not distorted by proteins entering or leaving it.
    full = m[m.n_proteins == m.n_proteins.max()]
    last = full.iloc[-1]
    m["applied_frac_of_last"] = m.cumulative_applied / last.cumulative_applied if last.cumulative_applied else np.nan
    m["realised_frac_of_last"] = m.realised / last.realised if last.realised else np.nan
    m.to_csv(out / "persistence_trace_mean.csv", index=False)

    print(f"\n=== mean trace over {int(m.n_proteins.max())} proteins ({len(tr.groupby(['entry', 'seed', 'sample']))} "
          f"rollouts), averaged within protein first ===")
    show = m.iloc[::max(1, len(m) // 12)]
    if m.iloc[-1].step not in set(show.step):
        show = pd.concat([show, m.iloc[[-1]]])
    print(show[["step", "n_proteins", "cumulative_applied", "realised", "realised_lo", "realised_hi",
                "applied_frac_of_last", "realised_frac_of_last"]].round(6).to_string(index=False))
    f = m[m.step.isin(full.step)]
    for share in (0.5, 0.9):
        hit_r = f[f.realised_frac_of_last >= share].step.min()
        hit_a = f[f.applied_frac_of_last >= share].step.min()
        print(f"  first step reaching {share:.0%} of the final value: applied {hit_a}, realised {hit_r}")
    print("  (if realised reaches 90% well before applied does, corrections late in the window are not surviving)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("/home/mlee116/stage6-runs/campaign_torsion"))
    ap.add_argument("--arm", default="torsion")
    ap.add_argument("--reference", default="control")
    ap.add_argument("--out", type=Path, default=Path("stage6/results/campaign_torsion"))
    a = ap.parse_args()

    rows, traces, all_traces = [], [], []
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
            # Full trace for every rollout, over every step of its guided window (first to last applied step) that both
            # arms logged. A step where guidance was attempted but not applied adds nothing to C_t but still has a D_t.
            window = [t for t in gi.index if steps[0] <= t <= last and t in cs.index]
            cum_all = gain.reindex(window, fill_value=0.0).cumsum()
            for t in window:
                all_traces.append(dict(entry=entry, seed=seed, sample=int(s), step=int(t),
                                       cumulative_applied=float(cum_all.loc[t]),
                                       realised=float(gi.loc[t, "loss_before"] - cs.loc[t])))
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

    if all_traces:
        write_mean_trace(pd.DataFrame(all_traces), a.out)

    if traces:
        t = pd.DataFrame(traces)
        t.to_csv(a.out / "persistence_trace.csv", index=False)
        print(f"\nexample rollout ({len(t)} guided steps), cumulative applied vs realised:")
        print(t.iloc[::max(1, len(t) // 12)].round(6).to_string(index=False))
    print(f"\nwrote {a.out / 'persistence.csv'}")


if __name__ == "__main__":
    main()
