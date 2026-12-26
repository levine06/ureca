#!/usr/bin/env python
"""The pre-registered analysis of the iterated-descent experiment.

Implements stage6/ITERATED_PREREGISTRATION.md Sections 5 and 6 exactly: P1, P2, P3, S1-S5 and the decision
rule as a coded branch. WRITTEN AND COMMITTED BEFORE THE ARRAY FINISHED, which is the one thing the oracle
analysis could not claim (see ORACLE_PREREGISTRATION.md Section 9).

Every contrast is paired within candidate -- both levers act on the SAME starting structure, so the difference
is within-structure and its variance is far smaller than the difference of two independently averaged arms --
then averaged per protein before bootstrapping, so no protein contributes more than one unit regardless of how
many candidates it has.

    python stage6/scripts/iterated_analysis.py --in <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
N_BOOT = 10000
SEED = 0                      # Section 5
ITER_END = 25                 # Section 5: endpoints are at iteration 25
PILOTS = ("4QY7_A", "7QB8_A")  # Section 9 / Section 10: reported with and without these


def boot_mean(v, rng):
    """Percentile bootstrap of the mean of one paired quantity, resampling PROTEINS."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan"), float("nan"), 0
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    d = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(v)


def boot_diff(a, b, rng):
    """Percentile bootstrap of mean(a) - mean(b) for two INDEPENDENT groups of proteins (S4-style)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan"), (len(a), len(b))
    da = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), size=(N_BOOT, len(b)))].mean(1)
    d = da - db
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), (len(a), len(b))


def per_candidate(df, col, it):
    """(entry, candidate, lever) -> value of `col` at iteration `it`, minus its value at iteration 0."""
    a = df[df.iteration == it].set_index(["entry", "candidate", "lever"])[col]
    z = df[df.iteration == 0].set_index(["entry", "candidate", "lever"])[col]
    return (a - z).rename(f"d_{col}")


def protein_means(s, levers):
    """Wide per-protein table of a per-candidate delta, one column per lever."""
    w = s.reset_index().pivot_table(index=["entry", "candidate"], columns="lever", values=s.name)
    for lv in levers:
        if lv not in w:
            w[lv] = np.nan
    return w.groupby("entry").mean()


def row(name, m, lo, hi, n, passes=None, note=""):
    return dict(endpoint=name, mean=m, lo=lo, hi=hi, n=n, passes=passes, note=note)


def main():
    global ITER_END
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path,
                    default=Path("/home/mlee116/stage6-runs/oracle/iterated"))
    ap.add_argument("--subgroups", type=Path,
                    default=ROOT / "stage6" / "datasets" / "oracle_subgroups.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "stage6" / "results" / "iterated")
    ap.add_argument("--iter-end", type=int, default=ITER_END,
                    help="endpoint iteration; the registered value, overridable ONLY to dry-run the script "
                         "on a short pilot before the real array lands")
    a = ap.parse_args()
    ITER_END = a.iter_end
    a.out.mkdir(parents=True, exist_ok=True)

    files = sorted(a.inp.glob("iter_*.csv"))
    if not files:
        raise SystemExit(f"FATAL: no iter_*.csv in {a.inp}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    sg = pd.read_csv(a.subgroups).set_index("entry")["subgroup"]

    # Guard: every protein must have reached the registered endpoint, or the endpoint is not what it says.
    reached = df[df.iteration == ITER_END].groupby("entry").lever.nunique()
    short = sorted(set(df.entry.unique()) - set(reached[reached >= 3].index))
    if short:
        print(f"WARNING: {len(short)} proteins lack all 3 levers at iteration {ITER_END}: {short[:8]}")

    levers = ["v2_atom", "v2_torsion", "random"]
    d_rmsd = protein_means(per_candidate(df, "rmsd", ITER_END), levers)
    d_loss = protein_means(per_candidate(df, "loss", ITER_END), levers)
    d_v2 = protein_means(per_candidate(df, "loss_v2", ITER_END), levers)
    d_rmsd["subgroup"] = sg.reindex(d_rmsd.index)

    out = {"n_proteins": int(len(d_rmsd)), "n_rows": int(len(df)), "iter_end": ITER_END}

    for tag, frame in (("all", d_rmsd), ("no_pilots", d_rmsd.drop(index=[p for p in PILOTS if p in d_rmsd.index]))):
        low = frame[frame.subgroup == "low_plddt"]
        high = frame[frame.subgroup == "high_plddt"]
        rng = np.random.default_rng(SEED)
        res = []

        m, lo, hi, n = boot_mean(low.v2_atom - low.random, rng)
        res.append(row("P1 d_rmsd(v2_atom) - d_rmsd(random), low pLDDT", m, lo, hi, n, bool(hi < 0),
                       "confounded by cumulative displacement; see Deviations"))
        m2, lo2, hi2, n2 = boot_mean(low.v2_atom, rng)
        res.append(row("P2 d_rmsd(v2_atom), low pLDDT", m2, lo2, hi2, n2, bool(hi2 < 0)))
        m3, lo3, hi3, n3 = boot_mean(low.v2_atom - low.v2_torsion, rng)
        res.append(row("P3 d_rmsd(v2_atom) - d_rmsd(v2_torsion), low pLDDT", m3, lo3, hi3, n3, bool(hi3 < 0),
                       "the lever test: same objective, same step, only parameterisation differs"))
        m4, lo4, hi4, n4 = boot_mean(high.v2_atom, rng)
        res.append(row("S4 d_rmsd(v2_atom), high pLDDT", m4, lo4, hi4, n4, None, "predicted positive"))

        out[tag] = dict(endpoints=res,
                        better_counts={lv: int((low[lv] < 0).sum()) for lv in levers},
                        n_low=int(len(low)), n_high=int(len(high)))

        if tag == "all":
            p1, p2, p3 = (hi < 0), (hi2 < 0), (hi3 < 0)
            # n from boot_mean is 0 whenever fewer than 2 proteins survived, and `nan < 0` is False, so an
            # incomplete or broken run would otherwise fall through every branch below and print the most
            # damning verdict with no data behind it. The dry run on 2 pilot proteins did exactly that.
            enough = min(n, n2, n3) >= 10

    # S2: does descending the surrogate also reduce REAL SASA disagreement?
    rng = np.random.default_rng(SEED)
    s2 = {}
    for lv in levers:
        m, lo, hi, n = boot_mean(d_loss[lv], rng)
        s2[lv] = dict(mean=m, lo=lo, hi=hi, n=n)
    v2m = {lv: dict(zip(("mean", "lo", "hi", "n"), boot_mean(d_v2[lv], np.random.default_rng(SEED))))
           for lv in levers}
    out["S2_real_sasa"] = s2
    out["S2_surrogate"] = v2m
    s2_ok = bool(s2["v2_atom"]["hi"] < 0)
    out["S2_passes"] = s2_ok

    # S1: the trajectory, averaged over proteins at every iteration.
    traj = []
    for it in sorted(df.iteration.unique()):
        w = protein_means(per_candidate(df, "rmsd", it), levers)
        w["subgroup"] = sg.reindex(w.index)
        lw = w[w.subgroup == "low_plddt"]
        traj.append(dict(iteration=int(it),
                         **{f"{lv}_low": float(lw[lv].mean()) for lv in levers},
                         **{f"{lv}_all": float(w[lv].mean()) for lv in levers}))
    pd.DataFrame(traj).to_csv(a.out / "trajectory.csv", index=False)
    tl = [t["v2_atom_low"] for t in traj]
    best_it = int(np.nanargmin(tl))
    out["S1_trajectory"] = dict(best_iteration=best_it, best_value=float(tl[best_it]),
                                final_value=float(tl[-1]),
                                shape=("compounds" if best_it == len(tl) - 1
                                       else "turns" if tl[-1] > tl[best_it] + 1e-9 else "plateaus"))

    # S3: geometry at the endpoint, against random at matched cumulative displacement.
    g = df[df.iteration == ITER_END].groupby("lever")[
        ["n_peptide_outliers", "n_ca_bond_outliers", "n_ca_clashes", "cum_disp"]].mean()
    out["S3_geometry"] = json.loads(g.to_json(orient="index"))

    # S5: honest early stopping -- the iteration minimising loss_v2, which is all that is visible in deployment.
    stop = (df[df.lever == "v2_atom"]
            .loc[lambda d: d.groupby(["entry", "candidate"]).loss_v2.idxmin()]
            .set_index(["entry", "candidate"]))
    base = (df[(df.lever == "v2_atom") & (df.iteration == 0)].set_index(["entry", "candidate"]))
    d_stop = (stop.rmsd - base.rmsd).groupby("entry").mean()
    low_idx = sg[sg == "low_plddt"].index
    m, lo, hi, n = boot_mean(d_stop.reindex(low_idx).dropna(), np.random.default_rng(SEED))
    out["S5_early_stop"] = dict(mean=m, lo=lo, hi=hi, n=n,
                                mean_iteration=float(stop.iteration.mean()))

    # Section 6, as a coded branch.
    if not enough:
        verdict = (f"NO VERDICT: only {min(n, n2, n3)} proteins reached iteration {ITER_END} on all three "
                   "levers, against the 37 the registration assumes. The endpoints above are not evaluable "
                   "and Section 6 is not applied.")
    elif not s2_ok:
        verdict = ("S2 FAILS: v2_atom does not reduce real SASA disagreement. Report as a surrogate-"
                   "optimisation result, not an accessibility result.")
    elif p3 and p2:
        verdict = ("P3 AND P2 PASS: the plan's Cartesian formulation works and the torsion lever was the "
                   "binding constraint. The Stage 6 null is a lever artefact. Next: a guided campaign with "
                   "--lever cartesian.")
    elif p3:
        verdict = ("P3 PASSES, P2 FAILS: Cartesian beats torsion but neither reaches truth. The lever "
                   "mattered and was not sufficient.")
    elif p1:
        verdict = ("P1 PASSES, P3 FAILS: information without conversion, as in RESULTS.md 2.16. The "
                   "parameterisation was not the problem.")
    else:
        verdict = ("P1 FAILS: iteration does not rescue the approach. With 2.15 and 2.16 this closes the "
                   "mechanism; accessibility-guided diffusion does not work in this design.")
    out["verdict"] = verdict

    json.dump(out, open(a.out / "endpoints.json", "w"), indent=2, default=float)
    d_rmsd.to_csv(a.out / "per_protein.csv")

    for tag in ("all", "no_pilots"):
        print(f"\n=== {tag} ===")
        for r in out[tag]["endpoints"]:
            p = "" if r["passes"] is None else ("  PASS" if r["passes"] else "  fail")
            print(f"  {r['endpoint']:<58} {r['mean']:+.4f}  [{r['lo']:+.4f}, {r['hi']:+.4f}]  n={r['n']}{p}")
    print(f"\nS1 {out['S1_trajectory']}")
    print(f"S2 real SASA, v2_atom: {s2['v2_atom']['mean']:+.3e} "
          f"[{s2['v2_atom']['lo']:+.3e}, {s2['v2_atom']['hi']:+.3e}]  passes={s2_ok}")
    print(f"S5 early stop: {out['S5_early_stop']}")
    print(f"\nVERDICT: {verdict}")
    print(f"wrote {a.out}/endpoints.json")


if __name__ == "__main__":
    main()
