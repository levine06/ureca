#!/usr/bin/env python
"""Analyse the Stage 6 validation campaign, following stage6/PREREGISTRATION.md exactly.

The protocol is fixed in that document and this script implements it rather than leaving it to judgement after the
numbers exist. In particular the decision rule is coded, not applied by eye: the effect under test is ~0.003 A against a
paired noise level of ~0.004 A, which is small enough that choosing the analysis afterwards would decide the outcome.

Endpoint: paired delta = rmsd(guided) - rmsd(control), paired on (protein, seed, sample), averaged per protein, then
bootstrapped over PROTEINS -- structures within a protein are not independent. The primary set is ALL 15 validation
proteins: the guidance fraction is selected on development proteins (stage6/scripts/select_fraction.py), so no validation
protein informed a parameter used to generate its own structures and there is nothing to exclude.

This is the MECHANISM analysis. The Stage 6 deliverable is the A-E condition tables, built from the same runs by
build_condition_tables.py; this script asks the separate question of whether guidance moves structures towards the
truth at all, independently of whether a selection rule can then exploit it.

    python stage6/scripts/analyse_campaign.py --runs /home/mlee116/stage6-runs/campaign --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from compare_runs import kabsch_rmsd, load_v2, model_ca, native_ca      # noqa: E402
from guide_diffusion import TRUTH, find_entry, geometry                 # noqa: E402

sys.path.insert(0, str(ROOT / "stage5"))
from accessibility_v2 import residue_types                              # noqa: E402
from differentiable_accessibility import accessibility as access_v1     # noqa: E402
from fit_accessibility_v2 import predicted as all_atoms                 # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
ARMS = ("control", "control2", "chi", "shuffled")      # rebound by main() when --guided names another lever
TOL = 0.01                           # Stage 4's "unchanged" tolerance, in angstroms


def per_structure(entry, runs_dir):
    """One row per (seed, sample, arm) for `entry`, or an empty list if nothing was produced."""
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
    for arm in ARMS:
        for cif in sorted((Path(runs_dir) / entry).rglob(f"{arm}/**/*_model.cif")):
            xyz, ok = model_ca(cif, n_res)
            both = ok & cmask.numpy()
            g = geometry(torch.tensor(np.nan_to_num(xyz["CA"])), torch.tensor(both),
                         bb_c=torch.tensor(np.nan_to_num(xyz["C"])), bb_n=torch.tensor(np.nan_to_num(xyz["N"])))
            m = both & nat_ok
            ca_np, sc_np = all_atoms(cif, n_res)
            ca = torch.tensor(np.nan_to_num(ca_np), dtype=torch.float64)
            sc = torch.tensor(np.nan_to_num(sc_np), dtype=torch.float64)
            est2 = v2(ca[cmask], sc[cmask], aa[cmask])
            o2 = torch.zeros(n_res, dtype=est2.dtype).masked_scatter(cmask, est2)
            est1 = access_v1(torch.tensor(np.nan_to_num(xyz["CA"]), dtype=torch.float64)[cmask])
            o1 = torch.zeros(n_res, dtype=est1.dtype).masked_scatter(cmask, est1)
            key = cif.name.replace(f"{entry}_", "").replace("_model.cif", "")      # seed_<s>_sample_<i>
            out.append(dict(entry=entry, arm=arm, structure=key,
                            rmsd=kabsch_rmsd(xyz["CA"][m], nat["CA"][m]),
                            L_access=float(((o1[lmask] - ref[lmask]) ** 2).mean()),
                            L_access_v2=float(((o2[lmask] - ref.to(o2.dtype)[lmask]) ** 2).mean()), **g))
    return out


def boot(values, n=10000, seed=0):
    """Percentile bootstrap over the elements of `values` (protein-level means)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def contrast(df, a, b, entries):
    """Paired per-protein mean of rmsd(a) - rmsd(b), bootstrapped over proteins."""
    means, kept = [], []
    for e in entries:
        sub = df[df.entry == e]
        pa = sub[sub.arm == a].set_index("structure").rmsd
        pb = sub[sub.arm == b].set_index("structure").rmsd
        common = pa.index.intersection(pb.index)
        if len(common):
            means.append(float((pa[common] - pb[common]).mean()))
            kept.append(e)
    m, lo, hi = boot(means)
    return dict(contrast=f"{a} - {b}", n_proteins=len(kept), mean=m, lo=lo, hi=hi,
                excludes_zero=bool(np.isfinite(lo) and (hi < 0 or lo > 0)), improves=bool(np.isfinite(hi) and hi < 0),
                per_protein=dict(zip(kept, means)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="/home/mlee116/stage6-runs/campaign")
    ap.add_argument("--out", default="/home/mlee116/stage6-runs/campaign/analysis")
    ap.add_argument("--guided", default="chi",
                    help="name of the guided arm; the phi/psi campaign passes `torsion`. The decision rule below was "
                         "pre-registered for the chi campaign -- reusing it unchanged is deliberate, but this run was "
                         "not itself pre-registered and the write-up has to say so.")
    a = ap.parse_args()
    global ARMS
    G = a.guided
    ARMS = ("control", "control2", G, "shuffled")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "stage1" / "datasets" / "validation.csv") as fh:
        entries = [f"{r['pdb_id']}_{r['label_chain_id']}" for r in csv.DictReader(fh)]

    rows = []
    for e in entries:
        r = per_structure(e, a.runs)
        print(f"  {e}: {len(r)} structures across {len({x['arm'] for x in r})} arms", flush=True)
        rows += r
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no structures found; has the campaign run?")
    df.to_csv(out / "per_structure.csv", index=False)

    primary = entries
    print(f"\n=== primary set: all {len(primary)} validation proteins (fraction selected on development) ===")
    results = {}
    # control2 - control FIRST: it is the noise floor, and every other contrast is read against it. If it is not
    # distinguishable from zero, the paired design is sound and a non-zero chi - control means something. If it is
    # NOT, then run-to-run nondeterminism is on the same scale as the effect and no paired contrast here is
    # interpretable -- which is a finding about the measurement, and has to be known before the others are read.
    for a_, b_ in (("control2", "control"), (G, "control"), (G, "shuffled"), ("shuffled", "control")):
        r = contrast(df, a_, b_, primary)
        results[r["contrast"]] = r
        print(f"  {r['contrast']:22s} n={r['n_proteins']:2d}  mean {r['mean']:+.5f} A  "
              f"[95% CI {r['lo']:+.5f}, {r['hi']:+.5f}]  {'excludes 0' if r['excludes_zero'] else 'spans 0'}")

    # ---- the pre-registered decision rule, applied mechanically --------------------------------------------------
    c, s = results[f"{G} - control"], results[f"{G} - shuffled"]
    print("\n=== decision (stage6/PREREGISTRATION.md) ===")
    if c["excludes_zero"] and c["improves"] and s["excludes_zero"] and s["improves"]:
        verdict = "GUIDANCE WORKS: improves over control AND over the shuffled reference"
        if abs(c["mean"]) < TOL:
            verdict += f"; but |{c['mean']:.5f}| < {TOL} A, so statistically detectable and practically negligible"
    elif c["excludes_zero"] and c["improves"]:
        verdict = (f"PERTURBATION, NOT ACCESSIBILITY: {G} beats control, but not the shuffled reference, so the "
                   "objective is not doing the work")
    else:
        verdict = ("FALSIFIED at this parameterisation: no improvement over control, with the best available model, "
                   "the best available lever and no geometry confound")
    print(" ", verdict)

    # The contrasts above average over every structure in the pool. The Stage 6 question is narrower and harder:
    # does guidance put a BETTER structure in the pool at all?  That is best-of-N, which depends only on the pool's
    # best member and is unaffected by how the other 24 fared. It is also the number directly comparable to the chi
    # campaign's -0.0006 A, so it is computed the same way: per protein, then bootstrapped over proteins.
    print(f"\n=== best-of-N containment: min rmsd over all 25 structures per protein ===")
    best = df.groupby(["entry", "arm"]).rmsd.min().unstack()
    for arm in ARMS[1:]:
        if arm not in best.columns:
            continue
        d = (best[arm] - best["control"]).dropna()
        m, lo, hi = boot(d.values)
        print(f"  best-of-N {arm:9s} - control   n={len(d):2d}  mean {m:+.5f} A  [95% CI {lo:+.5f}, {hi:+.5f}]  "
              f"better/unchanged/worse {int((d < -TOL).sum())}/{int((d.abs() <= TOL).sum())}/{int((d > TOL).sum())}")
    best.round(4).to_csv(out / "best_of_n.csv")
    print(best.round(4).to_string())

    geo = df[df.n_peptide_outliers > 0]
    print(f"\ngeometry gate: {len(geo)} of {len(df)} structures have a non-zero peptide C-N outlier count"
          + (" (flagged, not dropped)" if len(geo) else ""))
    for arm in ARMS:
        sub = df[df.arm == arm]
        print(f"  {arm:9s} L_access_v2 {sub.L_access_v2.mean():.5f}   L_access {sub.L_access.mean():.5f}   "
              f"Ca outliers {sub.n_ca_bond_outliers.mean():.2f}   clashes {sub.n_ca_clashes.mean():.2f}")

    json.dump(dict(results=results, verdict=verdict, n_structures=len(df)), open(out / "decision.json", "w"), indent=2)
    print(f"\nwrote {out}/per_structure.csv and {out}/decision.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
