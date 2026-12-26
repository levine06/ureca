#!/usr/bin/env python
"""Numerical robustness audit of the torsion gradient behind RESULTS.md 2.16.

Frozen in stage6/TORSION_AUDIT.md BEFORE any result here was examined. This audits an existing committed
number. It cannot confirm 2.16; it can only establish whether -0.0075 A survives its own numerical choices.

gradient_probe.py's oracle arm takes dL/dtheta by central differences at FD_DEG = 0.5 degrees against real
Shrake-Rupley SASA at n_points = 1000. Neither constant was ever varied. The separate Cartesian sweep
(stage6/results/fd_convergence/) found 0.944 direction agreement between the committed Cartesian setting and
a finer one, which is why this exists -- but that sweep was Cartesian and says nothing about this gradient.

The deciding quantity is Section 5 item 4: the accessibility-loss and Ca-RMSD change after one step at
matched displacement. Cosine and relative norm are diagnostics that explain it. No cosine value is a pass.

The target is RECOMPUTED from the experimental structure at each n_points. Holding it at 1000 while varying
the candidate would confound a moved target with a better-resolved gradient. The Gly-X-Gly max-ASA
denominator is a per-residue-type constant built at n_points = 10000 and does not move with this setting, so
only the numerator varies. Fidelity of that recomputation against the committed npz is reported as
ref_maxdiff_1000, which should be ~0.

    python stage6/scripts/torsion_audit.py --entries 7WCI_A --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold import compute_accessibility                                  # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif                 # noqa: E402
from accessfold.structures.predicted import load_predicted_chain             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "stage5"))
# The exact torsion definitions and coordinate-processing path 2.16 used.
from gradient_probe import ca_rmsd_to_truth, scale_to_displacement            # noqa: E402
from backbone_sensitivity import apply_torsions, torsion_masks                # noqa: E402

N_POINTS = (1000, 4000, 10000)          # 10000 is the reference, at FD_DEG 0.5 only
FD_DEGS = (0.25, 0.5, 1.0)              # 0.5 is committed
REF_SETTING = (10000, 0.5)
COMMITTED = (1000, 0.5)
TARGETS = (0.05, 0.10)                  # Angstroms of Ca RMSD, matched across settings
TOP_K = 10                              # largest torsion components tracked for rank stability


def rel_profile(st, coords, probe, n_points):
    res = compute_accessibility(st.with_coords(coords), method="relative_sasa",
                                probe_radius=probe, n_points=n_points)
    return res.values("relative")


def loss_of(st, coords, probe, ref, mask, n_points):
    y = rel_profile(st, coords, probe, n_points)
    m = mask & np.isfinite(y)
    return float(np.mean((y[m] - ref[m]) ** 2)) if m.any() else float("nan")


def fd_torsion_grad(st, coords, torsions, probe, ref, mask, fd_deg, n_points):
    """dL/dtheta for every phi/psi, central differences. Same form as gradient_probe.fd_gradient."""
    g = np.zeros(len(torsions))
    d = np.radians(fd_deg)
    for k in range(len(torsions)):
        step = np.zeros(len(torsions))
        step[k] = d
        lp = loss_of(st, apply_torsions(coords, torsions, step), probe, ref, mask, n_points)
        step[k] = -d
        lm = loss_of(st, apply_torsions(coords, torsions, step), probe, ref, mask, n_points)
        if np.isfinite(lp) and np.isfinite(lm):
            g[k] = (lp - lm) / (2.0 * d)
    return g


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def top_overlap(a, b, k=TOP_K):
    """Overlap count and Spearman of the k largest-|component| torsions of the reference."""
    from scipy.stats import spearmanr
    ia = set(np.argsort(-np.abs(a))[:k].tolist())
    ib = np.argsort(-np.abs(b))[:k]
    rho = spearmanr(np.abs(a)[ib], np.abs(b)[ib]).statistic if k > 2 else float("nan")
    return len(ia & set(ib.tolist())), float(rho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "stage6" / "datasets" / "spares.csv")
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/oracle/pools"))
    ap.add_argument("--arm", default="control")
    ap.add_argument("--truth-dir", type=Path,
                    default=ROOT / "stage3" / "truth_accessibility" / "results_spares")
    ap.add_argument("--cif-cache", type=Path, default=Path("/home/mlee116/accessibility-run/accessfold/cif_cache"))
    ap.add_argument("--entries", nargs="+", required=True)
    ap.add_argument("--probe", type=float, default=1.4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r for r in csv.DictReader(open(a.csv))}
    rows, summary = [], {}

    for entry in a.entries:
        m = meta.get(entry)
        tpath = a.truth_dir / f"{entry}.npz"
        if m is None or not tpath.exists():
            print(f"  skip {entry}: no metadata or truth file", flush=True)
            continue
        cif = next((p for p in (a.cif_cache / f"{m['pdb_id']}.cif.gz", a.cif_cache / f"{m['pdb_id']}.cif")
                    if p.exists()), None)
        if cif is None:
            print(f"  skip {entry}: no experimental mmCIF", flush=True)
            continue
        truth = np.load(tpath, allow_pickle=True)
        ref_npz, tmask = truth["rel_1.4"], truth["mask"].astype(bool)
        tst, _, _ = load_chain_from_mmcif(cif, m["label_chain_id"], m["sequence"])
        t_idx = np.full(len(ref_npz), -1, dtype=int)
        for j, (r, nm) in enumerate(zip(tst.residue_index.tolist(), tst.atom_names.tolist())):
            if nm == "CA":
                t_idx[r] = j
        truth_has = t_idx >= 0
        truth_ca = np.full((len(ref_npz), 3), np.nan)
        truth_ca[truth_has] = tst.coords[t_idx[truth_has]]

        cands = sorted((a.pools / a.arm / "predictions" / entry).rglob("*_model.cif"))[:1]
        if not cands:
            print(f"  skip {entry}: no candidate", flush=True)
            continue
        st, _, _ = load_predicted_chain(cands[0], "A", m["sequence"])
        x0 = st.coords
        ca_idx = np.flatnonzero(st.atom_names == "CA")
        torsions = torsion_masks(st)
        if not torsions or len(ca_idx) < 10:
            print(f"  skip {entry}: no torsions", flush=True)
            continue
        r0, _ = ca_rmsd_to_truth(x0, st, truth_ca, truth_has)

        # Targets recomputed at each density, and the fidelity of that recomputation at the committed one.
        refs = {n: rel_profile(tst, tst.coords, a.probe, n) for n in N_POINTS}
        both = np.isfinite(refs[1000]) & np.isfinite(ref_npz)
        ref_maxdiff = float(np.max(np.abs(refs[1000][both] - ref_npz[both]))) if both.any() else float("nan")
        print(f"{entry}: {len(torsions)} torsions, {len(x0)} atoms, rmsd0 {r0:.4f}, "
              f"ref recompute vs npz max|diff| = {ref_maxdiff:.3e}", flush=True)

        grads = {}
        for n_points in N_POINTS:
            ref_n = refs[n_points]
            y0 = rel_profile(st, x0, a.probe, n_points)
            mask = tmask & np.isfinite(ref_n) & np.isfinite(y0)
            l0 = loss_of(st, x0, a.probe, ref_n, mask, n_points)
            for fd_deg in FD_DEGS:
                if n_points == REF_SETTING[0] and fd_deg != REF_SETTING[1]:
                    continue
                t0 = time.time()
                g = fd_torsion_grad(st, x0, torsions, a.probe, ref_n, mask, fd_deg, n_points)
                grads[(n_points, fd_deg)] = g
                row = dict(entry=entry, n_points=n_points, fd_deg=fd_deg, n_torsions=len(torsions),
                           rmsd0=r0, loss0=l0, ref_maxdiff_1000=ref_maxdiff,
                           grad_norm=float(np.linalg.norm(g)),
                           n_dead=int((g == 0).sum()), secs=round(time.time() - t0, 1))
                # The deciding quantity: one step at matched displacement.
                for target in TARGETS:
                    best = scale_to_displacement(x0, torsions, -g, ca_idx, target)
                    if best is None:
                        continue
                    x1, disp, _ = best
                    r1, _ = ca_rmsd_to_truth(x1, st, truth_ca, truth_has)
                    row[f"disp_{target}"] = float(disp)
                    row[f"dloss_{target}"] = loss_of(st, x1, a.probe, ref_n, mask, n_points) - l0
                    row[f"drmsd_{target}"] = float(r1 - r0)
                rows.append(row)
                print(f"  n={n_points:6d} fd={fd_deg:4.2f}  |g|={np.linalg.norm(g):.4e} "
                      f"dead={row['n_dead']:3d}  drmsd@0.05={row.get('drmsd_0.05', float('nan')):+.5f} "
                      f"drmsd@0.10={row.get('drmsd_0.1', float('nan')):+.5f}  ({time.time() - t0:.0f}s)",
                      flush=True)

        gref = grads[REF_SETTING]
        for key, g in grads.items():
            row = next(x for x in rows if x["entry"] == entry
                       and x["n_points"] == key[0] and x["fd_deg"] == key[1])
            row["cos_to_ref"] = cos(g, gref)
            row["rel_norm"] = float(np.linalg.norm(g) / max(np.linalg.norm(gref), 1e-30))
            ov, rho = top_overlap(gref, g)
            row[f"top{TOP_K}_overlap"], row[f"top{TOP_K}_spearman"] = ov, rho

        c = next(x for x in rows if x["entry"] == entry
                 and x["n_points"] == COMMITTED[0] and x["fd_deg"] == COMMITTED[1])
        summary[entry] = {k: c.get(k) for k in
                          ("rmsd0", "ref_maxdiff_1000", "cos_to_ref", "rel_norm",
                           f"top{TOP_K}_overlap", "drmsd_0.05", "drmsd_0.1",
                           "dloss_0.05", "dloss_0.1")}
        print(f"  COMMITTED vs reference: cos = {c['cos_to_ref']:.4f}, "
              f"top{TOP_K} overlap = {c[f'top{TOP_K}_overlap']}/{TOP_K}", flush=True)

    if rows:
        with open(a.out / f"torsion_audit_{a.entries[0]}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
        with open(a.out / f"torsion_audit_{a.entries[0]}.json", "w") as fh:
            json.dump(dict(n_points=list(N_POINTS), fd_degs=list(FD_DEGS), targets=list(TARGETS),
                           reference=list(REF_SETTING), committed=list(COMMITTED),
                           per_entry=summary), fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
