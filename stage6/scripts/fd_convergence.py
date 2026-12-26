#!/usr/bin/env python
"""Is the Cartesian finite-difference gradient of real SASA signal, or discretisation noise?

Shrake-Rupley counts test points on each atom's sphere, so the area it returns is quantised: the quantum is
4*pi*R^2 / n_points, about 0.12 A^2 at R = 3.1 A with the committed DEFAULT_N_POINTS = 1000. iterated_descent.py takes
central differences with FD_ANG = 0.05 A against that floor. If a 0.05 A displacement moves the objective by only a
few quanta, the resulting gradient field is mostly rounding, and every result that rests on it -- including the oracle
ceiling in RESULTS.md 2.16, whose whole point was that it has no forward-model error -- is measuring the noise floor
rather than a bound.

This decides that before any further compute is spent. It takes one candidate structure, fixes a random subset of
Cartesian coordinates, and computes the same partial derivatives across a grid of (n_points, fd_ang). A gradient that
is real converges: raising n_points and widening the step should leave the DIRECTION alone. A gradient that is noise
decorrelates from itself.

Three diagnostics, in order of how damning they are:

  dead      fraction of coordinates where loss(+d) == loss(-d) EXACTLY. Those coordinates return a derivative of
            exactly zero, not a small one. If this is large the gradient field is sparse by quantisation alone.
  cos       cosine similarity of the subsampled gradient vector against the most converged setting in the grid.
            This is the number that matters: it asks whether the direction survives refinement.
  rel_norm  magnitude relative to the same reference, to catch a direction that is stable but badly scaled.

The reference target `ref` is held at the committed n_points so that only the CANDIDATE's discretisation varies. That
leaves a small smooth bias in the target, which is the intended design: a bias that is smooth in x cannot create
per-coordinate noise, and per-coordinate noise is the entire question here.

    python stage6/scripts/fd_convergence.py --entries 4QY7_A --out <dir>
"""
from __future__ import annotations

import argparse
import json
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold import compute_accessibility                                  # noqa: E402
from accessfold.structures.predicted import load_predicted_chain             # noqa: E402

SEED = 0                       # deterministic: never hash(), which is salted per process
N_POINTS = (1000, 2000, 4000, 8000)
FD_ANGS = (0.025, 0.05, 0.1, 0.2)


def rel_profile(st, coords, probe, n_points):
    res = compute_accessibility(st.with_coords(coords), method="relative_sasa",
                                probe_radius=probe, n_points=n_points)
    return res.values("relative")


def loss_of(st, coords, probe, ref, mask, n_points):
    y = rel_profile(st, coords, probe, n_points)
    m = mask & np.isfinite(y)
    return float(np.mean((y[m] - ref[m]) ** 2)) if m.any() else float("nan")


def fd_subset(st, x0, probe, ref, mask, coords_sel, fd_ang, n_points):
    """Central-difference partial derivatives for the selected (atom, axis) pairs only."""
    g = np.zeros(len(coords_sel))
    dead = 0
    for i, (at, k) in enumerate(coords_sel):
        d = np.zeros_like(x0)
        d[at, k] = fd_ang
        lp = loss_of(st, x0 + d, probe, ref, mask, n_points)
        lm = loss_of(st, x0 - d, probe, ref, mask, n_points)
        if not (np.isfinite(lp) and np.isfinite(lm)):
            continue
        if lp == lm:
            dead += 1
        g[i] = (lp - lm) / (2.0 * fd_ang)
    return g, dead / max(len(coords_sel), 1)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "stage6" / "datasets" / "spares.csv")
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/oracle/pools"))
    ap.add_argument("--arm", default="control")
    ap.add_argument("--truth-dir", type=Path,
                    default=ROOT / "stage3" / "truth_accessibility" / "results_spares")
    ap.add_argument("--entries", nargs="*", default=["4QY7_A"])
    ap.add_argument("--n-coords", type=int, default=120, help="coordinates sampled per structure")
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
        truth = np.load(tpath, allow_pickle=True)
        ref, tmask = truth["rel_1.4"], truth["mask"]
        cands = sorted((a.pools / a.arm / "predictions" / entry).rglob("*_model.cif"))[:1]
        if not cands:
            print(f"  skip {entry}: no candidate", flush=True)
            continue
        st, _, _ = load_predicted_chain(cands[0], "A", m["sequence"])
        x0 = st.coords
        y0 = rel_profile(st, x0, a.probe, 1000)
        mask = tmask & np.isfinite(ref) & np.isfinite(y0)
        if mask.sum() < 10:
            print(f"  skip {entry}: {int(mask.sum())} scorable residues", flush=True)
            continue

        rng = np.random.default_rng(SEED)
        flat = rng.choice(len(x0) * 3, size=min(a.n_coords, len(x0) * 3), replace=False)
        coords_sel = [(int(f // 3), int(f % 3)) for f in sorted(flat)]
        quantum = 4.0 * np.pi * (1.7 + a.probe) ** 2
        print(f"{entry}: {int(mask.sum())} residues, {len(x0)} atoms, {len(coords_sel)} coordinates sampled",
              flush=True)
        print(f"  area quantum at R={1.7 + a.probe:.1f}: "
              + ", ".join(f"n={n}:{quantum / n:.4f} A^2" for n in N_POINTS), flush=True)

        grads = {}
        for n_points in N_POINTS:
            for fd in FD_ANGS:
                t0 = time.time()
                g, dead = fd_subset(st, x0, a.probe, ref, mask, coords_sel, fd, n_points)
                grads[(n_points, fd)] = g
                rows.append(dict(entry=entry, n_points=n_points, fd_ang=fd, dead_frac=dead,
                                 norm=float(np.linalg.norm(g)), secs=round(time.time() - t0, 1)))
                print(f"  n={n_points:5d} fd={fd:5.3f}  dead={dead:5.1%}  |g|={np.linalg.norm(g):.4e}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)

        # Reference: the most converged setting in the grid.
        gref = grads[(max(N_POINTS), 0.1)]
        for key, g in grads.items():
            r = next(x for x in rows if x["entry"] == entry
                     and x["n_points"] == key[0] and x["fd_ang"] == key[1])
            r["cos_to_ref"] = cos(g, gref)
            r["rel_norm"] = float(np.linalg.norm(g) / max(np.linalg.norm(gref), 1e-30))

        # The committed setting, which is what every existing Stage 6 Cartesian result used.
        committed = grads[(1000, 0.05)]
        summary[entry] = dict(
            n_res=int(mask.sum()), n_atoms=int(len(x0)), n_coords=len(coords_sel),
            cos_committed_vs_ref=cos(committed, gref),
            cos_1000_vs_8000_at_fd05=cos(grads[(1000, 0.05)], grads[(8000, 0.05)]),
            cos_fd05_vs_fd10_at_n1000=cos(grads[(1000, 0.05)], grads[(1000, 0.1)]),
            dead_frac_committed=next(x["dead_frac"] for x in rows if x["entry"] == entry
                                     and x["n_points"] == 1000 and x["fd_ang"] == 0.05),
        )
        print(f"  COMMITTED (n=1000, fd=0.05) vs converged (n=8000, fd=0.10): "
              f"cos = {summary[entry]['cos_committed_vs_ref']:.4f}", flush=True)

    with open(a.out / "fd_convergence.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "fd_convergence.json", "w") as fh:
        json.dump(dict(seed=SEED, n_points=list(N_POINTS), fd_angs=list(FD_ANGS),
                       per_entry=summary), fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
