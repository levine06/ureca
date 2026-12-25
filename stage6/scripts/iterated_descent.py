#!/usr/bin/env python
"""Does ITERATED descent on the true accessibility objective reach a better structure than one step does?

gradient_probe.py took a single step along the gradient and found that beyond ~0.10 A the damage from moving exceeds
the gain from moving in the right direction. Its docstring then generalised that to "no schedule, dose or window can
make it work", which does not follow: the campaign's guidance applied displacement over 40 sampler steps, recomputing
the gradient each time, and a single step is not an upper bound on what repeated small steps can do. The step
response -- improvement roughly linear below 0.10 A, damage superlinear above it -- is the signature of an objective
that should be descended in many small steps rather than one large one. This measures that directly.

It also tests the formulation the project plan actually specifies, which Stage 6 never did. The plan writes guidance
as  dX = dX_OpenFold3 - lambda * grad_X L_access  -- a gradient with respect to COORDINATES. Stage 6 worked in phi/psi
torsion space instead, to keep bond geometry intact for free. That was a defensible engineering choice, but it is a
restriction of the plan's formulation to a 460-dimensional subspace of a ~5000-dimensional one, and the chi-lever
episode is the standing reminder that the parameterisation can be the thing that fails.

LEVERS
  cartesian_atom     grad_X over every atom: the plan's formulation, unrestricted. 6 x n_atoms SASA evaluations.
  cartesian_residue  grad_X restricted to rigid per-residue translation. 6 x n_res evaluations. Keeps intra-residue
                     geometry exact; only peptide bonds between residues can stretch.
  torsion            phi/psi, as Stage 6 and gradient_probe.py. 2 x n_torsions evaluations.
  random             a fresh random Cartesian direction each iteration, same step size. The control: iterating ANY
                     direction accumulates displacement, and displacement alone changes RMSD.

Real SASA is a step function of the coordinates -- Shrake-Rupley surface points flip in or out -- so every gradient
here is a finite difference at a deliberately finite offset, not a derivative. Geometry is recorded at every
iteration because, unlike inside the sampler, nothing here repairs it: the plan relies on the OpenFold3 prior for
that, and a Cartesian arm with no prior will damage bonds. That damage is a result, not a nuisance.

    python stage6/scripts/iterated_descent.py --entries 4QY7_A --levers torsion cartesian_residue random --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "stage5"))

from accessfold.structures.mmcif import load_chain_from_mmcif          # noqa: E402
from accessfold.structures.predicted import load_predicted_chain       # noqa: E402
from gradient_probe import loss_of                                     # noqa: E402
from compare_runs import kabsch_rmsd                                   # noqa: E402
from guide_diffusion import geometry                                   # noqa: E402
from backbone_sensitivity import apply_torsions, torsion_masks         # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
FD_DEG = 0.5      # torsion finite-difference half-step, degrees (as gradient_probe.py)
FD_ANG = 0.05     # Cartesian finite-difference half-step, angstrom
LEVERS = ("cartesian_atom", "cartesian_residue", "torsion", "random")


def residue_groups(st):
    """Atom indices of each residue, in residue order."""
    ridx = np.asarray(st.residue_index)
    return [np.flatnonzero(ridx == r) for r in np.unique(ridx)]


def fd_cartesian(st, coords, probe, ref, mask, groups=None):
    """dL/dx by central differences, per atom or per rigid group. Returns an (n_atoms, 3) direction field."""
    g = np.zeros_like(coords)
    blocks = [np.array([i]) for i in range(len(coords))] if groups is None else groups
    for blk in blocks:
        for k in range(3):
            d = np.zeros_like(coords)
            d[blk, k] = FD_ANG
            lp = loss_of(st, coords + d, probe, ref, mask)
            lm = loss_of(st, coords - d, probe, ref, mask)
            if np.isfinite(lp) and np.isfinite(lm):
                g[blk, k] = (lp - lm) / (2.0 * FD_ANG)
    return g


def fd_torsion(st, coords, torsions, probe, ref, mask):
    """dL/dtheta for every phi/psi, by central differences, then expanded to an atom-space direction."""
    g = np.zeros(len(torsions))
    d = np.radians(FD_DEG)
    for k in range(len(torsions)):
        s = np.zeros(len(torsions))
        s[k] = d
        lp = loss_of(st, apply_torsions(coords, torsions, s), probe, ref, mask)
        s[k] = -d
        lm = loss_of(st, apply_torsions(coords, torsions, s), probe, ref, mask)
        if np.isfinite(lp) and np.isfinite(lm):
            g[k] = (lp - lm) / (2.0 * d)
    return g


def step_cartesian(coords, direction, ca_idx, target, iters=24):
    """Move along `direction` until the C-alpha RMSD from `coords` is `target`. Bisection; no SASA calls."""
    n = np.linalg.norm(direction)
    if n < 1e-12:
        return coords, 0.0
    u = direction / n
    lo, hi, s, best = 0.0, None, target, None
    for _ in range(iters):
        x = coords + u * s
        r = kabsch_rmsd(x[ca_idx], coords[ca_idx])
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (x, r)
        if abs(r - target) <= 0.02 * target:
            break
        if r < target:
            lo, s = s, (s * 2.0 if hi is None else 0.5 * (s + hi))
        else:
            hi, s = s, 0.5 * (lo + s)
    return best


def step_torsion(coords, torsions, direction, ca_idx, target, iters=24):
    n = np.linalg.norm(direction)
    if n < 1e-12:
        return coords, 0.0
    u = direction / n
    lo, hi, s, best = 0.0, None, max(target / 30.0, 1e-6), None
    for _ in range(iters):
        x = apply_torsions(coords, torsions, u * s)
        r = kabsch_rmsd(x[ca_idx], coords[ca_idx])
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (x, r)
        if abs(r - target) <= 0.02 * target:
            break
        if r < target:
            lo, s = s, (s * 2.0 if hi is None else 0.5 * (s + hi))
        else:
            hi, s = s, 0.5 * (lo + s)
    return best


def geom_of(st, coords, resolved):
    """C-alpha chain and peptide-bond geometry of `coords`, keyed by residue."""
    n_res = len(resolved)
    xyz = {k: np.full((n_res, 3), np.nan) for k in ("CA", "C", "N")}
    for j, (r, nm) in enumerate(zip(np.asarray(st.residue_index), np.asarray(st.atom_names))):
        if nm in xyz and 0 <= int(r) < n_res:
            xyz[nm][int(r)] = coords[j]
    ok = torch.tensor(resolved & ~np.isnan(xyz["CA"][:, 0]))
    return geometry(torch.tensor(np.nan_to_num(xyz["CA"])), ok,
                    bb_c=torch.tensor(np.nan_to_num(xyz["C"])), bb_n=torch.tensor(np.nan_to_num(xyz["N"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", nargs="+", required=True)
    ap.add_argument("--csv", type=Path, default=ROOT / "stage6" / "datasets" / "spares.csv")
    ap.add_argument("--truth-dir", type=Path,
                    default=ROOT / "stage3" / "truth_accessibility" / "results_spares")
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/oracle/pools"))
    ap.add_argument("--arm", default="control")
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--levers", nargs="+", default=["torsion", "cartesian_residue", "random"], choices=LEVERS)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--step", type=float, default=0.05, help="C-alpha RMSD moved per iteration, angstrom")
    ap.add_argument("--probe", type=float, default=1.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r for r in csv.DictReader(open(a.csv))}
    a.out.mkdir(parents=True, exist_ok=True)

    for entry in a.entries:
        m = meta.get(entry)
        tpath = a.truth_dir / f"{entry}.npz"
        if m is None or not tpath.exists():
            print(f"  skip {entry}: no metadata or truth file", flush=True)
            continue
        cif = next((p for p in (CIF_CACHE / f"{m['pdb_id']}.cif.gz", CIF_CACHE / f"{m['pdb_id']}.cif")
                    if p.exists()), None)
        if cif is None:
            print(f"  skip {entry}: no experimental mmCIF", flush=True)
            continue

        truth = np.load(tpath, allow_pickle=True)
        ref, tmask = truth["rel_1.4"], truth["mask"]
        resolved = truth["resolved"].astype(bool)
        tst, _, _ = load_chain_from_mmcif(cif, m["label_chain_id"], m["sequence"])
        t_idx = np.full(len(ref), -1, dtype=int)
        for j, (r, nm) in enumerate(zip(tst.residue_index.tolist(), tst.atom_names.tolist())):
            if nm == "CA":
                t_idx[int(r)] = j
        truth_has = t_idx >= 0
        truth_ca = np.full((len(ref), 3), np.nan)
        truth_ca[truth_has] = tst.coords[t_idx[truth_has]]

        cands = sorted((a.pools / a.arm / "predictions" / entry).rglob("*_model.cif"))[: a.candidates]
        rows = []
        for cif_c in cands:
            st, _, _ = load_predicted_chain(cif_c, "A", m["sequence"])
            x0 = st.coords
            names, ridx = np.asarray(st.atom_names), np.asarray(st.residue_index)
            ca_idx = np.flatnonzero(names == "CA")
            # Index of each residue's CA within ca_idx order, for the RMSD against the experimental structure.
            ca_res = ridx[ca_idx].astype(int)
            both = truth_has.copy()
            both[:] = False
            both[ca_res] = truth_has[ca_res]
            sel_model = ca_idx[np.isin(ca_res, np.flatnonzero(both))]
            sel_truth = np.flatnonzero(both)
            if len(sel_truth) < 10:
                print(f"  skip {entry}/{cif_c.name}: {len(sel_truth)} shared residues", flush=True)
                continue
            groups = residue_groups(st)
            torsions = torsion_masks(st)
            mask0 = tmask & np.isfinite(ref)

            def report(x, it, lever, t0):
                g = geom_of(st, x, resolved)
                return dict(entry=entry, candidate=cif_c.name, lever=lever, iteration=it,
                            loss=loss_of(st, x, a.probe, ref, mask0),
                            rmsd=kabsch_rmsd(x[sel_model], truth_ca[sel_truth]),
                            cum_disp=kabsch_rmsd(x[ca_idx], x0[ca_idx]),
                            seconds=round(time.time() - t0, 1), **g)

            for lever in a.levers:
                t0 = time.time()
                rng = np.random.default_rng(a.seed + abs(hash((entry, cif_c.name, lever))) % 2**31)
                x = x0.copy()
                rows.append(report(x, 0, lever, t0))
                for it in range(1, a.iters + 1):
                    if lever == "cartesian_atom":
                        d = -fd_cartesian(st, x, a.probe, ref, mask0, None)
                        x, _ = step_cartesian(x, d, ca_idx, a.step)
                    elif lever == "cartesian_residue":
                        d = -fd_cartesian(st, x, a.probe, ref, mask0, groups)
                        x, _ = step_cartesian(x, d, ca_idx, a.step)
                    elif lever == "torsion":
                        d = -fd_torsion(st, x, torsions, a.probe, ref, mask0)
                        x, _ = step_torsion(x, torsions, d, ca_idx, a.step)
                    else:
                        d = rng.normal(size=x.shape)
                        x, _ = step_cartesian(x, d, ca_idx, a.step)
                    rows.append(report(x, it, lever, t0))
                r = rows[-1]
                print(f"  {entry} {cif_c.name[:28]:<28} {lever:<18} {a.iters} iters  "
                      f"rmsd {rows[-(a.iters+1)]['rmsd']:.4f} -> {r['rmsd']:.4f}  "
                      f"loss {rows[-(a.iters+1)]['loss']:.3e} -> {r['loss']:.3e}  "
                      f"disp {r['cum_disp']:.3f}  cn_out {r['n_peptide_outliers']}  {r['seconds']:.0f}s", flush=True)

        if rows:
            import pandas as pd
            pd.DataFrame(rows).to_csv(a.out / f"iter_{entry}.csv", index=False)
            json.dump(dict(entry=entry, levers=a.levers, iters=a.iters, step=a.step, probe=a.probe,
                           fd_ang=FD_ANG, fd_deg=FD_DEG, seed=a.seed, n_rows=len(rows)),
                      open(a.out / f"iter_{entry}.json", "w"), indent=2)
            print(f"  wrote {a.out}/iter_{entry}.csv", flush=True)


if __name__ == "__main__":
    main()
