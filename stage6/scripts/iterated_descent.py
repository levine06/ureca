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
  v2_atom            grad_X of the v2 loss over every atom, by autograd. THIS IS THE PLAN'S FORMULATION as written:
                     the plan specifies a differentiable surrogate for accessibility (a smooth neighbour density, or
                     "a small differentiable network to approximate conventional SASA" -- v1 and v2), and guidance as
                     dX = -lambda * grad_X L_access over coordinates. One backward pass per iteration; no finite
                     differences, no GPU. Stage 6 never ran this: both campaigns used phi/psi instead.
  v2_torsion         the SAME v2 loss, but its gradient projected onto backbone phi/psi -- the lever both Stage 6
                     campaigns used. Paired with v2_atom this isolates the lever from the objective: same loss, same
                     step size, same iteration count, only the parameterisation differs.
  cartesian_atom     grad_X of REAL SASA over every atom, by finite differences. Not the plan's formulation -- it is
                     the oracle equivalent, and costs 6 x n_atoms SASA evaluations.
  cartesian_residue  grad_X restricted to rigid per-residue translation. 6 x n_res evaluations. Keeps intra-residue
                     geometry exact; only peptide bonds between residues can stretch.
  torsion            phi/psi, as Stage 6 and gradient_probe.py. 2 x n_torsions evaluations.
  random             a fresh random Cartesian direction each iteration, same step size. The control: iterating ANY
                     direction accumulates displacement, and displacement alone changes RMSD.

Real SASA is a step function of the coordinates -- Shrake-Rupley surface points flip in or out -- so every gradient
here is a finite difference at a deliberately finite offset, not a derivative. Geometry is recorded at every
iteration because, unlike inside the sampler, nothing here repairs it: the plan relies on the OpenFold3 prior for
that, and a Cartesian arm with no prior will damage bonds. That damage is a result, not a nuisance.

Every row records BOTH objectives -- `loss` (real SASA) and `loss_v2` (the surrogate) -- whichever lever is driving.
A lever that drives its own objective down while the other stays flat is optimising the surrogate, not accessibility.

    python stage6/scripts/iterated_descent.py --entries 4QY7_A --levers v2_atom random --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from torsion_lever import atom_depth                                   # noqa: E402
from accessibility_v2 import AccessibilityV2, residue_types            # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
FD_DEG = 0.5      # torsion finite-difference half-step, degrees (as gradient_probe.py)
FD_ANG = 0.05     # Cartesian finite-difference half-step, angstrom
LEVERS = ("v2_atom", "v2_torsion", "cartesian_atom", "cartesian_residue", "torsion", "random")
V2_PARAMS = ROOT / "stage5" / "results" / "accessibility_v2.pt"


class V2Grad:
    """grad_X of the v2 accessibility loss: THE PLAN'S FORMULATION, by autograd in one backward pass.

    The plan writes guidance as  dX = dX_OpenFold3 - lambda * grad_X L_access  and specifies for L_access either a
    smooth neighbour-density surrogate or "a small differentiable network to approximate conventional SASA" -- which
    is what v1 and v2 respectively are. So v2 IS the plan's forward model, and its gradient with respect to atomic
    coordinates is the plan's gradient. Nothing here is finite-differenced: v2 is differentiable by construction, so
    one backward pass gives the exact derivative of the model (not of real SASA, which is a different quantity and is
    what the `cartesian_*` levers approximate instead).

    Cost is one cdist backward over n_res x n_res, which is why this lever is thousands of times cheaper than
    finite-differencing real SASA at 6 x n_atoms evaluations, and why it needs no GPU.
    """

    def __init__(self, st, ref, mask, sequence, params=V2_PARAMS):
        names, ridx = np.asarray(st.atom_names), np.asarray(st.residue_index).astype(int)
        n_res, n_atom = len(ref), len(names)

        ca_row = np.full(n_res, -1, dtype=int)
        for j, nm in enumerate(names):
            if nm == "CA" and 0 <= ridx[j] < n_res:
                ca_row[ridx[j]] = j
        self.cmask = torch.tensor(ca_row >= 0)
        self.ca_row = torch.tensor(np.where(ca_row >= 0, ca_row, 0))

        # Side-chain centroid as a LINEAR map on the atom array, so autograd reaches side-chain atoms too.
        # Identical construction to guide_diffusion.Guide: a residue with no side chain falls back to its C-alpha.
        w = torch.zeros(n_res, n_atom, dtype=torch.float64)
        for j, nm in enumerate(names):
            if 0 <= ridx[j] < n_res and atom_depth(nm) > 0:
                w[ridx[j], j] = 1.0
        missing = (w.sum(-1) == 0).nonzero().flatten()
        for i in missing.tolist():
            if ca_row[i] >= 0:
                w[i, ca_row[i]] = 1.0
        self.sc_w = w / w.sum(-1, keepdim=True).clamp_min(1.0)

        self.aa = residue_types(sequence)[:n_res] if len(sequence) >= n_res else residue_types(sequence)
        if len(self.aa) < n_res:                      # pad with GLY, as residue_types does for unknowns
            self.aa = torch.cat([self.aa, torch.zeros(n_res - len(self.aa), dtype=torch.long)])
        self.ref = torch.tensor(np.nan_to_num(np.asarray(ref, dtype=float)))
        self.lmask = torch.tensor(np.asarray(mask, dtype=bool))

        self.v2 = AccessibilityV2().double()
        self.v2.load_state_dict({k: v.double() for k, v in torch.load(params).items()})
        for q in self.v2.parameters():
            q.requires_grad_(False)

    def _loss(self, x):
        ca = x[self.ca_row]
        sc = self.sc_w @ x
        est = self.v2(ca[self.cmask], sc[self.cmask], self.aa[self.cmask])
        out = torch.zeros(len(self.ref), dtype=est.dtype).masked_scatter(self.cmask, est)
        m = self.lmask & self.cmask
        return ((out[m] - self.ref[m]) ** 2).mean()

    def loss(self, coords):
        with torch.no_grad():
            return float(self._loss(torch.tensor(np.asarray(coords, dtype=float))))

    def grad(self, coords):
        z = torch.tensor(np.asarray(coords, dtype=float), requires_grad=True)
        loss = self._loss(z)
        (g,) = torch.autograd.grad(loss, z)
        return float(loss.detach()), g.detach().numpy()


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


def fd_torsion_v2(v2g, coords, torsions):
    """dL_v2/dtheta for every phi/psi, by central differences on the v2 loss.

    This exists to separate the LEVER from the OBJECTIVE. `v2_atom` and `v2_torsion` descend the identical loss; the
    only difference is whether the gradient is applied freely in Cartesian space (the plan's formulation) or projected
    onto backbone torsions (what both Stage 6 campaigns did). Any gap between them is attributable to the lever alone.

    Finite differences rather than the analytic projection because v2 is cheap: 2 x n_torsions forward passes is still
    milliseconds, and it reuses the same apply_torsions path the torsion lever itself uses, so the two cannot disagree
    about what a torsion move is.
    """
    g = np.zeros(len(torsions))
    d = np.radians(FD_DEG)
    for k in range(len(torsions)):
        s = np.zeros(len(torsions))
        s[k] = d
        lp = v2g.loss(apply_torsions(coords, torsions, s))
        s[k] = -d
        lm = v2g.loss(apply_torsions(coords, torsions, s))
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
    ap.add_argument("--v2-params", type=Path, default=V2_PARAMS,
                    help="v2 weights; the committed Stage 5 fit by default")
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
            v2g = V2Grad(st, ref, mask0, m["sequence"], a.v2_params)

            def report(x, it, lever, t0):
                g = geom_of(st, x, resolved)
                return dict(entry=entry, candidate=cif_c.name, lever=lever, iteration=it,
                            loss=loss_of(st, x, a.probe, ref, mask0),
                            loss_v2=v2g.loss(x),
                            rmsd=kabsch_rmsd(x[sel_model], truth_ca[sel_truth]),
                            cum_disp=kabsch_rmsd(x[ca_idx], x0[ca_idx]),
                            seconds=round(time.time() - t0, 1), **g)

            for lever in a.levers:
                t0 = time.time()
                # blake2b, not hash(): hash() on a str/tuple is salted per process by PYTHONHASHSEED, so
                # --seed 0 did NOT reproduce a run. Only the `random` arm draws from this rng, so the
                # guided levers were never affected, but the committed random column cannot be regenerated.
                tag = f"{entry}/{cif_c.name}/{lever}".encode()
                off = int.from_bytes(hashlib.blake2b(tag, digest_size=8).digest(), "big") % 2**31
                rng = np.random.default_rng(a.seed + off)
                x = x0.copy()
                rows.append(report(x, 0, lever, t0))
                for it in range(1, a.iters + 1):
                    if lever == "v2_atom":
                        _, gx = v2g.grad(x)
                        x, _ = step_cartesian(x, -gx, ca_idx, a.step)
                    elif lever == "v2_torsion":
                        d = -fd_torsion_v2(v2g, x, torsions)
                        x, _ = step_torsion(x, torsions, d, ca_idx, a.step)
                    elif lever == "cartesian_atom":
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
                      f"v2 {rows[-(a.iters+1)]['loss_v2']:.3e} -> {r['loss_v2']:.3e}  "
                      f"disp {r['cum_disp']:.3f}  cn_out {r['n_peptide_outliers']}  {r['seconds']:.0f}s", flush=True)

        if rows:
            import pandas as pd
            pd.DataFrame(rows).to_csv(a.out / f"iter_{entry}.csv", index=False)
            json.dump(dict(entry=entry, levers=a.levers, iters=a.iters, step=a.step, probe=a.probe,
                           fd_ang=FD_ANG, fd_deg=FD_DEG, seed=a.seed, n_rows=len(rows),
                           v2_params=str(a.v2_params)),
                      open(a.out / f"iter_{entry}.json", "w"), indent=2)
            print(f"  wrote {a.out}/iter_{entry}.csv", flush=True)


if __name__ == "__main__":
    main()
