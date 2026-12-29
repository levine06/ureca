"""Measurement-completion study: finish the rotation/gradient diagnostics and test calibration.

NOT another grid. Three settings only, chosen from the frozen grid's results:
    (w=0.05, K=64)   the cheap accurate setting
    (w=0.05, K=256)  accurate, at the corrected cost limit (7.29 s/str vs the 8.89 s budget)
    (w=0.10, K=256)  a smoother setting at the same cost limit

WHY. The frozen grid's R2 compared rotation error against each setting's OWN MAE, which rewards bias: a
less accurate model gets a larger allowance. That rule's verdict is kept on the record but is unsound, and
R3 was never measured at all -- the grid logged no gradient norm. This study measures what R2 and R3 should
have, with MATCHED REDUCTIONS and ABSOLUTE tolerances.

PART A -- rotation robustness, over N_ROT random rotations:
  values     mean, RMS, p95, p99, max |y_rot - y|, in relative-SASA units (absolute, not normalised by the
             model's own error)
  gradients  relative error ||g_rot - R g|| / ||g||, and cosine(g_rot, R g). This is what R3 needed and
             the grid could not supply.
  response   the finite-step dMAE recomputed in the rotated frame. This is the quantity guidance actually
             consumes; a model may wobble in values yet deliver a stable step, or the reverse. Neither is
             assumed.

PART B -- calibration, on HELD-OUT proteins:
  Fit on `train` role, evaluate on the `model_selection` panel. Three correctors:
    geometry-only          no correction
    offset   y + b         one scalar
    affine   a*y + b       two scalars
  Reported for values (MAE, bias) AND for the finite-step response, because a constant offset has ZERO
  gradient -- it can change values without touching descent directions at all -- and an affine scale
  changes gradient magnitude but not direction. Whether the smoothing bias is a reproducible calibration
  error or a physics defect is decided by whether a corrector fitted on OTHER proteins transfers.

The learned head is deliberately NOT fitted here. If a two-scalar corrector transfers, a 745-parameter
network has to beat it to be worth having.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import load_experimental, load_model, align                        # noqa: E402
from forward_model_v3 import SoftShrakeRupley, AA                                # noqa: E402
from accessfold import compute_accessibility                                     # noqa: E402
from accessfold.accessibility.reference import get_reference                     # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
SEED = "seed_123"
SETTINGS = [(0.05, 64), (0.05, 256), (0.10, 256)]
N_ROT = 8
N_PANEL = 4
N_TRAIN = 6
STEPS = (0.05, 0.10, 0.20)

ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def max_asa():
    t = get_reference(1.4)
    return torch.tensor(np.asarray(t.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))


def conv_rel(st):
    return np.asarray(compute_accessibility(st, method="relative_sasa",
                                            probe_radius=1.4).values("relative"), dtype=float)


def rand_rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return torch.tensor(q, dtype=torch.float64)


def est_and_grad(m, p, tm, tg, coords=None):
    x = (p.coords if coords is None else coords).clone().requires_grad_(True)
    est = m.soft_sr(x, p.elem, p.res, p.n_res) / m.max_asa[p.aa]
    g = torch.autograd.grad(((est[tm] - tg[tm]) ** 2).mean(), x)[0]
    return est.detach(), g.detach()


def step_dmae(p, grad, mask, target, ca_only=False, rows=None):
    base = np.asarray(p.st.coords, dtype=float).copy()
    g = np.array(grad, dtype=float)
    if ca_only:
        keep = np.zeros_like(g); valid = rows[rows >= 0]; keep[valid] = g[valid]; g = keep
    moving = np.any(g != 0, axis=1)
    if not moving.any():
        return {s: float("nan") for s in STEPS}
    rms = float(np.sqrt((g[moving] ** 2).sum(axis=1).mean()))
    if not np.isfinite(rms) or rms == 0:
        return {s: float("nan") for s in STEPS}
    d = -g / rms
    m0 = float(np.mean(np.abs(conv_rel(p.st)[mask] - target[mask])))
    out = {}
    for s in STEPS:
        p.st.coords[:] = base + s * d
        out[s] = float(np.mean(np.abs(conv_rel(p.st)[mask] - target[mask]))) - m0
    p.st.coords[:] = base
    return out


def load_set(role, n, splits, meta, need_pools=True):
    av = []
    for e, r in splits.items():
        if r["role"] != role or e not in meta:
            continue
        if need_pools:
            pc = sorted((POOLS / e / SEED).glob("*_sample_1_model.cif")) if (POOLS / e / SEED).is_dir() else []
            pt = sorted((POOLS_T / e / SEED).glob("*_sample_1_model.cif")) if (POOLS_T / e / SEED).is_dir() else []
            if not (pc and pt):
                continue
            av.append((int(r["length"]), e, pc[0], pt[0]))
        else:
            av.append((int(r["length"]), e, None, None))
    av.sort()
    return av[:n]


def main():
    splits = {r["entry"]: r for r in csv.DictReader(open(ROOT / "stage5/datasets/forward_model_splits.csv"))}
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    panel = load_set("model_selection", N_PANEL, splits, meta, True)
    train = load_set("train", N_TRAIN, splits, meta, False)
    print(f"panel (model_selection, held-out for calibration): {[e for _, e, _, _ in panel]}")
    print(f"calibration fitted on (train role):                {[e for _, e, _, _ in train]}")

    MA = max_asa()
    items = []
    for L, e, cp, ct in panel:
        row = meta[e]
        ex = load_experimental(e, row)
        for kind, p in (("predicted", load_model(e, "predicted", cp, row["sequence"])),
                        ("perturbed", load_model(e, "perturbed", ct, row["sequence"]))):
            items.append(dict(entry=e, kind=kind, p=p, mask=align(ex, p), target=ex.own, rows=p.ca_rows()))
    tr_items = []
    for L, e, _, _ in train:
        try:
            ex = load_experimental(e, meta[e])
        except Exception as err:
            print(f"   train {e}: skipped ({err})")
            continue
        tr_items.append(dict(entry=e, p=ex, mask=ex.complete & np.isfinite(ex.own)))
    print(f"   {len(tr_items)} train structures loaded for fitting\n")

    rng = np.random.default_rng(20261229)
    rots = [rand_rot(rng) for _ in range(N_ROT)]

    print("=" * 100)
    print("PART A -- rotation robustness (absolute units; matched reductions; not normalised by own MAE)")
    print("=" * 100)
    for w, K in SETTINGS:
        m = SoftShrakeRupley(n_points=K, max_asa=MA)
        with torch.no_grad():
            m.log_w.copy_(torch.tensor(float(np.log(w)), dtype=torch.float64))
        dv, gre, gco, dresp = [], [], [], []
        for it in items:
            p, mask = it["p"], it["mask"]
            tm, tg = torch.tensor(mask), torch.tensor(it["target"], dtype=torch.float64)
            est0, g0 = est_and_grad(m, p, tm, tg)
            r0 = step_dmae(p, g0.numpy(), mask, it["target"])
            gn = float(g0.norm())
            for R in rots:
                estr, gr = est_and_grad(m, p, tm, tg, coords=p.coords @ R.T)
                dv.append(np.abs((estr - est0).numpy()[mask]))
                gre.append(float((gr - g0 @ R.T).norm()) / max(gn, 1e-300))
                a, b = gr.flatten(), (g0 @ R.T).flatten()
                gco.append(float((a * b).sum() / (a.norm() * b.norm())))
            # response stability: recompute dMAE from the gradient obtained in ONE rotated frame,
            # mapped back, so the comparison is of the step the model would actually take
            estr, gr = est_and_grad(m, p, tm, tg, coords=p.coords @ rots[0].T)
            rr = step_dmae(p, (gr @ rots[0]).numpy(), mask, it["target"])
            dresp.append(abs(rr[0.10] - r0[0.10]))
        d = np.concatenate(dv)
        print(f"\nw={w}  K={K}   ({len(items)} structures x {N_ROT} rotations)")
        print(f"   VALUES    mean {d.mean():.2e}   RMS {np.sqrt((d**2).mean()):.2e}   "
              f"p95 {np.percentile(d,95):.2e}   p99 {np.percentile(d,99):.2e}   max {d.max():.2e}")
        print(f"   GRADIENTS rel. err mean {np.mean(gre):.3f}  p95 {np.percentile(gre,95):.3f}   "
              f"cosine mean {np.mean(gco):+.4f}  min {np.min(gco):+.4f}")
        print(f"   RESPONSE  |d(dMAE)| at 0.10 A: mean {np.mean(dresp):.2e}  max {np.max(dresp):.2e}   "
              f"(the quantity guidance consumes)")

    print("\n" + "=" * 100)
    print("PART B -- calibration fitted on `train`, evaluated on the held-out panel")
    print("=" * 100)
    for w, K in SETTINGS:
        m = SoftShrakeRupley(n_points=K, max_asa=MA)
        with torch.no_grad():
            m.log_w.copy_(torch.tensor(float(np.log(w)), dtype=torch.float64))
        # fit on train (experimental structures), least squares
        xs, ys = [], []
        for it in tr_items:
            p, mask = it["p"], it["mask"]
            with torch.no_grad():
                e_ = (m.soft_sr(p.coords, p.elem, p.res, p.n_res) / m.max_asa[p.aa]).numpy()
            xs.append(e_[mask]); ys.append(p.own[mask])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        b_off = float(np.mean(ys - xs))
        A = np.stack([xs, np.ones_like(xs)], 1)
        a_aff, b_aff = np.linalg.lstsq(A, ys, rcond=None)[0]
        print(f"\nw={w}  K={K}   fitted on {len(tr_items)} train proteins, {len(xs)} residues")
        print(f"   offset b = {b_off:+.5f}      affine a = {a_aff:.5f}, b = {b_aff:+.5f}")
        for name, fn in (("geometry-only", lambda v: v),
                         ("offset", lambda v: v + b_off),
                         ("affine", lambda v: a_aff * v + b_aff)):
            errs, resp = [], []
            for it in items:
                p, mask = it["p"], it["mask"]
                tm, tg = torch.tensor(mask), torch.tensor(it["target"], dtype=torch.float64)
                with torch.no_grad():
                    e_ = (m.soft_sr(p.coords, p.elem, p.res, p.n_res) / m.max_asa[p.aa]).numpy()
                errs.append(fn(e_)[mask] - p.own[mask])
                # the corrector's effect on the DESCENT DIRECTION, via its own gradient
                x = p.coords.clone().requires_grad_(True)
                est = m.soft_sr(x, p.elem, p.res, p.n_res) / m.max_asa[p.aa]
                corr = est + b_off if name == "offset" else (a_aff * est + b_aff if name == "affine" else est)
                g = torch.autograd.grad(((corr[tm] - tg[tm]) ** 2).mean(), x)[0]
                resp.append(step_dmae(p, g.detach().numpy(), mask, it["target"])[0.10])
            e = np.concatenate(errs)
            print(f"   {name:<14} held-out MAE {np.abs(e).mean():.5f}  bias {e.mean():+.5f}   "
                  f"step dMAE(0.10) {np.mean(resp):+.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
