"""Bounded three-arm comparison: geometry-only vs affine-calibrated vs the learned monotone head.

IDENTICAL training data, evaluation structures and masks for every arm. `internal_eval` stays CLOSED.
Setting fixed at the provisional development choice (w=0.10, K=256) -- not re-selected here.

ARMS
  geometry-only   soft-SR / max_asa, nothing fitted
  affine          a * y + b, two scalars by least squares on `train`
  learned head    the 746-parameter monotone head, fitted on the SAME `train` residues

REPRESENTATIONAL FAIRNESS. The head was previously `rel + head(rel, type)` with the head constrained
non-decreasing, so its total slope was `1 + head' >= 1`. The affine baseline that wins on held-out data has
slope **0.987**, a contraction, which that parameterisation provably CANNOT represent. The comparison would
have handicapped the network for a reason unrelated to capacity. The model is now
`softplus(log_s) * rel + head(rel, type)`, slope `softplus(log_s) + head' > 0`: still monotone, no longer
bounded below by 1. This is verified numerically below before any fitting.

WHAT IS COMPARED. Value accuracy is not sufficient -- guidance consumes the loss gradient:
  1. held-out MAE, signed bias
  2. **calibrated vs uncalibrated loss-gradient direction.** Claimed earlier, wrongly, that a constant
     offset cannot change the descent direction. For y' = a*f(x) + b,
         grad_x L = (2a/N) * J_f^T ( a*f(x) + b - y_ref )
     b shifts every residual and so reweights the columns of J_f: the direction CAN change. Measured here
     directly as cosine(grad with corrector, grad without).
  3. rotation sensitivity of values and of the loss gradient, over N_ROT rotations
  4. finite-step response at 0.05 / 0.10 / 0.20 A

If the head does not meaningfully outperform two scalars, the simpler model is kept. The brief permits a
small network; it does not require one where a simpler differentiable model does better.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import load_experimental, load_model, align                        # noqa: E402
from forward_model_v3 import SoftShrakeRupley, AA, parameter_count               # noqa: E402
from accessfold import compute_accessibility                                     # noqa: E402
from accessfold.accessibility.reference import get_reference                     # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
SEED = "seed_123"
W, K = 0.10, 256
N_ROT, N_PANEL, N_TRAIN, STEPS = 8, 4, 6, (0.05, 0.10, 0.20)

# --- fitting budget and checkpoint rule, DECLARED BEFORE THE RUN ---
SEED_TORCH = 20261229       # fixed; head init is constant-valued, so the fit is deterministic anyway
EPOCHS, LR = 400, 5e-3      # budget: 400 Adam epochs, full batch
CKPT_EVERY = 10             # evaluate the checkpoint set every 10 epochs
# Checkpoints are selected on model_selection proteins whose CLUSTERS are disjoint from the evaluation
# panel's, so selection never touches the structures the arms are compared on. `internal_eval` stays
# CLOSED. Picking on the evaluation panel would make "held out" false; picking on train alone would select
# on the fitting data.
N_CKPT = 6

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


def step_dmae(p, grad, mask, target):
    """Finite-step response. Returns (values, reason). `reason` is None on success, else a string naming
    WHY the step could not be taken. Failures are never silently folded into a smaller sample: the caller
    counts them. An earlier version returned bare NaN and relied on np.nanmean, which would have let an
    arm that fails on hard structures look better by being scored on the easy remainder."""
    base = np.asarray(p.st.coords, dtype=float).copy()
    g = np.array(grad, dtype=float)
    if not np.all(np.isfinite(g)):
        return {s: float("nan") for s in STEPS}, "nonfinite_gradient"
    moving = np.any(g != 0, axis=1)
    if not moving.any():
        return {s: float("nan") for s in STEPS}, "zero_gradient"
    rms = float(np.sqrt((g[moving] ** 2).sum(axis=1).mean()))
    if not np.isfinite(rms) or rms == 0:
        return {s: float("nan") for s in STEPS}, "degenerate_norm"
    d = -g / rms
    m0 = float(np.mean(np.abs(conv_rel(p.st)[mask] - target[mask])))
    if not np.isfinite(m0):
        p.st.coords[:] = base
        return {s: float("nan") for s in STEPS}, "nonfinite_baseline_mae"
    out, reason = {}, None
    for s in STEPS:
        p.st.coords[:] = base + s * d
        v = float(np.mean(np.abs(conv_rel(p.st)[mask] - target[mask])))
        if not np.isfinite(v):
            reason = f"nonfinite_mae_at_{s:g}"
        out[s] = v - m0
    p.st.coords[:] = base
    return out, reason


def main():
    splits = {r["entry"]: r for r in csv.DictReader(open(ROOT / "stage5/datasets/forward_model_splits.csv"))}
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    def pick(role, n, pools):
        av = []
        for e, r in splits.items():
            if r["role"] != role or e not in meta:
                continue
            if pools:
                a = sorted((POOLS / e / SEED).glob("*_sample_1_model.cif")) if (POOLS / e / SEED).is_dir() else []
                b = sorted((POOLS_T / e / SEED).glob("*_sample_1_model.cif")) if (POOLS_T / e / SEED).is_dir() else []
                if a and b:
                    av.append((int(r["length"]), e, a[0], b[0]))
            else:
                av.append((int(r["length"]), e, None, None))
        av.sort()
        return av[:n]

    panel_entries = pick("model_selection", N_PANEL, True)
    assert not any(splits[e]["role"] == "internal_eval" for _, e, _, _ in panel_entries), \
        "internal_eval must stay closed"
    panel_clusters = {splits[e]["sequence_cluster"] for _, e, _, _ in panel_entries}
    ckpt_entries, seen = [], set()
    for e, r in sorted(splits.items()):
        c = r["sequence_cluster"]
        if (r["role"] == "model_selection" and e in meta and c not in panel_clusters and c not in seen):
            ckpt_entries.append(e); seen.add(c)
        if len(ckpt_entries) >= N_CKPT:
            break
    torch.manual_seed(SEED_TORCH)
    np.random.seed(SEED_TORCH)

    m = SoftShrakeRupley(n_points=K, max_asa=max_asa())
    with torch.no_grad():
        m.log_w.copy_(torch.tensor(float(np.log(W)), dtype=torch.float64))
    print(f"setting: w={W}, K={K} (provisional development choice, not re-selected here)")
    print(f"model: {parameter_count(m)} parameters\n")

    # --- representational check, BEFORE fitting ---
    gg = torch.linspace(0, 1, 201, dtype=torch.float64)
    oh1 = torch.zeros(201, len(AA), dtype=torch.float64); oh1[:, 0] = 1
    with torch.no_grad():
        tgt = 0.987
        m.log_s.copy_(torch.log(torch.expm1(torch.tensor(tgt, dtype=torch.float64))))
        o = nn.functional.softplus(m.log_s) * gg + m.head(gg, oh1)
        slope = float((o[-1] - o[0]) / (gg[-1] - gg[0]))
        mono = bool((o.diff() >= -1e-15).all())
        m.log_s.copy_(torch.tensor(0.5413, dtype=torch.float64))
    print(f"representational check: head can realise slope {slope:.4f} (target {tgt}), monotone {mono}")
    print(f"   the previous `rel + head(rel)` form had slope >= 1 and could NOT represent this\n")

    # --- data ---
    tr = []
    for _, e, _, _ in pick("train", N_TRAIN, False):
        try:
            p = load_experimental(e, meta[e])
        except Exception as err:
            print(f"   train {e}: skipped ({err})")
            continue
        tr.append((e, p, p.complete & np.isfinite(p.own)))
    ck = []
    for e in ckpt_entries:
        try:
            q = load_experimental(e, meta[e])
        except Exception as err:
            print(f"   ckpt {e}: skipped ({err})")
            continue
        ck.append((e, q, q.complete & np.isfinite(q.own)))
    ev = []
    for _, e, cp, ct in panel_entries:
        ex = load_experimental(e, meta[e])
        for kind, p in (("predicted", load_model(e, "predicted", cp, meta[e]["sequence"])),
                        ("perturbed", load_model(e, "perturbed", ct, meta[e]["sequence"]))):
            ev.append((e, kind, p, align(ex, p), ex.own))
    print(f"train (fit):          {[e for e, _, _ in tr]}")
    print(f"checkpoint selection: {[e for e, _, _ in ck]}  clusters disjoint from the panel")
    print(f"eval (held out):      {sorted({e for e, _, _, _, _ in ev})}  {len(ev)} structures")
    assert not (set(e for e, _, _ in ck) & set(e for e, _, _, _, _ in ev)), "ckpt set overlaps eval"
    print(f"budget: {EPOCHS} epochs, lr {LR}, checkpoint every {CKPT_EVERY}, torch seed {SEED_TORCH}\n")

    # cache geometry on train (fixed: no geometry parameter is fitted)
    gx, gy = [], []
    for e, p, msk in tr:
        with torch.no_grad():
            gx.append((m.soft_sr(p.coords, p.elem, p.res, p.n_res) / m.max_asa[p.aa])[torch.tensor(msk)])
        gy.append(torch.tensor(p.own[msk], dtype=torch.float64))
    GX, GY = torch.cat(gx), torch.cat(gy)
    cx, cy, ca_ = [], [], []
    for e, q, msk in ck:
        with torch.no_grad():
            cx.append((m.soft_sr(q.coords, q.elem, q.res, q.n_res) / m.max_asa[q.aa])[torch.tensor(msk)])
        cy.append(torch.tensor(q.own[msk], dtype=torch.float64))
        ca_.append(torch.tensor(q.aa.numpy()[msk]))
    CX, CY, CAA = torch.cat(cx), torch.cat(cy), torch.cat(ca_)
    oh_ck = torch.zeros(len(CAA), len(AA), dtype=torch.float64)
    oh_ck.scatter_(1, CAA[:, None], 1.0)
    xs, ys = GX.numpy(), GY.numpy()
    b_off = float(np.mean(ys - xs))
    a_aff, b_aff = np.linalg.lstsq(np.stack([xs, np.ones_like(xs)], 1), ys, rcond=None)[0]
    print(f"affine fitted on {len(xs)} train residues: a = {a_aff:.5f}, b = {b_aff:+.5f}")

    # --- fit the head on the SAME residues ---
    aa_tr = torch.cat([torch.tensor(p.aa.numpy()[msk]) for _, p, msk in tr])
    oh_tr = torch.zeros(len(aa_tr), len(AA), dtype=torch.float64)
    oh_tr.scatter_(1, aa_tr[:, None], 1.0)
    # ONLY the corrector's parameters. The geometry (log_w, dr) is FROZEN at the fixed setting, so the
    # head is compared against affine on exactly the same geometric estimate -- neither arm is allowed to
    # move w or the radii. (The cached features would already have left them without gradients; relying on
    # that rather than saying it is how a fairness bug hides.)
    head_params = [m.log_s, m.w_exp, m.w_aa, m.b1, m.w_out, m.b2]
    frozen = {"log_w": m.log_w.detach().clone(), "dr": m.dr.detach().clone()}
    opt = torch.optim.Adam(head_params, lr=LR)
    best = (float("inf"), -1, None)
    for ep in range(EPOCHS):
        opt.zero_grad()
        pred = nn.functional.softplus(m.log_s) * GX + m.head(GX, oh_tr)
        loss = ((pred - GY) ** 2).mean()
        loss.backward(); opt.step()
        if ep % CKPT_EVERY == 0 or ep == EPOCHS - 1:
            with torch.no_grad():
                cmse = float(((nn.functional.softplus(m.log_s) * CX + m.head(CX, oh_ck) - CY) ** 2).mean())
            if cmse < best[0]:
                best = (cmse, ep, {k: v.detach().clone() for k, v in m.state_dict().items()})
            if ep % 100 == 0 or ep == EPOCHS - 1:
                print(f"   head fit  epoch {ep:>3}  train MSE {float(loss):.6f}  ckpt MSE {cmse:.6f}  "
                      f"slope s = {float(nn.functional.softplus(m.log_s)):.4f}")
    m.load_state_dict(best[2])
    print(f"   checkpoint selected: epoch {best[1]} (ckpt-set MSE {best[0]:.6f}), "
          f"final slope s = {float(nn.functional.softplus(m.log_s)):.4f}")
    drift_w = float((m.log_w.detach() - frozen["log_w"]).abs().max())
    drift_r = float((m.dr.detach() - frozen["dr"]).abs().max())
    assert drift_w == 0.0 and drift_r == 0.0, f"geometry drifted: log_w {drift_w}, dr {drift_r}"
    print(f"   geometry frozen and verified: w = {float(m.width()):.4f}, max |d log_w| = {drift_w:.1e}, "
          f"max |d dr| = {drift_r:.1e}\n")

    def corrected(est, aa_idx, arm):
        if arm == "geometry-only":
            return est
        if arm == "affine":
            return a_aff * est + b_aff
        oh = torch.zeros(len(aa_idx), len(AA), dtype=torch.float64)
        oh.scatter_(1, aa_idx[:, None], 1.0)
        return nn.functional.softplus(m.log_s) * est + m.head(est, oh)

    rng = np.random.default_rng(20261229)
    rots = [rand_rot(rng) for _ in range(N_ROT)]
    recs, per, failures = [], [], []
    print("=" * 104)
    print(f"{'arm':<15}{'MAE':>9}{'bias':>9} | {'cos vs geom':>12} | {'val rot RMS':>12}{'grad relerr':>12}"
          f"{'grad cos':>10} | {'dMAE .05':>9}{'.10':>9}{'.20':>9}")
    print("=" * 104)
    for arm in ("geometry-only", "affine", "learned head"):
        errs, cosg, vrot, grel, gcos, resp = [], [], [], [], [], {s: [] for s in STEPS}
        norms, reldiff = [], []
        for e, kind, p, msk, target in ev:
            tm, tg = torch.tensor(msk), torch.tensor(target, dtype=torch.float64)

            def loss_grad(coords, arm_):
                x = coords.clone().requires_grad_(True)
                est = m.soft_sr(x, p.elem, p.res, p.n_res) / m.max_asa[p.aa]
                y = corrected(est, p.aa, arm_)
                g = torch.autograd.grad(((y[tm] - tg[tm]) ** 2).mean(), x)[0]
                return y.detach(), g.detach()

            y0, g0 = loss_grad(p.coords, arm)
            _, gg0 = loss_grad(p.coords, "geometry-only")
            errs.append(y0.numpy()[msk] - p.own[msk])
            a_, b_ = g0.flatten(), gg0.flatten()
            cosg.append(float((a_ * b_).sum() / (a_.norm() * b_.norm())))
            norms.append((float(a_.norm()), float(b_.norm())))
            reldiff.append(float((a_ - b_).norm()) / max(float(b_.norm()), 1e-300))
            d, why = step_dmae(p, g0.numpy(), msk, target)
            for s in STEPS:
                resp[s].append(d[s])
            if why is not None:
                failures.append({"arm": arm, "entry": e, "kind": kind, "reason": why})
            gn = float(g0.norm())
            pv, pg, pc = [], [], []
            for R in rots:
                yr, gr = loss_grad(p.coords @ R.T, arm)
                vrot.append(np.abs((yr - y0).numpy()[msk]))
                rel_ = float((gr - g0 @ R.T).norm()) / max(gn, 1e-300)
                grel.append(rel_); pg.append(rel_)
                u, v = gr.flatten(), (g0 @ R.T).flatten()
                c_ = float((u * v).sum() / (u.norm() * v.norm()))
                gcos.append(c_); pc.append(c_)
                pv.append(float(np.abs((yr - y0).numpy()[msk]).mean()))
            er_p = y0.numpy()[msk] - p.own[msk]
            per.append(dict(arm=arm, entry=e, kind=kind, n_res=int(msk.sum()),
                            n_atoms=int(p.coords.shape[0]), length=int(p.n_res),
                            mae=float(np.abs(er_p).mean()), bias=float(er_p.mean()),
                            gnorm=gn, cos_vs_geometry=cosg[-1], reldiff_vs_geometry=reldiff[-1],
                            val_rot_mean=float(np.mean(pv)), val_rot_max=float(np.max(pv)),
                            grad_relerr_mean=float(np.mean(pg)), grad_relerr_max=float(np.max(pg)),
                            grad_cos_mean=float(np.mean(pc)), grad_cos_min=float(np.min(pc)),
                            step_fail=why or "",
                            **{f"dmae_{s:g}": d[s] for s in STEPS}))
        er = np.concatenate(errs); vr = np.concatenate(vrot)
        row = dict(arm=arm, w=W, K=K, n=len(er), mae=float(np.abs(er).mean()), bias=float(er.mean()),
                   cos_vs_geometry=float(np.mean(cosg)), cos_vs_geometry_min=float(np.min(cosg)),
                   val_rot_rms=float(np.sqrt((vr ** 2).mean())), val_rot_p99=float(np.percentile(vr, 99)),
                   grad_relerr=float(np.mean(grel)), grad_cos=float(np.mean(gcos)),
                   grad_cos_min=float(np.min(gcos)),
                   gnorm_arm=float(np.mean([a for a, _ in norms])),
                   gnorm_geom=float(np.mean([b for _, b in norms])),
                   reldiff_vs_geometry=float(np.mean(reldiff)),
                   n_struct=len(ev), n_step_failures=sum(1 for f in failures if f["arm"] == arm),
                   **{f"dmae_{s:g}": float(np.nanmean(resp[s])) for s in STEPS},
                   **{f"n_valid_{s:g}": int(np.sum(np.isfinite(resp[s]))) for s in STEPS})
        recs.append(row)
        print(f"{arm:<15}{row['mae']:>9.5f}{row['bias']:>+9.5f} | {row['cos_vs_geometry']:>12.5f} | "
              f"{row['val_rot_rms']:>12.2e}{row['grad_relerr']:>12.3f}{row['grad_cos']:>10.4f} | "
              f"{row['dmae_0.05']:>+9.5f}{row['dmae_0.1']:>+9.5f}{row['dmae_0.2']:>+9.5f}")

    rd = ROOT / "stage5" / "results"
    with open(rd / "fit_comparison_per_structure.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(per[0].keys())); wr.writeheader()
        for r in per:
            wr.writerow(r)
    with open(rd / "fit_comparison_failures.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["arm", "entry", "kind", "reason"]); wr.writeheader()
        for r in failures:
            wr.writerow(r)
    torch.save({"state_dict": m.state_dict(), "affine_a": float(a_aff), "affine_b": float(b_aff),
                "offset_b": float(b_off), "selected_epoch": int(best[1]), "ckpt_mse": float(best[0]),
                "w": W, "K": K, "seed": SEED_TORCH, "epochs": EPOCHS, "lr": LR,
                "ckpt_every": CKPT_EVERY, "steps": list(STEPS), "n_rot": N_ROT},
               rd / "fit_comparison_model.pt")
    with open(rd / "fit_comparison_manifest.json", "w") as fh:
        import json
        json.dump({"setting": {"w": W, "K": K, "probe": 1.4, "radii": "bondi"},
                   "config": {"seed": SEED_TORCH, "epochs": EPOCHS, "lr": LR,
                              "ckpt_every": CKPT_EVERY, "n_rot": N_ROT, "steps": list(STEPS),
                              "selected_epoch": int(best[1])},
                   "affine": {"a": float(a_aff), "b": float(b_aff)},
                   "train": [{"entry": e, "n_res_scored": int(k.sum())} for e, _, k in tr],
                   "checkpoint": [{"entry": e, "n_res_scored": int(k.sum())} for e, _, k in ck],
                   "eval": [{"entry": e, "kind": kd, "n_res_scored": int(mk.sum())}
                            for e, kd, _, mk, _ in ev],
                   "n_train_residues": int(len(xs)),
                   "step_failures": failures,
                   "internal_eval_used": False}, fh, indent=2)
    out = rd / "fit_comparison.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        wr.writeheader()
        for r in recs:
            wr.writerow(r)
    print(f"\nwritten: {out}")
    print(f"         {rd / 'fit_comparison_per_structure.csv'}  ({len(per)} rows)")
    print(f"         {rd / 'fit_comparison_failures.csv'}  ({len(failures)} step-response failures)")
    print(f"         {rd / 'fit_comparison_model.pt'}  (selected state + affine coefficients)")
    print(f"         {rd / 'fit_comparison_manifest.json'}  (inputs + configuration)")
    if failures:
        print("\nSTEP-RESPONSE FAILURES (these are NOT averaged away):")
        for f in failures:
            print(f"   {f['arm']:<15} {f['entry']} {f['kind']}: {f['reason']}")
    for r in recs:
        for s_ in STEPS:
            if r[f"n_valid_{s_:g}"] != r["n_struct"]:
                print(f"   WARNING {r['arm']} @ {s_} A: {r[f'n_valid_{s_:g}']}/{r['n_struct']} valid")
    print("\ncos vs geom = cosine between this arm's LOSS gradient and the uncorrected one.")
    print("A value below 1 shows a DIRECTION CHANGE only if the difference exceeds numerical error AND both")
    print("gradients have meaningful nonzero norms -- so the norms and the relative difference are reported")
    print("alongside. In float64 a genuine change is ~1e-2 or larger; ~1e-15 is round-off.")
    for r in recs:
        print(f"   {r['arm']:<15} |g_arm| {r['gnorm_arm']:.3e}  |g_geom| {r['gnorm_geom']:.3e}  "
              f"rel.diff {r['reldiff_vs_geometry']:.3e}  cos {r['cos_vs_geometry']:.6f}")
    print("\nCAUTION: the head can now represent contraction, so the comparison is fair in that respect,")
    print("but a worse head result could still reflect OPTIMISATION rather than insufficient capacity.")
    print("Train MSE and the selected epoch are reported above so the two can be told apart.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
