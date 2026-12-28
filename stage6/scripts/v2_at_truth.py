#!/usr/bin/env python
"""Stage 6 diagnostic: does V2 produce a corrective gradient at the EXPERIMENTAL structure?

Guidance descends V2's accessibility loss. If that loss is already near zero at the experimental structure, the
correction vanishes where the structure is right and acts only where it is wrong. If it is substantially nonzero
there, guidance pushes a *correct* structure away from truth -- local surrogate inconsistency, and the motivation
for an uncertainty-aware (tolerance-band) restraint rather than exact matching.

This generates no structures and runs no sampler. It is a diagnostic, not a restart of Stage 6.

Four parts, as scoped:
  1. V2 residuals against the conventional reference SASA at the experimental structure, using the SAME masks and
     preprocessing as `guide_diffusion.loss_atoms` (clipped rel_1.4 reference, m = lmask & cmask, side-chain
     centroid over non-backbone heavy atoms with a CA fallback).
  2. Gradient norms under a stated coordinate metric: per-atom RMS of dL/dx over heavy atoms, in loss units per A.
  3. The same quantities on matched predicted candidates, plus small steps along -g from the experimental
     structure, scoring conventional SASA, covalent geometry and Ca displacement from truth.
  4. Self-consistency: replace the reference with V2's OWN prediction at the experimental structure. Loss and
     gradient must then be ~0; this validates the implementation rather than the model.

INTERPRETATION (fixed before the run). A nonzero gradient at truth demonstrates local surrogate inconsistency.
It does NOT show that uncertainty-aware guidance would improve predictions. A small gradient makes that
explanation less compelling; it does not certify V2 anywhere else. No campaign follows from this result.

    python stage6/scripts/v2_at_truth.py --out <csv>
"""
from __future__ import annotations

import argparse
import csv as csvmod
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage6" / "scripts"))
sys.path.insert(0, str(ROOT / "stage5"))
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))

from guide_diffusion import find_entry, geometry                              # noqa: E402
from compare_runs import load_v2                                              # noqa: E402
from accessibility_v2 import residue_types                                    # noqa: E402
from accessfold import compute_accessibility                                  # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif                 # noqa: E402
from accessfold.structures.predicted import load_predicted_chain             # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
POOLS = Path("/home/mlee116/stage6-runs/pools_torsion/control/predictions")
BACKBONE = ("N", "CA", "C", "O")
EPS = (0.01, 0.02, 0.05, 0.10)          # per-atom RMS displacement, A


def centroid_weights(res_idx, names, n_res):
    """(n_res, n_atom) row-stochastic map to the side-chain centroid, CA fallback -- `_collect`'s convention."""
    w = np.zeros((n_res, len(names)))
    ca = np.zeros((n_res, len(names)))
    for j, (i, nm) in enumerate(zip(res_idx, names)):
        if not (0 <= i < n_res):
            continue
        if nm == "CA":
            ca[i, j] = 1.0
        elif nm not in BACKBONE and not nm.startswith("H"):
            w[i, j] = 1.0
    n = w.sum(1, keepdims=True)
    w = np.divide(w, np.maximum(n, 1), out=np.zeros_like(w))
    w[(n[:, 0] == 0)] = ca[(n[:, 0] == 0)]                    # GLY and any residue with no side chain
    return w, ca


def kabsch(a, b):
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a0 @ r - b0) ** 2).sum(1).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(ROOT / "stage1" / "datasets" / "validation.csv"))
    p.add_argument("--out", required=True)
    p.add_argument("--probe", type=float, default=1.4)
    a = p.parse_args()

    v2 = load_v2()
    if v2 is None:
        sys.exit("V2 parameters not found")
    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r for r in csvmod.DictReader(open(a.csv))}

    rows, steps = [], []
    for entry in sorted(meta):
        m = meta[entry]
        cif = next((q for q in (CIF_CACHE / f"{m['pdb_id']}.cif.gz", CIF_CACHE / f"{m['pdb_id']}.cif")
                    if q.exists()), None)
        if cif is None:
            continue
        try:
            row, truth = find_entry(entry)
        except SystemExit:
            continue
        d = np.load(truth, allow_pickle=True)
        rel = d["rel_1.4"].astype(float)
        ref = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float64)
        lmask = torch.tensor(d["mask"].astype(bool) & ~np.isnan(rel))
        cmask = torch.tensor(d["resolved"].astype(bool))
        n_res = len(rel)
        mm = (lmask & cmask)
        aa = residue_types(row.sequence)

        st, _, _ = load_chain_from_mmcif(cif, m["label_chain_id"], m["sequence"])
        res_idx, names = np.asarray(st.residue_index), np.asarray(st.atom_names)
        w, ca_sel = centroid_weights(res_idx, names, n_res)
        if ca_sel.sum() < 10:
            continue
        W = torch.tensor(w, dtype=torch.float64)
        CA = torch.tensor(ca_sel, dtype=torch.float64)

        def loss_of(x, target):
            """V2 loss from the full atom array, exactly guide_diffusion.loss_atoms' aggregation."""
            ca, sc = CA @ x, W @ x
            est = v2(ca[cmask], sc[cmask], aa[cmask])
            out = torch.zeros(n_res, dtype=est.dtype).masked_scatter(cmask, est)
            return ((out[mm] - target.to(est.dtype)[mm]) ** 2).mean(), out

        x0 = torch.tensor(np.asarray(st.coords), dtype=torch.float64)

        def grad_at(x, target):
            z = x.detach().clone().requires_grad_(True)
            L, out = loss_of(z, target)
            (g,) = torch.autograd.grad(L, z)
            return float(L), g.detach(), out.detach()

        # --- parts 1 and 2: V2 at the experimental structure, true reference ---
        L_truth, g_truth, est_truth = grad_at(x0, ref)
        resid = (est_truth[mm] - ref[mm]).numpy()
        g_rms = float(g_truth.pow(2).sum(-1).mean().sqrt())          # per-atom RMS of |dL/dx|, loss units per A
        g_ca = float((CA @ g_truth).pow(2).sum(-1)[cmask].mean().sqrt())

        # --- part 4: self-consistency, V2's own prediction as the target ---
        L_self, g_self, _ = grad_at(x0, est_truth.detach())

        # --- part 3a: matched predicted candidates ---
        cand = sorted((POOLS / entry).rglob("*_model.cif"))
        cl, cg, crm = [], [], []
        for c in cand[:3]:
            try:
                pst, _, _ = load_predicted_chain(c, "A", m["sequence"])
            except Exception:                                        # noqa: BLE001
                continue
            pw, pca = centroid_weights(np.asarray(pst.residue_index), np.asarray(pst.atom_names), n_res)
            Wp, CAp = torch.tensor(pw, dtype=torch.float64), torch.tensor(pca, dtype=torch.float64)
            xp = torch.tensor(np.asarray(pst.coords), dtype=torch.float64).requires_grad_(True)
            cap, scp = CAp @ xp, Wp @ xp
            e = v2(cap[cmask], scp[cmask], aa[cmask])
            o = torch.zeros(n_res, dtype=e.dtype).masked_scatter(cmask, e)
            Lp = ((o[mm] - ref.to(e.dtype)[mm]) ** 2).mean()
            (gp,) = torch.autograd.grad(Lp, xp)
            cl.append(float(Lp)); cg.append(float(gp.pow(2).sum(-1).mean().sqrt()))
            both = np.isfinite(np.asarray(pst.coords)[:, 0])
            crm.append(float(np.nan))

        # --- part 3b: small steps along -g from the experimental structure ---
        base = compute_accessibility(st, method="relative_sasa", probe_radius=a.probe).values("relative")
        sm = mm.numpy() & np.isfinite(base) & np.isfinite(rel)
        mae0 = float(np.mean(np.abs(base[sm] - rel[sm])))
        ca_np = (CA.numpy() @ x0.numpy())
        gi = {nm: np.asarray([j for j, (i, q) in enumerate(zip(res_idx, names)) if q == nm]) for nm in ("CA", "C", "N")}
        ri = {nm: np.asarray([i for i, q in zip(res_idx, names) if q == nm]) for nm in ("CA", "C", "N")}

        def geom(xc):
            arr = {}
            for nm in ("CA", "C", "N"):
                t = np.full((n_res, 3), np.nan)
                t[ri[nm]] = xc[gi[nm]]
                arr[nm] = torch.tensor(np.nan_to_num(t))
            ok = torch.tensor(np.isfinite(np.full(n_res, 0.0)) | True) & cmask
            return geometry(arr["CA"], ok, bb_c=arr["C"], bb_n=arr["N"])

        g0 = geom(x0.numpy())
        unit = g_truth / max(g_rms, 1e-30)
        for e_rms in EPS:
            xe = (x0 - e_rms * unit).numpy()
            rel_e = compute_accessibility(st.with_coords(xe), method="relative_sasa",
                                          probe_radius=a.probe).values("relative")
            se = mm.numpy() & np.isfinite(rel_e) & np.isfinite(rel)
            ge = geom(xe)
            Le, _, _ = grad_at(torch.tensor(xe, dtype=torch.float64), ref)
            steps.append(dict(
                entry=entry, eps_rms=e_rms, L_v2=Le, d_L_v2=Le - L_truth,
                sasa_mae=float(np.mean(np.abs(rel_e[se] - rel[se]))), d_sasa_mae=float(
                    np.mean(np.abs(rel_e[se] - rel[se]))) - mae0,
                ca_displacement=kabsch(xe[gi["CA"]], x0.numpy()[gi["CA"]]),
                d_ca_outliers=ge["n_ca_bond_outliers"] - g0["n_ca_bond_outliers"],
                d_peptide_outliers=ge["n_peptide_outliers"] - g0["n_peptide_outliers"],
                d_clashes=ge["n_ca_clashes"] - g0["n_ca_clashes"]))

        rows.append(dict(
            entry=entry, n_res=n_res, n_scored=int(mm.sum()), n_atoms=len(names),
            L_v2_truth=L_truth, resid_mae=float(np.abs(resid).mean()),
            resid_bias=float(resid.mean()), resid_rmse=float(np.sqrt((resid ** 2).mean())),
            pearson=float(stats.pearsonr(est_truth[mm].numpy(), ref[mm].numpy())[0]),
            spearman=float(stats.spearmanr(est_truth[mm].numpy(), ref[mm].numpy()).statistic),
            grad_rms_per_atom=g_rms, grad_rms_per_ca=g_ca,
            conventional_sasa_mae=mae0,
            L_v2_selftarget=L_self, grad_rms_selftarget=float(g_self.pow(2).sum(-1).mean().sqrt()),
            cand_L_v2=float(np.mean(cl)) if cl else np.nan,
            cand_grad_rms=float(np.mean(cg)) if cg else np.nan, n_cand=len(cl)))
        print(f"  {entry}: L_truth {L_truth:.6f}  |g| {g_rms:.3e}  cand L {rows[-1]['cand_L_v2']:.6f} "
              f"cand |g| {rows[-1]['cand_grad_rms']:.3e}  self L {L_self:.2e} |g| {rows[-1]['grad_rms_selftarget']:.2e}",
              flush=True)

    df, sd = pd.DataFrame(rows), pd.DataFrame(steps)
    df.to_csv(a.out, index=False)
    sd.to_csv(str(a.out).replace(".csv", "_steps.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n=== V2 at the experimental structure (n = %d) ===" % len(df))
    print(df[["entry", "L_v2_truth", "cand_L_v2", "grad_rms_per_atom", "cand_grad_rms",
              "resid_mae", "resid_bias", "spearman", "L_v2_selftarget", "grad_rms_selftarget"]].round(6).to_string(index=False))
    print("\nmeans:", df[["L_v2_truth", "cand_L_v2", "grad_rms_per_atom", "cand_grad_rms"]].mean().round(6).to_dict())
    print("\nratio truth/candidate  loss %.3f   |g| %.3f"
          % (df.L_v2_truth.mean() / df.cand_L_v2.mean(), df.grad_rms_per_atom.mean() / df.cand_grad_rms.mean()))
    print("\n=== steps along -g from the experimental structure (mean over proteins) ===")
    print(sd.groupby("eps_rms")[["ca_displacement", "d_L_v2", "d_sasa_mae", "d_ca_outliers",
                                 "d_peptide_outliers", "d_clashes"]].mean().round(6).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
