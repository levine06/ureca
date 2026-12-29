"""Stage 5 — choose the sigmoid width w and the probe-point count K TOGETHER, before substantial fitting.

Declared before the run:

PANEL  A small FIXED development panel, `model_selection` role ONLY (w and K are hyper-parameters, which is
       what that split exists to choose). `internal_eval` is NOT opened here, and Test A/B are untouched.
       Three structure types per protein:
         experimental  the deposited chain
         predicted     an OpenFold3 candidate (pools/control, seed_123, sample 1)
         perturbed     a geometry-preserving backbone-torsion variant (pools_torsion/torsion, same seed)
       Proteins: the N smallest by length among model_selection entries present in all three pools. The
       rule is deterministic and COST-MOTIVATED; small chains may be unrepresentative, which is a stated
       limitation of this study, not a property of the model.

GRID   w in {0.05, 0.10, 0.20, 0.35} A  x  K in {64, 128, 256, 512}.

MEASURES, per grid point. Selection is NOT on MAE alone: a narrow sigmoid can give accurate values with
poorly resolved gradients at finite probe density. That trade-off is measured here, not assumed in either
direction.
  OBJECTIVE AND METRIC ARE NOT THE SAME, and two different references are in play. State plainly:
    * the gradient descends **MSE** of predicted relative SASA against the **experimental** structure's
      conventional values -- this is the guidance objective;
    * the finite-step response is reported as a change in **MAE** against that same experimental target;
    * the accuracy columns are **MAE / signed bias / MSE** against **this structure's own** conventional
      values, which asks a different question: is the forward model right about the conformation in front
      of it?
  An improvement in MSE is not guaranteed to improve MAE, and accuracy on a structure's own values is not
  the same as usefulness for moving towards the experimental one.

  1. ACCURACY   geometry-only (head bypassed) vs conventional relative SASA of the SAME structure:
                MAE, SIGNED BIAS, MSE. Bias is reported because the sigmoid adds exposure at buried points
                and subtracts it at exposed ones; the net sign depends on geometry and is not assumed.
  2. DIRECTION  FINITE-STEP response, NOT a gradient cosine. Step along the model's descent direction by
                a realistic RMS displacement and measure the ACTUAL change in conventional SASA error.
                Negative is an improvement.

                WHY NOT A COSINE. An earlier version of this study scored the model's gradient against a
                finite-difference reference gradient of the true objective. That reference is invalid, and
                an independent check (`verify_gradient.py`, 2026-12-29) showed why: conventional
                Shrake-Rupley counts a FIXED INTEGER number of exposed probe points, so the true objective
                is PIECEWISE-CONSTANT in the coordinates. A directional central difference at h = 1e-4 A
                returned EXACTLY 0.000000000000e+00 -- no probe point flips -- while h = 1e-2 and h = 1e-3
                disagreed in sign. The reference was numerical noise, so every cosine computed against it
                was meaningless, for v2 as much as for v3. A finite step large enough to flip many probe
                points is well defined for a step function; an infinitesimal one is not.

                Matched comparison with v2 uses CA-only steps, the one coordinate space both models share,
                at identical step sizes. v3 is additionally stepped on all atoms, which is its natural use.
                Experimental structures are EXCLUDED: their error is exactly 0, so the direction is
                degenerate (established in the Stage 6 V2-at-truth diagnostic).
  3. ROTATION   values AND gradients under a fixed random rotation. Rotation invariance is approximate by
                construction (the probe set is not rotation-invariant); gradients must rotate covariantly.
  4. COST       wall time for forward+backward, and the peak chunk working set.

Nothing here fits anything. The learned head is bypassed throughout: this study chooses the GEOMETRY's
hyper-parameters. Whether the head earns its place is a separate question, asked after w and K are fixed.
"""
from __future__ import annotations

import csv
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import load_experimental, load_model, align, LoaderError, CIF_CACHE   # noqa: E402
from forward_model_v3 import SoftShrakeRupley, ELEMENTS, AA                         # noqa: E402
from accessibility_v2 import AccessibilityV2, sidechain_centroid                    # noqa: E402
from accessfold import compute_accessibility                                        # noqa: E402
from accessfold.accessibility.reference import get_reference                        # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
SEED = "seed_123"
OUT = ROOT / "stage5" / "results" / ("select_w_k_smoke.csv" if __import__("os").environ.get("SMOKE")
                                     else "select_w_k.csv")

WIDTHS = [0.05, 0.10, 0.20, 0.35]
KS = [64, 128, 256, 512]
N_PROTEINS = 4
# SMOKE=1 runs ONE grid point on the full panel, to prove the harness end to end and measure cost before
# the frozen grid is entered. It writes to a different file so it cannot be mistaken for the real run.
if __import__("os").environ.get("SMOKE"):
    WIDTHS, KS = [0.10], [128]
STEPS = (0.05, 0.10, 0.20)

ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def accessfold_max_asa(probe=1.4):
    tab = get_reference(probe)
    return torch.tensor(np.asarray(tab.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))


def conv_rel(st):
    return np.asarray(compute_accessibility(st, method="relative_sasa",
                                            probe_radius=1.4).values("relative"), dtype=float)


def step_response(panel, grad, rows, mask, target, ca_only=False):
    """Step along -g and report the ACTUAL change in conventional SASA MAE. Negative = improvement.

    The direction is scaled so `s` is the RMS displacement in Angstrom of the atoms that move, making the
    dose comparable between models whose gradients differ in magnitude. Stage 6 established that unequal
    doses make such comparisons uninterpretable.
    """
    base = np.asarray(panel.st.coords, dtype=float).copy()
    g = np.array(grad, dtype=float)
    if ca_only:
        keep = np.zeros_like(g)
        valid = rows[rows >= 0]
        keep[valid] = g[valid]
        g = keep
    moving = np.any(g != 0, axis=1)
    if not moving.any():
        return {s: float("nan") for s in STEPS}
    rms = float(np.sqrt((g[moving] ** 2).sum(axis=1).mean()))
    if not np.isfinite(rms) or rms == 0:
        return {s: float("nan") for s in STEPS}
    d = -g / rms
    mae0 = float(np.mean(np.abs(conv_rel(panel.st)[mask] - target[mask])))
    out = {}
    for s in STEPS:
        panel.st.coords[:] = base + s * d
        out[s] = float(np.mean(np.abs(conv_rel(panel.st)[mask] - target[mask]))) - mae0
    panel.st.coords[:] = base
    return out


def v2_grad(panel, v2, mask, target):
    """v2's gradient with respect to CA coordinates, scattered back to the full atom array."""
    rows = panel.ca_rows()
    ca = torch.tensor(np.asarray(panel.st.coords)[rows.clip(0)], dtype=torch.float64)
    groups = [[] for _ in range(panel.n_res)]
    for i, (nm, rr) in enumerate(zip(np.asarray(panel.st.atom_names), np.asarray(panel.st.residue_index))):
        if str(nm).strip() not in ("N", "CA", "C", "O"):
            groups[int(rr)].append(torch.tensor(np.asarray(panel.st.coords)[i], dtype=torch.float64))
    cav = ca.clone().requires_grad_(True)
    tm, tg = torch.tensor(mask), torch.tensor(target, dtype=torch.float64)
    loss = ((v2(cav, sidechain_centroid(groups, cav), panel.aa)[tm] - tg[tm]) ** 2).mean()
    g_ca = torch.autograd.grad(loss, cav)[0].numpy()
    full = np.zeros((int(panel.coords.shape[0]), 3))
    for r_, row in enumerate(rows):
        if row >= 0:
            full[row] = g_ca[r_]
    return full


def main():
    splits = {r["entry"]: r for r in csv.DictReader(open(ROOT / "stage5/datasets/forward_model_splits.csv"))}
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    avail = []
    for e, r in splits.items():
        if r["role"] != "model_selection" or e not in meta:
            continue
        pc = sorted((POOLS / e / SEED).glob("*_sample_1_model.cif")) if (POOLS / e / SEED).is_dir() else []
        pt = sorted((POOLS_T / e / SEED).glob("*_sample_1_model.cif")) if (POOLS_T / e / SEED).is_dir() else []
        if pc and pt:
            avail.append((int(r["length"]), e, pc[0], pt[0]))
    avail.sort()
    if not avail:
        raise LoaderError("panel is empty")
    panel = avail[:N_PROTEINS]
    print("panel (model_selection role, smallest-first by length):")
    for L, e, _, _ in panel:
        print(f"   {e}  {L} residues  cluster {splits[e]['sequence_cluster']}")

    v2 = AccessibilityV2().double()
    v2.load_state_dict(torch.load(ROOT / "stage5/results/accessibility_v2.pt", map_location="cpu"))
    v2.eval()
    max_asa = accessfold_max_asa()
    rng = np.random.default_rng(20261228)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    R = torch.tensor(q, dtype=torch.float64)

    items, v2_steps = [], {}
    print("\nbuilding panel and the v2 baseline (independent of w and K)")
    for L, e, cif_pred, cif_pert in panel:
        row = meta[e]
        ex = load_experimental(e, row)
        target = ex.own
        for kind, st in (("experimental", ex),
                         ("predicted", load_model(e, "predicted", cif_pred, row["sequence"])),
                         ("perturbed", load_model(e, "perturbed", cif_pert, row["sequence"]))):
            mask = align(ex, st) if kind != "experimental" else (ex.complete & np.isfinite(ex.own))
            rec = dict(entry=e, kind=kind, p=st, mask=mask, target=target, rows=st.ca_rows())
            items.append(rec)
            if kind != "experimental":
                t0 = time.time()
                gv2 = v2_grad(st, v2, mask, target)
                v2_steps[(e, kind)] = step_response(st, gv2, rec["rows"], mask, target, ca_only=True)
                d = v2_steps[(e, kind)]
                print(f"   {e:>8} {kind:<12} v2 CA-step dMAE  "
                      + "  ".join(f"{s:.2f}A {d[s]:+.5f}" for s in STEPS)
                      + f"   ({time.time() - t0:.1f}s)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fh = open(OUT, "w", newline="")
    cols = (["w", "K", "kind", "n", "mae", "bias", "mse"]
            + [f"d_all_{s:g}" for s in STEPS] + [f"d_ca_{s:g}" for s in STEPS]
            + [f"d_v2_ca_{s:g}" for s in STEPS]
            + ["rot_val", "rot_grad", "sec_per_struct", "working_set_mb"])
    wr = csv.DictWriter(fh, fieldnames=cols)
    wr.writeheader()

    print(f"\n{'w':>5} {'K':>5} {'kind':<13} {'MAE':>8} {'bias':>8} | "
          f"{'v3 all .10':>11} {'v3 CA .10':>10} {'v2 CA .10':>10} | "
          f"{'rot val':>9} {'rot grad':>9} {'s/str':>7} {'MB':>7}")
    for w in WIDTHS:
        for K in KS:
            m = SoftShrakeRupley(n_points=K, max_asa=max_asa)
            with torch.no_grad():
                m.log_w.copy_(torch.tensor(float(np.log(w)), dtype=torch.float64))
            acc = {}
            for rec in items:
                pz, mask, target = rec["p"], rec["mask"], rec["target"]
                tm = torch.tensor(mask)
                tg = torch.tensor(target, dtype=torch.float64)
                t0 = time.time()
                x = pz.coords.clone().requires_grad_(True)
                est = m.soft_sr(x, pz.elem, pz.res, pz.n_res) / m.max_asa[pz.aa]
                g = torch.autograd.grad(((est[tm] - tg[tm]) ** 2).mean(), x)[0]
                dt = time.time() - t0
                err = est.detach().numpy()[mask] - pz.own[mask]

                if rec["kind"] == "experimental":
                    d_all = d_ca = {s: float("nan") for s in STEPS}
                else:
                    gn = g.detach().numpy()
                    d_all = step_response(pz, gn, rec["rows"], mask, target, ca_only=False)
                    d_ca = step_response(pz, gn, rec["rows"], mask, target, ca_only=True)

                xr = (pz.coords @ R.T).requires_grad_(True)
                er = m.soft_sr(xr, pz.elem, pz.res, pz.n_res) / m.max_asa[pz.aa]
                gr = torch.autograd.grad(((er[tm] - tg[tm]) ** 2).mean(), xr)[0]
                rot_v = float((er - est).abs().max())
                rot_g = float((gr - g @ R.T).abs().max())

                a = acc.setdefault(rec["kind"], dict(e=[], da=[], dc=[], dv=[], rv=[], rg=[], t=[]))
                a["e"].append(err); a["rv"].append(rot_v); a["rg"].append(rot_g); a["t"].append(dt)
                a["da"].append(d_all); a["dc"].append(d_ca)
                if (rec["entry"], rec["kind"]) in v2_steps:
                    a["dv"].append(v2_steps[(rec["entry"], rec["kind"])])

            n_at = max(int(r["p"].coords.shape[0]) for r in items)
            mb = 1024 * K * n_at * 8 / 1e6
            for kind, a in acc.items():
                e = np.concatenate(a["e"])
                def mean_of(dicts, s):
                    v = [d[s] for d in dicts if np.isfinite(d[s])]
                    return float(np.mean(v)) if v else float("nan")
                r = dict(w=w, K=K, kind=kind, n=len(e), mae=float(np.abs(e).mean()),
                         bias=float(e.mean()), mse=float((e ** 2).mean()),
                         rot_val=float(np.max(a["rv"])), rot_grad=float(np.max(a["rg"])),
                         sec_per_struct=float(np.mean(a["t"])), working_set_mb=mb)
                for s in STEPS:
                    r[f"d_all_{s:g}"] = mean_of(a["da"], s)
                    r[f"d_ca_{s:g}"] = mean_of(a["dc"], s)
                    r[f"d_v2_ca_{s:g}"] = mean_of(a["dv"], s) if a["dv"] else float("nan")
                wr.writerow(r); fh.flush()
                print(f"{w:>5} {K:>5} {kind:<13} {r['mae']:>8.4f} {r['bias']:>+8.4f} | "
                      f"{r['d_all_0.1']:>+11.5f} {r['d_ca_0.1']:>+10.5f} {r['d_v2_ca_0.1']:>+10.5f} | "
                      f"{r['rot_val']:>9.2e} {r['rot_grad']:>9.2e} {r['sec_per_struct']:>7.2f} {mb:>7.0f}")
    fh.close()
    print(f"\npeak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
