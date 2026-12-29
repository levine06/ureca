"""Independent verification of ONE gradient comparison, at full precision, before any grid is trusted.

Two separate questions, deliberately not conflated:

  (1) Is the model's analytic gradient correct?  Checked against a DIRECTIONAL finite difference of the
      model's own loss -- central differences along a random unit direction, over a range of step sizes,
      so the characteristic FD error curve (truncation falling as h^2, then round-off rising as 1/h) is
      visible rather than a single number that could pass by luck.

  (2) Is the finite-difference REFERENCE gradient of the true objective correct?  Checked the same way,
      independently. A cosine between two gradients is meaningless if either side is wrong, and the grid's
      cosine column depends entirely on this reference.

Then, and only then, the cosine itself is recomputed at full precision. The grid reported 1PTF_A predicted
-0.1075 and perturbed +0.1075 -- equal in magnitude to four decimals and opposite in sign. That is a reason
to inspect, not proof of a defect: it may be coincidence at four digits. Full-precision values settle it.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import load_experimental, load_model, align                       # noqa: E402
from forward_model_v3 import SoftShrakeRupley                                   # noqa: E402
from accessibility_v2 import AccessibilityV2, sidechain_centroid                # noqa: E402
from accessfold import compute_accessibility                                    # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
SEED, ENTRY, N_FD = "seed_123", "1PTF_A", 16


def conv_rel(st):
    return np.asarray(compute_accessibility(st, method="relative_sasa",
                                            probe_radius=1.4).values("relative"), dtype=float)


def true_loss(st, target, mask):
    y = conv_rel(st)
    return float(np.mean((y[mask] - target[mask]) ** 2))


def main():
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)
    row = meta[ENTRY]
    ex = load_experimental(ENTRY, row)
    out = {}
    for kind, base in (("predicted", POOLS), ("perturbed", POOLS_T)):
        cif = sorted((base / ENTRY / SEED).glob("*_sample_1_model.cif"))[0]
        out[kind] = load_model(ENTRY, kind, cif, row["sequence"])

    m = SoftShrakeRupley(n_points=256)
    with torch.no_grad():
        m.log_w.copy_(torch.tensor(np.log(0.05)))
    v2 = AccessibilityV2().double()
    v2.load_state_dict(torch.load(ROOT / "stage5/results/accessibility_v2.pt", map_location="cpu"))
    v2.eval()

    for kind, p in out.items():
        print(f"\n{'=' * 78}\n{ENTRY} / {kind}\n{'=' * 78}")
        mask = align(ex, p)
        target = ex.own
        rows = p.ca_rows()
        sub = [int(i) for i in rows[mask][:N_FD] if i >= 0]
        tm = torch.tensor(mask)
        tg = torch.tensor(target, dtype=torch.float64)

        # ---- (1) the MODEL's analytic gradient vs a directional finite difference of its own loss ----
        def model_loss(x):
            est = m.soft_sr(x, p.elem, p.res, p.n_res) / m.max_asa[p.aa]
            return ((est[tm] - tg[tm]) ** 2).mean()

        x0 = p.coords.clone().requires_grad_(True)
        g_model = torch.autograd.grad(model_loss(x0), x0)[0]
        rng = np.random.default_rng(7)
        d = torch.zeros_like(p.coords)
        dv = rng.normal(size=(len(sub), 3))
        dv /= np.linalg.norm(dv)
        d[sub] = torch.tensor(dv, dtype=torch.float64)
        analytic = float((g_model * d).sum())
        print(f"  (1) model gradient . direction  = {analytic:+.12e}")
        print(f"      {'h':>8} {'central difference':>24} {'rel. error':>14}")
        best = None
        for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            with torch.no_grad():
                fp_ = float(model_loss(p.coords + h * d))
                fm_ = float(model_loss(p.coords - h * d))
            fd = (fp_ - fm_) / (2 * h)
            rel = abs(fd - analytic) / max(abs(analytic), 1e-300)
            best = rel if best is None else min(best, rel)
            print(f"      {h:>8.0e} {fd:>+24.12e} {rel:>14.3e}")
        print(f"      --> best relative error {best:.3e}  "
              f"{'OK' if best < 1e-6 else 'SUSPECT: analytic gradient disagrees with its own loss'}")

        # ---- (2) the REFERENCE finite-difference gradient of the TRUE objective ----
        base_xyz = np.asarray(p.st.coords, dtype=float).copy()
        h_ref = 1e-3
        gref = np.zeros((len(sub), 3))
        for a, r_ in enumerate(sub):
            for c in range(3):
                vals = []
                for s in (+1.0, -1.0):
                    xx = base_xyz.copy(); xx[r_, c] += s * h_ref
                    p.st.coords[:] = xx
                    vals.append(true_loss(p.st, target, mask))
                gref[a, c] = (vals[0] - vals[1]) / (2 * h_ref)
        p.st.coords[:] = base_xyz
        pred_dir = float((gref * dv).sum())
        print(f"\n  (2) reference FD gradient . direction = {pred_dir:+.12e}")
        print(f"      {'h':>8} {'directional CD of true L':>26} {'vs assembled':>14}")
        for h in (1e-2, 1e-3, 1e-4):
            vals = []
            for s in (+1.0, -1.0):
                xx = base_xyz.copy()
                for a, r_ in enumerate(sub):
                    xx[r_] += s * h * dv[a]
                p.st.coords[:] = xx
                vals.append(true_loss(p.st, target, mask))
            p.st.coords[:] = base_xyz
            fd = (vals[0] - vals[1]) / (2 * h)
            print(f"      {h:>8.0e} {fd:>+26.12e} {abs(fd - pred_dir) / max(abs(pred_dir), 1e-300):>14.3e}")
        print("      (a per-coordinate gradient assembled from 1-D differences must reproduce a genuine")
        print("       directional difference; if it does not, the reference itself is unreliable)")

        # ---- (3) the cosines, at FULL precision ----
        gm = g_model.detach().numpy()[sub]
        ca = torch.tensor(np.asarray(p.st.coords)[rows.clip(0)], dtype=torch.float64)
        groups = [[] for _ in range(p.n_res)]
        for i, (nm, rr) in enumerate(zip(np.asarray(p.st.atom_names), np.asarray(p.st.residue_index))):
            if str(nm).strip() not in ("N", "CA", "C", "O"):
                groups[int(rr)].append(torch.tensor(np.asarray(p.st.coords)[i], dtype=torch.float64))
        cav = ca.clone().requires_grad_(True)
        lv2 = ((v2(cav, sidechain_centroid(groups, cav), p.aa)[tm] - tg[tm]) ** 2).mean()
        gv2_full = torch.autograd.grad(lv2, cav)[0].numpy()
        lut = {int(r_): a for a, r_ in enumerate(rows) if r_ >= 0}
        gv2 = np.stack([gv2_full[lut[i]] for i in sub])

        def cos(a, b):
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            return float("nan") if na == 0 or nb == 0 else float((a * b).sum() / (na * nb))

        print(f"\n  (3) cosines at full precision")
        print(f"      v3 . reference = {cos(gm, gref):+.15f}   |g_v3| = {np.linalg.norm(gm):.6e}")
        print(f"      v2 . reference = {cos(gv2, gref):+.15f}   |g_v2| = {np.linalg.norm(gv2):.6e}")
        print(f"      v3 . v2        = {cos(gm, gv2):+.15f}   |g_ref| = {np.linalg.norm(gref):.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
