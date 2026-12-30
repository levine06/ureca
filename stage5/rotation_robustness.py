"""Bounded rotation-robustness check of the FROZEN affine-calibrated V3.

SCOPE (binding): tests the DETACHED CARTESIAN sampler update with PER-RESIDUE RIGID TRANSLATION only.
Not composed-input guidance, not torsion/chi levers, not the `confidence` gate.

Criteria are pre-registered in stage5/ROTATION_ROBUSTNESS_PREREG.md and are NOT re-derived here.
Nothing is fitted. w, K and the affine coefficients are frozen inputs. `internal_eval` is CLOSED.

TWO DEFINITIONS THAT MATTER
1. Per-residue gradient = SUM of that residue's atom gradients. For a rigid translation of residue i by
   d_i, dL/dd_i = sum_{a in i} dL/dx_a. A C-alpha-only gradient would be a DIFFERENT heuristic (it is
   what the V2 lever uses, because V2 has no other atoms); it is not the derivative of this movement.
2. Each step's MAE change is measured against its OWN SAME-FRAME no-step baseline:
       dMAE_R = MAE(R.x + step_R) - MAE(R.x)
   The conventional reference scorer is itself finite-point and moves under rotation; differencing
   within a frame cancels that instead of charging it to V3. The reference-only variation is measured
   separately as delta_ref and reported in its own column.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import load_experimental, load_model, align                  # noqa: E402
from forward_model_v3 import SoftShrakeRupley, AA                         # noqa: E402
from accessfold import compute_accessibility                              # noqa: E402
from accessfold.accessibility.reference import get_reference              # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
SEED = "seed_123"

# ---- FROZEN (pre-registered; do not change) ----
W, K = 0.10, 256
A_AFF, B_AFF = 0.98688, -0.00677
PANEL = ["6SRL_A", "7EHF_A", "5BOI_A", "5JJO_A", "6YZE_A", "6F4C_A"]
X0_STEPS = (0.15, 0.40, 0.75)      # x0-space per-residue RMS, spanning lam/amp over the guided window
FREE_STEP = 0.10                   # secondary continuity measurement, free per-atom
N_ROT, ROT_SEED = 8, 20261229
REL_LIMIT, ABS_MULT = 0.25, 2.0    # C-B: disclosed engineering convention, not a derived bound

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
    return q


def main():
    splits = {r["entry"]: r for r in csv.DictReader(open(ROOT / "stage5/datasets/forward_model_splits.csv"))}
    for e in PANEL:
        assert splits[e]["role"] == "model_selection", f"{e} is {splits[e]['role']}, not model_selection"
    assert not any(splits[e]["role"] == "internal_eval" for e in PANEL), "internal_eval must stay CLOSED"
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    m = SoftShrakeRupley(n_points=K, max_asa=max_asa())
    with torch.no_grad():
        m.log_w.copy_(torch.tensor(float(np.log(W)), dtype=torch.float64))

    rng = np.random.default_rng(ROT_SEED)
    rots = [rand_rot(rng) for _ in range(N_ROT)]
    rows, failures = [], []

    for e in PANEL:
        ex = load_experimental(e, meta[e])
        cp = sorted((POOLS / e / SEED).glob("*_sample_1_model.cif"))
        ct = sorted((POOLS_T / e / SEED).glob("*_sample_1_model.cif"))
        structs = [("experimental", ex, ex.complete & np.isfinite(ex.own))]
        if cp:
            p = load_model(e, "predicted", cp[0], meta[e]["sequence"])
            structs.append(("predicted", p, align(ex, p)))
        if ct:
            p = load_model(e, "perturbed", ct[0], meta[e]["sequence"])
            structs.append(("perturbed", p, align(ex, p)))

        for kind, p, msk in structs:
            target = ex.own
            base = np.asarray(p.st.coords, dtype=float).copy()
            tm, tg = torch.tensor(msk), torch.tensor(target, dtype=torch.float64)
            res_np = p.res.numpy()

            def mae_at(coords_np):
                p.st.coords[:] = coords_np
                v = conv_rel(p.st)
                p.st.coords[:] = base
                return float(np.mean(np.abs(v[msk] - target[msk])))

            def res_grad(coords_t):
                """Per-residue gradient = SUM of the residue's atom gradients (true rigid-translation derivative)."""
                x = coords_t.clone().requires_grad_(True)
                est = m.soft_sr(x, p.elem, p.res, p.n_res) / m.max_asa[p.aa]
                y = A_AFF * est + B_AFF
                g_atom = torch.autograd.grad(((y[tm] - tg[tm]) ** 2).mean(), x)[0]
                gr = torch.zeros(p.n_res, 3, dtype=torch.float64)
                gr.index_add_(0, p.res, g_atom)              # <-- the SUM
                return g_atom.detach(), gr.detach(), y.detach()

            def rigid_step(coords_np, gr_np, s):
                """Translate each residue rigidly; normalise so per-residue RMS translation == s."""
                moving = np.any(gr_np != 0, axis=1)
                if not moving.any():
                    return None, "zero_residue_gradient"
                if not np.all(np.isfinite(gr_np)):
                    return None, "nonfinite_gradient"
                rms = float(np.sqrt((gr_np[moving] ** 2).sum(axis=1).mean()))
                if not np.isfinite(rms) or rms == 0:
                    return None, "degenerate_norm"
                d_res = -gr_np / rms * s
                return coords_np + d_res[res_np], None

            # ---- canonical frame ----
            g_at0, gr0, y0 = res_grad(p.coords)
            mae0 = mae_at(base)
            can = {}
            for s in X0_STEPS:
                mv, why = rigid_step(base, gr0.numpy(), s)
                if mv is None:
                    failures.append(dict(entry=e, kind=kind, frame="canonical", step=s, reason=why))
                    can[s] = float("nan")
                else:
                    can[s] = mae_at(mv) - mae0
            mvf, whyf = (base - g_at0.numpy() / max(float(np.sqrt((g_at0.numpy()[np.any(g_at0.numpy() != 0, axis=1)] ** 2).sum(axis=1).mean())), 1e-300) * FREE_STEP, None) \
                if np.any(g_at0.numpy() != 0) else (None, "zero_atom_gradient")
            can_free = mae_at(mvf) - mae0 if mvf is not None else float("nan")

            # ---- rotated frames ----
            per_rot = {s: [] for s in X0_STEPS}
            ref_only, val_var, free_rot = [], [], []
            for R in rots:
                Rt = torch.tensor(R, dtype=torch.float64)
                xr = base @ R.T
                mae0_R = mae_at(xr)                           # SAME-FRAME no-step baseline
                ref_only.append(abs(mae0_R - mae0))           # reference-scorer rotation noise ONLY
                g_atR, grR, yR = res_grad(p.coords @ Rt.T)
                val_var.append(float(np.abs((yR - y0).numpy()[msk]).mean()))
                for s in X0_STEPS:
                    mv, why = rigid_step(xr, grR.numpy(), s)
                    if mv is None:
                        failures.append(dict(entry=e, kind=kind, frame="rotated", step=s, reason=why))
                        per_rot[s].append(float("nan"))
                    else:
                        per_rot[s].append(mae_at(mv) - mae0_R)   # <-- same-frame difference
                ga = g_atR.numpy()
                if np.any(ga != 0):
                    rms_a = float(np.sqrt((ga[np.any(ga != 0, axis=1)] ** 2).sum(axis=1).mean()))
                    free_rot.append(mae_at(xr - ga / max(rms_a, 1e-300) * FREE_STEP) - mae0_R)
                else:
                    free_rot.append(float("nan"))

            d_ref = float(np.max(ref_only))
            for s in X0_STEPS:
                arr = np.array(per_rot[s], dtype=float)
                ok = np.isfinite(arr) & np.isfinite(can[s])
                absd = float(np.max(np.abs(arr[ok] - can[s]))) if ok.any() else float("nan")
                resolved = bool(np.isfinite(can[s]) and abs(can[s]) > d_ref)
                rel = absd / max(abs(can[s]), d_ref) if np.isfinite(absd) else float("nan")
                flips = int(np.sum((arr[ok] > 0) & (can[s] < 0))) if ok.any() else 0
                res_flips = flips if resolved else 0
                unres_flips = 0 if resolved else flips
                rows.append(dict(
                    entry=e, kind=kind, length=int(p.n_res), n_res_scored=int(msk.sum()),
                    movement="per_residue_rigid", step_x0=s,
                    dmae_canonical=can[s], dmae_rot_mean=float(np.nanmean(arr)),
                    dmae_rot_worst=float(arr[ok][np.argmax(np.abs(arr[ok] - can[s]))]) if ok.any() else float("nan"),
                    abs_spread=absd, rel_spread=rel, resolved=resolved,
                    delta_ref=d_ref, v3_value_rot_mean=float(np.mean(val_var)),
                    resolved_sign_flips=res_flips, unresolved_sign_flips=unres_flips,
                    n_valid_rot=int(ok.sum()), n_rot=N_ROT,
                    passes_CA=(res_flips == 0),
                    passes_CB=(rel <= REL_LIMIT) if resolved else (absd <= ABS_MULT * d_ref)))
            fa = np.array(free_rot, dtype=float); okf = np.isfinite(fa) & np.isfinite(can_free)
            rows.append(dict(entry=e, kind=kind, length=int(p.n_res), n_res_scored=int(msk.sum()),
                             movement="free_per_atom", step_x0=FREE_STEP,
                             dmae_canonical=can_free, dmae_rot_mean=float(np.nanmean(fa)),
                             dmae_rot_worst=float(fa[okf][np.argmax(np.abs(fa[okf] - can_free))]) if okf.any() else float("nan"),
                             abs_spread=float(np.max(np.abs(fa[okf] - can_free))) if okf.any() else float("nan"),
                             rel_spread=float("nan"), resolved=False, delta_ref=d_ref,
                             v3_value_rot_mean=float(np.mean(val_var)),
                             resolved_sign_flips=0, unresolved_sign_flips=0,
                             n_valid_rot=int(okf.sum()), n_rot=N_ROT, passes_CA=True, passes_CB=True))
            print(f"{e} {kind:<12} len {p.n_res:>4}  delta_ref {d_ref:.2e}  V3 val-rot {np.mean(val_var):.2e}  "
                  + "  ".join(f"{s:g}A: dC {can[s]:+.5f} spread {rows[-1-len(X0_STEPS)+i]['abs_spread']:.2e}"
                              for i, s in enumerate(X0_STEPS)))

    rd = ROOT / "stage5" / "results"
    with open(rd / "rotation_robustness.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader()
        for r in rows:
            wr.writerow(r)
    with open(rd / "rotation_robustness_failures.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["entry", "kind", "frame", "step", "reason"]); wr.writeheader()
        for r in failures:
            wr.writerow(r)
    json.dump({"w": W, "K": K, "affine": {"a": A_AFF, "b": B_AFF}, "panel": PANEL,
               "x0_steps": list(X0_STEPS), "free_step": FREE_STEP, "n_rot": N_ROT, "rot_seed": ROT_SEED,
               "rel_limit": REL_LIMIT, "abs_mult": ABS_MULT,
               "movement": "per_residue_rigid_translation", "gradient": "sum_of_atom_gradients",
               "scope": "detached Cartesian lever only; not composed-input, torsion or confidence",
               "internal_eval_used": False, "n_failures": len(failures)},
              open(rd / "rotation_robustness_manifest.json", "w"), indent=2)

    rig = [r for r in rows if r["movement"] == "per_residue_rigid"]
    print("\n" + "=" * 96)
    for s in X0_STEPS:
        sub = [r for r in rig if r["step_x0"] == s]
        worst = max(sub, key=lambda r: r["rel_spread"] if np.isfinite(r["rel_spread"]) else -1)
        nf = sum(r["resolved_sign_flips"] for r in sub)
        nu = sum(r["unresolved_sign_flips"] for r in sub)
        print(f"{s:g} A  C-A resolved flips {nf} (unresolved {nu})   "
              f"worst rel_spread {worst['rel_spread']:.3f} on {worst['entry']}/{worst['kind']}   "
              f"C-B {'PASS' if all(r['passes_CB'] for r in sub) else 'FAIL'}")
    print(f"\nC-A: {'PASS' if all(r['passes_CA'] for r in rig) else 'FAIL'}   "
          f"C-B: {'PASS' if all(r['passes_CB'] for r in rig) else 'FAIL'}   "
          f"step failures: {len(failures)}")
    print("delta_ref is REFERENCE-SCORER rotation noise, not a V3 property; V3's own value variation is "
          "reported beside it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
