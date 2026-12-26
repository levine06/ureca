#!/usr/bin/env python
"""Does descending the accessibility objective in phi/psi space move a real structure closer to the experiment?

Stage 6 spent a campaign discovering, after the fact, that its lever applied about one degree of rotation and could
not reach the backbone at all. This asks the equivalent question BEFORE any sampler is involved, on structures that
already exist, so a negative costs hours rather than GPU-days.

The test is deliberately easier than guidance. Guidance must improve a partially-denoised structure at every step of a
trajectory while the network pulls in its own direction. Here the structure is final, nothing competes with the step,
and the gradient is exact.

CORRECTION (2026-12-25). This docstring previously concluded that if the objective cannot improve a finished candidate
under those conditions, "no schedule, dose or window can make it work inside the sampler". That does not follow. The
probe takes ONE step; the campaign applied displacement over 40 guided sampler steps, recomputing the gradient each
time. A single step is an upper bound on single-step guidance only, not on repeated small steps that re-aim after each
move. See iterated_descent.py, which tests that case directly. What this probe does bound is the forward model: a null
here cannot be blamed on V2, because there is no forward model in the oracle arm at all.

ORACLE arm. The objective is the mean squared error between the candidate's real SASA and the reference accessibility
computed from the experimental structure -- the same a_ref the project uses throughout, with no forward model in the
way. Its phi/psi gradient is taken by central finite differences, because real SASA is only piecewise differentiable.
A null result here is decisive for the whole approach: it would mean the objective does not point towards better
backbones, and no improvement to the forward model could rescue it.

RANDOM arm. The same displacement magnitude along a random phi/psi direction. This is the control that makes the
oracle arm interpretable. Moving a structure at all changes its RMSD, and over a population those changes are not
symmetric -- a structure near its own optimum gets worse under almost any perturbation. Without this arm an
improvement of zero could be mistaken for a failure, and a small degradation for a specific one.

Both arms are reported against displacement, in Angstroms of Ca motion, so the result is a dose-response rather than a
single point. Negative delta RMSD means the step moved the structure closer to the experimental structure.

    python stage6/scripts/gradient_probe.py --entries 1JN3_A --out stage6/results/gradient_probe

Accessibility is computed here by compute_accessibility directly, not through the Stage 3 scorer's environment-aware
path, so absolute values differ slightly from the ac_rel_mae_1.4 column. The gradient and every evaluation use the one
function, so the comparison is self-consistent; only cross-reference to the score tables needs that caveat.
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
from backbone_sensitivity import apply_torsions, kabsch_rmsd, torsion_masks   # noqa: E402

TRUTH_DIR = ROOT / "stage3" / "truth_accessibility" / "results"
V2_PARAMS = Path("/home/mlee116/stage5-runs/v2/accessibility_v2.pt")
STEPS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
FD_DEG = 0.5          # central finite-difference half-step, degrees


def v2_inputs(st, sequence):
    """(ca_idx, sc_w, aa) for AccessibilityV2, built the way guide_diffusion.py builds them.

    V2 is a function of C-alpha positions and side-chain centroids only, so the centroid is kept as a linear map on
    the atom array and the whole thing stays differentiable in the coordinates. A residue with no side chain (GLY, or
    one whose side chain is absent) falls back to its own C-alpha, as the Stage 5 fit does.
    """
    import torch
    from torsion_lever import atom_depth
    from accessibility_v2 import residue_types

    names, ridx = st.atom_names, st.residue_index
    n_tok, n_atom = len(st.residue_names), len(names)
    ca_idx = torch.full((n_tok,), -1, dtype=torch.long)
    for j, (r, nm) in enumerate(zip(ridx.tolist(), names.tolist())):
        if nm == "CA":
            ca_idx[int(r)] = j
    w = torch.zeros(n_tok, n_atom, dtype=torch.float64)
    for j, (r, nm) in enumerate(zip(ridx.tolist(), names.tolist())):
        if atom_depth(nm) > 0:
            w[int(r), j] = 1.0
    missing = (w.sum(-1) == 0).nonzero().flatten()
    for r in missing.tolist():
        if ca_idx[r] >= 0:
            w[r, int(ca_idx[r])] = 1.0
    return ca_idx, w / w.sum(-1, keepdim=True).clamp_min(1.0), residue_types(sequence)


def v2_torsion_gradient(model, st, coords, torsions, ca_idx, sc_w, aa, ref, mask):
    """dL_v2/dtheta for every phi/psi: autograd in Cartesian, then projected onto each rotation axis.

    The projection is the torque identity the lever itself uses -- dx_i/dtheta_k = u_k x (x_i - p_k) -- so this is the
    same quantity guidance would act on, not an approximation of it.
    """
    import torch

    x = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
    ok = torch.tensor(mask)
    est = model(x[ca_idx][ok], (sc_w @ x)[ok], aa[ok])
    loss = ((est - torch.tensor(ref, dtype=torch.float64)[ok]) ** 2).mean()
    (g,) = torch.autograd.grad(loss, x)
    g, xd = g.detach().numpy(), coords
    out = np.zeros(len(torsions))
    for k, (_, _, ia, ib, m) in enumerate(torsions):
        axis = xd[ib] - xd[ia]
        n = np.linalg.norm(axis)
        if n < 1e-8:
            continue
        u = axis / n
        lever = np.cross(u, xd[m] - xd[ia])
        out[k] = float((lever * g[m]).sum())
    return float(loss.detach()), out


def rel_profile(st, coords, probe):
    res = compute_accessibility(st.with_coords(coords), method="relative_sasa", probe_radius=probe)
    return res.values("relative")


def loss_of(st, coords, probe, ref, mask):
    """Mean squared error against the experimental structure's accessibility, over residues both define."""
    y = rel_profile(st, coords, probe)
    m = mask & np.isfinite(y)
    return float(np.mean((y[m] - ref[m]) ** 2)) if m.any() else float("nan")


def fd_gradient(st, coords, torsions, probe, ref, mask):
    """dL/dtheta for every phi/psi, by central differences. Real SASA is not analytically differentiable."""
    g = np.zeros(len(torsions))
    d = np.radians(FD_DEG)
    for k in range(len(torsions)):
        step = np.zeros(len(torsions))
        step[k] = d
        lp = loss_of(st, apply_torsions(coords, torsions, step), probe, ref, mask)
        step[k] = -d
        lm = loss_of(st, apply_torsions(coords, torsions, step), probe, ref, mask)
        if np.isfinite(lp) and np.isfinite(lm):
            g[k] = (lp - lm) / (2.0 * d)
    return g


def scale_to_displacement(coords, torsions, direction, ca_idx, target, iters=10, tol=0.03):
    """Scale a torsion direction until the rebuilt structure has moved `target` Angstroms of Ca RMSD."""
    lo, hi, best, s = 0.0, None, None, max(target / 30.0, 1e-6)
    for _ in range(iters):
        x = apply_torsions(coords, torsions, direction * s)
        r = kabsch_rmsd(x[ca_idx], coords[ca_idx])
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (x, r, s)
        if abs(r - target) <= tol * target:
            break
        if r < target:
            lo, s = s, (s * 2.0 if hi is None else 0.5 * (s + hi))
        else:
            hi, s = s, 0.5 * (lo + s)
    return best


def ca_rmsd_to_truth(cand_coords, st_cand, truth_ca, truth_has):
    """Ca RMSD over residues resolved in both, after Kabsch superposition."""
    idx = np.full(len(truth_has), -1, dtype=int)
    for j, (r, nm) in enumerate(zip(st_cand.residue_index.tolist(), st_cand.atom_names.tolist())):
        if nm == "CA":
            idx[r] = j
    both = truth_has & (idx >= 0)
    if both.sum() < 10:
        return float("nan"), both
    return kabsch_rmsd(cand_coords[idx[both]], truth_ca[both]), both


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=ROOT / "stage1" / "datasets" / "validation.csv")
    ap.add_argument("--cif-cache", type=Path, default=Path("/home/mlee116/accessibility-run/accessfold/cif_cache"))
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/pools"))
    ap.add_argument("--arm", default="control")
    ap.add_argument("--entries", nargs="*", default=None)
    ap.add_argument("--candidates", type=int, default=3, help="candidates per protein")
    ap.add_argument("--probe", type=float, default=1.4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--v2-params", type=Path, default=V2_PARAMS)
    ap.add_argument("--truth-dir", type=Path, default=TRUTH_DIR,
                    help="directory of per-entry truth-accessibility .npz files; the Stage 1 split results by default")
    ap.add_argument("--no-v2", action="store_true", help="oracle and random arms only")
    a = ap.parse_args()

    v2_model = None
    if not a.no_v2 and a.v2_params.exists():
        import torch
        from accessibility_v2 import AccessibilityV2
        v2_model = AccessibilityV2().double()
        v2_model.load_state_dict({k: v.double() for k, v in torch.load(a.v2_params).items()})
        v2_model.eval()
        for q in v2_model.parameters():
            q.requires_grad_(False)
        print(f"V2 arm enabled from {a.v2_params}")
    elif not a.no_v2:
        print(f"WARNING: {a.v2_params} not found; running oracle and random arms only")

    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r for r in csv.DictReader(open(a.csv))}
    entries = a.entries or sorted(p.name for p in (a.pools / a.arm / "predictions").iterdir() if p.is_dir())
    rows = []

    for entry in entries:
        m = meta.get(entry)
        tpath = a.truth_dir / f"{entry}.npz"
        if m is None or not tpath.exists():
            print(f"  skip {entry}: no metadata or truth file")
            continue
        cif = next((p for p in (a.cif_cache / f"{m['pdb_id']}.cif.gz", a.cif_cache / f"{m['pdb_id']}.cif")
                    if p.exists()), None)
        if cif is None:
            print(f"  skip {entry}: no experimental mmCIF")
            continue
        truth = np.load(tpath, allow_pickle=True)
        ref, tmask = truth["rel_1.4"], truth["mask"]
        # V2 was calibrated against the clipped reference over resolved residues; match guide_diffusion.py exactly,
        # so this measures the gradient guidance would really have followed.
        v2_ref = np.clip(np.nan_to_num(ref), 0.0, 1.0)
        v2_mask_full = tmask.astype(bool) & ~np.isnan(ref) & truth["resolved"].astype(bool)
        tst, _, _ = load_chain_from_mmcif(cif, m["label_chain_id"], m["sequence"])
        t_idx = np.full(len(ref), -1, dtype=int)
        for j, (r, nm) in enumerate(zip(tst.residue_index.tolist(), tst.atom_names.tolist())):
            if nm == "CA":
                t_idx[r] = j
        truth_has = t_idx >= 0
        truth_ca = np.full((len(ref), 3), np.nan)
        truth_ca[truth_has] = tst.coords[t_idx[truth_has]]

        cands = sorted((a.pools / a.arm / "predictions" / entry).rglob("*_model.cif"))[: a.candidates]
        for cif_c in cands:
            t0 = time.time()
            try:
                st, _, _ = load_predicted_chain(cif_c, "A", m["sequence"])
            except Exception as exc:                                   # noqa: BLE001
                print(f"  skip {entry}/{cif_c.name}: {type(exc).__name__}: {exc}")
                continue
            x0 = st.coords
            ca_idx = np.flatnonzero(st.atom_names == "CA")
            torsions = torsion_masks(st)
            if not torsions or len(ca_idx) < 10:
                continue
            y0 = rel_profile(st, x0, a.probe)
            mask = tmask & np.isfinite(ref) & np.isfinite(y0)
            if mask.sum() < 10:
                print(f"  skip {entry}/{cif_c.name}: {int(mask.sum())} scorable residues")
                continue
            l0 = loss_of(st, x0, a.probe, ref, mask)
            r0, _ = ca_rmsd_to_truth(x0, st, truth_ca, truth_has)

            ca_idx = sc_w = aa = v2_mask = None
            if v2_model is not None:
                ca_idx, sc_w, aa = v2_inputs(st, m["sequence"])
                v2_mask = v2_mask_full & (ca_idx.numpy() >= 0)

            g = fd_gradient(st, x0, torsions, a.probe, ref, mask)
            gn = np.linalg.norm(g)
            if gn < 1e-12:
                print(f"  {entry}/{cif_c.name}: zero gradient, skipping")
                continue
            seed = int.from_bytes(cif_c.name.encode(), "little") % 2**32
            directions = {"oracle": -g / gn,
                          "random": (lambda v: v / np.linalg.norm(v))(
                              np.random.default_rng(seed).normal(size=len(torsions)))}
            cos_v2 = float("nan")
            if v2_model is not None:
                _, gv = v2_torsion_gradient(v2_model, st, x0, torsions, ca_idx, sc_w, aa, v2_ref, v2_mask)
                gvn = np.linalg.norm(gv)
                if gvn > 1e-12:
                    directions["v2"] = -gv / gvn
                    # The single most informative number here: does the forward model point where the truth points?
                    cos_v2 = float(np.dot(-gv / gvn, -g / gn))

            for name, d in directions.items():
                for target in STEPS:
                    got = scale_to_displacement(x0, torsions, d, ca_idx, target)
                    if got is None:
                        continue
                    x, moved, _ = got
                    r1, _ = ca_rmsd_to_truth(x, st, truth_ca, truth_has)
                    rows.append(dict(entry=entry, candidate=cif_c.name, direction=name, target=target,
                                     displacement=moved, rmsd0=r0, rmsd1=r1, d_rmsd=r1 - r0,
                                     loss0=l0, loss1=loss_of(st, x, a.probe, ref, mask),
                                     cos_v2_oracle=cos_v2,
                                     n_torsions=len(torsions), n_scored=int(mask.sum())))
            print(f"  {entry}/{cif_c.name}: {len(torsions)} torsions, rmsd0 {r0:.3f} A, "
                  f"loss0 {l0:.6f}, {time.time() - t0:.0f}s")

    if not rows:
        sys.exit("no candidates could be probed")
    a.out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    tag = (a.entries[0] if a.entries and len(a.entries) == 1 else "all")
    with open(a.out / f"probe_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (a.out / f"probe_{tag}.json").write_text(json.dumps(dict(arm=a.arm, probe=a.probe, steps=list(STEPS),
                                                             fd_deg=FD_DEG, n_rows=len(rows)), indent=1))

    cs = [r["cos_v2_oracle"] for r in rows if np.isfinite(r.get("cos_v2_oracle", np.nan))]
    if cs:
        print(f"\ncosine(V2 direction, oracle direction) over {len(set((r['entry'], r['candidate']) for r in rows))} "
              f"candidates: mean {np.mean(cs):+.4f}")
    print(f"\n{'direction':<10}{'target':>8}{'moved':>9}{'mean d RMSD':>14}{'better/worse':>14}")
    for name in ("oracle", "v2", "random"):
        for target in STEPS:
            sel = [r for r in rows if r["direction"] == name and r["target"] == target
                   and np.isfinite(r["d_rmsd"])]
            if not sel:
                continue
            v = np.array([r["d_rmsd"] for r in sel])
            print(f"{name:<10}{target:>8.2f}{np.mean([r['displacement'] for r in sel]):>9.3f}"
                  f"{v.mean():>+14.4f}{f'{int((v < 0).sum())}/{int((v > 0).sum())}':>14}")
    print(f"\nNegative = the step moved the structure CLOSER to the experimental structure.\n"
          f"The oracle arm must beat the random arm; on its own it says nothing. Wrote {a.out}")


if __name__ == "__main__":
    main()
