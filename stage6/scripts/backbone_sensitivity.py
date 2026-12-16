#!/usr/bin/env python
"""Half B of the coupling question: how much does accessibility change when ONLY the backbone moves?

sensitivity_observational.py showed that accessibility error ranks a protein's own candidates against each other at
Spearman ~+0.19, and that a perfect accessibility selector would capture about half the available oracle gain. That
measurement cannot say where the coupling comes from, because candidates differ in backbone and side chains at once.
If the coupling is carried entirely by side-chain differences, then a backbone-moving lever has nothing to follow and
the chi lever, which cannot move Calpha at any dose, is the only one that could ever have worked.

This isolates the backbone. Each experimental structure's phi/psi torsions are perturbed by a controlled amount and the
structure is rebuilt; accessibility is then recomputed by the Stage 3 scorer. Rotating phi/psi carries each side chain
rigidly, so every chi angle and every bond length and angle is preserved exactly -- the only thing that changes is
where the backbone puts the side chains. The resulting curve is d(accessibility error) / d(Calpha RMSD) with the
side-chain contribution held out by construction.

Perturbation. Torsion noise is drawn once per replicate as a unit vector over all phi/psi angles, then scaled by
bisection until the rebuilt structure sits at the requested Calpha RMSD from the original (after Kabsch
superposition, so rigid-body drift is not counted). Scaling a fixed direction rather than redrawing keeps the
replicate's character constant across magnitudes, which makes the curve a dose-response rather than a scatter.

Realism caveat, which belongs in any reading of the result: uniform phi/psi noise perturbs helices and sheets as
readily as loops, whereas a structure predictor's errors concentrate in loops and in the relative placement of
well-formed secondary structure. The curve is therefore a lower bound on how informative accessibility is about
REALISTIC backbone error -- random noise exposes and buries residues less systematically than a real misprediction
does. The observed candidate pools are reported alongside as the realistic anchor.

    python stage6/scripts/backbone_sensitivity.py --out stage6/results/sensitivity_backbone

Writes per_perturbation.csv, per_protein_slope.csv, summary.csv and summary.json, and prints the curve.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold import compute_accessibility                                  # noqa: E402
from accessfold.controls import bootstrap_mean                                # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif                 # noqa: E402

BACKBONE_N, BACKBONE_CA, BACKBONE_C = "N", "CA", "C"
PSI_EXTRA = ("O", "OXT")          # carried by psi_i along with every later residue
TARGETS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def rodrigues(x, origin, axis, angle):
    """Rotate points `x` about the line (origin, axis) by `angle` radians."""
    u = axis / np.linalg.norm(axis)
    v = x - origin
    c, s = np.cos(angle), np.sin(angle)
    return origin + v * c + np.cross(u, v) * s + u * (v @ u)[:, None] * (1.0 - c)


def torsion_masks(st):
    """[(kind, residue, axis_a_atom, axis_b_atom, moved_mask)] for every phi and psi in the chain.

    phi_i rotates about N_i -> CA_i and moves every atom of residue i except N, plus all later residues.
    psi_i rotates about CA_i -> C_i and moves O/OXT of residue i, plus all later residues. The side chain of i hangs
    off CA, before the psi axis, so psi_i does not move it -- which is what keeps chi angles untouched.
    """
    names, ridx = st.atom_names, st.residue_index
    idx_of = {}
    for j, (r, nm) in enumerate(zip(ridx.tolist(), names.tolist())):
        idx_of[(int(r), nm)] = j
    out = []
    for i in sorted(set(ridx.tolist())):
        n, ca, c = idx_of.get((i, BACKBONE_N)), idx_of.get((i, BACKBONE_CA)), idx_of.get((i, BACKBONE_C))
        later = ridx > i
        if n is not None and ca is not None:
            m = later | ((ridx == i) & (names != BACKBONE_N))
            if m.any():
                out.append(("phi", i, n, ca, m))
        if ca is not None and c is not None:
            m = later | ((ridx == i) & np.isin(names, PSI_EXTRA))
            if m.any():
                out.append(("psi", i, ca, c, m))
    return out


def apply_torsions(coords, torsions, angles):
    """Rotate sequentially from the N-terminus, recomputing each axis from the current coordinates."""
    x = coords.copy()
    for (_, _, a, b, mask), ang in zip(torsions, angles):
        if ang == 0.0:
            continue
        axis = x[b] - x[a]
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            continue
        x[mask] = rodrigues(x[mask], x[a], axis / norm, ang)
    return x


def kabsch_rmsd(mob, ref):
    cm, cr = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - cm).T @ (ref - cr))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return float(np.sqrt((((mob - cm) @ rot.T + cr - ref) ** 2).sum(1).mean()))


def scale_to_rmsd(st, torsions, direction, ca_idx, target, iters=12, tol=0.02):
    """Scale a fixed torsion direction until the rebuilt structure sits at `target` Calpha RMSD."""
    lo, hi, best = 0.0, None, None
    s = target / 30.0                                     # degrees per Angstrom, a deliberately rough starting guess
    for _ in range(iters):
        x = apply_torsions(st.coords, torsions, np.radians(direction * s))
        r = kabsch_rmsd(x[ca_idx], st.coords[ca_idx])
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (x, r, s)
        if abs(r - target) <= tol * target:
            break
        if r < target:
            lo = s
            s = s * 2.0 if hi is None else 0.5 * (s + hi)
        else:
            hi = s
            s = 0.5 * (lo + s)
    return best


def accessibility(st, coords, probe):
    res = compute_accessibility(st.with_coords(coords), method="relative_sasa", probe_radius=probe)
    return res.values("relative"), res.values("sidechain_relative")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=ROOT / "stage1" / "datasets" / "validation.csv")
    ap.add_argument("--cif-cache", type=Path, default=Path("/home/mlee116/accessibility-run/accessfold/cif_cache"))
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/pools"),
                    help="scored pools, used only for the realistic anchor; omit with --no-anchor")
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--probe", type=float, default=1.4)
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--targets", type=float, nargs="+", default=list(TARGETS))
    ap.add_argument("--entries", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r for r in csv.DictReader(open(a.csv))}
    entries = a.entries or sorted(meta)
    rows = []
    for entry in entries:
        m = meta.get(entry)
        if m is None:
            print(f"  skip {entry}: not in {a.csv.name}")
            continue
        path = next((p for p in (a.cif_cache / f"{m['pdb_id']}.cif.gz", a.cif_cache / f"{m['pdb_id']}.cif")
                     if p.exists()), None)
        if path is None:
            print(f"  skip {entry}: no mmCIF in {a.cif_cache}")
            continue
        try:
            st, _, _ = load_chain_from_mmcif(path, m["label_chain_id"], m["sequence"])
        except Exception as exc:                                   # noqa: BLE001 - report and carry on
            print(f"  skip {entry}: {type(exc).__name__}: {exc}")
            continue

        ca_idx = np.flatnonzero(st.atom_names == BACKBONE_CA)
        torsions = torsion_masks(st)
        if len(ca_idx) < 10 or not torsions:
            print(f"  skip {entry}: {len(ca_idx)} CA atoms, {len(torsions)} torsions")
            continue
        rel0, sc0 = accessibility(st, st.coords, a.probe)
        ok = np.isfinite(rel0)
        oksc = np.isfinite(sc0)
        print(f"  {entry}: {len(ca_idx)} residues, {len(torsions)} phi/psi, {int(ok.sum())} scored")

        for rep in range(a.replicates):
            rng = np.random.default_rng(1000 + rep)
            direction = rng.normal(size=len(torsions))
            direction /= np.linalg.norm(direction) / np.sqrt(len(torsions))    # unit RMS per angle
            for target in a.targets:
                got = scale_to_rmsd(st, torsions, direction, ca_idx, target)
                if got is None:
                    continue
                x, achieved, scale = got
                rel, sc = accessibility(st, x, a.probe)
                rows.append(dict(
                    entry=entry, replicate=rep, target_rmsd=target, rmsd_ca=achieved,
                    rms_angle_deg=float(np.sqrt(np.mean((direction * scale) ** 2))),
                    n_residues=int(ok.sum()),
                    rel_mae=float(np.nanmean(np.abs(rel[ok] - rel0[ok]))),
                    sc_rel_mae=float(np.nanmean(np.abs(sc[oksc] - sc0[oksc]))) if oksc.any() else float("nan"),
                ))

    if not rows:
        sys.exit("no proteins could be perturbed")
    df = pd.DataFrame(rows)

    # Per-protein slope of accessibility error against Calpha RMSD, through the origin: at zero perturbation the
    # error is exactly zero by construction, so an intercept would only absorb curvature.
    slopes = []
    for entry, g in df.groupby("entry"):
        row = {"entry": entry}
        for col in ("rel_mae", "sc_rel_mae"):
            v = g[col].values
            r = g.rmsd_ca.values
            good = np.isfinite(v) & np.isfinite(r) & (r > 0)
            if good.sum() >= 3:
                row[f"slope__{col}"] = float((r[good] @ v[good]) / (r[good] @ r[good]))
                row[f"at1A__{col}"] = float(np.interp(1.0, g.rmsd_ca.values, g[col].values))
        slopes.append(row)
    sl = pd.DataFrame(slopes)

    print(f"\n== accessibility error induced by backbone-only perturbation ({len(df)} perturbations, "
          f"{df.entry.nunique()} proteins)")
    print(f"   {'target RMSD':<14}{'achieved':>10}{'RMS angle':>12}{'rel SASA MAE':>16}{'side-chain MAE':>16}")
    for target, g in df.groupby("target_rmsd"):
        print(f"   {target:<14.2f}{g.rmsd_ca.mean():>10.3f}{g.rms_angle_deg.mean():>11.2f}deg"
              f"{g.rel_mae.mean():>16.5f}{g.sc_rel_mae.mean():>16.5f}")

    summary = []
    for col in ("rel_mae", "sc_rel_mae"):
        c = f"slope__{col}"
        if c not in sl:
            continue
        v = sl[c].dropna().values
        m, lo, hi = bootstrap_mean(v, a.n_boot, np.random.default_rng(1))
        summary.append(dict(quantity=f"d({col}) / d(rmsd_ca), per Angstrom", mean=m, mean_lo=lo, mean_hi=hi,
                            median=float(np.median(v)), n_proteins=len(v)))
        print(f"\n   slope d({col})/d(RMSD) = {m:+.5f} per A  [{lo:+.5f}, {hi:+.5f}]  over {len(v)} proteins")

    # Realistic anchor: what accessibility error do the real candidates show, at the RMSD they actually sit at?
    if not a.no_anchor:
        try:
            pool = pd.read_csv(a.pools / "control" / "scores" / "candidate_scores.csv")
            per = pool.groupby("entry").agg(rmsd=("rmsd_ca", "mean"), mae=("ac_rel_mae_1.4", "mean"))
            pred = {}
            for entry, g in df.groupby("entry"):
                if entry in per.index:
                    pred[entry] = float(np.interp(per.loc[entry, "rmsd"], g.rmsd_ca.values, g.rel_mae.values))
            if pred:
                obs = np.array([per.loc[e, "mae"] for e in pred])
                prd = np.array([pred[e] for e in pred])
                print(f"\n== realistic anchor ({len(pred)} proteins)")
                print(f"   mean Calpha RMSD of real candidates           {per.loc[list(pred)].rmsd.mean():.3f} A")
                print(f"   their mean relative-SASA error vs experiment  {obs.mean():.5f}")
                print(f"   error this curve predicts at that RMSD        {prd.mean():.5f}")
                print(f"   ratio observed / predicted                    {obs.mean() / max(prd.mean(), 1e-12):.3f}")
                summary.append(dict(quantity="observed candidate rel_mae / curve prediction at the same RMSD",
                                    mean=float(obs.mean() / max(prd.mean(), 1e-12)), mean_lo=None, mean_hi=None,
                                    median=None, n_proteins=len(pred)))
        except FileNotFoundError:
            print("\n  (no scored pool found; skipping the realistic anchor)")

    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "per_perturbation.csv", index=False)
    sl.to_csv(a.out / "per_protein_slope.csv", index=False)
    pd.DataFrame(summary).to_csv(a.out / "summary.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(dict(probe=a.probe, replicates=a.replicates,
                                                        targets=list(a.targets), summary=summary), indent=1))
    print(f"\nphi/psi rotation carries side chains rigidly, so every chi angle is unchanged and the error above is\n"
          f"attributable to backbone motion alone. Wrote {a.out}")


if __name__ == "__main__":
    main()
