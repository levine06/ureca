#!/usr/bin/env python
"""Stage 6: score the frozen gradient-through-denoiser pilot (`DENOISER_PILOT.md`).

Walks  <base>/<entry>/seed<S>/<arm>/structures/  for every (protein, seed, arm) the frozen spec declares and
writes one tidy row per run.  Nothing here chooses or filters: every attempted setting is scored, and RMSD is
reported within each protein -- never averaged across proteins (DENOISER_PILOT.md section 4).

Per run:
  * rmsd_native      -- C-alpha RMSD to the experimental chain (Kabsch), residues resolved in both.  PRIMARY.
  * rmsd_vs_unguided -- C-alpha RMSD to the matched `unguided` run of the SAME seed: how far guidance moved it.
  * L_access, L_access_v2  -- the guided objective (v1 backbone proxy, v2 side-chain-aware).
  * sasa_mae, sasa_rho     -- conventional Shrake-Rupley relative SASA of the model vs the Stage 3 reference,
                              i.e. agreement measured OUTSIDE the differentiable surrogate that was guided on.
  * geometry         -- adjacent C-alpha, peptide C-N, outliers, clashes, radius of gyration.
  * delivered_rms, n_capped  -- parsed from run.out: the correction actually applied, not the one requested.

    python stage6/scripts/pilot_score.py --base /home/mlee116/stage6-runs/pilot --out <csv>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage6" / "scripts"))
sys.path.insert(0, str(ROOT / "stage5"))
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))

from guide_diffusion import find_entry, geometry                              # noqa: E402
from compare_runs import native_ca, model_ca, kabsch_rmsd, load_v2            # noqa: E402
from differentiable_accessibility import accessibility                        # noqa: E402
from accessibility_v2 import AccessibilityV2, residue_types                   # noqa: E402
from fit_accessibility_v2 import predicted as all_atoms                       # noqa: E402
from accessfold import compute_accessibility                                  # noqa: E402
from accessfold.structures.predicted import load_predicted_chain              # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
ARM_RE = re.compile(r"^(unguided|composed|shuffled|detached)([0-9.]*)$")


def delivered(run_dir):
    """Correction actually applied, parsed from run.out.  Returns (rms, n_capped) or (nan, nan)."""
    out = run_dir / "run.out"
    if not out.exists():
        return float("nan"), float("nan")
    txt = out.read_text(errors="replace")
    m = re.search(r"requested input RMS [0-9.]+ A\s+actual ([0-9.]+) A \(atoms capped: (\d+) total\)", txt)
    if m:
        return float(m.group(1)), int(m.group(2))
    m = re.search(r"lambda = ([0-9.]+) A", txt)       # detached arm: per-residue sample RMS target
    return (float(m.group(1)) if m else float("nan")), float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="/home/mlee116/stage6-runs/pilot")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    base = Path(a.base)

    v2 = load_v2()
    rows, coords = [], {}        # coords: (entry, arm, strength) -> {seed: (CA, mask)} for the diversity pass
    for ent_dir in sorted(d for d in base.iterdir() if d.is_dir()):
        entry = ent_dir.name
        row, truth = find_entry(entry)
        d = np.load(truth, allow_pickle=True)
        rel = d["rel_1.4"].astype(float)
        ref = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float64)
        lmask = torch.tensor(d["mask"].astype(bool) & ~np.isnan(rel))
        cmask = torch.tensor(d["resolved"].astype(bool))
        n_res = len(rel)
        aa = residue_types(row.sequence)

        cif = next(q for q in (CIF_CACHE / f"{row.pdb_id}.cif.gz", CIF_CACHE / f"{row.pdb_id}.cif") if q.exists())
        nat, nat_ok = native_ca(cif, row.label_chain_id, n_res)

        for seed_dir in sorted(ent_dir.glob("seed*")):
            seed = int(seed_dir.name[4:])
            # the matched control for this seed, scored first so every other arm can be compared to it
            arms = sorted(seed_dir.iterdir(), key=lambda q: (q.name != "unguided", q.name))
            ctrl_ca = None
            for arm_dir in arms:
                if not arm_dir.is_dir():
                    continue
                m = ARM_RE.match(arm_dir.name)
                if not m:
                    continue
                arm, strength = m.group(1), float(m.group(2) or 0.0)
                cifs = sorted(arm_dir.rglob("*_model.cif"))
                if not cifs:
                    rows.append(dict(entry=entry, seed=seed, arm=arm, strength=strength, status="NO_STRUCTURE"))
                    continue
                mdl = cifs[0]
                xyz, ok = model_ca(mdl, n_res)
                both = ok & cmask.numpy()

                g = geometry(torch.tensor(np.nan_to_num(xyz["CA"])), torch.tensor(both),
                             bb_c=torch.tensor(np.nan_to_num(xyz["C"])), bb_n=torch.tensor(np.nan_to_num(xyz["N"])))

                ca = torch.tensor(np.nan_to_num(xyz["CA"])[cmask.numpy()], dtype=torch.float64)
                est = accessibility(ca)
                idx = torch.cumsum(cmask.long(), 0) - 1
                sel = lmask & cmask
                l1 = float(((est[idx[sel]] - ref[sel]) ** 2).mean())

                l2 = float("nan")
                if v2 is not None:
                    ca_np, sc_np = all_atoms(mdl, n_res)
                    e2 = v2(torch.tensor(np.nan_to_num(ca_np), dtype=torch.float64)[cmask],
                            torch.tensor(np.nan_to_num(sc_np), dtype=torch.float64)[cmask], aa[cmask])
                    o2 = torch.zeros(n_res, dtype=e2.dtype).masked_scatter(cmask, e2)
                    l2 = float(((o2[sel] - ref.to(e2.dtype)[sel]) ** 2).mean())

                # conventional SASA, outside the differentiable surrogate
                st, _, _ = load_predicted_chain(mdl, "A", row.sequence)
                y = compute_accessibility(st, method="relative_sasa", probe_radius=1.4).values("relative")
                sm = sel.numpy() & np.isfinite(y) & np.isfinite(rel)
                sasa_mae = float(np.mean(np.abs(y[sm] - rel[sm])))
                sasa_rho = float(pd.Series(y[sm]).corr(pd.Series(rel[sm]), method="spearman"))

                r = dict(entry=entry, seed=seed, arm=arm, strength=strength, status="OK",
                         n_ca=int(both.sum()), L_access=l1, L_access_v2=l2,
                         sasa_mae=sasa_mae, sasa_rho=sasa_rho, **g)
                mm = both & nat_ok
                r["rmsd_native"] = kabsch_rmsd(xyz["CA"][mm], nat["CA"][mm])
                r["n_native_ca"] = int(mm.sum())
                if arm == "unguided":
                    ctrl_ca = (xyz, ok)
                    r["rmsd_vs_unguided"] = 0.0
                elif ctrl_ca is not None:
                    mc = both & ctrl_ca[1] & cmask.numpy()
                    r["rmsd_vs_unguided"] = kabsch_rmsd(xyz["CA"][mc], ctrl_ca[0]["CA"][mc])
                r["delivered_rms"], r["n_capped"] = delivered(arm_dir)
                coords.setdefault((entry, arm, strength), {})[seed] = (xyz["CA"], both)
                rows.append(r)
                print(f"  {entry} seed{seed} {arm_dir.name:<14} rmsd {r['rmsd_native']:.3f}", flush=True)

    # diversity: mean pairwise C-alpha RMSD across the three seeds, within one protein and one setting
    div = []
    for (entry, arm, strength), bys in sorted(coords.items()):
        ss = sorted(bys)
        pw = []
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                (x1, m1), (x2, m2) = bys[ss[i]], bys[ss[j]]
                m = m1 & m2
                pw.append(kabsch_rmsd(x1[m], x2[m]))
        div.append(dict(entry=entry, arm=arm, strength=strength, n_seeds=len(ss),
                        diversity_mean=float(np.mean(pw)) if pw else float("nan"),
                        diversity_max=float(np.max(pw)) if pw else float("nan")))
    pd.DataFrame(div).to_csv(str(a.out).replace(".csv", "_diversity.csv"), index=False)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}  ({len(df)} runs)")


if __name__ == "__main__":
    main()
