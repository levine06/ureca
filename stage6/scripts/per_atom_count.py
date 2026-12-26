#!/usr/bin/env python
"""How many per-atom SASA values are actually non-zero, and what constraint ratio does that buy?

RESULTS.md 2.17 established that per-residue accessibility under-determines structure: one scalar per
residue against 4N-24N coordinate degrees of freedom, depending on the lever. Per-atom SASA raises the
constraint count ~8x at no extra compute, since Shrake-Rupley computes per-atom areas and residue_sasa
then bincounts them away.

But the count that matters is NON-ZERO atoms, not atoms. A buried atom has SASA exactly 0, its reference
is exactly 0, and the squared error and its gradient are both 0 -- it constrains nothing. 26.6% of
RESIDUES are already effectively buried at probe 1.4; the per-atom fraction will be higher, and if it is
high enough the extra constraints are illusory. This measures that before any of the per-atom work is
committed to.

    python stage6/scripts/per_atom_count.py --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))

from accessfold.accessibility.sasa import atom_sasa                     # noqa: E402
from accessfold.accessibility.radii import radii_from_elements         # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif           # noqa: E402

CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
PROBE = 1.4
# An atom contributes a usable gradient only if its area is above the discretisation floor. With the
# default point count the area quantum is ~4*pi*(r+probe)^2 / n_points, about 0.1-0.2 A^2, so anything
# below ~0.5 A^2 is one or two test points and is noise rather than signal.
FLOORS = (0.0, 0.5, 1.0, 5.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "stage6" / "datasets" / "spares.csv")
    ap.add_argument("--truth-dir", type=Path,
                    default=ROOT / "stage3" / "truth_accessibility" / "results_spares")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows, per_protein = [], []
    for r in csv.DictReader(open(a.csv)):
        entry = f"{r['pdb_id']}_{r['label_chain_id']}"
        tpath = a.truth_dir / f"{entry}.npz"
        cif = next((p for p in (CIF_CACHE / f"{r['pdb_id']}.cif.gz", CIF_CACHE / f"{r['pdb_id']}.cif")
                    if p.exists()), None)
        if cif is None or not tpath.exists():
            print(f"  skip {entry}", flush=True)
            continue
        truth = np.load(tpath, allow_pickle=True)
        keep = truth["mask"]                       # the residues the project actually scores
        st, _, _ = load_chain_from_mmcif(cif, r["label_chain_id"], r["sequence"])
        radii = radii_from_elements(st.elements, "bondi")
        area = atom_sasa(st.coords, radii, PROBE)
        ridx = np.asarray(st.residue_index).astype(int)
        inmask = (ridx >= 0) & (ridx < len(keep))
        inmask[inmask] &= keep[ridx[inmask]]       # only atoms of scored residues
        area, sc = area[inmask], np.asarray(st.is_sidechain)[inmask]
        n_res = int(keep.sum())
        if n_res == 0 or len(area) == 0:
            continue
        d = dict(entry=entry, n_res=n_res, n_atom=len(area), atoms_per_res=len(area) / n_res)
        for f in FLOORS:
            d[f"nz_{f}"] = int((area > f).sum())
            d[f"frac_{f}"] = float((area > f).mean())
            d[f"per_res_{f}"] = (area > f).sum() / n_res
        d["bb_nz_0.5"] = int((area[~sc] > 0.5).sum())
        d["sc_nz_0.5"] = int((area[sc] > 0.5).sum())
        d["n_bb"], d["n_sc"] = int((~sc).sum()), int(sc.sum())
        per_protein.append(d)
        rows.append(area)
        print(f"  {entry:<9} {n_res:>4} res {len(area):>5} atoms  "
              f"non-zero {d['frac_0.5']*100:5.1f}%  -> {d['per_res_0.5']:.2f} constraints/residue",
              flush=True)

    import pandas as pd
    df = pd.DataFrame(per_protein)
    df.to_csv(a.out / "per_atom_count.csv", index=False)
    allarea = np.concatenate(rows)

    # Degrees of freedom per residue for each lever, as in the RESULTS.md 2.17 table.
    DOF = {"torsion (phi/psi+chi)": 4.0, "v2 (CA+SC centroid)": 6.0,
           "cartesian atom": 3.0 * float(df.atoms_per_res.mean())}
    out = dict(n_proteins=int(len(df)), n_atoms=int(len(allarea)),
               atoms_per_residue=float(df.atoms_per_res.mean()), probe=PROBE)
    print(f"\n{len(df)} proteins, {len(allarea)} atoms, {df.atoms_per_res.mean():.2f} atoms/residue\n")
    print("fraction of atoms with SASA above a floor, and constraints per residue:")
    for f in FLOORS:
        k = float(df[f"per_res_{f}"].mean())
        out[f"constraints_per_residue_{f}"] = k
        out[f"frac_nonzero_{f}"] = float((allarea > f).mean())
        print(f"  > {f:>4} A^2 : {100*(allarea>f).mean():5.1f}% of atoms -> {k:5.2f} constraints/residue")
    k = float(df["per_res_0.5"].mean())
    print(f"\nusing the 0.5 A^2 floor ({k:.2f} effective constraints per residue):")
    out["ratios"] = {}
    for lev, dof in DOF.items():
        out["ratios"][lev] = k / dof
        verdict = "OVER-determined" if k / dof >= 1 else f"{dof/k:.1f}x UNDER-determined"
        print(f"  {lev:<24} {dof:5.1f} DOF/res   ratio {k/dof:5.2f}   {verdict}")
    print(f"\nbackbone atoms non-zero: {100*df['bb_nz_0.5'].sum()/df['n_bb'].sum():.1f}%  "
          f"side-chain: {100*df['sc_nz_0.5'].sum()/df['n_sc'].sum():.1f}%")
    out["bb_frac_nonzero"] = float(df["bb_nz_0.5"].sum() / df["n_bb"].sum())
    out["sc_frac_nonzero"] = float(df["sc_nz_0.5"].sum() / df["n_sc"].sum())
    json.dump(out, open(a.out / "per_atom_count.json", "w"), indent=2)
    print(f"\nwrote {a.out}/per_atom_count.json")


if __name__ == "__main__":
    main()
