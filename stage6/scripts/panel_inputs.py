#!/usr/bin/env python
"""Mapping and input diagnostics for the torsion-audit panel: is any protein's numerical behaviour an input defect?

Step 1 of the 5CET_A investigation. 5CET_A showed the largest committed-setting error in the audit, but the
existing data already shows it CONVERGES above n=1000 (|n4000 - n10000| = 0.00025 A). 7AD5_A does not
(0.00407 A, the worst top-pair gap). This asks whether either is explained by residue/atom correspondence,
missing atoms, alternate conformations, or mask inconsistency rather than by discretisation.

The marginal-band fraction is the mechanistically relevant number: Shrake-Rupley discretisation bites where
residues sit near the exposure threshold, because that is where a finite point set flips occlusion.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold import compute_accessibility                                  # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif                 # noqa: E402
from accessfold.structures.predicted import load_predicted_chain             # noqa: E402

PANEL = ("5CET_A", "7AD5_A", "7WCI_A", "7F1H_A", "9VOQ_A", "8QVO_A", "9DJ9_A", "7ZEE_A")
CSV = ROOT / "stage6" / "datasets" / "spares.csv"
TRUTH = ROOT / "stage3" / "truth_accessibility" / "results_spares"
POOLS = Path("/home/mlee116/stage6-runs/oracle/pools/control/predictions")
CIF = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
BACKBONE = ("N", "CA", "C", "O")


def main():
    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r for r in csv.DictReader(open(CSV))}
    rows = []
    for entry in PANEL:
        m = meta[entry]
        truth = np.load(TRUTH / f"{entry}.npz", allow_pickle=True)
        ref, tmask = truth["rel_1.4"], truth["mask"].astype(bool)
        resolved = truth["resolved"].astype(bool)
        cif = next(p for p in (CIF / f"{m['pdb_id']}.cif.gz", CIF / f"{m['pdb_id']}.cif") if p.exists())
        tst, _, _ = load_chain_from_mmcif(cif, m["label_chain_id"], m["sequence"])
        cand = sorted((POOLS / entry).rglob("*_model.cif"))[0]
        st, _, _ = load_predicted_chain(cand, "A", m["sequence"])

        # residue correspondence between truth and candidate, via CA presence
        t_has = np.zeros(len(ref), bool)
        for r, nm in zip(tst.residue_index.tolist(), tst.atom_names.tolist()):
            if nm == "CA":
                t_has[r] = True
        c_has = np.zeros(len(ref), bool)
        for r, nm in zip(st.residue_index.tolist(), st.atom_names.tolist()):
            if nm == "CA":
                c_has[r] = True

        # missing backbone atoms in the EXPERIMENTAL structure, over residues it claims to resolve
        tb = {}
        for r, nm in zip(tst.residue_index.tolist(), tst.atom_names.tolist()):
            if nm in BACKBONE:
                tb.setdefault(r, set()).add(nm)
        miss_bb = sum(1 for r in np.flatnonzero(t_has) if len(tb.get(int(r), ())) < 4)

        y = compute_accessibility(st, method="relative_sasa", probe_radius=1.4).values("relative")
        mask = tmask & np.isfinite(ref) & np.isfinite(y)
        # residues sitting where discretisation flips occlusion
        marg = float(np.mean((y[mask] > 0.01) & (y[mask] < 0.10)))
        buried = float(np.mean(y[mask] < 0.01))

        rows.append(dict(
            entry=entry, seq_len=len(ref), n_atoms_cand=len(st.atom_names), n_atoms_truth=len(tst.atom_names),
            truth_ca=int(t_has.sum()), cand_ca=int(c_has.sum()),
            ca_mismatch=int((t_has & ~c_has).sum() + (c_has & ~t_has).sum()),
            n_resolved=int(resolved.sum()), n_tmask=int(tmask.sum()), n_scored=int(mask.sum()),
            mask_not_resolved=int((tmask & ~resolved).sum()),
            missing_bb_res=miss_bb, frac_marginal=round(marg, 4), frac_buried=round(buried, 4),
            atoms_per_res_truth=round(len(tst.atom_names) / max(int(t_has.sum()), 1), 3),
        ))
        print(f"{entry}: scored {rows[-1]['n_scored']}/{len(ref)}  ca_mismatch {rows[-1]['ca_mismatch']}  "
              f"missing_bb {miss_bb}  marginal {marg:.3f}  buried {buried:.3f}", flush=True)

    out = ROOT / "stage6" / "results" / "panel_inputs"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "panel_inputs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
