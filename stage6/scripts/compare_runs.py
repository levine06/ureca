#!/usr/bin/env python
"""Stage 6: compare the structures produced by two or more `guide_diffusion.py` runs (e.g. guided vs matched control).

For every model CIF under each run's `structures/` directory this reports, on C-alpha:

  * `rmsd_native`    -- RMSD to the experimental chain after optimal superposition (Kabsch), over the residues resolved in both;
  * `rmsd_first_run` -- RMSD to the structure with the same seed and sample index in the FIRST run given, i.e. how far guidance moved it;
  * `L_access`       -- the Stage 5 accessibility loss against the Stage 3 reference relative SASA (probe 1.4 A), the quantity guided on;
  * geometry         -- adjacent C-alpha distance, peptide C(i)-N(i+1) distance, radius of gyration and C-alpha clash count.

The native chain is read from the gzipped mmCIF the Stage 3 truth table was computed from and matched to the prediction by
`label_asym_id` and `label_seq_id`, so the residue indexing is the Stage 1 sequence indexing used everywhere else in the project.

    python stage6/scripts/compare_runs.py --entry 1L66_A --native <cache>/1L66.cif.gz --runs control=<dir>/control guided=<dir>/guided \
        --out <dir>/comparison.csv
"""
from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage5"))
from differentiable_accessibility import accessibility  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guide_diffusion import TRUTH, find_entry, geometry  # noqa: E402

import gemmi  # noqa: E402

sys.path.insert(0, str(ROOT / "stage5"))
from accessibility_v2 import AccessibilityV2, residue_types  # noqa: E402
from fit_accessibility_v2 import predicted as all_atoms      # noqa: E402

V2_PARAMS = "/home/mlee116/stage5-runs/v2/accessibility_v2.pt"


def load_v2(path=V2_PARAMS):
    """The fitted side-chain-aware model, or None if it has not been fitted here. Stage 6 pilot 6 guides on v2, so the
    comparison has to report v2's loss as well as v1's: otherwise there is no way to see whether guidance reduced the
    objective it was actually given."""
    if not Path(path).exists():
        return None
    m = AccessibilityV2().double()
    m.load_state_dict({k: v.double() for k, v in torch.load(path).items()})
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def native_ca(path, chain, n_res):
    """C-alpha (and backbone C/N) of the label chain, placed at `label_seq_id - 1`. Returns (N, 3) arrays and a present mask."""
    text = gzip.open(path, "rt").read() if str(path).endswith(".gz") else Path(path).read_text()
    st = gemmi.cif.read_string(text)
    block = st.sole_block()
    cols = block.find("_atom_site.", ["label_asym_id", "label_seq_id", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z",
                                      "label_alt_id", "pdbx_PDB_model_num"])
    xyz = {k: np.full((n_res, 3), np.nan) for k in ("CA", "C", "N")}
    for r in cols:
        if r[0] != chain or r[7] != "1" or r[6] not in (".", "?", "A"):
            continue
        name = r[2].strip('"')
        if name not in xyz or r[1] in (".", "?"):
            continue
        i = int(r[1]) - 1
        if 0 <= i < n_res:
            xyz[name][i] = [float(r[3]), float(r[4]), float(r[5])]
    return xyz, ~np.isnan(xyz["CA"][:, 0])


def model_ca(path, n_res):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    xyz = {k: np.full((n_res, 3), np.nan) for k in ("CA", "C", "N")}
    for res in st[0][0]:
        i = res.seqid.num - 1
        if not (0 <= i < n_res):
            continue
        for at in res:
            if at.name in xyz:
                xyz[at.name][i] = [at.pos.x, at.pos.y, at.pos.z]
    return xyz, ~np.isnan(xyz["CA"][:, 0])


def kabsch_rmsd(a, b):
    """RMSD after optimal superposition of a onto b."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True)
    p.add_argument("--native", help="gzipped mmCIF of the experimental entry; omit to skip rmsd_native")
    p.add_argument("--runs", nargs="+", required=True, help="name=directory, the first one is the reference for rmsd_first_run")
    p.add_argument("--out")
    a = p.parse_args()

    row, truth = find_entry(a.entry)
    d = np.load(truth, allow_pickle=True)
    rel = d["rel_1.4"].astype(float)
    ref = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float64)
    lmask = torch.tensor(d["mask"].astype(bool) & ~np.isnan(rel))
    cmask = torch.tensor(d["resolved"].astype(bool))
    n_res = len(rel)

    nat, nat_ok = (None, None)
    if a.native:
        nat, nat_ok = native_ca(a.native, row.label_chain_id, n_res)

    v2 = load_v2()
    aa = residue_types(row.sequence)

    def access_loss_v2(cif):
        if v2 is None:
            return float("nan")
        ca_np, sc_np = all_atoms(cif, n_res)
        ca = torch.tensor(np.nan_to_num(ca_np), dtype=torch.float64)
        sc = torch.tensor(np.nan_to_num(sc_np), dtype=torch.float64)
        est = v2(ca[cmask], sc[cmask], aa[cmask])
        out = torch.zeros(n_res, dtype=est.dtype).masked_scatter(cmask, est)
        m = lmask & cmask
        return float(((out[m] - ref.to(est.dtype)[m]) ** 2).mean())

    def access_loss(ca):
        x = torch.tensor(ca[cmask.numpy()], dtype=torch.float64)
        est = accessibility(x)
        idx = torch.cumsum(cmask.long(), 0) - 1
        sel = lmask & cmask
        return float(((est[idx[sel]] - ref[sel]) ** 2).mean())

    runs, base = {}, None
    rows = []
    for spec in a.runs:
        name, _, folder = spec.partition("=")
        cifs = sorted(Path(folder).rglob("*_model.cif"))
        if not cifs:
            sys.exit(f"no *_model.cif under {folder}")
        runs[name] = {}
        for cif in cifs:
            xyz, ok = model_ca(cif, n_res)
            key = cif.name.replace(f"{a.entry}_", "").replace("_model.cif", "")      # seed_<s>_sample_<i>
            runs[name][key] = (xyz, ok)
            both = ok & cmask.numpy()
            g = geometry(torch.tensor(np.nan_to_num(xyz["CA"])), torch.tensor(both),
                         bb_c=torch.tensor(np.nan_to_num(xyz["C"])), bb_n=torch.tensor(np.nan_to_num(xyz["N"])))
            r = dict(run=name, structure=key, n_ca=int(both.sum()), L_access=access_loss(np.nan_to_num(xyz["CA"])),
                     L_access_v2=access_loss_v2(cif), **g)
            if nat is not None:
                m = both & nat_ok
                r["rmsd_native"] = kabsch_rmsd(xyz["CA"][m], nat["CA"][m])
                r["n_native_ca"] = int(m.sum())
            if base is None:
                r["rmsd_first_run"] = 0.0
            elif key in runs[base]:
                m = both & runs[base][key][1]
                r["rmsd_first_run"] = kabsch_rmsd(xyz["CA"][m], runs[base][key][0]["CA"][m])
            rows.append(r)
        if base is None:
            base = name

    df = pd.DataFrame(rows)
    cols = [c for c in ("run", "structure", "rmsd_native", "rmsd_first_run", "L_access", "L_access_v2", "ca_adjacent_mean", "n_ca_bond_outliers",
                        "peptide_cn_mean", "n_peptide_outliers", "radius_of_gyration", "n_ca_clashes", "n_ca") if c in df]
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(df.groupby("run")[[c for c in cols if c not in ("run", "structure")]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
