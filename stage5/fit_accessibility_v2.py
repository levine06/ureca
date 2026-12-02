#!/usr/bin/env python
"""Fit the v2 side-chain-aware accessibility model, validate it, and measure what Stage 5 never measured.

Three outputs, in order of importance to Stage 6:

  1. VALIDATION, on the same protocol and metrics as v1, so the two are directly comparable (fit on the 30 development
     proteins only; the 15 validation proteins are never optimised against; the Stage 3 test splits are not read).
  2. The DIFFERENTIAL DIAGNOSTIC. v1's validation MAE of 0.101 is ~53x the standard deviation of the between-candidate
     differences it would have to resolve (sd 0.0019 in ac_rel_mae_1.4 across a protein's 25 candidates). Most of that
     0.101 is systematic per protein and cancels when comparing near-identical candidates, so the absolute number does
     not settle anything. What matters, and what has never been measured, is how well the surrogate ranks a protein's
     OWN candidates by their true accessibility error. That is the number a better forward model has to beat.
  3. CHI SENSITIVITY. v1 gives side-chain torsions exactly zero gradient, since chi does not move C-alpha. v2 reads the
     side-chain centroid, so chi should acquire one. This reports the ratio directly.

    python stage5/fit_accessibility_v2.py --out stage5/results_v2
"""
from __future__ import annotations

import argparse, csv, gzip, json, sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accessibility_v2 import AccessibilityV2, BACKBONE, residue_types          # noqa: E402
from differentiable_accessibility import accessibility as access_v1            # noqa: E402

import gemmi                                                                   # noqa: E402

TRUTH = ROOT / "stage3" / "truth_accessibility" / "results"
CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
CAND_ROOT = Path("/home/mlee116/stage3-predictions/stage3/candidate_generation/candidates")
SCORES = Path("/home/mlee116/stage3-runs/accessibility_all_sets/candidate_scores.csv")


def split_rows(split):
    with open(ROOT / "stage1" / "datasets" / f"{split}.csv") as fh:
        return list(csv.DictReader(fh))


def _collect(blocks, n_res):
    """(ca, sidechain centroid) from an iterable of (res_index, atom_name, x, y, z)."""
    ca = np.full((n_res, 3), np.nan)
    sc_sum, sc_n = np.zeros((n_res, 3)), np.zeros(n_res)
    for i, name, x, y, z in blocks:
        if not (0 <= i < n_res):
            continue
        if name == "CA":
            ca[i] = (x, y, z)
        elif name not in BACKBONE and not name.startswith("H"):
            sc_sum[i] += (x, y, z); sc_n[i] += 1
    sc = np.where(sc_n[:, None] > 0, sc_sum / np.maximum(sc_n, 1)[:, None], ca)
    return ca, sc


def native(pdb_id, chain, n_res):
    text = gzip.open(CIF_CACHE / f"{pdb_id}.cif.gz", "rt").read()
    block = gemmi.cif.read_string(text).sole_block()
    cols = block.find("_atom_site.", ["label_asym_id", "label_seq_id", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z",
                                      "label_alt_id", "pdbx_PDB_model_num", "type_symbol"])
    def rows():
        for r in cols:
            if r[0] != chain or r[7] != "1" or r[6] not in (".", "?", "A") or r[8].strip('"') == "H" or r[1] in (".", "?"):
                continue
            yield int(r[1]) - 1, r[2].strip('"'), float(r[3]), float(r[4]), float(r[5])
    return _collect(rows(), n_res)


def predicted(path, n_res):
    st = gemmi.read_structure(str(path)); st.setup_entities()
    def rows():
        for res in st[0][0]:
            for at in res:
                if at.element.name != "H":
                    yield res.seqid.num - 1, at.name, at.pos.x, at.pos.y, at.pos.z
    return _collect(rows(), n_res)


def load(row):
    d = np.load(TRUTH / f"{row['pdb_id']}_{row['label_chain_id']}.npz", allow_pickle=True)
    rel = d["rel_1.4"].astype(float)
    n = len(rel)
    ca, sc = native(row["pdb_id"], row["label_chain_id"], n)
    cmask = d["resolved"].astype(bool) & ~np.isnan(ca[:, 0])
    lmask = d["mask"].astype(bool) & ~np.isnan(rel) & cmask
    return dict(entry=f"{row['pdb_id']}_{row['label_chain_id']}", n=n, seq=row["sequence"],
                ca=torch.tensor(np.nan_to_num(ca), dtype=torch.float32),
                sc=torch.tensor(np.nan_to_num(sc), dtype=torch.float32),
                aa=residue_types(row["sequence"]),
                ref=torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float32),
                cmask=torch.tensor(cmask), lmask=torch.tensor(lmask))


def est_v2(model, p, ca=None, sc=None):
    """v2 estimate on the contributing residues, scattered back to full length."""
    c = p["cmask"]
    a = model((p["ca"] if ca is None else ca)[c], (p["sc"] if sc is None else sc)[c], p["aa"][c])
    out = torch.zeros(p["n"], dtype=a.dtype)
    return out.masked_scatter(c, a)


def est_v1(p, ca=None):
    c = p["cmask"]
    a = access_v1((p["ca"] if ca is None else ca)[c].double())
    out = torch.zeros(p["n"], dtype=a.dtype)
    return out.masked_scatter(c, a)


def metrics(est, ref, lmask):
    e, r = est[lmask].detach().numpy().astype(float), ref[lmask].numpy().astype(float)
    bur_e, bur_r = e < 0.2, r < 0.2
    tpr = (bur_e & bur_r).sum() / max(bur_r.sum(), 1)
    tnr = (~bur_e & ~bur_r).sum() / max((~bur_r).sum(), 1)
    return dict(pearson=pearsonr(e, r)[0], spearman=spearmanr(e, r)[0], mae=float(np.abs(e - r).mean()),
                accuracy=float((bur_e == bur_r).mean()), balanced=float((tpr + tnr) / 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="stage5/results_v2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--skip-candidates", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    dev = [load(r) for r in split_rows("development")]
    val = [load(r) for r in split_rows("validation")]
    print(f"loaded {len(dev)} development and {len(val)} validation proteins", flush=True)

    model = AccessibilityV2()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    for step in range(a.steps):
        opt.zero_grad()
        loss = sum(((est_v2(model, p)[p["lmask"]] - p["ref"][p["lmask"]]) ** 2).mean() for p in dev) / len(dev)
        loss.backward(); opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            print(f"  step {step:5d}  development MSE {float(loss):.5f}", flush=True)

    rows = []
    for name, split in (("development", dev), ("validation", val)):
        for ver, fn in (("v1", lambda p: est_v1(p)), ("v2", lambda p: est_v2(model, p))):
            m = [metrics(fn(p), p["ref"], p["lmask"]) for p in split]
            agg = {k: (float(np.mean([x[k] for x in m])), float(np.std([x[k] for x in m]))) for k in m[0]}
            rows.append(dict(split=name, model=ver, n=len(split), **{k: v[0] for k, v in agg.items()},
                             **{f"{k}_sd": v[1] for k, v in agg.items()}))
            print(f"{name:12s} {ver}  " + "  ".join(f"{k} {v[0]:.3f}+/-{v[1]:.3f}" for k, v in agg.items()), flush=True)
    json.dump(rows, open(out / "validation_metrics_v2.json", "w"), indent=2)

    # ---- chi sensitivity: does a side-chain torsion carry gradient at all? ------------------------------------------
    p = val[0]
    chi = {}
    for ver in ("v1", "v2"):
        sc = p["sc"].clone().requires_grad_(True); ca = p["ca"].clone().requires_grad_(True)
        e = est_v1(p, ca=ca) if ver == "v1" else est_v2(model, p, ca=ca, sc=sc)
        ((e[p["lmask"]] - p["ref"][p["lmask"]]) ** 2).mean().backward()
        chi[ver] = dict(grad_ca=float(ca.grad[p["cmask"]].norm()),
                        grad_sidechain=float(sc.grad[p["cmask"]].norm()) if sc.grad is not None else 0.0)
        print(f"chi sensitivity {ver}: |dL/d(CA)| {chi[ver]['grad_ca']:.4e}   "
              f"|dL/d(side chain)| {chi[ver]['grad_sidechain']:.4e}", flush=True)
    json.dump(chi, open(out / "chi_sensitivity.json", "w"), indent=2)
    if a.skip_candidates:
        return 0

    # ---- the differential diagnostic -------------------------------------------------------------------------------
    truth = {}
    with open(SCORES) as fh:
        for r in csv.DictReader(fh):
            try: truth[(r["entry"], r["candidate"])] = float(r["ac_rel_mae_1.4"])
            except ValueError: pass
    by_entry = {p["entry"]: p for p in dev + val}
    diag = []
    for key_entry, p in by_entry.items():
        cands = sorted(k for k in truth if k[0] == key_entry)
        if len(cands) < 5:
            continue
        true, e1, e2 = [], [], []
        for _, rel_path in cands:
            f = CAND_ROOT / rel_path
            if not f.exists():
                continue
            ca_np, sc_np = predicted(f, p["n"])
            ca = torch.tensor(np.nan_to_num(ca_np), dtype=torch.float32)
            sc = torch.tensor(np.nan_to_num(sc_np), dtype=torch.float32)
            lm = p["lmask"]
            true.append(truth[(key_entry, rel_path)])
            e1.append(float((est_v1(p, ca=ca)[lm] - p["ref"][lm]).abs().mean()))
            e2.append(float((est_v2(model, p, ca=ca, sc=sc)[lm] - p["ref"][lm]).abs().mean()))
        if len(true) < 5:
            continue
        row = dict(entry=key_entry, n_candidates=len(true), sd_true=float(np.std(true)),
                   sd_v1=float(np.std(e1)), sd_v2=float(np.std(e2)))
        for ver, e in (("v1", e1), ("v2", e2)):
            row[f"spearman_{ver}"] = float(spearmanr(e, true)[0])
            row[f"pearson_{ver}"] = float(pearsonr(e, true)[0])
        diag.append(row); print(f"  {key_entry}  n={len(true)}  rho_v1 {row['spearman_v1']:+.3f}  "
                                f"rho_v2 {row['spearman_v2']:+.3f}", flush=True)

    import pandas as pd
    df = pd.DataFrame(diag); df.to_csv(out / "candidate_diagnostic.csv", index=False)
    print("\n=== differential diagnostic: can the surrogate rank a protein's OWN candidates? ===")
    for ver in ("v1", "v2"):
        r = df[f"spearman_{ver}"]
        print(f"  {ver}: median rho {r.median():+.3f}   mean {r.mean():+.3f}   positive {int((r > 0).sum())}/{len(r)}")
    print(f"  between-candidate signal  sd(true) median {df.sd_true.median():.5f}")
    print(f"  surrogate spread          sd(v1)   median {df.sd_v1.median():.5f}   sd(v2) median {df.sd_v2.median():.5f}")
    torch.save(model.state_dict(), out / "accessibility_v2.pt")
    json.dump({k: (v.tolist() if v.numel() > 1 else float(v)) for k, v in model.state_dict().items()},
              open(out / "calibrated_params_v2.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
