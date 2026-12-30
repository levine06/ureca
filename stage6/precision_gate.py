"""Precision gate for the bounded-update experiment (stage6/BOUNDED_UPDATE_PREREG.md SS9).

Declared BEFORE any timing was seen. A dtype below float64 is admissible ONLY if, against a float64
reference on the panel's experimental structures:
    max relative per-residue VALUE error  <= 1e-4
    GRADIENT cosine (per-residue G_i)     >= 0.9999
    relative error in ||G_i||             <= 1e-3

Speed is NOT a criterion here and cannot override a failure. The model applies sigmoid(gap / w) with
w = 0.10 and a true `min` over probe-point gaps; both can lose resolution in reduced precision, so this
is a correctness question, not a performance one.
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

from panel_io import load_experimental                              # noqa: E402
from forward_model_v3 import SoftShrakeRupley, AA                   # noqa: E402
from accessfold.accessibility.reference import get_reference        # noqa: E402

K, W = 256, 0.10
A_AFF, B_AFF = 0.98688, -0.00677
# reduced-precision gate
VAL_TOL, COS_TOL, NRM_TOL = 1e-4, 0.9999, 1e-3
# float64 cross-device / chunking equivalence (required: float64 is not bit-identical across devices)
VAL_TOL64, COS_TOL64, NRM_TOL64 = 1e-8, 1.0 - 1e-12, 1e-8
# near-zero regime: relative error and cosine are unstable/undefined here, so absolute bounds apply
VAL_FLOOR, VAL_ABS = 1e-3, 1e-5          # |y_ref| below VAL_FLOOR -> judge |dy| <= VAL_ABS
GRAD_FLOOR_FRAC = 1e-3                   # ||G_i|| below this fraction of max_j||G_j|| -> no cosine
ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def build(dev, dt, masa):
    m = SoftShrakeRupley(n_points=K, max_asa=masa)
    with torch.no_grad():
        m.log_w.copy_(torch.tensor(float(np.log(W)), dtype=torch.float64))
    return m.to(device=dev, dtype=dt)


def evaluate(m, p, dev, dt):
    co = p.coords.to(device=dev, dtype=dt)
    ei, ri, ai = p.elem.to(dev), p.res.to(dev), p.aa.to(dev)
    tgt = torch.tensor(np.nan_to_num(p.own), device=dev, dtype=dt)
    msk = torch.tensor(p.complete & np.isfinite(p.own), device=dev)
    x = co.clone().requires_grad_(True)
    est = m.soft_sr(x, ei, ri, p.n_res) / m.max_asa[ai]
    y = A_AFF * est + B_AFF
    g = torch.autograd.grad(((y[msk] - tgt[msk]) ** 2).sum(), x)[0]
    gr = torch.zeros(p.n_res, 3, device=dev, dtype=dt)
    gr.index_add_(0, ri, g)
    return y.detach().double().cpu(), gr.double().cpu(), msk.cpu()


def main():
    sm = ROOT / "stage6/results/smoke_cost.json"
    if not sm.exists():
        print("smoke_cost.json missing; run the smoke test first"); return 1
    panel = [d["entry"] for d in json.load(open(sm))["panel"]]
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    t = get_reference(1.4)
    masa = torch.tensor(np.asarray(t.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))

    cands = []
    if torch.cuda.is_available():
        cands = [("cuda", torch.float32), ("cuda", torch.float64)]
    cands.append(("cpu", torch.float32))

    ref = build("cpu", torch.float64, masa)
    print(f"gate: value <= {VAL_TOL:g}   cosine >= {COS_TOL}   ||G|| rel <= {NRM_TOL:g}")
    print(f"{'device':<7}{'dtype':<10}{'entry':<9}{'max val rel':>13}{'min cos':>11}{'max |G| rel':>13}"
          f"{'nz v/g':>12}")
    print("-" * 76)
    out = {}
    for dev, dt in cands:
        m = build(dev, dt, masa)
        v_, c_, n_, va_, ga_, nsv, nsg, ntot = [], [], [], [], [], [], [], []
        for e in panel:
            try:
                p = load_experimental(e, meta[e])
            except Exception as err:
                print(f"   {e}: skipped ({err})"); continue
            y0, g0, msk = evaluate(ref, p, "cpu", torch.float64)
            y1, g1, _ = evaluate(m, p, dev, dt)

            # --- values: split strict (relative) from near-zero (absolute) ---
            ya, yb, dy = y0[msk], y1[msk], (y1[msk] - y0[msk]).abs()
            small_v = ya.abs() < VAL_FLOOR
            vr = float((dy[~small_v] / ya[~small_v].abs()).max()) if (~small_v).any() else 0.0
            va = float(dy[small_v].max()) if small_v.any() else 0.0

            # --- gradients: strict cosine only above a fraction of the structure's largest ---
            n0 = g0.norm(dim=1)
            gmax = float(n0.max())
            thr = GRAD_FLOOR_FRAC * gmax
            strict = n0 >= thr
            small_g = (n0 > 0) & ~strict
            if strict.any():
                cs = torch.nn.functional.cosine_similarity(g1[strict], g0[strict], dim=1)
                cmin = float(cs.min())
                nr = float(((g1[strict].norm(dim=1) - n0[strict]).abs() / n0[strict]).max())
            else:
                cmin, nr = 1.0, 0.0
            ga = float((g1[small_g] - g0[small_g]).norm(dim=1).max()) if small_g.any() else 0.0

            v_.append(vr); c_.append(cmin); n_.append(nr)
            va_.append(va); ga_.append(ga / max(gmax, 1e-300))
            nsv.append(int(small_v.sum())); nsg.append(int(small_g.sum())); ntot.append(int(msk.sum()))
            print(f"{dev:<7}{str(dt).split('.')[-1]:<10}{e:<9}{vr:>13.2e}{cmin:>11.6f}{nr:>13.2e}"
                  f"{int(small_v.sum()):>6}/{int(small_g.sum()):<5}")
        if not v_:
            continue
        f64 = (dt == torch.float64)
        vt, ct, nt = (VAL_TOL64, COS_TOL64, NRM_TOL64) if f64 else (VAL_TOL, COS_TOL, NRM_TOL)
        ok = (max(v_) <= vt and min(c_) >= ct and max(n_) <= nt
              and max(va_) <= VAL_ABS and max(ga_) <= GRAD_FLOOR_FRAC)
        key = f"{dev}/{str(dt).split('.')[-1]}"
        out[key] = dict(max_value_rel=max(v_), min_cosine=min(c_), max_gnorm_rel=max(n_),
                        max_value_abs_nearzero=max(va_), max_grad_abs_nearzero_frac=max(ga_),
                        n_nearzero_value=sum(nsv), n_nearzero_grad=sum(nsg), n_residues=sum(ntot),
                        gate=("float64_equivalence" if f64 else "reduced_precision"), admissible=ok)
        print(f"  --> {key} [{'f64 equivalence' if f64 else 'reduced precision'}]: "
              f"val {max(v_):.2e} (tol {vt:g})  cos {min(c_):.9f} (tol {ct:.9f})  "
              f"|G| {max(n_):.2e} (tol {nt:g})")
        print(f"      near-zero: value {sum(nsv)}/{sum(ntot)} res (max abs {max(va_):.2e}, tol "
              f"{VAL_ABS:g});  grad {sum(nsg)}/{sum(ntot)} res (max {max(ga_):.2e} of gmax, tol "
              f"{GRAD_FLOOR_FRAC:g})   {'ADMISSIBLE' if ok else 'REJECTED'}\n")
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()

    json.dump({"tolerances": {"value_rel": VAL_TOL, "cosine": COS_TOL, "gnorm_rel": NRM_TOL},
               "results": out,
               "nearzero": {"value_floor": VAL_FLOOR, "value_abs": VAL_ABS,
                            "grad_floor_frac": GRAD_FLOOR_FRAC},
               "float64_equivalence": {"value_rel": VAL_TOL64, "cosine": COS_TOL64,
                                       "gnorm_rel": NRM_TOL64},
               "note": "declared before timing was seen; speed cannot override a failure"},
              open(ROOT / "stage6/results/precision_gate.json", "w"), indent=2)
    adm = [k for k, v in out.items() if v["admissible"]]
    print(f"ADMISSIBLE: {adm if adm else 'none below float64 -- float64 stands'}")
    print("float64 is the default and needs no gate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
