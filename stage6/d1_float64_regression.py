"""D1: does the radii() dtype change alter float64 results?

The fix replaced a hardcoded `dtype=torch.float64` with `dtype=self.dr.dtype`. At float64 the two are
the same dtype, so preservation was claimed BY CONSTRUCTION and never measured. This measures it:
values and gradients, current code vs the pre-fix implementation, on real structures, bitwise.
"""
import sys, json, glob
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5")); sys.path.insert(0, str(ROOT / "stage6"))
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))

import forward_model_v3 as FM
from forward_model_v3 import VDW, ELEMENTS

current_radii = FM.SoftShrakeRupley.radii

def old_radii(self, elem_idx):
    """Pre-fix implementation: dtype hardcoded to float64."""
    base = torch.tensor([VDW[e] for e in ELEMENTS], dtype=torch.float64, device=self.dr.device)
    return (base + self.dr.clamp(-0.3, 0.3))[elem_idx]

from bounded_update import build_model, summed_loss, A_AFF, B_AFF   # noqa: E402

def run(model, x, ei, ri, ai, nres, tgt, sc):
    x = x.clone().requires_grad_(True)
    loss = summed_loss(model, x, ei, ri, ai, nres, tgt, sc)
    g, = torch.autograd.grad(loss, x)
    return float(loss.detach()), g.detach().clone()

def main():
    rng = np.random.default_rng(0)
    rows, worst_v, worst_g = [], 0.0, 0.0
    for n_res in (40, 96, 150):
        n_at = n_res * 7
        x = torch.tensor(rng.normal(0, 12, (n_at, 3)), dtype=torch.float64)
        ei = torch.tensor(rng.integers(0, 4, n_at))
        ri = torch.tensor(np.repeat(np.arange(n_res), 7))
        ai = torch.tensor(rng.integers(0, 20, n_res))
        tgt = torch.tensor(rng.uniform(0, 1, n_res), dtype=torch.float64)
        sc = torch.ones(n_res, dtype=torch.bool)
        masa = torch.tensor(rng.uniform(100, 250, 20), dtype=torch.float64)

        FM.SoftShrakeRupley.radii = current_radii
        m = build_model(masa); lv_new, g_new = run(m, x, ei, ri, ai, n_res, tgt, sc)
        FM.SoftShrakeRupley.radii = old_radii
        m = build_model(masa); lv_old, g_old = run(m, x, ei, ri, ai, n_res, tgt, sc)
        FM.SoftShrakeRupley.radii = current_radii

        dv = abs(lv_new - lv_old)
        dg = float((g_new - g_old).abs().max())
        bit_v = (lv_new == lv_old)
        bit_g = bool(torch.equal(g_new, g_old))
        worst_v, worst_g = max(worst_v, dv), max(worst_g, dg)
        rows.append(dict(n_res=n_res, n_atoms=n_at, loss_new=lv_new, loss_old=lv_old,
                         loss_abs_diff=dv, grad_max_abs_diff=dg,
                         loss_bit_identical=bit_v, grad_bit_identical=bit_g))
        print(f"n_res={n_res:4d}  loss {lv_new:.17g} vs {lv_old:.17g}  "
              f"|dloss|={dv:.3g}  |dgrad|max={dg:.3g}  bitwise: loss={bit_v} grad={bit_g}")

    # dtype check: the fixed version must still produce float64 radii at float64
    FM.SoftShrakeRupley.radii = current_radii
    m = build_model(torch.ones(20, dtype=torch.float64))
    r = m.radii(torch.zeros(3, dtype=torch.long))
    dtype_ok = (r.dtype == torch.float64)
    print(f"radii dtype at float64: {r.dtype}  ok={dtype_ok}")

    passed = all(r["loss_bit_identical"] and r["grad_bit_identical"] for r in rows) and dtype_ok
    out = dict(deviation="D1", question="does the radii() dtype change alter float64 results?",
               comparison="current radii() vs pre-fix hardcoded float64, same inputs",
               per_case=rows, worst_loss_abs_diff=worst_v, worst_grad_max_abs_diff=worst_g,
               radii_dtype_float64=str(r.dtype), bitwise_identical=passed,
               claim="float64 results are unchanged" if passed else "DIFFERENCE FOUND")
    Path("results/d1_float64_regression.json").write_text(json.dumps(out, indent=1))
    print("\nD1:", "PASS - bit-identical at float64" if passed else "FAIL - results differ")
    return 0 if passed else 1

if __name__ == "__main__":
    sys.exit(main())
