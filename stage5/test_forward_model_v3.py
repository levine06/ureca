#!/usr/bin/env python
"""Stage 5 v3 prototype: the checks that must pass before any fitting.

A model that fails these cannot be debugged by training it harder. Two real defects were already caught this
way -- a cdist precision bug that broke translation invariance, and a log-sum-exp softmin that made predicted
exposure depend on the NUMBER of neighbours rather than on the nearest surface clearance.

  T1  translation invariance             exact
  T2  rotation invariance                APPROXIMATE by construction (fixed probe-point grid). Output AND
                                         GRADIENT deviation measured against K -- guidance needs both.
  T3  atom-order permutation invariance  exact
  T4  coordinate gradients               autograd vs central finite differences
  T5  cutoff boundary                    atoms placed deliberately at the neighbour cutoff; ordinary FD
                                         checks sample random coordinates and miss this
  T6  physics unit cases                 isolated atom, one occluder (ANALYTIC spherical cap), two occluders
                                         overlapping vs opposite, distant neighbour added
  T7  hard-indicator vs conventional     same radii and probe points, step instead of sigmoid: isolates a
                                         geometry/indexing defect from a smoothing difference
  T8  chunked vs unchunked               value and gradient
  T9  head monotonicity                  more occlusion must not raise predicted accessibility
  T10 tiny-subset overfit                2 proteins

Train-role proteins only. No evaluation protein is touched.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))

from forward_model_v3 import SoftShrakeRupley, ELEMENTS, AA, VDW, PROBE, parameter_count   # noqa: E402
from accessfold import compute_accessibility                                               # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif                              # noqa: E402
from accessfold.accessibility.reference import get_reference, residue_sasa                 # noqa: E402

ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def accessfold_max_asa(probe=1.4):
    "The reference maxima the TARGET is normalised by, so the model uses the same denominator."
    tab = get_reference(probe)
    return torch.tensor(np.asarray(tab.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))

CIF = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
SPLITS = ROOT / "stage5" / "datasets" / "forward_model_splits.csv"
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLU": "E", "GLN": "Q", "GLY": "G",
         "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
         "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
F = []          # failures


def check(name, ok, detail=""):
    print(f"{name:<46}{'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        F.append(name.split()[0])


def train_entries(n):
    want = {r["entry"] for r in csv.DictReader(open(SPLITS)) if r["role"] == "train"}
    meta = {f"{r['pdb_id']}_{r['label_chain_id']}": r
            for r in csv.DictReader(open(ROOT / "stage1" / "datasets" / "development.csv"))}
    out = []
    for e in sorted(want):
        if e in meta and (CIF / f"{meta[e]['pdb_id']}.cif.gz").exists():
            out.append((e, meta[e]))
        if len(out) >= n:
            break
    return out


def load(meta):
    st, _, _ = load_chain_from_mmcif(CIF / f"{meta['pdb_id']}.cif.gz", meta["label_chain_id"], meta["sequence"])
    keep = np.array([e in ELEMENTS for e in st.elements])
    coords = torch.tensor(np.asarray(st.coords)[keep], dtype=torch.float64)
    elem = torch.tensor([ELEMENTS.index(e) for e, k in zip(st.elements, keep) if k], dtype=torch.long)
    res = torch.tensor(np.asarray(st.residue_index)[keep], dtype=torch.long)
    # n_res comes from `residue_names` (per RESIDUE), NOT from max(residue_index)+1 (per ATOM). A residue
    # with no resolved atoms -- an unresolved terminus, say -- never appears in residue_index, so the atom
    # array undercounts and every downstream per-residue array silently misaligns. Caught on 7DU6_A:
    # 88 residue names vs max(residue_index)+1 = 87. On 1AYD_A the two happened to coincide.
    names_ = np.asarray(st.residue_names)
    n_res = len(names_)
    # `residue_index` is PER ATOM (n_atom); `residue_names` is PER RESIDUE (n_res). Zipping them truncated
    # to the shorter, leaving 87 of 101 residues defaulted to ALA and inflating every relative value by
    # ~1.4x -- which is what T7 caught as a calibration slope of 1.374. Index directly, and assert.
    names = names_
    assert int(np.asarray(st.residue_index).max()) < n_res, "residue_index outside n_res"
    assert all(str(nm) in THREE for nm in names), "unmapped residue name"
    aa = torch.tensor([AA.index(THREE[str(nm)]) for nm in names], dtype=torch.long)
    ref = compute_accessibility(st, method="relative_sasa", probe_radius=1.4).values("relative")
    return st, coords, elem, res, aa, n_res, torch.tensor(np.nan_to_num(ref), dtype=torch.float64), np.isfinite(ref)


def cap_fraction(Ra, Rb, d):
    """Exact fraction of a sphere of radius Ra (centre distance d) lying inside a sphere of radius Rb."""
    if d >= Ra + Rb:
        return 0.0
    if d + Ra <= Rb:
        return 1.0
    c = (d * d + Ra * Ra - Rb * Rb) / (2 * d * Ra)
    return float((1.0 - c) / 2.0)


def two_atoms(sep, elem=0, direction=(1.0, 0.0, 0.0)):
    v = torch.tensor(direction, dtype=torch.float64)
    v = v / v.norm()
    x = torch.stack([torch.zeros(3, dtype=torch.float64), sep * v])
    return x, torch.tensor([elem, elem]), torch.tensor([0, 1])


def main():
    torch.manual_seed(0)
    m = SoftShrakeRupley(n_points=256, max_asa=accessfold_max_asa())
    print(f"model: {parameter_count(m)} parameters, 256 probe points, width {float(m.width()):.3f} A\n")
    ents = train_entries(2)
    if not ents:
        sys.exit("no train-role proteins with a cached mmCIF")
    name, meta = ents[0]
    st, x, elem, res, aa, n_res, ref, ok = load(meta)
    sel = res < 20
    xs, es, rs, aas = x[sel].clone(), elem[sel], res[sel], aa[:20]
    print(f"{name}: {len(x)} heavy atoms, {n_res} residues, slice {int(sel.sum())} atoms\n")

    with torch.no_grad():
        y0 = m(xs, es, rs, aas, 20)
        y1 = m(xs + torch.tensor([13.0, -7.0, 29.0], dtype=torch.float64), es, rs, aas, 20)
    check("T1 translation invariance", float((y1 - y0).abs().max()) < 1e-9,
          f"max |dy| = {float((y1 - y0).abs().max()):.3e}")

    print("\nT2 rotation invariance (approximate by construction; output AND gradient)")
    q = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
    q = q * torch.sign(torch.det(q))
    for k in (64, 128, 256, 512):
        mk = SoftShrakeRupley(n_points=k, max_asa=accessfold_max_asa())
        with torch.no_grad():
            tgt = dict(mk.named_parameters())
            for nm_, pb in m.named_parameters():
                tgt[nm_].copy_(pb)
        za, zb = xs.clone().requires_grad_(True), (xs @ q.T).clone().requires_grad_(True)
        a, b = mk(za, es, rs, aas, 20), mk(zb, es, rs, aas, 20)
        (ga,) = torch.autograd.grad(a.sum(), za)
        (gb,) = torch.autograd.grad(b.sum(), zb)
        dy = float((a - b).abs().max())
        dg = float((ga - gb @ q).pow(2).sum(-1).sqrt().max())     # gradient is a vector: rotate it back
        print(f"     K={k:>4}  max |dy| = {dy:.3e}   max |dg| = {dg:.3e}")

    perm = torch.randperm(int(sel.sum()))
    with torch.no_grad():
        y3 = m(xs[perm], es[perm], rs[perm], aas, 20)
    check("\nT3 permutation invariance", float((y3 - y0).abs().max()) < 1e-9,
          f"max |dy| = {float((y3 - y0).abs().max()):.3e}")

    z = xs.clone().requires_grad_(True)
    L = m(z, es, rs, aas, 20).pow(2).sum()
    (g,) = torch.autograd.grad(L, z)
    rng = np.random.default_rng(0)
    idx = [(int(i), int(j)) for i, j in zip(rng.integers(0, len(xs), 10), rng.integers(0, 3, 10))]
    best = 1e9
    for h in (1e-4, 1e-3):
        num, ana = [], []
        for i, j in idx:
            xp, xm = xs.clone(), xs.clone()
            xp[i, j] += h; xm[i, j] -= h
            with torch.no_grad():
                num.append((float(m(xp, es, rs, aas, 20).pow(2).sum()) -
                            float(m(xm, es, rs, aas, 20).pow(2).sum())) / (2 * h))
            ana.append(float(g[i, j]))
        rel = np.abs(np.array(num) - np.array(ana)).max() / max(np.abs(ana).max(), 1e-12)
        best = min(best, rel)
        print(f"T4 gradient vs FD   h={h:<8} max rel err = {rel:.3e}")
    check("T4 gradients", best < 1e-3, f"best rel err {best:.3e}")

    # --- T5 cutoff boundary: place a neighbour exactly at the cutoff and step it across ---
    print("\nT5 cutoff boundary (neighbour stepped across the 12.0 A mask edge)")
    jumps = []
    for off in (-1e-6, 0.0, 1e-6):
        xb, eb, rb = two_atoms(m.cutoff + off)
        with torch.no_grad():
            jumps.append(float(m.soft_sr(xb, eb, rb, 2).sum()))
    span = max(jumps) - min(jumps)
    zb = two_atoms(m.cutoff - 1e-6)[0].requires_grad_(True)
    gb1 = torch.autograd.grad(m.soft_sr(zb, eb, rb, 2).sum(), zb)[0].abs().max()
    zc = two_atoms(m.cutoff + 1e-6)[0].requires_grad_(True)
    gb2 = torch.autograd.grad(m.soft_sr(zc, eb, rb, 2).sum(), zc)[0].abs().max()
    scale = 4 * np.pi * (VDW["C"] + PROBE) ** 2                      # one atom's full sphere, ~121 A^2
    rel_jump = span / scale
    check("T5 cutoff step negligible vs the quantity", rel_jump < 1e-6,
          f"jump {span:.2e} A^2 = {rel_jump:.1e} of a full sphere; |grad| "
          f"{float(gb1):.1e} / {float(gb2):.1e}  (a hard mask HAS a step; it must be negligible, not absent)")

    # --- T6 physics unit cases, against analytic spherical caps ---
    print("\nT6 physics unit cases (hard indicator vs analytic; 256 probe points)")
    R = VDW["C"] + PROBE
    full = 4 * np.pi * R ** 2
    xi = torch.zeros(1, 3, dtype=torch.float64)
    with torch.no_grad():
        iso = float(m.hard_sr(xi, torch.tensor([0]), torch.tensor([0]), 1))
    check("   isolated atom = 4*pi*R^2", abs(iso - full) / full < 0.02, f"{iso:.2f} vs {full:.2f} A^2")

    sep = 3.0
    xb, eb, rb = two_atoms(sep)
    with torch.no_grad():
        got = float(m.hard_sr(xb, eb, rb, 2)[0])
    want = full * (1 - cap_fraction(R, R, sep))
    check("   one occluder = analytic cap", abs(got - want) / want < 0.03, f"{got:.2f} vs {want:.2f} A^2")

    # two neighbours: opposite directions (disjoint caps) vs same direction (overlapping caps)
    v = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    u = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    opp = torch.stack([torch.zeros(3, dtype=torch.float64), sep * v, -sep * v])
    sam = torch.stack([torch.zeros(3, dtype=torch.float64), sep * v, sep * 0.5 * v + 0.1 * u])
    e3, r3 = torch.zeros(3, dtype=torch.long), torch.arange(3)
    with torch.no_grad():
        a_opp = float(m.hard_sr(opp, e3, r3, 3)[0])
        a_sam = float(m.hard_sr(sam, e3, r3, 3)[0])
    want_opp = full * (1 - 2 * cap_fraction(R, R, sep))
    check("   two opposite occluders = two caps", abs(a_opp - want_opp) / want_opp < 0.05,
          f"{a_opp:.2f} vs {want_opp:.2f} A^2")
    check("   overlapping occluders occlude less than two disjoint", a_sam > a_opp + 1.0,
          f"same-side {a_sam:.2f} > opposite {a_opp:.2f} A^2  (directional, not a count)")

    far = torch.stack([torch.zeros(3, dtype=torch.float64), sep * v, 11.0 * u])
    with torch.no_grad():
        a_far = float(m.soft_sr(far, e3, r3, 3)[0])
        a_two = float(m.soft_sr(xb, eb, rb, 2)[0])
    check("   distant neighbour changes nothing", abs(a_far - a_two) < 1e-9,
          f"|d| = {abs(a_far - a_two):.3e} A^2")

    # EXACTLY duplicated coordinates. Near-identical occluders legitimately change the covered area, so
    # only exact duplicates test count-independence as such. The earlier version used 0.001*j offsets and
    # its pass did NOT validate this property.
    ident = torch.cat([torch.zeros(1, 3, dtype=torch.float64)] + [(sep * v)[None, :]] * 16)
    with torch.no_grad():
        a_ident = float(m.soft_sr(ident, torch.zeros(17, dtype=torch.long), torch.arange(17), 17)[0])
    check("   16 EXACTLY duplicated occluders == 1", abs(a_ident - a_two) < 1e-9,
          f"|d| = {abs(a_ident - a_two):.2e} A^2  (count-independence, numerical tolerance)")

    # --- T7 hard indicator vs the conventional calculation, ABSOLUTE areas ---
    # Criterion is an absolute discrepancy with a QUADRATURE tolerance, not a correlation: with matched
    # radii (Bondi) and matched probe points the two calculations should agree to the quadrature error of
    # the point set, and that error must fall with K. Pearson is reported, never decisive -- an earlier
    # version used Pearson > 0.95 as the criterion, which is not a correctness test.
    print("\nT7 hard indicator vs conventional, ABSOLUTE residue area (A^2), nothing fitted")
    total_ref, _ = residue_sasa(st, probe_radius=1.4)
    aref = np.asarray(total_ref, dtype=float)
    okA = np.isfinite(aref) & (aref > 0)
    mae_k = {}
    for k in (256, 512, 1024):
        mk = SoftShrakeRupley(n_points=k, max_asa=accessfold_max_asa())
        with torch.no_grad():
            hk = mk.hard_sr(x, elem, res, n_res).numpy()      # not `v`: that is the +x direction vector
        mae_k[k] = float(np.abs(hk[okA] - aref[okA]).mean())
        print(f"     K={k:>5}  MAE {mae_k[k]:.3f} A^2   mean ratio {hk[okA].mean() / aref[okA].mean():.4f}"
              f"   slope {np.polyfit(aref[okA], hk[okA], 1)[0]:.4f}"
              f"   Pearson {np.corrcoef(hk[okA], aref[okA])[0, 1]:+.5f}")
    # tolerance: 2 A^2 at K=256 is ~3% of the 58 A^2 mean residue area, and must FALL with K
    check("T7 hard == conventional within quadrature",
          mae_k[256] < 2.0 and mae_k[1024] < mae_k[256],
          f"MAE {mae_k[256]:.3f} -> {mae_k[1024]:.3f} A^2 as K goes 256 -> 1024")

    # soft vs hard, as a function of width: the smoothing bias must vanish as w -> 0
    print("\nT7b smoothing bias: soft vs hard at the same K (relative units)")
    with torch.no_grad():
        hard_rel = (m.hard_sr(x, elem, res, n_res) / m.max_asa[aa]).numpy()
        rr = ref.numpy()
        for wv in (0.35, 0.20, 0.10, 0.05):
            m.log_w.data = torch.tensor(float(np.log(wv)), dtype=torch.float64)
            sv = (m.soft_sr(x, elem, res, n_res) / m.max_asa[aa]).numpy()
            print(f"     w={wv:<5} soft-hard bias {float((sv[ok] - hard_rel[ok]).mean()):+.4f}"
                  f"   soft MAE vs conventional {float(np.abs(sv[ok] - rr[ok]).mean()):.4f}")
        m.log_w.data = torch.tensor(float(np.log(0.35)), dtype=torch.float64)
    print(f"     hard   MAE vs conventional {float(np.abs(hard_rel[ok] - rr[ok]).mean()):.4f}"
          f"   bias {float((hard_rel[ok] - rr[ok]).mean()):+.4f}"
          f"   calib slope {float(np.polyfit(rr[ok], hard_rel[ok], 1)[0]):.3f}")

    # --- T7c tie gradients: a true min is NOT differentiable at ties. Measure how much that matters. ---
    print("\nT7c gradient routing at ties (a known limitation of min, not a bug)")
    print("     NOTE: the mirror-symmetry statistic below is CONFOUNDED -- the Fibonacci point grid is not")
    print("     itself symmetric under x -> -x, so a nonzero value mixes grid asymmetry with tie routing")
    print("     and does not isolate either. The near-tie fraction is the interpretable number.")
    xt = torch.stack([torch.zeros(3, dtype=torch.float64), sep * v, -sep * v]).requires_grad_(True)
    gt = torch.autograd.grad(m.soft_sr(xt, e3, r3, 3)[0], xt)[0]
    sym = float((gt[1] + gt[2]).abs().max())       # exact mirror symmetry -> the two ties must share evenly
    print(f"     symmetric tie, |g1 + g2| = {sym:.3e}  (0 means the tie was split, not routed to one atom)")
    with torch.no_grad():
        gapall = (torch.cdist((x[:, None, :] + (m.radii(elem) + PROBE)[:, None, None]
                               * m.sphere[None, :, :]).reshape(-1, 3), x)
                  - (m.radii(elem) + PROBE)[None, :])
        srt = gapall.sort(dim=1).values
        near_tie = float(((srt[:, 1] - srt[:, 0]) < 1e-3).to(torch.float64).mean())
    print(f"     probe points whose two nearest occluders are within 1e-3 A: {100 * near_tie:.3f}%"
          f"   (practical significance on a real protein)")

    # --- T8 chunked vs unchunked, value and gradient ---
    za = xs.clone().requires_grad_(True); zb2 = xs.clone().requires_grad_(True)
    va = m.soft_sr(za, es, rs, 20, chunk=None)
    vb = m.soft_sr(zb2, es, rs, 20, chunk=7)
    (gva,) = torch.autograd.grad(va.sum(), za)
    (gvb,) = torch.autograd.grad(vb.sum(), zb2)
    check("\nT8 chunked == unchunked (value and gradient)",
          float((va - vb).abs().max()) < 1e-10 and float((gva - gvb).abs().max()) < 1e-10,
          f"dv {float((va - vb).abs().max()):.2e}  dg {float((gva - gvb).abs().max()):.2e}")

    # --- T9 head monotonicity ---
    with torch.no_grad():
        grid = torch.linspace(0, 1, 101, dtype=torch.float64)
        bad = 0
        for a_i in range(len(AA)):
            oh = torch.zeros(101, len(AA), dtype=torch.float64); oh[:, a_i] = 1.0
            out = grid + m.head(grid, oh)          # head(rel, onehot) since the monotone rewrite
            bad += int((out.diff() < 0).sum())
    check("T9 head monotone in exposure", bad == 0,
          f"{bad} decreasing steps over {20 * 100} (more occlusion must not raise accessibility)")

    # --- T10 tiny-subset overfit ---
    # The loss is the SUM over proteins of per-protein MSE. It is NOT an MAE and must never be compared
    # against one. Geometry-only and fitted predictions are reported below in IDENTICAL metrics, so the
    # learned head has to demonstrate added value over the unfitted geometric calculation.
    print("\nT10 tiny-subset overfit (2 proteins, 60 steps); loss = sum of per-protein MSE")
    data = [load(mt)[1:] for _, mt in ents]

    def panel_metrics():
        "MAE, signed bias and MSE of the FITTED model, pooled over the subset."
        e = np.concatenate([(m(x2, e2, r2, a2, n2)[torch.tensor(o2)]
                             - f2[torch.tensor(o2)]).detach().numpy()
                            for x2, e2, r2, a2, n2, f2, o2 in data])
        return float(np.abs(e).mean()), float(e.mean()), float((e ** 2).mean())

    def geometry_only_metrics():
        "Same metrics for the UNFITTED geometric calculation: soft-SR / max_asa, head bypassed."
        e = np.concatenate([((m.soft_sr(x2, e2, r2, n2) / m.max_asa[a2])[torch.tensor(o2)]
                             - f2[torch.tensor(o2)]).detach().numpy()
                            for x2, e2, r2, a2, n2, f2, o2 in data])
        return float(np.abs(e).mean()), float(e.mean()), float((e ** 2).mean())

    g_mae, g_bias, g_mse = geometry_only_metrics()
    p_mae, p_bias, p_mse = panel_metrics()
    print(f"     before fit  geometry-only  MAE {g_mae:.4f}  bias {g_bias:+.4f}  MSE {g_mse:.6f}")
    print(f"     before fit  with head      MAE {p_mae:.4f}  bias {p_bias:+.4f}  MSE {p_mse:.6f}")
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    first = None
    for step in range(60):
        opt.zero_grad()
        tot = 0.0
        for x2, e2, r2, a2, n2, f2, o2 in data:
            p2 = m(x2, e2, r2, a2, n2)
            tot = tot + ((p2[torch.tensor(o2)] - f2[torch.tensor(o2)]) ** 2).mean()
        tot.backward(); opt.step()
        first = float(tot) if first is None else first
        if step % 20 == 0 or step == 59:
            print(f"     step {step:>3}  loss {float(tot):.6f}")
    f_mae, f_bias, f_mse = panel_metrics()
    print(f"     after fit   geometry-only  MAE {g_mae:.4f}  bias {g_bias:+.4f}  MSE {g_mse:.6f}   (unchanged "
          f"reference; w is a fitted parameter so this moves only if w moved)")
    print(f"     after fit   with head      MAE {f_mae:.4f}  bias {f_bias:+.4f}  MSE {f_mse:.6f}")
    print(f"     added value of the head: MAE {g_mae:.4f} -> {f_mae:.4f} "
          f"({'better' if f_mae < g_mae else 'NO BETTER'} than geometry alone, same metric, same subset)")
    check("T10 tiny-subset overfit", float(tot) < 0.5 * first,
          f"loss (sum of per-protein MSE) {first:.6f} -> {float(tot):.6f}; "
          f"fitted MAE {f_mae:.4f} vs geometry-only {g_mae:.4f}")

    print("\n" + ("ALL CHECKS PASS" if not F else f"FAILED: {', '.join(F)}"))
    return 1 if F else 0


if __name__ == "__main__":
    sys.exit(main())
