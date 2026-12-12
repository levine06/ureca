#!/usr/bin/env python
"""Checks for `torsion_lever.py`, on a synthetic chain built with ideal internal geometry.

Three assertions, all independent of OpenFold3 and of the Stage 5 surrogate:

  1. a torsion step preserves every bond length and bond angle exactly (to floating point), which is the whole point of
     changing the lever;
  2. `torsion_gradient` agrees with a central finite difference of the true rotation, i.e. the O(N) triple-product
     derivation is right;
  3. `predict_ca_displacement` agrees with the real displacement to first order, so the step-scaling it is used for is sound.

    python stage6/scripts/test_torsion_lever.py
"""
import torch
from torsion_lever import (apply_torsions, downstream_masks, predict_ca_displacement, torsion_gradient)

torch.manual_seed(0)
R = 12                                      # residues
IDEAL = dict(N_CA=1.458, CA_C=1.525, C_N=1.329, C_O=1.231, CA_CB=1.521)


def place(a, b, c, bond, angle, tors):
    """NeRF: position D from A,B,C with |CD|=bond, angle BCD, dihedral ABCD."""
    bc = (c - b) / (c - b).norm()
    nv = torch.cross(b - a, bc, dim=-1)
    nv = nv / nv.norm()
    m = torch.stack([bc, torch.cross(nv, bc, dim=-1), nv], dim=-1)
    d = torch.tensor([-bond * torch.cos(angle), bond * torch.sin(angle) * torch.cos(tors),
                      bond * torch.sin(angle) * torch.sin(tors)], dtype=torch.float64)
    return c + m @ d


def build():
    """A chain of R residues with atoms N, CA, C, O, CB and random but ideal-geometry torsions."""
    t = lambda d: torch.tensor(d * 3.14159265358979 / 180.0, dtype=torch.float64)
    xyz, names, tok = [], [], []
    p = [torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64),
         torch.tensor([IDEAL["N_CA"], 0.0, 0.0], dtype=torch.float64), None]
    p[2] = place(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), p[0], p[1], IDEAL["CA_C"], t(111.0), t(0.0))
    for i in range(R):
        if i == 0:
            n, ca, c = p
        else:
            n = place(prev_n, prev_ca, prev_c, IDEAL["C_N"], t(116.2), t(180.0))           # omega trans
            ca = place(prev_ca, prev_c, n, IDEAL["N_CA"], t(121.7), t(float(torch.rand(1) * 360 - 180)))
            c = place(prev_c, n, ca, IDEAL["CA_C"], t(111.0), t(float(torch.rand(1) * 360 - 180)))
        o = place(n, ca, c, IDEAL["C_O"], t(120.8), t(float(torch.rand(1) * 360 - 180)))
        cb = place(c, n, ca, IDEAL["CA_CB"], t(110.5), t(float(torch.rand(1) * 360 - 180)))
        for nm, v in (("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", cb)):
            xyz.append(v); names.append(nm); tok.append(i)
        prev_n, prev_ca, prev_c = n, ca, c
    return torch.stack(xyz), names, torch.tensor(tok)


def bonds_angles(x, ca_i, n_i, c_i):
    """Every covalent bond length and bond angle the chain has, as one flat vector."""
    lens = [(x[n_i] - x[ca_i]).norm(dim=-1), (x[ca_i] - x[c_i]).norm(dim=-1),
            (x[c_i][:-1] - x[n_i][1:]).norm(dim=-1)]
    def ang(a, b, c):
        u, v = a - b, c - b
        return torch.acos(((u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))).clamp(-1, 1))
    angs = [ang(x[n_i], x[ca_i], x[c_i]), ang(x[ca_i][:-1], x[c_i][:-1], x[n_i][1:]),
            ang(x[c_i][:-1], x[n_i][1:], x[ca_i][1:])]
    return torch.cat(lens + angs)


x, names, tok = build()
present = torch.ones(len(names), dtype=torch.bool)
pick = lambda w: torch.tensor([j for j, nm in enumerate(names) if nm == w])
ca_i, n_i, c_i = pick("CA"), pick("N"), pick("C")
phi_m, psi_m = downstream_masks(tok, names, R, present)

# ---- 1. geometry is preserved exactly -------------------------------------------------------------------------------
dphi, dpsi = torch.randn(R, dtype=torch.float64) * 0.3, torch.randn(R, dtype=torch.float64) * 0.3
y = apply_torsions(x.clone(), ca_i, n_i, c_i, phi_m, psi_m, dphi, dpsi)
dev = (bonds_angles(y, ca_i, n_i, c_i) - bonds_angles(x, ca_i, n_i, c_i)).abs().max()
moved = (y[ca_i] - x[ca_i]).norm(dim=-1).mean()
print(f"1. max bond-length/angle change {float(dev):.3e}   (C-alpha moved {float(moved):.2f} A on average)")
assert dev < 1e-9, dev

# ---- 2. analytic torsion gradient vs central finite difference -------------------------------------------------------
target = x[ca_i] + torch.randn(R, 3, dtype=torch.float64) * 0.5
loss = lambda c: ((c - target) ** 2).sum()
g = 2.0 * (x[ca_i] - target)
ga, gb = torsion_gradient(x[ca_i], x[n_i], x[c_i], g, torch.ones(R, dtype=torch.bool))
eps, errs = 1e-6, []
for k in (0, 1, R // 2, R - 2, R - 1):
    for which, analytic in (("phi", ga), ("psi", gb)):
        z = torch.zeros(R, dtype=torch.float64); z[k] = eps
        a, b = (z, torch.zeros(R, dtype=torch.float64)) if which == "phi" else (torch.zeros(R, dtype=torch.float64), z)
        lp = loss(apply_torsions(x.clone(), ca_i, n_i, c_i, phi_m, psi_m, a, b)[ca_i])
        lm = loss(apply_torsions(x.clone(), ca_i, n_i, c_i, phi_m, psi_m, -a, -b)[ca_i])
        fd = float((lp - lm) / (2 * eps))
        errs.append(abs(fd - float(analytic[k])) / max(abs(fd), 1e-9))
print(f"2. max relative error vs finite difference {max(errs):.3e}")
assert max(errs) < 1e-5, max(errs)

# ---- 3. first-order displacement prediction --------------------------------------------------------------------------
sm = 1e-4
dphi, dpsi = torch.randn(R, dtype=torch.float64) * sm, torch.randn(R, dtype=torch.float64) * sm
pred = predict_ca_displacement(x[ca_i], x[n_i], x[c_i], dphi, dpsi)
true = apply_torsions(x.clone(), ca_i, n_i, c_i, phi_m, psi_m, dphi, dpsi)[ca_i] - x[ca_i]
rel = float((pred - true).norm(dim=-1).max() / true.norm(dim=-1).max())
print(f"3. first-order displacement relative error {rel:.3e}")
assert rel < 1e-3, rel

print("\nall three checks passed")

# ---- 4. the real AccessGuidance.torsion_step code path ----------------------------------------------------------------
# Exercises the method the diffusion hook actually calls: descent direction, first-order scaling, the correction loop
# against the true rotation, and superposition. No OpenFold3 and no checkpoint are involved.
import pathlib, tempfile                                                        # noqa: E402
from guide_diffusion import AccessGuidance                                      # noqa: E402

cm = torch.ones(R, dtype=torch.bool)
gd = AccessGuidance(torch.zeros(R, dtype=torch.float64), cm, cm,
                    pathlib.Path(tempfile.mkdtemp()), "TEST_A", 0.1, "const", 0.3, "A" * R)
gd.lever = "torsion"
gd.ca_idx, gd.n_idx, gd.c_idx = ca_i, n_i, c_i
gd.tok_all = tok
gd.phi_mask, gd.psi_mask = phi_m, psi_m
gd.atom_cmask = torch.zeros(len(names), dtype=torch.bool); gd.atom_cmask[ca_i[cm]] = True

torch.manual_seed(1)
g = torch.randn(R, 3, dtype=torch.float64)
before = bonds_angles(x, ca_i, n_i, c_i)
print()
for target in (0.01, 0.05, 0.20, 1.00):
    d, got = gd.torsion_step(x, g, target)
    assert d is not None, f"torsion_step returned None at target {target}"
    y = x + d
    dev = float((bonds_angles(y, ca_i, n_i, c_i) - before).abs().max())
    err = abs(got - target) / target
    print(f"4. target {target:5.2f} A -> achieved {got:6.4f} A  (err {err:6.2%})   max geometry change {dev:.2e}")
    assert err < 0.02, (target, got)
    assert dev < 1e-9, dev

print("\ntorsion_step check passed")
