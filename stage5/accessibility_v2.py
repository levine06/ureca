"""Differentiable accessibility, v2: side-chain aware.

Why v2 exists. v1 is a soft C-alpha coordination number, rho_i = sum_j sigmoid((r0 - d_ij)/tau), mapped through a
logistic. It validates well AS AN ESTIMATOR (validation Pearson 0.837, MAE 0.101) but has two properties that Stage 6
showed to be disqualifying as a guidance objective:

  * it is blind to residue identity. Burial is a side-chain packing phenomenon; a Gly and a Trp at the same C-alpha
    coordination get the same predicted accessibility, though their maximum SASA differs by ~150 A^2.
  * side-chain torsions carry EXACTLY ZERO gradient, because chi angles do not move C-alpha. The only lever v1 offers is
    moving backbone atoms relative to each other -- which is why Stage 6 pilots 1-4 strained bonds, and why pilot 5's
    geometry-exact torsion lever was restricted to backbone phi/psi and still degraded structures.

v2 therefore reads the SIDE-CHAIN CENTROID as well as C-alpha, and weights each neighbour by its residue type. The
centroid moves when chi moves, so chi angles acquire a non-zero gradient for the first time: accessibility can then be
changed by rotating a side chain, at fixed backbone, which is how it is actually changed in a real protein.

    rho_i = sum_{j != i} w_{t(j)} sigmoid((r0 - d^SC_ij) / tau)  +  u sum_{j != i} sigmoid((r1 - d^CA_ij) / tau)
    a_i   = sigmoid((b + beta_{t(i)} - rho_i) / s)

`w` and `beta` are per-residue-type (20 each); r0, r1, tau, s, b, u are scalars; 45 parameters in all, fitted on the 30
development proteins only, exactly as v1 was. The parameterisation NESTS v1: w = 0, u = 1, r1 = 8.65 reproduces it, so a
fitted v2 cannot validate worse than v1 except through optimisation failure.
"""
import torch
import torch.nn as nn

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {c: i for i, c in enumerate(AA)}
BACKBONE = {"N", "CA", "C", "O", "OXT"}


def residue_types(sequence):
    """(N,) long tensor of 0-19 indices; anything unknown maps to Gly, the least side-chain-bearing residue."""
    return torch.tensor([AA_INDEX.get(c, AA_INDEX["G"]) for c in sequence], dtype=torch.long)


class AccessibilityV2(nn.Module):
    """Side-chain aware accessibility. Call with (ca, sc, aa) -> (N,) in (0, 1)."""

    def __init__(self):
        super().__init__()
        # Initialised AT v1: the side-chain channel starts switched off (w = 0 via log-space weights at -inf is not
        # differentiable, so softplus(-6) ~ 0.0025) and the C-alpha channel starts at v1's calibrated values.
        self.r0 = nn.Parameter(torch.tensor(6.5))
        self.r1 = nn.Parameter(torch.tensor(8.65))
        self.log_tau = nn.Parameter(torch.tensor(0.0))       # tau = 1.0
        self.log_s = nn.Parameter(torch.tensor(1.2176))      # s = 3.379
        self.b = nn.Parameter(torch.tensor(9.022))
        self.log_u = nn.Parameter(torch.tensor(0.5413))      # softplus -> 1.0
        self.w_raw = nn.Parameter(torch.full((20,), -6.0))   # softplus -> ~0.0025, i.e. v1
        self.beta = nn.Parameter(torch.zeros(20))

    def density(self, ca, sc, aa):
        tau = self.log_tau.exp().clamp_min(1e-3)
        w = nn.functional.softplus(self.w_raw)[aa]           # (N,) weight of each neighbour j by ITS residue type
        c_sc = torch.sigmoid((self.r0 - torch.cdist(sc, sc)) / tau)
        c_ca = torch.sigmoid((self.r1 - torch.cdist(ca, ca)) / tau)
        c_sc = c_sc - torch.diag_embed(c_sc.diagonal())
        c_ca = c_ca - torch.diag_embed(c_ca.diagonal())
        return (c_sc * w[None, :]).sum(-1) + nn.functional.softplus(self.log_u) * c_ca.sum(-1)

    def forward(self, ca, sc, aa):
        s = self.log_s.exp().clamp_min(1e-3)
        return torch.sigmoid((self.b + self.beta[aa] - self.density(ca, sc, aa)) / s)


def sidechain_centroid(atoms, ca):
    """Mean of the side-chain heavy atoms of each residue; C-alpha where a residue has none (Gly, or unresolved).

    `atoms` is a list of (N, 3) tensors plus names; see the loader in fit_accessibility_v2.py. Kept separate from the
    model so that the model itself is a pure function of coordinates and therefore differentiable end to end.
    """
    out = ca.clone()
    for i, xs in enumerate(atoms):
        if len(xs):
            out[i] = torch.stack(xs).mean(0)
    return out
