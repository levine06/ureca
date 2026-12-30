#!/usr/bin/env python
"""Stage 5 v3 (PROTOTYPE): a differentiable, directionally-aware accessibility forward model.

WHY THIS ARCHITECTURE. v1 and v2 are sums of *radial* kernels: accessibility is a function of how many
neighbours lie within some distance. A radial sum cannot represent *where* the neighbours are, so it cannot
represent occlusion -- two atoms on the same side of a residue occlude it no more than one, and a residue can
lower its predicted error by adjusting neighbour distances whether or not its true surface changed. That is
the defect measured in `stage6/DENOISER_PILOT_RESULTS.md` section 12. Being a neural network fixes nothing by
itself; the directional information has to enter through the FEATURES.

So the prototype is a **soft Shrake-Rupley**: the conventional calculation with its one non-differentiable
step replaced. Shrake-Rupley puts K probe points on a sphere of radius (r_a + probe) around each atom and
counts how many are inside a neighbour's expanded sphere. The count is a hard indicator; here it is a
sigmoid, which is the only change:

    hard:  exposed(p) = 1 if min_j (|p - x_j| - (r_j + probe)) > 0   else 0
    soft:  exposed(p) = sigmoid( min_j (|p - x_j| - (r_j + probe)) / w )

The minimum is a TRUE min, not a log-sum-exp softmin. This matters and was got wrong once. A softmin
-tau*logsumexp(-gap/tau) equals min(gap) - tau*log(N_effective), so it drifts with the NUMBER of neighbours
even when the nearest surface clearance is unchanged: measured, 16 neighbours at an identical clearance of
0.5 A took predicted exposure from 0.807 to 0.207. That is neighbour-count sensitivity -- exactly the radial
density dependence this architecture exists to remove -- so it would have rebuilt v2's defect in a new form.
A true min is count-independent by construction (adding neighbours that are further away changes nothing at
all), reaches the hard Shrake-Rupley indicator exactly as w -> 0, and needs only ONE width parameter rather
than a softmin temperature and a sigmoid width. Its gradient flows to the nearest occluder per probe point,
as max-pooling does.

Exposure is then a genuine solid-angle fraction, so a neighbour only occludes the directions it actually
covers. Per-atom areas are summed to per-residue and divided by the residue type's reference maximum, giving
ONE ACCESSIBILITY VALUE PER RESIDUE -- the brief's output, from atom-level inputs, needing no atom-level
experimental measurement.

Learned parameters are deliberately few (the point is the geometry, not the capacity):
  * `log_w`           -- occlusion width, 1 parameter, positive by construction (exp), clamped to [0.02, 2.0]
  * `dr`              -- a per-element radius offset, one per entry of ELEMENTS
  * `head`            -- a small MLP on [soft-SR estimate, residue one-hot] -> relative SASA, ~2k parameters,
                         The prediction is `softplus(log_s) * rel + head(rel, type)`, so the total slope in
                         exposure is `softplus(log_s) + head'` -- strictly positive, hence monotone, but NOT
                         bounded below by 1, so a contraction such as the affine baseline's 0.987 is
                         representable.
                         MONOTONE IN EXPOSURE BY CONSTRUCTION: the exposure-dependent path carries
                         non-negative weights (softplus-parameterised) and a monotone activation, so more
                         occlusion can never raise predicted accessibility. A non-negative output layer alone
                         would NOT be enough -- the whole exposure path must be monotone, and the previous
                         SiLU activation is itself non-monotone (its minimum is at x = -1.278). T9 stays as a
                         regression check anyway: the constraint is easy to break silently in a later edit.

ROTATION INVARIANCE IS APPROXIMATE, BY CONSTRUCTION. Sphere points are a fixed set of offsets, so rotating
the structure does not rotate the point grid with it; the residual is the same discretisation artefact the
conventional algorithm has, and it falls with K. `test_forward_model_v3.py` MEASURES it rather than assuming
it. Translation invariance is exact (only differences of coordinates enter).

PROTOTYPE. Not fitted, not evaluated, not compared with v2. Criteria for that are frozen in
FORWARD_MODEL_PLAN.md and are not restated here.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

# van der Waals radii, A. Shrake-Rupley convention (Shrake & Rupley 1973 J Mol Biol 79:351).
# Bondi radii, matching `accessfold.accessibility.radii.RADII_TABLES["bondi"]` exactly -- the table the
# TARGET is computed with. SE is present because selenomethionine structures are real in this dataset
# (4DXZ_A's deposited chain carries 2 SE atoms where its OpenFold3 prediction carries S); dropping an
# element rather than giving it a radius would silently remove an occluder and overestimate exposure.
VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "P": 1.80}
ELEMENTS = ("C", "N", "O", "S", "SE", "P", "H")
PROBE = 1.4

# Tien et al. 2013 (PLoS ONE 8:e80635) theoretical maximum ASA per residue, A^2 -- the denominator that turns
# absolute area into RELATIVE accessibility, matching what Stage 3 computes.
MAX_ASA = dict(A=129.0, R=274.0, N=195.0, D=193.0, C=167.0, E=223.0, Q=225.0, G=104.0, H=224.0, I=197.0,
               L=201.0, K=236.0, M=224.0, F=240.0, P=159.0, S=155.0, T=172.0, W=285.0, Y=263.0, V=174.0)
AA = "ACDEFGHIKLMNPQRSTVWY"


def fibonacci_sphere(k: int) -> torch.Tensor:
    """k near-uniform unit vectors. Deterministic, so the point grid is identical across runs and models."""
    i = torch.arange(k, dtype=torch.float64) + 0.5
    phi = torch.acos(1.0 - 2.0 * i / k)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return torch.stack([torch.cos(theta) * torch.sin(phi),
                        torch.sin(theta) * torch.sin(phi),
                        torch.cos(phi)], dim=-1)


class SoftShrakeRupley(nn.Module):
    """Differentiable per-residue relative SASA from atom coordinates.

    forward(coords, elem_idx, res_idx, aa_idx, n_res) -> (n_res,) predicted relative SASA.
      coords    (n_atom, 3) float64, heavy atoms only
      elem_idx  (n_atom,)   long, index into ELEMENTS
      res_idx   (n_atom,)   long, residue index of each atom
      aa_idx    (n_res,)    long, index into AA
    """

    def __init__(self, n_points: int = 64, tau: float = 0.35, hidden: int = 32, cutoff: float = 12.0,
                 max_asa=None):
        """`max_asa` SHOULD be the reference table the TARGET uses. Defaulting to the published Tien et al.
        values while the target is normalised by accessfold's own Gly-X-Gly table introduces a systematic
        scale error (measured: the two differ by ~2% per residue type). Pass the matching table."""
        super().__init__()
        self.register_buffer("sphere", fibonacci_sphere(n_points))
        self.register_buffer("max_asa", torch.tensor([MAX_ASA[c] for c in AA], dtype=torch.float64)
                             if max_asa is None else torch.as_tensor(max_asa, dtype=torch.float64))
        self.log_w = nn.Parameter(torch.tensor(float(np.log(tau)), dtype=torch.float64))
        self.dr = nn.Parameter(torch.zeros(len(ELEMENTS), dtype=torch.float64))
        # exposure path: weights forced non-negative. residue-type path: free (constant in exposure).
        self.w_exp = nn.Parameter(torch.full((hidden,), -2.0, dtype=torch.float64))
        self.w_aa = nn.Parameter(torch.zeros(hidden, len(AA), dtype=torch.float64))
        self.b1 = nn.Parameter(torch.zeros(hidden, dtype=torch.float64))
        # Learnable POSITIVE slope on the geometric estimate. Without it the model is rel + head(rel),
        # and since the head is constrained non-decreasing the total slope d(out)/d(rel) = 1 + head' is
        # at least 1. The affine calibration that works best on held-out proteins has slope 0.987, a
        # CONTRACTION, which that parameterisation provably cannot represent -- it would have handicapped
        # the network against a two-scalar baseline for a reason unrelated to capacity.
        # With out = s*rel + head(rel), slope = s + head' > 0: monotone, and free to go below 1.
        self.log_s = nn.Parameter(torch.tensor(0.5413, dtype=torch.float64))   # softplus -> 1.0
        self.w_out = nn.Parameter(torch.full((hidden,), -8.0, dtype=torch.float64))
        self.b2 = nn.Parameter(torch.zeros((), dtype=torch.float64))
        # The monotone head sums `hidden` STRICTLY POSITIVE terms, so it cannot output 0 at init without a
        # compensating bias. Left uncorrected it started at delta ~ +1.13, pinning every prediction at the
        # 1.5 clamp before the first step -- T10 then "passed" merely by climbing back out of that hole.
        # Start the head as a near-identity correction: small output weights, and b2 cancelling the rest.
        with torch.no_grad():
            probe = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
            oh = torch.full((11, len(AA)), 1.0 / len(AA), dtype=torch.float64)
            self.b2.copy_(-self.head(probe, oh).mean())
        self.cutoff = cutoff
        self.n_points = n_points
        self.chunk = 48

    def head(self, rel, onehot):
        """Monotone non-decreasing in `rel` by construction: non-negative weights on the exposure path and a
        monotone activation (softplus). The residue-type path enters only as a bias, constant in `rel`."""
        pre = nn.functional.softplus(self.w_exp)[None, :] * rel[:, None] + onehot @ self.w_aa.T + self.b1
        return (nn.functional.softplus(pre) * nn.functional.softplus(self.w_out)[None, :]).sum(-1) + self.b2

    def width(self):
        """Occlusion width, strictly positive by parameterisation and bounded away from 0 and from over-smoothing."""
        return self.log_w.exp().clamp(0.02, 2.0)

    def radii(self, elem_idx):
        # dtype follows self.dr, not a hardcoded float64: the module must be runnable at a lower
        # precision for the SS9 precision gate to be measurable at all. Exactly float64 when dr is
        # float64, so float64 results are unchanged (bit-identical).
        base = torch.tensor([VDW[e] for e in ELEMENTS], dtype=self.dr.dtype, device=self.dr.device)
        return (base + self.dr.clamp(-0.3, 0.3))[elem_idx]

    def soft_sr(self, coords, elem_idx, res_idx, n_res, chunk=None):
        """Soft Shrake-Rupley absolute area per residue, A^2. No learned head: the geometry alone.

        `compute_mode="donot_use_mm_for_euclid_dist"` is REQUIRED, not a preference. cdist's default
        matrix-multiply path loses about 7e-7 of precision under a large translation, which is enough to flip
        the `d < cutoff` neighbour mask and break translation invariance outright (measured: max |dy| =
        1.8e-01 before this fix, 1.1e-13 after). Any future change here must re-run T1.

        The central atom is excluded by INDEX, not by `d > 0`: two atoms at coincident coordinates would
        otherwise mask each other out.

        Atoms are processed in chunks purely for memory; `chunk=None` runs a single unchunked pass, which
        T7 checks against the chunked path in both value and gradient.
        """
        r = self.radii(elem_idx)
        rp = r + PROBE
        w = self.width()
        n_atom = len(coords)
        chunk = n_atom if chunk is None else chunk
        EXACT = "donot_use_mm_for_euclid_dist"
        FAR = 1.0e6                       # stands in for "no neighbour": never occludes, never gradients

        d = torch.cdist(coords, coords, compute_mode=EXACT)
        eye = torch.eye(n_atom, dtype=torch.bool, device=coords.device)
        near = (d < self.cutoff) & ~eye                       # self excluded by index
        area = 4.0 * np.pi * rp.pow(2) / self.n_points
        sphere = self.sphere.to(coords.dtype)

        exposed = []
        for lo in range(0, n_atom, chunk):
            hi = min(lo + chunk, n_atom)
            pts = coords[lo:hi, None, :] + rp[lo:hi, None, None] * sphere[None, :, :]   # (B, K, 3)
            gap = (torch.cdist(pts.reshape(-1, 3), coords, compute_mode=EXACT)
                   .reshape(hi - lo, self.n_points, n_atom) - rp[None, None, :])        # (B, K, n_atom)
            gap = gap.masked_fill((~near[lo:hi])[:, None, :], FAR)
            nearest = gap.min(dim=2).values                                             # (B, K) TRUE min
            exposed.append(torch.sigmoid(nearest / w).sum(dim=1))
        atom_area = torch.cat(exposed) * area
        out = torch.zeros(n_res, dtype=coords.dtype, device=coords.device)
        return out.index_add(0, res_idx, atom_area)

    def hard_sr(self, coords, elem_idx, res_idx, n_res):
        """The HARD-indicator reference: identical radii and probe points, step function instead of sigmoid.

        Non-differentiable and not for training. It isolates whether a discrepancy against the conventional
        calculation comes from the SMOOTHING or from the geometry, radii, indexing or normalisation -- a
        difference the smoothed version alone cannot attribute.
        """
        with torch.no_grad():
            r = self.radii(elem_idx) + PROBE
            n_atom = len(coords)
            EXACT = "donot_use_mm_for_euclid_dist"
            d = torch.cdist(coords, coords, compute_mode=EXACT)
            near = (d < self.cutoff) & ~torch.eye(n_atom, dtype=torch.bool, device=coords.device)
            area = 4.0 * np.pi * r.pow(2) / self.n_points
            sphere = self.sphere.to(coords.dtype)
            out = torch.zeros(n_res, dtype=coords.dtype, device=coords.device)
            exposed = []
            for lo in range(0, n_atom, self.chunk):
                hi = min(lo + self.chunk, n_atom)
                pts = coords[lo:hi, None, :] + r[lo:hi, None, None] * sphere[None, :, :]
                gap = (torch.cdist(pts.reshape(-1, 3), coords, compute_mode=EXACT)
                       .reshape(hi - lo, self.n_points, n_atom) - r[None, None, :])
                gap = gap.masked_fill((~near[lo:hi])[:, None, :], 1.0e6)
                exposed.append((gap.min(dim=2).values > 0).to(coords.dtype).sum(dim=1))
            return out.index_add(0, res_idx, torch.cat(exposed) * area)

    def forward(self, coords, elem_idx, res_idx, aa_idx, n_res):
        abs_area = self.soft_sr(coords, elem_idx, res_idx, n_res)
        rel = abs_area / self.max_asa[aa_idx]
        onehot = torch.zeros(n_res, len(AA), dtype=coords.dtype, device=coords.device)
        onehot.scatter_(1, aa_idx[:, None], 1.0)
        scale = nn.functional.softplus(self.log_s)
        return (scale * rel + self.head(rel, onehot)).clamp(0.0, 1.5)


def parameter_count(m):
    return sum(p.numel() for p in m.parameters())
