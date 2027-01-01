"""The bounded-update rule and its loss, as a library.

Specification: `stage6/BOUNDED_UPDATE_PREREG.md` SS1-SS3. Nothing here reads a structural outcome.

The update rule and the residue gradient live in ONE place so that the sampler runner
(`stage6/bounded_update_run.py`) and the technical checks (`stage6/bounded_update_checks.py`) exercise
the same code. A check that tested a re-implementation would prove nothing about the run.

    L_sum = SUM over scored residues j of ( a * f_j(x) + b - t_j )^2        <- SUM, not mean
    G_i   = SUM over atoms a in residue i of dL_sum / dx_a                  <- all cross terms retained
    dx_i  = -c * min( ||G_i|| / g_ref , 1 ) * G_i / ||G_i||,  dx_i = 0 when G_i = 0
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from forward_model_v3 import SoftShrakeRupley                               # noqa: E402

# ---- frozen constants (SS1-SS2). Changing any of these changes the experiment. --------------------------------
K, W = 256, 0.10
A_AFF, B_AFF = 0.98688, -0.00677
CAP_C = 0.40                      # angstroms, the CLEAN-COORDINATE (x0) per-residue cap
CAP_TOL = 1e-9                    # ONE declared tolerance on the cap, used by the rule and by its checks.
                                  # |dx| is c * (unit vector), so it carries the rounding of a float64
                                  # normalisation; an exactly-equal test would fail on arithmetic, not on
                                  # a real cap violation. The checks report the achieved excess so the
                                  # margin stays visible instead of hiding inside this number.
ARMS = ("unguided", "mandatory", "bounded", "shuffled")


class UpdateFailure(Exception):
    """Carries an explicit status string. Never swallowed into a silent no-op."""

    def __init__(self, status: str, detail: str = ""):
        super().__init__(f"{status}: {detail}" if detail else status)
        self.status, self.detail = status, detail


def build_model(max_asa, device="cpu", dtype=torch.float64) -> SoftShrakeRupley:
    """V3 geometry at the frozen (w, K). No learned head: SS1 scores `a * f(x) + b` on the geometry."""
    import numpy as np
    m = SoftShrakeRupley(n_points=K, max_asa=max_asa)
    with torch.no_grad():
        m.log_w.copy_(torch.tensor(float(np.log(W)), dtype=torch.float64))
    m = m.to(device=device, dtype=dtype)
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def summed_loss(model, x, elem_idx, res_idx, aa_idx, n_res, target, scored):
    """L_sum of SS1. `scored` is the boolean per-residue mask; `target` the per-residue reference.

    The SUM is deliberate (SS1): it removes the explicit 1/N that would otherwise make the step magnitude
    depend on protein size. It does NOT make the result size-independent, and is not claimed to.
    """
    est = model.soft_sr(x, elem_idx, res_idx, n_res) / model.max_asa[aa_idx]
    y = A_AFF * est + B_AFF
    return ((y[scored] - target[scored]) ** 2).sum()


def residue_gradient(model, x, elem_idx, res_idx, aa_idx, n_res, target, scored):
    """(L_sum, G) with G[i] = SUM of dL_sum/dx_a over the atoms of residue i.

    The sum over a residue's atoms IS the derivative of the total loss with respect to that residue's
    rigid-translation parameter. Taking only the C-alpha atom's gradient, or only the residue's own
    squared residual, would drop the cross-residue occlusion terms and is not in general a descent
    direction for L_sum (SS1).
    """
    with torch.inference_mode(False), torch.enable_grad():
        z = x.detach().clone().to(torch.float64).requires_grad_(True)
        loss = summed_loss(model, z, elem_idx, res_idx, aa_idx, n_res, target, scored)
        (g_atom,) = torch.autograd.grad(loss, z)
    if not torch.isfinite(g_atom).all():
        raise UpdateFailure("nonfinite_gradient", f"{int((~torch.isfinite(g_atom)).sum())} atom components")
    G = torch.zeros(n_res, 3, dtype=torch.float64, device=g_atom.device)
    G.index_add_(0, res_idx, g_atom.detach())
    return float(loss.detach()), G


def update_displacement(G, arm, c=CAP_C, g_ref=None):
    """dx (n_res, 3) under SS2/SS3. The ONLY difference between `mandatory` and `bounded` is the magnitude
    rule; the clean-coordinate convention and the amplification handling (none) are identical.

    Returns (dx, stats). Raises UpdateFailure with an explicit status rather than returning a silent zero.
    """
    if arm not in ARMS:
        raise UpdateFailure("unknown_arm", arm)
    if arm == "unguided":
        return torch.zeros_like(G), dict(n_moved=0, n_at_cap=0, n_zero_grad=int(len(G)))
    if arm in ("bounded", "shuffled") and (g_ref is None or not (g_ref > 0)):
        raise UpdateFailure("missing_g_ref", f"arm {arm} requires a positive frozen g_ref, got {g_ref!r}")
    if not torch.isfinite(G).all():
        raise UpdateFailure("nonfinite_gradient", "G has non-finite entries")

    norms = G.norm(dim=1)
    nz = norms > 0                                     # zero gradient -> zero movement, exactly (SS2)
    if not bool(nz.any()):
        raise UpdateFailure("zero_gradient", "every residue gradient is exactly zero")

    if arm == "mandatory":
        mag = torch.where(nz, torch.full_like(norms, float(c)), torch.zeros_like(norms))
        at_cap = nz                                    # every nonzero gradient is driven to the same magnitude
    else:                                              # bounded, shuffled -- same rule, same frozen g_ref
        frac = (norms / float(g_ref)).clamp(max=1.0)
        mag = torch.where(nz, float(c) * frac, torch.zeros_like(norms))
        at_cap = nz & (norms >= float(g_ref))

    unit = torch.zeros_like(G)
    unit[nz] = G[nz] / norms[nz, None]                 # never divides by zero: masked, not clamped
    dx = -mag[:, None] * unit

    achieved = dx.norm(dim=1)
    excess = float(achieved.max()) - float(c)
    if excess > CAP_TOL:                               # the cap is a bound, never a target (SS2)
        raise UpdateFailure("cap_violated", f"max |dx| = {float(achieved.max()):.17g} exceeds c = {c:g} by {excess:.3g}")
    stats = dict(n_moved=int(nz.sum()), n_at_cap=int(at_cap.sum()), n_zero_grad=int((~nz).sum()),
                 dx_max=float(achieved.max()), dx_mean=float(achieved[nz].mean()),
                 dx_rms=float(achieved.pow(2).mean().sqrt()),
                 grad_norm_median=float(norms[nz].median()), grad_norm_p75=float(norms[nz].quantile(0.75)),
                 grad_norm_max=float(norms.max()), cap_excess=excess)
    return dx, stats
