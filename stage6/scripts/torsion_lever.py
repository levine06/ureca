#!/usr/bin/env python
"""Stage 6: a torsion-space lever for accessibility guidance.

Pilots 1-4 moved the denoised estimate by translating each residue along -grad L_access in Cartesian space. That lever
cannot respect covalent geometry: bond strain is linear in step size (0.737 A of bond-length change per 1 A of
displacement), so pilot 4's strongest usable arm drove L_access from 0.0189 to 0.0044 -- the best objective value of the
whole campaign -- while putting 80 of 86 C-alpha bonds and 74 of 86 peptide bonds out of tolerance.

This module replaces the lever, not the objective. Guidance moves the structure by rotating about the backbone phi/psi
torsions, so every bond length and bond angle is preserved EXACTLY (to floating point), by construction rather than by a
repair budget. If L_access can then be driven to pilot-4 levels and the structure is still worse, the objective itself is
falsified and the forward model is the only remaining branch. If the structure improves, the campaign was lever-limited.

Scope and its one real limitation. The Stage 5 surrogate reads C-alpha coordinates only, and side-chain chi angles do not
move C-alpha, so they carry exactly zero gradient. A torsion lever on this objective is therefore necessarily
backbone-only. phi/psi have long lever arms -- phi at residue 10 swings every residue from 11 onward -- so the expected
failure mode moves from broken bonds to steric clashes, which `geometry()` already counts.

Conventions. Residue i contributes two rotations, both through the point CA_i:

    phi_i  about  N_i -> CA_i      moves C_i, O_i, the side chain of i, and every atom of residues > i
    psi_i  about  CA_i -> C_i      moves O_i and every atom of residues > i   (the side chain branches at CA, so it stays)

Because only C-alpha carries gradient and both torsions move the same C-alpha set {j > i}, the two derivatives share a
term and the whole gradient is O(N) by a single reverse cumulative sum rather than O(N^2).
"""
from __future__ import annotations

import torch

BACKBONE = ("N", "CA", "C", "O")


def _unit(v, eps=1e-8):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def _suffix_sum(v):
    """T_i = sum_{j > i} v_j, exclusive, over dim 0."""
    return v.sum(0, keepdim=True) - torch.cumsum(v, 0)


def _prefix_sum(v):
    """T_i = sum_{k < i} v_k, exclusive, over dim 0."""
    return torch.cumsum(v, 0) - v


def downstream_masks(tok_all, names, n_tok, present):
    """(n_tok, n_atom) bool masks of the atoms each phi_i / psi_i rotation moves.

    `tok_all` is each atom's residue index, `names` its atom name, `present` the atom mask. Padded or absent atoms are
    excluded from both masks so they are never moved.
    """
    n_atom = len(names)
    tok = tok_all.clone()
    is_name = {w: torch.tensor([nm == w for nm in names]) for w in BACKBONE}
    later = tok[None, :] > torch.arange(n_tok)[:, None]          # (n_tok, n_atom): atom belongs to a later residue
    same = tok[None, :] == torch.arange(n_tok)[:, None]
    # phi: everything after CA within the residue (C, O and the side chain), plus all later residues.
    own_phi = same & ~is_name["N"][None, :] & ~is_name["CA"][None, :]
    # psi: within the residue only the carbonyl oxygen is past the CA->C axis.
    own_psi = same & is_name["O"][None, :]
    keep = present[None, :]
    return (later | own_phi) & keep, (later | own_psi) & keep


def torsion_gradient(ca, n, c, g, mask):
    """dL/dphi and dL/dpsi, each (R,), from the C-alpha gradient `g` (R,3).

    Uses the scalar triple product g_j . (u x (ca_j - o)) = u . ((ca_j - o) x g_j), so that for a fixed axis the sum over
    the moved set {j > i} is a reverse cumulative sum. `mask` zeroes residues that do not contribute to the loss.
    """
    g = g * mask[:, None].to(g.dtype)
    s = _suffix_sum(torch.cross(ca, g, dim=-1))                  # sum_{j>i} ca_j x g_j
    gs = _suffix_sum(g)                                          # sum_{j>i} g_j
    common = s - torch.cross(ca, gs, dim=-1)                     # origin o_i = ca_i for both torsions
    return (_unit(ca - n) * common).sum(-1), (_unit(c - ca) * common).sum(-1)


def predict_ca_displacement(ca, n, c, dphi, dpsi):
    """First-order C-alpha displacement from a torsion step, used only to choose the step scale.

    d_i = sum_{k<i} dtheta_k (u_k x (ca_i - o_k)), expanded so that the sums over k are prefix sums.
    """
    a = _prefix_sum(dphi[:, None] * _unit(ca - n) + dpsi[:, None] * _unit(c - ca))
    b = _prefix_sum(dphi[:, None] * torch.cross(_unit(ca - n), ca, dim=-1)
                    + dpsi[:, None] * torch.cross(_unit(c - ca), ca, dim=-1))
    return torch.cross(a, ca, dim=-1) - b


def _rotate(x, o, u, ang, sel):
    """Rodrigues rotation of the atoms selected by `sel` about the axis (o, u) by `ang` radians, in place on a clone."""
    if not bool(sel.any()):
        return x
    p = x[sel] - o
    ct, st = torch.cos(ang), torch.sin(ang)
    x = x.clone()
    x[sel] = o + p * ct + torch.cross(u.expand_as(p), p, dim=-1) * st + u * (p @ u)[:, None] * (1.0 - ct)
    return x


def apply_torsions(x, ca_idx, n_idx, c_idx, phi_mask, psi_mask, dphi, dpsi, tol=1e-12):
    """Rotate `x` (n_atom, 3) by the per-residue torsion steps, sequentially from the N-terminus.

    Axes are recomputed from the CURRENT coordinates at each residue, which is what makes the composition a genuine
    internal-coordinate move: every bond length and bond angle is preserved exactly.
    """
    for i in range(len(dphi)):
        for ang, idx_a, idx_b, sel in ((dphi[i], n_idx[i], ca_idx[i], phi_mask[i]),
                                       (dpsi[i], ca_idx[i], c_idx[i], psi_mask[i])):
            if abs(float(ang)) < tol:
                continue
            u = _unit(x[idx_b] - x[idx_a])                       # both rotations pass through CA_i
            x = _rotate(x, x[ca_idx[i]], u, ang, sel)
    return x


# =====================================================================================================================
# General torsions, including side-chain chi.
#
# Added for Stage 6 pilot 6. Pilots 1-5 could only use backbone phi/psi, because the v1 surrogate reads C-alpha and chi
# angles do not move C-alpha, so they carried exactly zero gradient. The v2 model reads the side-chain centroid, which
# chi DOES move (measured: |dL/d(side chain)| 6.28e-4 against |dL/d(CA)| 2.67e-4, i.e. 2.35x the backbone), so side-chain
# torsions become usable for the first time.
#
# chi is a better lever than phi/psi for this objective on two counts. It does not move the backbone at all, so backbone
# geometry is untouched rather than merely preserved; and it has no lever arm, so it cannot swing distant residues into
# each other, which was the expected failure mode of phi/psi.
#
# A torsion is represented uniformly as (a, b, mask): rotate the atoms in `mask` about the axis through atoms a -> b.
#   phi_i   (N_i,  CA_i)        psi_i  (CA_i, C_i)
#   chi1_i  (CA_i, CB_i)        chi2_i (CB_i, CG_i)     chi3_i (CG_i, CD_i)     chi4_i (CD_i, CE_i)
#
# Side-chain depth is read straight off the PDB atom name: the second character is the Greek letter of the position
# (CB -> B, CG1 -> G, NH1 -> H), so chi_k rotates about the depth-(k-1) to depth-k bond and moves every atom at depth
# >= k+1. Where a depth has several atoms (ILE CG1/CG2) the alphabetically first is the main-chain continuation, which
# is the one the standard chi definition uses. Proline is excluded entirely: its side chain closes a ring back onto N,
# so rotating a "chi" would tear it open.
# =====================================================================================================================

GREEK = "BGDEZH"
MAX_CHI = 4

# Rotatable heavy-atom side-chain torsions per residue type. The depth rule alone over-counts the aromatics: in PHE the
# atoms run CB-CG-CD1-CE1-CZ by depth, but CG-CD1 and CD1-CE1 are RING bonds, and "rotating" one tears the ring open
# exactly as it would in proline. Capping by type is the standard fix; the ring then moves as the rigid body it is.
CHI_COUNT = {"A": 0, "G": 0, "P": 0,
             "C": 1, "S": 1, "T": 1, "V": 1,
             "D": 2, "F": 2, "H": 2, "I": 2, "L": 2, "N": 2, "W": 2, "Y": 2,
             "E": 3, "M": 3, "Q": 3,
             "K": 4, "R": 4}


def atom_depth(name):
    """Side-chain depth from the PDB atom name: CB -> 1, CG/CG1 -> 2, ... Returns 0 for backbone and unknown names."""
    if len(name) < 2 or name in ("N", "CA", "C", "O", "OXT"):
        return 0
    i = GREEK.find(name[1])
    return i + 1 if i >= 0 else 0


def chi_torsions(tok_all, names, n_tok, present, sequence):
    """[(a_idx, b_idx, mask)] for every rotatable side-chain torsion in the chain, in residue then chi order."""
    depth = [atom_depth(nm) for nm in names]
    by_res = {}
    for j, (t, d) in enumerate(zip(tok_all.tolist(), depth)):
        if bool(present[j]):
            by_res.setdefault(int(t), []).append((d, names[j], j))
    out = []
    for i in range(n_tok):
        n_chi = CHI_COUNT.get(sequence[i] if i < len(sequence) else "G", MAX_CHI)
        if n_chi == 0:                                        # ALA/GLY have no rotatable side chain; PRO's closes a ring
            continue
        atoms = by_res.get(i, [])
        rep, members = {}, {}
        for d, nm, j in atoms:
            members.setdefault(d, []).append(j)
            if d > 0 and (d not in rep or nm < rep[d][0]):
                rep[d] = (nm, j)
        ca = next((j for d, nm, j in atoms if nm == "CA"), None)
        if ca is None:
            continue
        for k in range(1, n_chi + 1):
            a = ca if k == 1 else rep.get(k - 1, (None, None))[1]
            b = rep.get(k, (None, None))[1]
            if a is None or b is None:
                break
            moved = [j for d, mem in members.items() if d >= k + 1 for j in mem]
            if not moved:
                break
            m = torch.zeros(len(names), dtype=torch.bool)
            m[torch.tensor(moved)] = True
            out.append((int(a), int(b), m))
    return out


def backbone_torsions(ca_idx, n_idx, c_idx, phi_mask, psi_mask):
    """The phi/psi torsions in the same (a, b, mask) form, so both kinds can be driven by one code path."""
    out = []
    for i in range(len(ca_idx)):
        out.append((int(n_idx[i]), int(ca_idx[i]), phi_mask[i]))
        out.append((int(ca_idx[i]), int(c_idx[i]), psi_mask[i]))
    return out


def _axes(x, torsions):
    a = torch.tensor([t[0] for t in torsions])
    b = torch.tensor([t[1] for t in torsions])
    u = _unit(x[b] - x[a])                                     # (K, 3)
    return u, x[b], torch.stack([t[2] for t in torsions])      # axis, origin, (K, n_atom) mask


def general_gradient(x, g, torsions):
    """dL/dtheta for arbitrary torsions, from the FULL per-atom gradient g (n_atom, 3)."""
    u, o, mask = _axes(x, torsions)
    lever = torch.cross(u[:, None, :].expand(-1, x.shape[0], -1), (x[None, :, :] - o[:, None, :]), dim=-1)
    return ((lever * g[None, :, :]).sum(-1) * mask.to(g.dtype)).sum(-1)


def predict_displacement(x, torsions, dtheta):
    """First-order displacement of every atom, used only to choose the step scale."""
    u, o, mask = _axes(x, torsions)
    lever = torch.cross(u[:, None, :].expand(-1, x.shape[0], -1), (x[None, :, :] - o[:, None, :]), dim=-1)
    return (lever * mask[:, :, None].to(x.dtype) * dtheta[:, None, None]).sum(0)


def apply_general(x, torsions, dtheta, tol=1e-12):
    """Apply the torsion steps sequentially, recomputing each axis from the current coordinates."""
    for (a, b, m), ang in zip(torsions, dtheta):
        if abs(float(ang)) < tol or not bool(m.any()):
            continue
        x = _rotate(x, x[b], _unit(x[b] - x[a]), ang, m)
    return x
