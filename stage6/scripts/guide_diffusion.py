#!/usr/bin/env python
"""Stage 6, step 3: apply the Stage 5 accessibility gradient inside OpenFold3's diffusion update.

Step 1 logged the loss, step 2 differentiated it; neither touched the structures. This script closes the loop. A forward hook on
`DiffusionModule` replaces the denoised estimate with

    x0' = x0 - lambda(tau) * grad_X L_access / rms(grad)        (C-alpha), broadcast to every atom of the residue

so the guidance is a **per-residue rigid translation of the denoised estimate**, never a move of C-alpha alone and never a move of the
noisy sample x_t. OpenFold3 is not modified: the hook is attached in `DiffusionModule.__init__` and the sampling loop is untouched.

Step size is set in angstroms, not as a bare multiplier (`--step-rms`). Because the sampler consumes x0 only through

    delta = (x_noisy - x0) / t ;   x <- x_noisy + step_scale * (c_tau - t) * delta

a displacement `d` of x0 moves the *sample* by `amp(tau) * d` with `amp(tau) = step_scale * |c_tau - t| / t`, which is ~0.70 while the
churn noise gamma_0 is on and ~0.13-0.25 after it switches off (sigma <= gamma_min). `--step-rms` is the per-residue RMS translation of
the **sample**; the x0 displacement is divided by `amp(tau)` so the requested angstroms are what the structure actually moves. The
schedule `lambda(tau)` -- `const`, `ramp` (0 -> step_rms) or `decay` (step_rms -> 0) over the guided window -- is a new Stage 6
hyperparameter to be selected on validation; it is NOT Stage 4's reranking lambda = 0.1.

Guidance runs only over the last `--guide-fraction` of the rollout (default 0.3), where steps 1-2 measured the gradient on x0 to be
meaningful. Geometry is logged every guided step, before and after the displacement, because the surrogate is a neighbour-count model
whose unconstrained optimum for exposed residues is an expanded chain: adjacent C-alpha distance (3.80 A), peptide C(i)-N(i+1) distance
(1.33 A; the bond a rigid per-residue translation actually strains), radius of gyration, and C-alpha clashes (|i-j| >= 3, d < 4.0 A).

    # guided
    python stage6/scripts/guide_diffusion.py --entry 1L66_A --seeds 42 --num-diffusion-samples 2 --step-rms 0.10 --out <dir>/guided
    # matched control: identical code path, identical seed, zero displacement
    python stage6/scripts/guide_diffusion.py --entry 1L66_A --seeds 42 --num-diffusion-samples 2 --step-rms 0    --out <dir>/control

Writes <out>/guided_steps_<entry>.csv (one row per guided step and sample), <out>/guidance_info.json and <out>/structures/.
Run in the openfold3 environment (CPU, cpu_inference.yml). Compare two runs with `compare_runs.py`.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage5"))
from differentiable_accessibility import accessibility  # noqa: E402

TRUTH = ROOT / "stage3" / "truth_accessibility"
MSA_GLOB = str(ROOT / "stage3/candidate_generation/candidates/*/msas/*/main/{sha}.npz")

CA_BOND = 3.80       # A, adjacent C-alpha in a trans peptide
PEPTIDE_CN = 1.329   # A, C(i)-N(i+1)
CLASH_CA = 4.0       # A, C-alpha pairs closer than this with |i - j| >= 3 are counted as clashes


def find_entry(name, extra_csv=None, extra_truth=None):
    """Metadata row and truth-accessibility path for `name`, searched in the four Stage 1 splits.

    `extra_csv` adds one more protein list, searched FIRST, for sets that are not Stage 1 splits -- the oracle experiment's spare
    proteins, say. It needs `extra_truth`, the directory holding that set's `<entry>.npz`, because the truth folder
    cannot be inferred from a split name that does not exist. Both default to None, so every existing caller is
    unaffected.
    """
    if extra_csv is not None:
        if extra_truth is None:
            sys.exit("find_entry: extra_csv given without extra_truth; the truth directory cannot be inferred")
        df = pd.read_csv(extra_csv)
        hit = df[(df.pdb_id + "_" + df.label_chain_id) == name]
        if len(hit):
            return hit.iloc[0], Path(extra_truth) / f"{name}.npz"
    for split, folder in (("development", "results"), ("validation", "results"), ("test_a", "results_test"), ("test_b", "results_test")):
        df = pd.read_csv(ROOT / "stage1/datasets" / f"{split}.csv")
        hit = df[(df.pdb_id + "_" + df.label_chain_id) == name]
        if len(hit):
            return hit.iloc[0], TRUTH / folder / f"{name}.npz"
    where = f" or {extra_csv}" if extra_csv is not None else ""
    sys.exit(f"{name} not found in the Stage 1 datasets{where}")


def superpose(x, ref, mask):
    """Rigid-body align `x` onto `ref` using the residues in `mask`. Needed because OpenFold3 applies a random rotation and
    translation to the sample at every step (`centre_random_augmentation`), so consecutive denoised estimates arrive in
    different frames and raw per-residue displacement between them would measure the augmentation, not structural change."""
    xc, rc = x[mask].mean(0), ref[mask].mean(0)
    h = (x[mask] - xc).T @ (ref[mask] - rc)
    u, _, vt = torch.linalg.svd(h)
    d = torch.sign(torch.linalg.det(u @ vt))
    r = u @ torch.diag(torch.tensor([1.0, 1.0, float(d)], dtype=x.dtype, device=x.device)) @ vt
    return (x - xc) @ r + rc


def geometry(ca, resolved, bb_c=None, bb_n=None):
    """C-alpha chain geometry of one structure, plus the peptide bond if the backbone C/N are given. All distances in angstrom."""
    ca = ca.double()
    adj = (ca[1:] - ca[:-1]).norm(dim=-1)
    pair = resolved[1:] & resolved[:-1]
    adj = adj[pair]
    centre = ca[resolved].mean(0)
    rg = (ca[resolved] - centre).pow(2).sum(-1).mean().sqrt()
    d = torch.cdist(ca[resolved], ca[resolved])
    idx = torch.arange(int(resolved.sum()))
    far = (idx[:, None] - idx[None, :]).abs() >= 3
    n_clash = int(((d < CLASH_CA) & far).sum() // 2)
    out = dict(ca_adjacent_mean=float(adj.mean()), ca_adjacent_max_dev=float((adj - CA_BOND).abs().max()),
               n_ca_bond_outliers=int(((adj - CA_BOND).abs() > 0.1).sum()), radius_of_gyration=float(rg), n_ca_clashes=n_clash)
    if bb_c is not None:
        cn = (bb_n[1:] - bb_c[:-1]).norm(dim=-1).double()[pair]
        out.update(peptide_cn_mean=float(cn.mean()), peptide_cn_max_dev=float((cn - PEPTIDE_CN).abs().max()),
                   n_peptide_outliers=int(((cn - PEPTIDE_CN).abs() > 0.1).sum()))
    return out


from torsion_lever import (apply_general, apply_torsions, atom_depth,  # noqa: E402
                           backbone_torsions, chi_torsions, downstream_masks,
                           general_gradient, predict_ca_displacement, predict_displacement, torsion_gradient)
sys.path.insert(0, str(ROOT / "stage5"))
from accessibility_v2 import AccessibilityV2, residue_types  # noqa: E402


def normal_tensor(t):
    """A non-inference copy of `t`.

    build_indices runs inside the DiffusionModule forward hook, so every tensor it creates is an INFERENCE tensor. Those
    cannot be saved for backward, and v2's loss multiplies by `sc_w` and indexes with `ca_idx` inside the autograd
    region, which makes both of them backward-saved. v1 never hit this because it clones C-alpha before computing its
    gradient, so the indexing happens outside. Cloning under inference_mode(False) is the documented escape.
    """
    if not torch.is_tensor(t):
        return t
    with torch.inference_mode(False):
        return t.clone()


class AccessGuidance:
    """Forward hook on DiffusionModule: translates each residue of the denoised estimate along -grad L_access."""

    def __init__(self, ref, loss_mask, contrib_mask, out_dir, entry, step_rms, schedule, guide_fraction, sequence):
        self.ref, self.lmask, self.cmask = ref, loss_mask, contrib_mask
        self.out, self.entry = out_dir, entry
        self.step_rms, self.schedule, self.fraction = step_rms, schedule, guide_fraction
        self.sequence = sequence
        self.rows, self.info = [], {}
        self.shuffle_note = None
        self.prev_ca = {}          # sample index -> C-alpha of the previous step's denoised estimate, for the confidence gate
        self.formed_threshold, self.formed_width = 0.5, 0.2
        self.repair_steps = 0
        self.relative_fraction = 0.1
        self.last_t, self.step = None, 0
        self.ca_idx = self.c_idx = self.n_idx = self.tok_all = None
        self.lever = "cartesian"   # cartesian | torsion (backbone phi/psi) | chi (side chain only) | torsion-all
        self.phi_mask = self.psi_mask = self.atom_cmask = None
        self.model = "v1"          # v1 = C-alpha coordination surrogate; v2 = side-chain aware (chi carries gradient)
        self.v2 = None             # fitted AccessibilityV2, when model == "v2"
        self.aa = None             # residue type indices, for v2
        self.sc_w = None           # (n_res, n_atom) averaging matrix giving each residue's side-chain centroid
        self.torsions = None       # [(a, b, mask)] when the lever needs more than backbone phi/psi
        self.sched = None          # noise schedule, filled by the SampleDiffusion pre-hook
        self.step_scale = self.gamma_0 = self.gamma_min = None
        self.first_step = None

    # ---- indices -------------------------------------------------------------------------------------------------
    def atom_names(self, batch):
        n_atom = batch["atom_mask"].shape[-1]
        chars = batch["ref_atom_name_chars"].reshape(-1, n_atom, 4, 64)[0].argmax(-1) + 32
        return ["".join(chr(int(c)) for c in row).strip() for row in chars], batch["atom_mask"].reshape(-1, n_atom)[0].bool().cpu()

    def build_indices(self, batch):
        """Atom index of each token's N, CA and C. One of each per token (single protein chain)."""
        names, present = self.atom_names(batch)
        n_atom = len(names)
        tok_all = batch["atom_to_token_index"].reshape(-1, n_atom)[0].cpu()
        n_tok = int(batch["token_mask"].reshape(-1, batch["token_mask"].shape[-1])[0].sum())
        picks = {}
        for want in ("CA", "C", "N"):
            is_it = torch.tensor([nm == want for nm in names]) & present
            tok = tok_all[is_it]
            assert len(tok) == n_tok == len(self.ref), f"{want}/token/reference mismatch: {len(tok)}, {n_tok}, {len(self.ref)}"
            out = torch.empty(n_tok, dtype=torch.long)
            out[tok] = is_it.nonzero().flatten()
            picks[want] = out
        assert bool((tok_all[picks["CA"]] == torch.arange(n_tok)).all()), "C-alpha token order is not the residue order"
        self.phi_mask, self.psi_mask = downstream_masks(tok_all, names, n_tok, present)
        if self.lever in ("chi", "torsion-all"):
            chi = chi_torsions(tok_all, names, n_tok, present, self.sequence)
            bb = backbone_torsions(picks["CA"], picks["N"], picks["C"], self.phi_mask, self.psi_mask)
            self.torsions = chi if self.lever == "chi" else bb + chi
        # Side-chain centroid as a linear map on the atom array, so it stays differentiable end to end. A residue with no
        # side chain (GLY, or one whose side chain is absent) falls back to its own C-alpha, as the Stage 5 v2 fit does.
        w = torch.zeros(n_tok, n_atom)
        for j, nm in enumerate(names):
            if bool(present[j]) and atom_depth(nm) > 0:
                w[int(tok_all[j]), j] = 1.0
        missing = (w.sum(-1) == 0).nonzero().flatten()       # GLY, or a residue whose side chain is absent
        if len(missing):
            w[missing] = 0.0
            w[missing, picks["CA"][missing]] = 1.0
        self.sc_w = normal_tensor(w / w.sum(-1, keepdim=True).clamp_min(1.0))
        self.atom_scmask = torch.zeros(n_atom, dtype=torch.bool)
        for j, nm in enumerate(names):
            if bool(present[j]) and atom_depth(nm) > 0 and bool(self.cmask[int(tok_all[j])]):
                self.atom_scmask[j] = True
        self.atom_cmask = torch.zeros(n_atom, dtype=torch.bool)      # C-alpha of the loss-contributing residues, for superposition
        self.atom_cmask[picks["CA"][self.cmask]] = True
        self.atom_cmask = normal_tensor(self.atom_cmask)
        return (normal_tensor(picks["CA"]), normal_tensor(picks["C"]), normal_tensor(picks["N"]),
                normal_tensor(tok_all.clamp(min=0, max=n_tok - 1)))   # padded atoms are zeroed by atom_mask below

    # ---- loss and gradient ---------------------------------------------------------------------------------------
    def loss_atoms(self, x):
        """The guidance loss from the FULL atom array. v1 ignores everything but C-alpha; v2 also reads the side-chain
        centroid, which is what gives side-chain torsions a non-zero gradient."""
        ca = x[self.ca_idx]
        if self.model == "v1":
            return self.loss_t(ca)
        sc = self.sc_w.to(x.dtype) @ x
        est = self.v2(ca[self.cmask], sc[self.cmask], self.aa[self.cmask])
        out = torch.zeros(len(self.ref), dtype=est.dtype).masked_scatter(self.cmask, est)
        m = self.lmask & self.cmask
        return ((out[m] - self.ref.to(est.dtype)[m]) ** 2).mean()

    def gradient_atoms(self, x):
        """(loss, dL/dx) over every atom, needed because v2 and the chi lever both act on side-chain coordinates."""
        with torch.inference_mode(False), torch.enable_grad():
            z = x.detach().clone().double().requires_grad_(True)
            loss = self.loss_atoms(z)
            (g,) = torch.autograd.grad(loss, z)
        return float(loss), g.detach()

    def torsion_step_general(self, x_atom, g_atom, x0_rms):
        """As torsion_step, but over an arbitrary torsion list (side-chain chi, or backbone and chi together) and driven
        by the full per-atom gradient. Scaling is measured on C-alpha for continuity with every earlier pilot, except for
        the chi-only lever, which does not move C-alpha at all and is therefore scaled on the side-chain atoms."""
        x0 = x_atom.detach().double()
        gt = general_gradient(x0, g_atom, self.torsions)
        scale = float(gt.pow(2).mean().sqrt())
        if not np.isfinite(scale) or scale <= 0.0:
            return None, 0.0
        step = -gt / scale
        probe = self.atom_scmask if self.lever == "chi" else self.atom_cmask
        pred = predict_displacement(x0, self.torsions, step)
        r = float(pred[probe].pow(2).sum(-1).mean().sqrt())
        if not np.isfinite(r) or r <= 0.0:
            return None, 0.0
        s, y, got = x0_rms / r, None, 0.0
        for _ in range(3):
            y = superpose(apply_general(x0.clone(), self.torsions, s * step), x0, self.atom_cmask)
            got = float((y - x0)[probe].pow(2).sum(-1).mean().sqrt())
            if got <= 1e-12 or not np.isfinite(got):
                return None, 0.0
            if abs(got - x0_rms) <= 0.02 * x0_rms:
                break
            s *= x0_rms / got
        return y - x0, got

    def loss_t(self, ca):
        a = accessibility(ca[self.cmask])
        idx = torch.cumsum(self.cmask.long(), 0) - 1
        sel = self.lmask & self.cmask
        return ((a[idx[sel]] - self.ref[sel]) ** 2).mean()

    def gradient(self, ca):
        with torch.inference_mode(False), torch.enable_grad():   # Lightning predicts under inference mode, where autograd is off
            x = ca.detach().clone().double().requires_grad_(True)
            loss = self.loss_t(x)
            (g,) = torch.autograd.grad(loss, x)
        return float(loss), g.detach()

    # ---- schedule ------------------------------------------------------------------------------------------------
    def settled(self, ca, sample):
        """Per-residue gate for the `confidence` schedule: which residues' denoised estimate has stopped moving.

        Returns (mask, displacement). The displacement is measured after superposing this step's estimate on the previous
        one, so it reflects structural change rather than the random re-framing applied between steps. Residues with no
        previous estimate, and all residues on the first step, are not guided."""
        prev = self.prev_ca.get(sample)
        if prev is None:
            return torch.zeros(len(self.ref), dtype=torch.float64), None
        moved = (superpose(ca.double(), prev.double(), self.cmask) - prev.double()).norm(dim=-1)
        # Soft weight, not a hard gate: w -> 1 for a residue that has stopped moving, 0 for one still being rearranged.
        # Same sigmoid form the Stage 5 surrogate uses for its own two soft thresholds. As --formed-width -> 0 this becomes
        # a step function, so the hard gate is the limiting case rather than a different model. A hard gate would also let a
        # residue oscillating about the threshold receive a full kick on one step and none on the next, for ~60 steps.
        w = torch.sigmoid((self.formed_threshold - moved) / max(self.formed_width, 1e-6))
        return w * self.cmask.double(), moved

    def in_window(self, tau, total):
        """Whether step tau is inside the guided window at all, before any magnitude is decided."""
        return self.first_step <= tau < total - self.repair_steps

    def lam(self, tau, total, motion=None):
        """lambda(tau): the per-residue RMS translation of the SAMPLE, in angstrom, at rollout step tau.

        `motion` is how far this sample's denoised estimate moved per residue since the previous step (median, after
        superposition). Only the `relative` schedule uses it: there, guidance is a fixed FRACTION of the structure's own
        motion rather than a fixed distance. The structure's motion spans two orders of magnitude over a rollout (about
        0.2 A per residue per step at step 50, 0.002 A at step 199, measured on the unguided control), so any fixed
        step size is simultaneously negligible early and overwhelming late."""
        if not self.in_window(tau, total):
            return 0.0            # outside the window, or in the final steps left for the prior to repair
        frac = (tau - self.first_step) / max(1, total - 1 - self.first_step)   # 0 at the first guided step, 1 at the last
        if self.schedule == "const":
            return self.step_rms
        if self.schedule == "ramp":
            return self.step_rms * frac
        if self.schedule == "decay":
            return self.step_rms * (1.0 - frac)
        if self.schedule == "confidence":
            return self.step_rms          # magnitude is constant; WHICH residues are guided is decided per residue
        if self.schedule == "relative":
            return 0.0 if motion is None else self.relative_fraction * float(motion)
        raise ValueError(self.schedule)

    def torsion_step(self, x_atom, g, x0_rms, gate=None):
        """Move the denoised estimate by a backbone phi/psi rotation rather than by translating residues.

        Returns (per-atom displacement, achieved C-alpha RMS), or (None, 0.0) where the torsion gradient vanishes. The step
        is scaled so the C-alpha RMS displacement matches `x0_rms` AFTER superposition: a torsion rotation also induces a
        global rigid motion, which the sampler would otherwise read as a large structural change. The scale is set from the
        first-order prediction and then corrected against the true rotation, since rotation is not linear in the angle.
        """
        x0 = x_atom.detach().double()
        ca, n, c = x0[self.ca_idx], x0[self.n_idx], x0[self.c_idx]
        gg = g.double() * (gate[:, None].double() if gate is not None else 1.0)
        dphi, dpsi = torsion_gradient(ca, n, c, gg, self.cmask)
        scale = float(torch.cat([dphi, dpsi]).pow(2).mean().sqrt())
        if not np.isfinite(scale) or scale <= 0.0:
            return None, 0.0
        dphi, dpsi = -dphi / scale, -dpsi / scale            # descent direction, unit RMS in torsion space
        pred = predict_ca_displacement(ca, n, c, dphi, dpsi)
        pred = pred - pred[self.cmask].mean(0)               # the mean is pure translation, removed by superposition anyway
        r = float(pred[self.cmask].pow(2).sum(-1).mean().sqrt())
        if not np.isfinite(r) or r <= 0.0:
            return None, 0.0
        s, y, got = x0_rms / r, None, 0.0
        for _ in range(3):
            y = apply_torsions(x0.clone(), self.ca_idx, self.n_idx, self.c_idx,
                               self.phi_mask, self.psi_mask, s * dphi, s * dpsi)
            y = superpose(y, x0, self.atom_cmask)
            got = float((y[self.ca_idx] - ca)[self.cmask].pow(2).sum(-1).mean().sqrt())
            if got <= 1e-12 or not np.isfinite(got):
                return None, 0.0
            if abs(got - x0_rms) <= 0.02 * x0_rms:
                break
            s *= x0_rms / got
        return y - x0, got

    def amplification(self, tau, t):
        """|d(sample) / d(x0)| at step tau: step_scale * |c_tau - t| / t, from the sampler's own update."""
        c_tau = float(self.sched[tau + 1])
        return self.step_scale * abs(c_tau - t) / t

    # ---- the hook ------------------------------------------------------------------------------------------------
    def capture_sampler(self, module, args, kwargs):
        """Pre-hook on SampleDiffusion: take the noise schedule and the update constants, change nothing."""
        self.sched = kwargs["noise_schedule"].detach().cpu().double()
        self.step_scale, self.gamma_0, self.gamma_min = module.step_scale, module.gamma_0, module.gamma_min
        total = len(self.sched) - 1
        self.first_step = int(round((1 - self.fraction) * total))
        return None

    def __call__(self, module, args, kwargs, output):
        batch, t = kwargs["batch"], float(kwargs["t"])
        if self.last_t is None or t > self.last_t:        # sigma falls during a rollout, so a rise means a new rollout (new seed)
            self.step = 0
            self.ca_idx, self.c_idx, self.n_idx, self.tok_all = self.build_indices(batch)
        self.last_t = t
        tau, total = self.step, len(self.sched) - 1
        gamma = self.gamma_0 if float(self.sched[tau + 1]) > self.gamma_min else 0.0
        assert abs(t - float(self.sched[tau]) * (gamma + 1)) < 1e-4 * max(t, 1.0), \
            f"step {tau}: t = {t:g} does not match the captured noise schedule ({float(self.sched[tau]) * (gamma + 1):g})"
        seed = batch["seed"][0] if isinstance(batch.get("seed"), list) else -1
        atom_mask = batch["atom_mask"].reshape(-1, batch["atom_mask"].shape[-1])[0].bool()
        if not self.info:
            self.info = dict(inference_mode=torch.is_inference_mode_enabled(), output_is_inference_tensor=output.is_inference(),
                             output_shape=tuple(output.shape), n_atom=int(output.shape[-2]), n_residues=len(self.ref),
                             n_resolved=int(self.cmask.sum()), n_scored=int((self.lmask & self.cmask).sum()),
                             total_steps=total, first_guided_step=self.first_step, step_scale=self.step_scale,
                             gamma_0=self.gamma_0, gamma_min=self.gamma_min, schedule=self.schedule, step_rms=self.step_rms,
                             repair_steps=self.repair_steps, formed_threshold=self.formed_threshold,
                             shuffled_reference=self.shuffle_note)

        # The per-residue displacement between consecutive denoised estimates is recorded on EVERY step, guided or not, so
        # the confidence gate has a previous estimate the moment the guided window opens, and so the distribution of that
        # displacement can be read off an unguided run to choose `--formed-threshold` from data rather than by guess.
        settle_stats = {}
        for s_i in range(output.shape[1]):
            ca_now = output[0, s_i][self.ca_idx].detach()
            gate, moved = self.settled(ca_now, s_i)
            if moved is not None:
                m = moved[self.cmask]
                settle_stats[s_i] = (gate, dict(settle_median=float(m.median()), settle_p90=float(m.quantile(0.9)),
                                                settle_max=float(m.max()), effective_residues=float(gate.sum())))
            else:
                settle_stats[s_i] = (gate, dict(settle_median=float("nan"), settle_p90=float("nan"),
                                                settle_max=float("nan"), effective_residues=0.0))
            self.prev_ca[s_i] = ca_now.clone()
        if not self.in_window(tau, total):
            # Still record the loss and the settle statistics. An unguided run (--step-rms 0) is then a full measurement of how
            # far each residue's denoised estimate moves per step, which is what --formed-threshold has to be chosen against.
            for s_i in range(output.shape[1]):
                self.rows.append(dict(seed=seed, step=tau, sigma=t, sample=s_i, applied=False, lambda_sample_rms=0.0,
                                      loss_before=float(self.loss_atoms(output[0, s_i].double())),
                                      **settle_stats[s_i][1]))
            self.step += 1
            return None                                    # outside the guided window: output untouched
        amp = self.amplification(tau, t)
        disp = torch.zeros_like(output)
        for s in range(output.shape[1]):
            lam = self.lam(tau, total, motion=settle_stats[s][1].get("settle_median"))
            if not (lam > 0.0):
                self.rows.append(dict(seed=seed, step=tau, sigma=t, sample=s, applied=False, lambda_sample_rms=0.0,
                                      loss_before=float(self.loss_atoms(output[0, s].double())),
                                      **settle_stats[s][1]))
                continue
            ca = output[0, s][self.ca_idx]
            general = self.lever in ("chi", "torsion-all")
            if general or self.model == "v2":
                loss0, g_atom = self.gradient_atoms(output[0, s])
                g = g_atom[self.ca_idx]
            else:
                loss0, g = self.gradient(ca)
                g_atom = None
            # For the chi lever the C-alpha gradient is irrelevant (and legitimately ~0), so the vanishing-gradient guard
            # below is measured on whatever actually drives the step.
            rms = float((g_atom if general else g).pow(2).sum(-1).mean().sqrt())
            gate, stats = settle_stats[s]
            row = dict(seed=seed, step=tau, sigma=t, sample=s, amplification=amp, lambda_sample_rms=lam,
                       grad_rms=rms, loss_before=loss0, **stats)
            row.update({f"before_{k}": v for k, v in geometry(ca.detach(), self.cmask, bb_c=output[0, s][self.c_idx].detach(),
                                                              bb_n=output[0, s][self.n_idx].detach()).items()})
            if rms == 0.0 or not np.isfinite(rms):
                row.update(x0_rms=0.0, loss_after=loss0, applied=False)
                self.rows.append(row)
                continue
            x0_rms = lam / amp                              # angstroms to move x0 so the SAMPLE moves lam angstroms
            if self.schedule == "confidence":
                row["effective_fraction"] = float(gate.sum() / max(float(self.cmask.sum()), 1.0))
            if self.lever in ("chi", "torsion-all"):
                d_atom, x0_disp = self.torsion_step_general(output[0, s], g_atom, x0_rms)
                if d_atom is None:
                    row.update(x0_rms=x0_rms, loss_after=loss0, applied=False)
                    self.rows.append(row)
                    continue
                d_atom = (d_atom * atom_mask[:, None]).to(output.dtype)
            elif self.lever == "torsion":
                # Rotating about backbone phi/psi preserves every bond length and angle exactly, so the confidence weight is
                # applied to the C-alpha GRADIENT rather than to a displacement: an unsettled residue contributes no torque.
                d_atom, x0_disp = self.torsion_step(output[0, s], g, x0_rms,
                                                    gate if self.schedule == "confidence" else None)
                if d_atom is None:
                    row.update(x0_rms=x0_rms, loss_after=loss0, applied=False)
                    self.rows.append(row)
                    continue
                d_atom = (d_atom * atom_mask[:, None]).to(output.dtype)
            else:
                d_res = (-x0_rms * g / rms).to(output.dtype)    # (N_res, 3), per-residue rigid translation
                if self.schedule == "confidence":
                    # The weight REDUCES the step where structure is not yet formed; it never redistributes the budget onto
                    # the settled residues. So --step-rms is the step a fully settled residue receives, an upper bound on the rest.
                    d_res = d_res * gate[:, None].to(d_res.dtype)
                    if float(d_res.pow(2).sum(-1).mean().sqrt()) < 1e-9:
                        row.update(x0_rms=x0_rms, loss_after=loss0, applied=False)
                        self.rows.append(row)
                        continue
                d_atom = d_res[self.tok_all] * atom_mask[:, None]
                x0_disp = float(d_res[self.cmask].pow(2).sum(-1).mean().sqrt())
            disp[0, s] = d_atom
            new_ca = (output[0, s] + d_atom)[self.ca_idx]
            row.update(x0_rms=x0_rms, applied=True,
                       loss_after=float(self.loss_atoms((output[0, s] + d_atom).double())),
                       x0_disp_rms=x0_disp, lever=self.lever, model=self.model)
            row.update({f"after_{k}": v for k, v in geometry(new_ca.detach(), self.cmask,
                                                             bb_c=(output[0, s] + d_atom)[self.c_idx].detach(),
                                                             bb_n=(output[0, s] + d_atom)[self.n_idx].detach()).items()})
            self.rows.append(row)
        self.step += 1
        return output + disp                                # a new denoised estimate; x_t and the sampling loop are untouched

    def save(self):
        path = self.out / f"guided_steps_{self.entry}.csv"
        if self.rows:
            keys = list({k: None for r in self.rows for k in r})
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, keys)
                w.writeheader()
                w.writerows(self.rows)
        (self.out / "guidance_info.json").write_text(json.dumps(self.info, indent=1, default=str))
        return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True, help="<PDB>_<label chain>, e.g. 1L66_A")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--num-diffusion-samples", type=int, default=2)
    p.add_argument("--step-rms", type=float, default=0.10,
                   help="lambda: per-residue RMS translation of the sample per guided step, in angstrom (0 = matched control)")
    p.add_argument("--relative-fraction", type=float, default=0.1,
                   help="relative schedule: guidance per step as a fraction of how far the denoised estimate moved on its "
                        "own that step, so guidance keeps the same weight against a structure whose motion varies 100-fold")
    p.add_argument("--schedule", default="const", choices=("const", "ramp", "decay", "confidence", "relative"),
                   help="shape of lambda(tau). `const` with --guide-fraction 0.3 is the plan's late-only schedule; `ramp` with "
                        "--guide-fraction 1.0 is its linear ramp; `confidence` guides only residues whose denoised estimate "
                        "has stopped moving (see --formed-threshold)")
    p.add_argument("--formed-threshold", type=float, default=0.5,
                   help="confidence schedule: midpoint of the soft weight, in angstroms of per-residue movement since the "
                        "previous step (measured after superposition); a residue moving less than this is mostly guided")
    p.add_argument("--formed-width", type=float, default=0.2,
                   help="confidence schedule: softness of that transition in angstroms; -> 0 gives a hard gate")
    p.add_argument("--guide-fraction", type=float, default=0.3, help="fraction of the rollout, at the end, where guidance is applied")
    p.add_argument("--lever", default="cartesian", choices=("cartesian", "torsion", "chi", "torsion-all"),
                   help="how guidance moves the denoised estimate. `cartesian` translates each residue along -grad (pilots "
                        "1-4; strains bonds linearly in step size). `torsion` rotates about the backbone phi/psi angles, which "
                        "preserves every bond length and angle exactly; note the Stage 5 surrogate reads C-alpha only, so "
                        "side-chain chi angles carry no gradient and this lever is necessarily backbone-only. `chi` "
                        "rotates ONLY side chains, so the backbone is untouched rather than merely preserved and there is "
                        "no lever arm; it requires --model v2, which is the only model whose gradient reaches chi at all")
    p.add_argument("--model", default="v1", choices=("v1", "v2"),
                   help="accessibility forward model. v1 is the C-alpha coordination surrogate (validation Pearson 0.837, "
                        "MAE 0.101); v2 is side-chain aware (0.964 / 0.049) and ranks a protein's own candidates far "
                        "better (median Spearman +0.73 against +0.19), which is what Stage 6 actually needs")
    p.add_argument("--v2-params", default="/home/mlee116/stage5-runs/v2/accessibility_v2.pt",
                   help="fitted v2 weights from stage5/fit_accessibility_v2.py")
    p.add_argument("--repair-steps", type=int, default=0,
                   help="leave this many FINAL steps unguided, so the OpenFold3 prior can repair the geometry guidance left "
                        "behind. With 0 the last guided step's damage reaches the output unrepaired")
    p.add_argument("--csv", help="protein list outside the four Stage 1 splits (the oracle experiment's spares, say). "
                                 "Searched "
                                 "before the splits, and requires --truth-dir")
    p.add_argument("--truth-dir", help="directory of <entry>.npz truth files for --csv")
    p.add_argument("--runner-yaml", default=str(ROOT / "cpu_inference.yml"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--msa-glob", help="extra glob for a cached main MSA .npz, if it is not under the Stage 3 candidates tree")
    p.add_argument("--no-msa", action="store_true", help="run single-sequence when no cached MSA is available (not comparable to Stage 3)")
    p.add_argument("--use-msa-server", action="store_true",
                   help="fetch the MSA from the MMseqs2 server when none is cached, as Stage 3's generate_candidates.py does")
    p.add_argument("--shuffle-seed", type=int,
                   help="condition E: permute the reference accessibility among the scored residues before guiding, so the "
                        "gradient carries no real accessibility signal while every other part of the run is unchanged")
    p.add_argument("--no-hook", action="store_true", help="control: same prediction with no hook attached at all")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    row, truth = find_entry(a.entry, a.csv, a.truth_dir)
    d = np.load(truth, allow_pickle=True)
    rel = d["rel_1.4"].astype(float)
    ref = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float32)
    lmask = torch.tensor(d["mask"].astype(bool) & ~np.isnan(rel))
    cmask = torch.tensor(d["resolved"].astype(bool))            # resolved C-alphas are the neighbours, as in the Stage 5 calibration
    shuffle_note = None
    if a.shuffle_seed is not None:
        # Condition E. Same permutation semantics as accessfold.controls.shuffled: the values are permuted AMONG the scored
        # residues only, so the profile keeps its own distribution and only its assignment to positions is destroyed.
        scored = (lmask & cmask).numpy()
        idx = np.flatnonzero(scored)
        seed = int(hashlib.sha256(f"{a.entry}:{a.shuffle_seed}".encode()).hexdigest()[:8], 16)
        perm = np.random.default_rng(seed).permutation(idx.size)
        values = ref.numpy().copy()
        values[idx] = values[idx[perm]]
        moved = int((np.flatnonzero(scored)[perm] != idx).sum())
        ref = torch.tensor(values, dtype=torch.float32)
        shuffle_note = dict(shuffle_seed=a.shuffle_seed, derived_seed=seed, n_scored=int(idx.size), n_positions_moved=moved)
        print(f"condition E: reference accessibility permuted among {idx.size} scored residues "
              f"({moved} moved, derived seed {seed})")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chain = {"molecule_type": "protein", "chain_ids": ["A"], "sequence": row.sequence}
    msa = glob.glob(MSA_GLOB.format(sha=hashlib.sha256(row.sequence.encode()).hexdigest())) + glob.glob(a.msa_glob or "")
    if msa:
        chain["main_msa_file_paths"] = [msa[0]]
    elif a.use_msa_server:
        print("no cached MSA; fetching from the MMseqs2 server (as Stage 3 did)")
    elif a.no_msa:
        print("WARNING: running single-sequence (no MSA). Predictions are NOT comparable to the Stage 3 candidates, "
              "which were generated with the cached MSAs.")
    else:
        sys.exit("no cached Stage 3 MSA for this sequence; pass --msa-glob <pattern> or --no-msa to run single-sequence")
    query = out / f"query_{a.entry}.json"
    query.write_text(json.dumps({"queries": {a.entry: {"chains": [chain]}}}))
    runner = yaml.safe_load(Path(a.runner_yaml).read_text())
    server = bool(a.use_msa_server and not msa)
    runner.setdefault("experiment_settings", {}).update(seeds=a.seeds, skip_existing=False, use_msa_server=server, use_templates=False)
    runner_path = out / "runner.yml"
    runner_path.write_text(yaml.safe_dump(runner, sort_keys=False))

    torch.set_num_threads(a.threads)
    guide = AccessGuidance(ref, lmask, cmask, out, a.entry, a.step_rms, a.schedule, a.guide_fraction, row.sequence)
    guide.formed_threshold, guide.formed_width = a.formed_threshold, a.formed_width
    guide.repair_steps = a.repair_steps
    guide.relative_fraction = a.relative_fraction
    guide.lever = a.lever
    guide.model = a.model
    guide.aa = residue_types(row.sequence)
    if a.model == "v2":
        guide.v2 = AccessibilityV2().double()
        guide.v2.load_state_dict({k: v.double() for k, v in torch.load(a.v2_params).items()})
        guide.v2.eval()
        for q in guide.v2.parameters():
            q.requires_grad_(False)
    if a.lever == "chi" and a.model != "v2":
        sys.exit("--lever chi requires --model v2: chi angles carry exactly zero gradient under v1")
    guide.shuffle_note = shuffle_note
    from openfold3.core.model.structure.diffusion_module import DiffusionModule, SampleDiffusion
    dm_init, sd_init = DiffusionModule.__init__, SampleDiffusion.__init__

    def dm_with_hook(self, *args, **kwargs):
        dm_init(self, *args, **kwargs)
        self.register_forward_hook(guide, with_kwargs=True)

    def sd_with_hook(self, *args, **kwargs):
        sd_init(self, *args, **kwargs)
        self.register_forward_pre_hook(guide.capture_sampler, with_kwargs=True)

    if not a.no_hook:
        DiffusionModule.__init__ = dm_with_hook              # the hooks are attached when the model is built; nothing else changes
        SampleDiffusion.__init__ = sd_with_hook
    from openfold3.run_openfold import cli
    cli.main(args=["predict", "--query-json", str(query), "--output-dir", str(out / "structures"), "--runner-yaml", str(runner_path),
                   "--use-msa-server", str(server), "--use-templates", "False",
                   "--num-diffusion-samples", str(a.num_diffusion_samples)], standalone_mode=False)
    if a.no_hook:
        return
    path = guide.save()
    if not guide.rows:
        print(f"no guided steps (step_rms = {a.step_rms:g}); structures in {out / 'structures'}")
        return
    df = pd.DataFrame(guide.rows)
    g = df[df.applied]
    g = df[df.applied] if "applied" in df else df
    print(f"{len(df)} step records ({len(g)} guided) over steps {int(df.step.min())}-{int(df.step.max())} "
          f"of {guide.info['total_steps']}; lambda = {a.step_rms:g} A ({a.schedule})")
    if "settle_median" in df:
        sm = df.settle_median.dropna()
        if len(sm):
            print(f"  per-residue movement of the denoised estimate between steps: median {sm.median():.3f} A, "
                  f"last step {sm.iloc[-1]:.3f} A  (what --formed-threshold is chosen against)")
    if not len(g):
        print(f"  no guided steps; structures in {out / 'structures'}")
        return
    print(f"  requested {a.step_rms:g} A -> x0 move {g.x0_disp_rms.mean():.3f} A on average "
          f"(amplification {g.amplification.min():.3f}-{g.amplification.max():.3f})")
    print(f"  L_access over the guided window: {g.loss_before.iloc[0]:.5f} -> {g.loss_before.iloc[-1]:.5f}; "
          f"mean per-step change from the displacement {float((g.loss_after - g.loss_before).mean()):+.3e}")
    print(f"  last guided step: C-alpha adjacent {g.after_ca_adjacent_mean.iloc[-1]:.3f} A "
          f"({int(g.after_n_ca_bond_outliers.iloc[-1])} outliers), peptide C-N {g.after_peptide_cn_mean.iloc[-1]:.3f} A "
          f"({int(g.after_n_peptide_outliers.iloc[-1])} outliers), Rg {g.after_radius_of_gyration.iloc[-1]:.2f} A, "
          f"{int(g.after_n_ca_clashes.iloc[-1])} clashes -> {path}")


if __name__ == "__main__":
    main()
