# Stage 6 method: how accessibility-guided diffusion works

This document describes the guided sampler used in the Stage 6 validation campaign, from the hook that intercepts
OpenFold3 to the size of each correction. It covers the final configuration only. The checks, pilots and rejected
alternatives behind each choice are in [DEVELOPMENT.md](DEVELOPMENT.md).

**In one line:** predict the clean structure → estimate its accessibility → measure the error against the reference →
differentiate → convert the gradient into side-chain rotations → rotate by a calibrated amount → let OpenFold3 continue.

| File | Role |
| --- | --- |
| [scripts/guide_diffusion.py](scripts/guide_diffusion.py) | Attaches the hooks, computes the loss and gradient, scales and applies each correction |
| [scripts/torsion_lever.py](scripts/torsion_lever.py) | Converts atom gradients into torsion gradients and applies rotations |
| [../stage5/accessibility_v2.py](../stage5/accessibility_v2.py) | The differentiable accessibility model (V2) |
| [jobs/submit_campaign.pbs](jobs/submit_campaign.pbs) | The validation configuration |

## Contents

1. [Overview](#1-overview)
2. [Where guidance enters OpenFold3](#2-where-guidance-enters-openfold3)
3. [The reference accessibility](#3-the-reference-accessibility)
4. [The V2 accessibility model](#4-the-v2-accessibility-model)
5. [The loss](#5-the-loss)
6. [The gradient](#6-the-gradient)
7. [From atom gradients to side-chain rotations](#7-from-atom-gradients-to-side-chain-rotations)
8. [How strong each correction is](#8-how-strong-each-correction-is)
9. [Compensating for the sampler](#9-compensating-for-the-sampler)
10. [When guidance runs](#10-when-guidance-runs)
11. [The complete algorithm](#11-the-complete-algorithm)
12. [Comparison with the research plan](#12-comparison-with-the-research-plan)
13. [Parameters and commands](#13-parameters-and-commands)

## Notation

| Symbol | Meaning |
| --- | --- |
| $k$ | Sampling step, $0,\dots,199$ |
| $X_{\mathrm{noisy}}$ | Noisy coordinates fed to the denoiser at step $k$ |
| $\hat X_0$ | OpenFold3's predicted clean structure (the *denoised estimate*) at step $k$ |
| $t$ | Current noise level; $c_{k+1}$ is the next scheduled level |
| $\mathbf x_j$, $\mathbf g_j$ | Position of atom $j$ and the loss gradient with respect to it |
| $\hat A_i$, $A_i^{\mathrm{ref}}$ | Predicted and reference relative accessibility of residue $i$ |
| $\chi_k$ | The $k$-th rotatable side-chain torsion in the protein |
| $f$ | Dimensionless relative strength (`--relative-fraction`); not the window fraction `--guide-fraction` |
| $m_k$ | OpenFold3's own movement at step $k$: median aligned Cα displacement, in Å |
| $\lambda_k$ | Target movement of the *next sample*, in Å |
| $a_k$ | Sampler amplification: Å of next-sample movement per Å of change in $\hat X_0$ |
| $D_k$ | Displacement applied to the *denoised estimate*, in Å: $D_k = \lambda_k / a_k$ |

---

## 1. Overview

During a late window of OpenFold3's 200 denoising steps, the hook estimates how solvent-exposed each residue of the
predicted clean structure is, compares this with a reference profile, and rotates side chains so the two agree more
closely. OpenFold3 then continues from the adjusted prediction. Its weights are frozen and its sampling loop is not
edited. The method has five parts: an accessibility model (§4), a loss (§5), its gradient (§6), a conversion of that
gradient into side-chain rotations (§7), and a rule for how far to rotate (§8–9).

## 2. Where guidance enters OpenFold3

At step $k$ the denoiser predicts

$$
\hat X_0 = D_\theta(X_{\mathrm{noisy}},\, t,\, c),
$$

where $D_\theta$ is the pretrained network and $c$ is the conditioning (sequence, MSA and other inputs). The sampler then
moves the sample towards $\hat X_0$. Guidance inserts one step between the two:

$$
X_{\mathrm{noisy}} \;\to\; \hat X_0 \;\to\; \hat X_0^{\mathrm{guided}} = \hat X_0 + \Delta X \;\to\; X_{\mathrm{next}}.
$$

Only the clean estimate the sampler receives changes. The noisy sample, noise schedule and update rule are OpenFold3's
own.

This is done with PyTorch hooks, functions that run when a module finishes its forward pass and may replace its output.
[guide_diffusion.py](scripts/guide_diffusion.py#L593-L603) registers two when OpenFold3 builds its model, so no
OpenFold3 source file is modified.

| Hook | Attached to | What it does |
| --- | --- | --- |
| Forward pre-hook, [`capture_sampler`](scripts/guide_diffusion.py#L344-L350) | `SampleDiffusion` | Reads the noise schedule and the sampler constants $s_{\mathrm{step}}$, $\gamma_0$, $\gamma_{\min}$. Changes nothing. |
| Forward hook, [`__call__`](scripts/guide_diffusion.py#L352-L468) | `DiffusionModule` | Receives $\hat X_0$ for every sample. Returns `None` (output untouched) outside the window, `output + disp` inside it. |

Each diffusion sample is handled independently, with its own history.

## 3. The reference accessibility

The target is `rel_1.4` from Stage 3: the relative solvent accessibility (RSA) of each residue in the experimental PDB
structure, computed with a 1.4 Å probe, $\mathrm{RSA}_i = \mathrm{SASA}_i / \mathrm{SASA}_{i,\max}$. It is
[loaded](scripts/guide_diffusion.py#L531-L536) with missing values set to 0 and values clipped to the closed interval
$[0, 1]$, and is fixed for the whole rollout. Two masks come with it:

| Mask | Meaning |
| --- | --- |
| `cmask` | The residue's Cα is resolved in the experimental structure, so it counts as a neighbour when computing density |
| `lmask` | The residue has a usable reference value, so it can contribute an error term |

These are synthetic measurements standing in for the CpK/tetrazine labelling experiment. Real labelling data,
measurement noise and dye reachability are not part of Stage 6.

## 4. The V2 accessibility model

The guide needs the accessibility of the current predicted structure as a differentiable function of its coordinates.
That is the Stage 5 V2 model. Its fitted parameters are loaded and frozen; nothing is trained during guidance.

### Why V2 and not V1

| Model | Inputs | Validation Pearson | Validation MAE |
| --- | --- | --- | --- |
| V1 | Cα positions | 0.837 | 0.101 |
| V2 | Cα positions, side-chain centroids, amino acid types | 0.964 | 0.049 |

The decisive difference for guidance is not accuracy. Rotating a side chain leaves its Cα in place, so V1 sees no change
and gives **exactly zero gradient** for any side-chain rotation. V2 reads the side-chain centroid, so rotating a side
chain towards the core or the surface changes its prediction. V2 also ranks a protein's own 25 candidates by their true
accessibility error better (median Spearman +0.73 against +0.19). See the [Stage 5 README](../stage5/README.md).

V2 has 46 trainable parameters, fitted on the 30 development proteins only: six scalars ($r_0$, $r_1$, $\tau$, $s$, $b$,
$u$) and two vectors of length 20 ($w$ and $\beta$, one entry per amino acid type).

### Side-chain centroids

For residue $i$ with side-chain heavy atoms $S_i$,

$$
\mathbf r_i^{SC} = \frac{1}{|S_i|}\sum_{j\in S_i}\mathbf x_j .
$$

Glycine, or any residue whose side chain is missing, uses its Cα position. In code the centroid is a fixed linear map
on the atom array, `sc = sc_w @ x` ([guide_diffusion.py](scripts/guide_diffusion.py#L200-L210)), so the loss stays
differentiable with respect to every atom.

### Local density

A residue with many close neighbours is more likely buried. V2 counts neighbours softly, through two channels:

$$
\rho_i =
\underbrace{\sum_{j\ne i} w_{q_j}\,\sigma\!\left(\frac{r_0 - d_{ij}^{SC}}{\tau}\right)}_{\text{side-chain channel}}
\;+\;
\underbrace{u\sum_{j\ne i} \sigma\!\left(\frac{r_1 - d_{ij}^{CA}}{\tau}\right)}_{\text{C}\alpha\text{ channel}}
$$

| Symbol | Meaning |
| --- | --- |
| $d_{ij}^{SC}$, $d_{ij}^{CA}$ | Distance between the side-chain centroids, and between the Cα atoms, of residues $i$ and $j$ |
| $q_j$ | Amino acid type of neighbour $j$ |
| $w_{q_j} \ge 0$ | How strongly a neighbour of that type crowds residue $i$ (softplus-constrained) |
| $u > 0$ | Weight of the Cα channel (softplus-constrained) |
| $r_0$, $r_1$ | Distance at which a neighbour contributes half its weight |
| $\tau$ | Width of the transition |
| $\sigma(z)$ | The logistic function $1/(1+e^{-z})$ |

Self-pairs are removed ([accessibility_v2.py](../stage5/accessibility_v2.py#L53-L60)).

A hard cutoff ("is the neighbour within 8 Å?") is constant almost everywhere and jumps at the cutoff, so it gives no
gradient to follow. The sigmoid falls smoothly with distance instead. With $r = 8$ Å and $\tau = 1$ Å, a neighbour at
6, 8 and 10 Å contributes 0.881, 0.500 and 0.119.

### Density to accessibility

$$
\hat A_i = \sigma\!\left(\frac{b + \beta_{q_i} - \rho_i}{s}\right)
$$

$b$ is a global bias, $\beta_{q_i}$ a correction for residue $i$'s own type, and $s$ a scale. For a given residue type,
more crowding means lower predicted accessibility. The prediction lies in the open interval $(0, 1)$; the reference lies
in $[0, 1]$.

## 5. The loss

[`loss_atoms()`](scripts/guide_diffusion.py#L200-L210) is the mean squared error over the residues in
$M = \texttt{cmask} \cap \texttt{lmask}$:

$$
L_{\mathrm{access}}(\hat X_0) = \frac{1}{|M|}\sum_{i\in M}\left(\hat A_i(\hat X_0) - A_i^{\mathrm{ref}}\right)^2 .
$$

All resolved residues contribute to density; only residues that also have a usable reference contribute an error term,
so unresolved residues and missing measurements cannot introduce spurious errors.

*Example.* Four scored residues with (reference, predicted) = (0.90, 0.50), (0.20, 0.60), (0.70, 0.65), (0.10, 0.15)
have squared errors 0.16, 0.16, 0.0025 and 0.0025, so $L_{\mathrm{access}} = 0.325/4 = 0.08125$.

The loss contains no terms for bond geometry, clashes, compactness, OpenFold3 confidence or RMSD to the native
structure. Plausibility is maintained by OpenFold3's own denoising, by a correction restricted to side-chain rotations
(§7), and by a step size tied to OpenFold3's own motion (§8). This loss is also distinct from Stage 4's reranking score,
which combines confidence with accessibility MAE after generation.

## 6. The gradient

The gradient $G = \nabla_X L_{\mathrm{access}} \in \mathbb R^{N\times 3}$ has one row
$\mathbf g_j = \partial L / \partial \mathbf x_j$ per atom.

OpenFold3 predicts under `torch.inference_mode()`, where autograd is disabled and its output carries no computational
graph. Only the accessibility model needs differentiating, so [`gradient_atoms()`](scripts/guide_diffusion.py#L212-L218)
re-enables autograd locally on an independent copy:

```python
with torch.inference_mode(False), torch.enable_grad():
    z = x.detach().clone().double().requires_grad_(True)
    loss = self.loss_atoms(z)
    (g,) = torch.autograd.grad(loss, z)
```

The copy (`detach().clone()`) leaves OpenFold3's tensor unaltered; double precision suits the small loss changes
involved; and the gradient passes through V2 only, never through OpenFold3. Index tensors built inside the hook are
themselves inference tensors and cannot be saved for backward, so they are cloned out of inference mode first
([`normal_tensor`](scripts/guide_diffusion.py#L111-L122)).

## 7. From atom gradients to side-chain rotations

Moving atoms directly along $-G$ distorts covalent geometry, and rotating backbone torsions increased RMSD in the pilots
([DEVELOPMENT.md](DEVELOPMENT.md#3-design-decisions)). The validation configuration (`--lever chi`) therefore only
**rotates side chains about their existing bonds**. A rigid rotation about a bond leaves that bond's length and every
bond length and angle within the rotated group unchanged, so the correction preserves local covalent geometry to
floating-point precision and does not move the backbone. Later denoising steps may still change both.

### The torsions that are rotated

| Torsion | Rotation axis | What moves |
| --- | --- | --- |
| $\chi_1$ | Cα → Cβ | Everything beyond Cβ (Cγ onwards) |
| $\chi_2$ | Cβ → Cγ | Everything beyond Cγ |
| $\chi_3$, $\chi_4$ | Further out | The remaining tips of long side chains |

[`chi_torsions()`](scripts/torsion_lever.py#L162-L194) reads each atom's depth from its PDB name (CB → 1, CG → 2, …), so
$\chi_k$ rotates about the bond from depth $k-1$ to depth $k$ and moves every atom at depth $k+1$ or more. The number of
rotatable torsions is [capped by residue type](scripts/torsion_lever.py#L144-L151) so that ring bonds are never rotated:

| Residue types | Rotatable χ |
| --- | --- |
| A, G, P | 0 (none, or a ring) |
| C, S, T, V | 1 |
| D, F, H, I, L, N, W, Y | 2 (aromatic rings move as a rigid body) |
| E, M, Q | 3 |
| K, R | 4 |

### The chain rule

For torsion $\chi_k$ let $\mathbf u_k$ be the unit vector along its bond, $\mathbf o_k$ a point on the bond, and $B_k$
the atoms it moves. A small rotation moves atom $j$ at velocity $\mathbf u_k \times (\mathbf x_j - \mathbf o_k)$, so

$$
\frac{\partial L}{\partial \chi_k}
= \sum_{j\in B_k} \mathbf g_j \cdot \frac{\partial \mathbf x_j}{\partial \chi_k}
= \sum_{j\in B_k} \mathbf g_j \cdot \left[\mathbf u_k \times (\mathbf x_j - \mathbf o_k)\right].
$$

This has the form of a torque: each atom's gradient acts at a lever arm from the bond axis. It is implemented in
[`general_gradient()`](scripts/torsion_lever.py#L213-L217):

```python
u, o, mask = _axes(x, torsions)
lever = torch.cross(u[:, None, :].expand(-1, x.shape[0], -1), x[None, :, :] - o[:, None, :], dim=-1)
return ((lever * g[None, :, :]).sum(-1) * mask.to(g.dtype)).sum(-1)
```

If a side chain points into the core but the reference says the residue is exposed, the gradient on its atoms points
outwards, and its projection onto each rotatable bond gives the direction and relative amount each bond should turn.

### Direction only

The angular gradient is normalised:

$$
\mathbf d_\chi = -\frac{\nabla_\chi L}{\mathrm{RMS}(\nabla_\chi L)} .
$$

This keeps the direction (which bonds turn, which way, and how much relative to each other) and discards the magnitude,
which is set separately (§8). Raw gradients are small (about $10^{-4}$ per residue) and vary between proteins and steps,
so they are a poor guide to distance. If the gradient scale is zero or not finite, the step is skipped
([`torsion_step_general`](scripts/guide_diffusion.py#L220-L244)).

## 8. How strong each correction is

OpenFold3's clean estimate moves substantially early in sampling and little late: a median of about 0.2 Å per residue
per step at step 50, and about 0.002 Å at step 199. A fixed guidance distance is therefore negligible early and large
late; 0.005 Å is 4% of OpenFold3's own motion at step 50 but 57% at step 175.

`--schedule relative` ties guidance to that motion. At every step, guided or not, the hook:

1. aligns the current clean Cα estimate onto the previous one for the same sample
   ([`superpose`](scripts/guide_diffusion.py#L71-L80)), because OpenFold3 randomly rotates and translates the sample
   between steps and raw differences would measure that rather than structural change;
2. takes the median displacement over resolved Cα atoms, $m_k$
   ([`settled`](scripts/guide_diffusion.py#L260-L275));
3. stores the current, uncorrected estimate as the reference for the next step.

The target movement of the next sample is then

$$
\lambda_k = f\, m_k \quad [\text{Å}]
$$

([`lam`](scripts/guide_diffusion.py#L281-L302)). $f = 1$ means guidance moves the structure as much as OpenFold3 itself
is moving it at that step, and guidance shrinks automatically as the structure settles. For the χ lever the movement is
measured as the RMS displacement of side-chain atoms, since Cα does not move.

$f$ is read from `chosen_fraction.json`, written by a selection run on development proteins. No tested value improved on
control there, so the pre-specified fallback $f = 1.0$ was used. It was not shown to be optimal
([DEVELOPMENT.md](DEVELOPMENT.md#4-guidance-strength-selection-on-development-proteins)).

## 9. Compensating for the sampler

The hook changes $\hat X_0$, but what matters is how far the next sample moves. OpenFold3's sampler forms

$$
\delta = \frac{X_{\mathrm{noisy}} - \hat X_0}{t}, \qquad
X_{\mathrm{next}} = X_{\mathrm{noisy}} + s_{\mathrm{step}}\,(c_{k+1} - t)\,\delta .
$$

A change $d$ in the clean estimate therefore moves the next sample by $a_k\, d$, where

$$
a_k = s_{\mathrm{step}}\,\frac{|c_{k+1} - t|}{t}
$$

([`amplification`](scripts/guide_diffusion.py#L338-L341)). Measured values are about 0.70 early in sampling, 0.13 when
the churn noise switches off, and 0.25 at the end. To make the next sample move $\lambda_k$, the hook moves the clean
estimate by

$$
D_k = \frac{\lambda_k}{a_k}
$$

(`x0_rms = lam / amp`, [line 426](scripts/guide_diffusion.py#L426)).

*Example.* With $m_k = 0.02$ Å and $f = 1$, the target is $\lambda_k = 0.02$ Å of next-sample movement. If
$a_k = 0.25$, the side chains of the clean estimate are rotated by $D_k = 0.02/0.25 = 0.08$ Å RMS.

Rotation is not linear in angle, so [`torsion_step_general()`](scripts/guide_diffusion.py#L220-L244) calibrates:

1. Predict the first-order displacement of a unit step along $\mathbf d_\chi$
   ([`predict_displacement`](scripts/torsion_lever.py#L220-L224)) and scale the angles to give $D_k$.
2. Apply the rotations one torsion at a time, recomputing each bond axis from the current coordinates
   ([`apply_general`](scripts/torsion_lever.py#L227-L233), Rodrigues' formula).
3. Superpose the result back onto the original on Cα, removing any rigid-body drift.
4. Measure the achieved side-chain RMS displacement. If it is more than 2% from $D_k$, rescale and repeat, up to three
   attempts.

The displacement is masked to real atoms and returned as `output + disp` ([line 468](scripts/guide_diffusion.py#L468)).
The 2% tolerance applies to distance moved, not to the loss: there is no accept-or-reject test, and individual
corrections are not required to lower the loss.

## 10. When guidance runs

The window is set by `--guide-fraction 0.3` and `--repair-steps 20`
([`capture_sampler`](scripts/guide_diffusion.py#L344-L350), [`in_window`](scripts/guide_diffusion.py#L277-L279)):

$$
\text{first guided step} = \mathrm{round}\big((1 - 0.3)\times 200\big) = 140, \qquad
140 \le k < 200 - 20 = 180 .
$$

| Steps | Count | What happens |
| --- | --- | --- |
| 0–139 | 140 | Unguided. OpenFold3 establishes the fold; motion $m_k$ is tracked. |
| 140–179 | 40 | Eligible for guidance, applied when $m_k > 0$ and the gradient is finite and non-zero |
| 180–199 | 20 | Unguided repair steps. OpenFold3 refines the adjusted structure. |

The window fraction is 30%, but with 20 repair steps reserved, at most 40 of 200 steps (20%) are guided. Accessibility
computed on near-random early coordinates is not meaningful, and in the pilots guidance applied earlier had little
lasting effect ([DEVELOPMENT.md](DEVELOPMENT.md#3-design-decisions)).

## 11. The complete algorithm

Pseudocode for one diffusion sample; the hook does the same for each sample in the batch.

```python
reference = load_rel_1_4(entry)                 # fixed, clipped to [0, 1]
v2 = load_fitted_v2()                           # frozen Stage 5 model
f = read_chosen_fraction()                      # 1.0 in the validation campaign

previous_ca = None
for k in range(200):
    noisy, t = sampler.prepare_step(sample, k)
    clean = denoiser(noisy, t, conditioning)                   # OpenFold3, unchanged

    motion = median_aligned_ca_motion(clean, previous_ca)      # unavailable at step 0
    previous_ca = copy_ca(clean)                               # stored BEFORE any correction

    if 140 <= k < 180 and motion > 0:
        loss, g = gradient_atoms(clean, v2, reference)         # masked MSE, autograd on a copy
        g_chi = general_gradient(clean, g, chi_torsions)       # chain rule onto torsions
        if finite_nonzero_rms(g_chi):
            direction = -g_chi / rms(g_chi)
            target = f * motion / amplification(k, t)          # D_k, in angstroms
            clean = rotate_to_target_rms(clean, direction, target)   # up to 3 tries, 2% tolerance

    sample = sampler.update(noisy, clean, t, k)                # OpenFold3's own update rule
```

**What is logged.** At every step the hook records the loss of the uncorrected estimate and OpenFold3's per-step
motion. On steps where a correction is attempted it also records the amplification, target movement, gradient size and
Cα-chain and peptide-bond geometry before the correction. When a correction is applied, it adds the achieved
displacement, the loss after the correction and the geometry after it.

Because χ rotations never move Cα, any change in Cα RMSD can only arise indirectly, through later denoising steps that
respond to the adjusted side chains.

## 12. Comparison with the research plan

The research plan wrote guidance schematically as $\Delta X = \Delta X_{\mathrm{OpenFold3}} - \lambda_t\nabla_X
L_{\mathrm{access}}$. The implementation keeps that structure and realises each part as follows.

| Component | Research plan | Stage 6 implementation |
| --- | --- | --- |
| Accessibility function | Differentiable neighbour density | Stage 5 V2, side-chain and residue-type aware |
| Gradient and update | Step along $-\nabla_X L$ | Gradient projected onto side-chain torsions; normalised χ rotations |
| Strength $\lambda_t$ | A schedule | $f \times$ OpenFold3's own motion, divided by the sampler amplification |
| Schedule | Late-only, ramp or confidence-based | Late window (steps 140–179) with 20 repair steps |
| Safeguards | Weak guidance, clipping, step limits, geometry monitoring | Geometry-preserving rotations, motion-relative steps, geometry logged on guided steps |
| Integration | Modify the denoising process | PyTorch hooks; OpenFold3 source unchanged |

## 13. Parameters and commands

### Validation configuration

| Flag | Value | Meaning | Source of the value |
| --- | --- | --- | --- |
| `--model` | `v2` | Accessibility model | Stage 5; V1 gives χ zero gradient |
| `--lever` | `chi` | Rotate side chains only | Pilots 1–6 ([DEVELOPMENT.md](DEVELOPMENT.md)) |
| `--schedule` | `relative` | $\lambda_k = f\,m_k$ | Pilot 3 |
| `--relative-fraction` | 1.0 | $f$ | Pre-specified fallback after development selection |
| `--guide-fraction` | 0.3 | Window starts at step 140 | Pilots 2–4 |
| `--repair-steps` | 20 | Steps 180–199 unguided | Pilots 2–4 |
| `--shuffle-seed` | sampling seed | Condition E only: permute the reference among scored residues | Control design |
| `--step-rms` | 0 | Control arms only: same code path, zero displacement | Control design |

Other options (`--lever cartesian | torsion | torsion-all`, `--schedule const | ramp | decay | confidence`,
`--model v1`) remain in the script for reproducing the pilots.

### Running one protein

From the repository root, in the `openfold3` environment:

```bash
# guided
python stage6/scripts/guide_diffusion.py --entry 1PTF_A --seeds 42 --num-diffusion-samples 5 \
    --model v2 --lever chi --schedule relative --relative-fraction 1.0 --guide-fraction 0.3 --repair-steps 20 \
    --out <dir>/chi
# matched control: identical code path and seed, zero displacement
python stage6/scripts/guide_diffusion.py --entry 1PTF_A --seeds 42 --num-diffusion-samples 5 \
    --model v2 --step-rms 0 --out <dir>/control
```

Each run writes `structures/`, `guidance_info.json` and `guided_steps_<entry>.csv` (one row per step and sample, with
the fields described under "What is logged"). `--v2-params` gives the path to
the fitted V2 weights.

The full campaign commands are in [README.md](README.md#running-it) and the outcome is in [RESULTS.md](RESULTS.md).
