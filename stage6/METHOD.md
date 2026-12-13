# Stage 6 method: how accessibility-guided diffusion works

This document explains the guided sampler used in the Stage 6 validation campaign, from the hook that intercepts
OpenFold3 to the size of each correction. It describes the final configuration only. Why each choice was made, and the
alternatives that were tried and rejected, are in [DEVELOPMENT.md](DEVELOPMENT.md).

**In one line:** predict the clean structure → estimate its accessibility → measure the error against the reference →
differentiate → turn the gradient into side-chain rotations → rotate by a calibrated amount → let OpenFold3 continue.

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
12. [What the plan proposed and what was built](#12-what-the-plan-proposed-and-what-was-built)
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
| $f$ | Relative strength (`--relative-fraction`). **Not** the window fraction `--guide-fraction` |
| $m_k$ | OpenFold3's own movement at step $k$ (median aligned Cα displacement) |
| $a_k$ | Sampler amplification: how far the next sample moves per Å of change in $\hat X_0$ |

---

## 1. Overview

OpenFold3 generates a structure by starting from random coordinates and denoising them over 200 steps. At every step its
diffusion module predicts what the finished, clean structure should look like, and the sampler uses that prediction to
take a step towards it.

Stage 6 intercepts that prediction. During a late window of steps, it estimates how solvent-exposed each residue is,
compares this with the reference profile, and rotates side chains so the two agree slightly better. OpenFold3 then
carries on from the adjusted prediction. Its pretrained weights never change and its sampling loop is not edited.

There are five mathematical pieces:

1. An accessibility model that maps coordinates to per-residue accessibility (§4).
2. A loss that scores disagreement with the reference (§5).
3. The gradient of that loss with respect to every atom (§6).
4. A conversion of that gradient into side-chain rotations (§7).
5. A rule for how far to rotate, given where the sampler is (§8–9).

```mermaid
flowchart TD
    A[Noisy coordinates] --> B[OpenFold3 predicts a clean structure]
    B --> C{Step inside the guidance window?}
    C -->|Yes| D[Estimate accessibility with V2 and calculate the loss]
    D --> E[Gradient on atoms, then on side-chain torsions]
    E --> F[Rotate side chains by a calibrated amount]
    F --> G[OpenFold3 updates the sample]
    C -->|No| G
    G -->|Next step| B
    G -->|Finished| H[Final structure]
```

## 2. Where guidance enters OpenFold3

### Normal sampling

At step $k$ the denoiser predicts

$$
\hat X_0 = D_\theta(X_{\mathrm{noisy}},\, t,\, c),
$$

where $D_\theta$ is the pretrained network and $c$ is the conditioning (sequence, MSA and other inputs). The sampler then
moves the sample towards $\hat X_0$ and repeats:

$$
X_{\mathrm{noisy}} \;\to\; \hat X_0 \;\to\; X_{\mathrm{next}}.
$$

### Guided sampling

Guidance inserts one extra step:

$$
X_{\mathrm{noisy}} \;\to\; \hat X_0 \;\to\; \hat X_0^{\mathrm{guided}} = \hat X_0 + \Delta X \;\to\; X_{\mathrm{next}}.
$$

Only the clean estimate the sampler receives changes. The noisy sample, the noise schedule and the update rule are
OpenFold3's own.

### How this is done in code

A PyTorch *forward hook* is a function that runs every time a module finishes its forward pass and may replace the
module's output. [guide_diffusion.py](scripts/guide_diffusion.py#L593-L603) registers two hooks when OpenFold3 builds
its model, so no OpenFold3 source file is modified.

| Hook | Attached to | What it does |
| --- | --- | --- |
| Forward pre-hook, [`capture_sampler`](scripts/guide_diffusion.py#L344-L350) | `SampleDiffusion` | Reads the noise schedule and the sampler constants $s_{\mathrm{step}}$, $\gamma_0$, $\gamma_{\min}$. Changes nothing. |
| Forward hook, [`__call__`](scripts/guide_diffusion.py#L352-L468) | `DiffusionModule` | Receives $\hat X_0$ for every sample. Returns `None` (output untouched) outside the window, or `output + disp` inside it. |

The hook handles each diffusion sample independently and keeps a separate history for each.

## 3. The reference accessibility

The target is `rel_1.4` from Stage 3: the relative solvent accessibility (RSA) of each residue in the experimental PDB
structure, computed with a 1.4 Å probe,

$$
\mathrm{RSA}_i = \frac{\mathrm{SASA}_i}{\mathrm{SASA}_{i,\max}}.
$$

It is [loaded](scripts/guide_diffusion.py#L531-L536), missing values are set to 0, and values are clipped to $[0, 1]$.
The profile is fixed for the whole rollout.

| Residue | Reference RSA | Interpretation |
| --- | --- | --- |
| 1 | 0.90 | Highly exposed |
| 2 | 0.15 | Mostly buried |
| 3 | 0.50 | Partially exposed |
| 4 | 0.05 | Deeply buried |

Two masks come with it:

| Mask | Meaning |
| --- | --- |
| `cmask` | The residue's Cα is resolved in the experimental structure, so it counts as a neighbour when computing density |
| `lmask` | The residue has a usable reference value, so it can contribute an error term |

**These are synthetic measurements.** They stand in for the CpK/tetrazine labelling experiment the project is building
towards. Real labelling data, measurement noise and dye reachability are not part of Stage 6.

## 4. The V2 accessibility model

To compare with the reference, the guide needs the accessibility of the *current* predicted structure, and it needs it
to be differentiable. That is the Stage 5 model. Its fitted parameters are loaded and frozen; nothing is trained during
guidance.

### Why V2 and not V1

| Model | Inputs | Validation Pearson | Validation MAE |
| --- | --- | --- | --- |
| V1 | Cα positions | 0.837 | 0.101 |
| V2 | Cα positions, side-chain centroids, amino acid types | 0.964 | 0.049 |

The decisive difference for guidance is not accuracy. Rotating a side chain leaves its Cα where it is, so V1 sees no
change and returns **exactly zero gradient** for any side-chain rotation. V2 reads the side-chain centroid, so a side
chain pointing into the core and one pointing into solvent get different accessibilities, and rotating between them has
a gradient. V2 also ranks a protein's own 25 candidates by their true accessibility error far better (median Spearman
+0.73 against +0.19). See the [Stage 5 README](../stage5/README.md).

V2 has 45 parameters, fitted on the 30 development proteins only.

### Step 1: side-chain centroids

For residue $i$ with side-chain heavy atoms $S_i$,

$$
\mathbf r_i^{SC} = \frac{1}{|S_i|}\sum_{j\in S_i}\mathbf x_j .
$$

Glycine, or any residue whose side chain is missing, uses its Cα position instead.

*Example.* A residue with CB at (2, 3, 4), CG at (4, 5, 6) and CD at (6, 7, 8) has centroid (4, 5, 6).

In code the centroid is a fixed linear map on the full atom array, `sc = sc_w @ x`
([guide_diffusion.py](scripts/guide_diffusion.py#L200-L210)), so it stays differentiable all the way back to every atom.

### Step 2: local density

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
| $w_{q_j} \ge 0$ | How much a neighbour of that type crowds residue $i$ |
| $u > 0$ | Weight of the Cα channel |
| $r_0$, $r_1$ | Distance at which a neighbour counts half |
| $\tau$ | Width of the transition |
| $\sigma(z)$ | The logistic function $1/(1+e^{-z})$ |

Self-pairs are removed ([accessibility_v2.py](../stage5/accessibility_v2.py#L53-L60)).

**Why a sigmoid instead of a cutoff.** A hard cutoff ("is the neighbour within 8 Å?") is flat almost everywhere and jumps
at 8 Å, so its gradient is zero or undefined and gives no direction to move in. The sigmoid falls smoothly with distance.
With $r = 8$ Å and $\tau = 1$ Å:

| Distance | Hard cutoff | Sigmoid |
| --- | --- | --- |
| 4 Å | 1 | 0.982 |
| 6 Å | 1 | 0.881 |
| 7 Å | 1 | 0.731 |
| 8 Å | 0 | 0.500 |
| 9 Å | 0 | 0.269 |
| 10 Å | 0 | 0.119 |
| 12 Å | 0 | 0.018 |

### Step 3: density to accessibility

$$
\hat A_i = \sigma\!\left(\frac{b + \beta_{q_i} - \rho_i}{s}\right)
$$

$b$ is a global bias, $\beta_{q_i}$ a correction for residue $i$'s own type, and $s$ a scale. For a given residue type,
more crowding means lower predicted accessibility, and the output always lies in $(0, 1)$ like the reference.

## 5. The loss

[`loss_atoms()`](scripts/guide_diffusion.py#L200-L210) uses the mean squared error over the residues in
$M = \texttt{cmask} \cap \texttt{lmask}$:

$$
L_{\mathrm{access}}(\hat X_0) = \frac{1}{|M|}\sum_{i\in M}\left(\hat A_i(\hat X_0) - A_i^{\mathrm{ref}}\right)^2 .
$$

All resolved residues contribute to everyone's density; only residues that also have a usable reference contribute an
error term. Unresolved residues and missing measurements therefore cannot introduce misleading errors.

**Worked example** with four scored residues:

| Residue | Reference | Predicted | Error | Squared error |
| --- | --- | --- | --- | --- |
| 1 | 0.90 | 0.50 | −0.40 | 0.1600 |
| 2 | 0.20 | 0.60 | +0.40 | 0.1600 |
| 3 | 0.70 | 0.65 | −0.05 | 0.0025 |
| 4 | 0.10 | 0.15 | +0.05 | 0.0025 |

$$
L_{\mathrm{access}} = \frac{0.16 + 0.16 + 0.0025 + 0.0025}{4} = 0.08125 .
$$

**What the loss does not contain.** There are no terms for bond geometry, clashes, compactness, OpenFold3 confidence or
RMSD to the native structure. Plausibility is kept by three other means: OpenFold3's own denoising, a correction that
can only rotate side chains about existing bonds (§7), and a step size tied to OpenFold3's own motion (§8). This loss is
also unrelated to Stage 4's reranking score, which combines confidence with accessibility MAE after generation.

## 6. The gradient

The loss tells us how wrong the accessibility is. The gradient tells us which atoms to move, and which way:

$$
G = \nabla_X L_{\mathrm{access}}, \qquad G \in \mathbb R^{N\times 3},
$$

one row $\mathbf g_j = \partial L / \partial \mathbf x_j$ per atom.

OpenFold3 predicts under `torch.inference_mode()`, where autograd is switched off and its output carries no graph. That
is fine, because only the accessibility model needs differentiating, not the network.
[`gradient_atoms()`](scripts/guide_diffusion.py#L212-L218) re-enables autograd locally on a fresh copy:

```python
with torch.inference_mode(False), torch.enable_grad():
    z = x.detach().clone().double().requires_grad_(True)
    loss = self.loss_atoms(z)
    (g,) = torch.autograd.grad(loss, z)
```

| Code | Purpose |
| --- | --- |
| `torch.inference_mode(False)`, `torch.enable_grad()` | Turn autograd back on inside the hook |
| `x.detach().clone()` | An independent copy, so OpenFold3's tensor is never altered |
| `.double()` | Double precision, because the loss changes are small |
| `.requires_grad_(True)` | Make the copy a leaf to differentiate with respect to |
| `torch.autograd.grad(loss, z)` | $\partial L/\partial X$, through V2 only, never through OpenFold3 |

Index tensors built inside the hook are themselves inference tensors and cannot be saved for backward, so they are
cloned out of inference mode first ([`normal_tensor`](scripts/guide_diffusion.py#L111-L122)).

Plain gradient descent would now set $X_{\mathrm{new}} = X - \lambda G$. Stage 6 does not, for the reason in the next
section.

## 7. From atom gradients to side-chain rotations

### Why not move atoms directly

Translating atoms along $-G$ ignores chemistry. Early pilots did exactly this, and bond strain grew linearly with step
size (0.74 Å of bond-length change per 1 Å moved). At its strongest setting the loss fell from 0.0189 to 0.0044 while
the structure moved from 0.61 Å to 1.01 Å RMSD from native, with 80 of 86 Cα bonds broken. Rotating backbone torsions
fixed the geometry but still made structures worse. See [DEVELOPMENT.md](DEVELOPMENT.md#what-each-lever-moves).

The validation configuration (`--lever chi`) therefore only **rotates side chains about their existing bonds**. Every
bond length and angle is preserved exactly, and the backbone is not moved at all by the correction.

### The torsions that are rotated

| Torsion | Rotation axis | What moves |
| --- | --- | --- |
| $\chi_1$ | Cα → Cβ | Everything beyond Cβ (Cγ onwards) |
| $\chi_2$ | Cβ → Cγ | Everything beyond Cγ |
| $\chi_3$, $\chi_4$ | Further out | The remaining tips of long side chains |

[`chi_torsions()`](scripts/torsion_lever.py#L162-L194) reads each atom's depth from its PDB name (CB → 1, CG → 2, …),
so $\chi_k$ rotates about the bond from depth $k-1$ to depth $k$ and moves every atom at depth $k+1$ or more. The number
of rotatable torsions is [capped by residue type](scripts/torsion_lever.py#L144-L151) so that ring bonds are never
rotated:

| Residue types | Rotatable χ |
| --- | --- |
| A, G, P | 0 (none, or a ring) |
| C, S, T, V | 1 |
| D, F, H, I, L, N, W, Y | 2 (aromatic rings move as a rigid body) |
| E, M, Q | 3 |
| K, R | 4 |

### The chain rule

For torsion $\chi_k$ let $\mathbf u_k$ be the unit vector along its bond, $\mathbf o_k$ a point on that bond, and $B_k$
the atoms it moves. Rotating by a small angle moves atom $j$ at velocity $\mathbf u_k \times (\mathbf x_j - \mathbf o_k)$,
so

$$
\frac{\partial L}{\partial \chi_k}
= \sum_{j\in B_k} \mathbf g_j \cdot \frac{\partial \mathbf x_j}{\partial \chi_k}
= \sum_{j\in B_k} \mathbf g_j \cdot \left[\mathbf u_k \times (\mathbf x_j - \mathbf o_k)\right].
$$

This is the same calculation as torque in mechanics: each atom's "force" $\mathbf g_j$ acts at a lever arm from the bond
axis. It is implemented in [`general_gradient()`](scripts/torsion_lever.py#L213-L217):

```python
u, o, mask = _axes(x, torsions)
lever = torch.cross(u[:, None, :].expand(-1, x.shape[0], -1), x[None, :, :] - o[:, None, :], dim=-1)
return ((lever * g[None, :, :]).sum(-1) * mask.to(g.dtype)).sum(-1)
```

**Intuition.** Suppose a side chain points into the core but the reference says the residue is exposed. The gradient on
its atoms points outwards. Projecting that onto each rotatable bond says which way, and how hard, each bond "wants" to
turn to swing the side chain out.

### Direction only

The angular gradient is then normalised:

$$
\mathbf d_\chi = -\frac{\nabla_\chi L}{\mathrm{RMS}(\nabla_\chi L)} .
$$

This keeps the **direction** (which bonds turn, which way, and how much relative to each other) and throws away the
**magnitude**, which is set separately in §8. Raw gradient sizes are tiny (about $10^{-4}$ per residue) and vary between
proteins and steps, so they are a poor guide to distance. If the gradient scale is zero or not finite, the step is
skipped ([torsion_step_general](scripts/guide_diffusion.py#L220-L244)).

## 8. How strong each correction is

### The problem with a fixed step

OpenFold3's clean estimate moves a great deal early in sampling and very little late: a median of about 0.2 Å per
residue per step at step 50, and about 0.002 Å at step 199. A fixed guidance distance is therefore negligible early and
overwhelming late. 0.005 Å is 4% of OpenFold3's own motion at step 50 but 57% of it at step 175.

### The relative schedule

`--schedule relative` ties guidance to OpenFold3's own motion. At every step, guided or not, the hook:

1. aligns the current clean Cα estimate onto the previous one for the same sample
   ([`superpose`](scripts/guide_diffusion.py#L71-L80)), because OpenFold3 randomly rotates and translates the sample
   between steps and raw differences would measure that rather than structural change;
2. takes the median displacement over resolved Cα atoms, $m_k$
   ([`settled`](scripts/guide_diffusion.py#L260-L275));
3. stores the current, uncorrected estimate as the reference for the next step.

The target movement of the **next sample** is then

$$
\lambda_k = f\, m_k
$$

([`lam`](scripts/guide_diffusion.py#L281-L302)). With $m_k = 0.02$ Å:

| $f$ | Target movement |
| --- | --- |
| 0 | 0 Å |
| 0.5 | 0.01 Å |
| 1.0 | 0.02 Å |
| 1.5 | 0.03 Å |
| 2.0 | 0.04 Å |

So $f = 1$ means "guidance moves the structure as much as OpenFold3 itself is moving it this step", and guidance fades
automatically as the structure settles. For the χ lever the movement is measured as the RMS displacement of side-chain
atoms, since Cα does not move.

**Where $f$ came from.** It is read from `chosen_fraction.json`, written by a selection run on development proteins.
That run found no fraction better than control, so the pre-specified fallback $f = 1.0$ was carried forward
**unselected** ([PREREGISTRATION.md](PREREGISTRATION.md#what-the-development-selection-actually-found)).

## 9. Compensating for the sampler

The hook changes $\hat X_0$, but what matters is how far the *next sample* moves. The two are not the same.

### The sampler update

OpenFold3's sampler forms

$$
\delta = \frac{X_{\mathrm{noisy}} - \hat X_0}{t}, \qquad
X_{\mathrm{next}} = X_{\mathrm{noisy}} + s_{\mathrm{step}}\,(c_{k+1} - t)\,\delta .
$$

Differentiating with respect to $\hat X_0$, a change $d$ in the clean estimate moves the next sample by $a_k\, d$, where

$$
a_k = s_{\mathrm{step}}\,\frac{|c_{k+1} - t|}{t}
$$

([`amplification`](scripts/guide_diffusion.py#L338-L341)). Measured values are about 0.70 early in sampling, 0.13 when
the churn noise switches off, and 0.25 at the end.

### Target displacement of the clean estimate

To make the next sample move $\lambda_k$, the hook moves the clean estimate by

$$
D_k = \frac{\lambda_k}{a_k}
$$

(`x0_rms = lam / amp`, [line 426](scripts/guide_diffusion.py#L426)).

*Example.* $m_k = 0.02$ Å, $f = 1$, $a_k = 0.25$: the target is $\lambda_k = 0.02$ Å in the next sample, so the
side chains in the clean estimate move $0.02/0.25 = 0.08$ Å RMS.

### Hitting the target

Rotation is not linear in angle, so [`torsion_step_general()`](scripts/guide_diffusion.py#L220-L244) calibrates:

1. Predict the first-order displacement of a unit step along $\mathbf d_\chi$
   ([`predict_displacement`](scripts/torsion_lever.py#L220-L224)) and scale the angles to give $D_k$.
2. Apply the rotations one torsion at a time, recomputing each bond axis from the current coordinates
   ([`apply_general`](scripts/torsion_lever.py#L227-L233), Rodrigues' formula).
3. Superpose the result back onto the original on Cα, removing any rigid-body drift.
4. Measure the achieved side-chain RMS displacement. If it is more than 2% from $D_k$, rescale and repeat, up to three
   attempts.

The resulting displacement is masked to real atoms and returned as `output + disp`
([line 468](scripts/guide_diffusion.py#L468)). That completes one guided step.

The 2% tolerance applies to **distance moved**, not to the loss. There is no accept-or-reject test: the hook logs the
loss before and after every correction, and individual corrections are not required to lower it.

## 10. When guidance runs

The window is set by `--guide-fraction 0.3` and `--repair-steps 20`
([`capture_sampler`](scripts/guide_diffusion.py#L344-L350), [`in_window`](scripts/guide_diffusion.py#L277-L279)):

$$
\text{first guided step} = \mathrm{round}\big((1 - 0.3)\times 200\big) = 140, \qquad
140 \le k < 200 - 20 = 180 .
$$

| Steps | Count | What happens |
| --- | --- | --- |
| 0–139 | 140 | Unguided. OpenFold3 establishes the fold. Motion $m_k$ is tracked. |
| 140–179 | 40 | Guided, whenever $m_k > 0$ and the gradient is finite and non-zero |
| 180–199 | 20 | Unguided. OpenFold3 refines the adjusted structure. |

So although the window fraction is 30%, guidance acts on at most 20% of steps.

Why late only: accessibility on a cloud of near-random atoms is meaningless, and pilots found that guidance applied
early is simply forgotten. Widening the window from 40 to 180 guided steps changed results only in the fourth decimal
place (see [DEVELOPMENT.md](DEVELOPMENT.md#choosing-the-window)).

## 11. The complete algorithm

Pseudocode for one diffusion sample. The real hook does the same for every sample in the batch, and also logs geometry
and the loss before and after each correction.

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
            target = f * motion / amplification(k, t)          # angstroms for the clean estimate
            clean = rotate_to_target_rms(clean, direction, target)   # up to 3 tries, 2% tolerance

    sample = sampler.update(noisy, clean, t, k)                # OpenFold3's own update rule
```

Because χ rotations never move Cα, any change in backbone RMSD can only arise indirectly: the adjusted side chains feed
into later denoising steps, which are free to move the backbone.

## 12. What the plan proposed and what was built

The research plan wrote guidance schematically as $\Delta X = \Delta X_{\mathrm{OpenFold3}} - \lambda_t\nabla_X
L_{\mathrm{access}}$. The implementation keeps that idea and changes how each part is realised.

| Component | Research plan | Stage 6 implementation |
| --- | --- | --- |
| Accessibility function | Differentiable neighbour density | Stage 5 V2, side-chain and residue-type aware |
| Loss | Accessibility disagreement | Masked MSE against PDB-derived RSA |
| Target data | Experimental accessibility | Synthetic: RSA of the experimental structure |
| Gradient | On coordinates | On coordinates, then projected onto side-chain torsions |
| Update | Step along $-\nabla_X L$ | Normalised χ rotations, calibrated in Å |
| Strength $\lambda_t$ | A schedule | $f \times$ OpenFold3's own motion, divided by the sampler's amplification |
| Schedule | Late-only, ramp or confidence | Late window (steps 140–179) with 20 repair steps |
| Safeguards | Weak guidance, clipping, step limits, geometry monitoring | Exact-geometry rotations, motion-relative steps, geometry logged every step |
| Integration | Modify the denoising process | PyTorch hooks; OpenFold3 source untouched |
| Training | None | None |

## 13. Parameters and commands

### Validation configuration

| Flag | Value | Meaning | Where the value came from |
| --- | --- | --- | --- |
| `--model` | `v2` | Accessibility model | Stage 5; V1 gives χ zero gradient |
| `--lever` | `chi` | Rotate side chains only | Pilots 1–6 ([DEVELOPMENT.md](DEVELOPMENT.md)) |
| `--schedule` | `relative` | Strength = $f \times$ own motion | Pilot 3 |
| `--relative-fraction` | 1.0 | $f$ | Development selection; null branch, carried forward unselected |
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

Each run writes `structures/`, `guidance_info.json` and `guided_steps_<entry>.csv` (one row per step and sample:
noise level, amplification, target and achieved movement, loss before and after, and geometry before and after).
`--v2-params` defaults to the fitted weights on the cluster; pass it explicitly elsewhere.

The full campaign commands are in [PREREGISTRATION.md](PREREGISTRATION.md#commands) and the outcome is in
[RESULTS.md](RESULTS.md).
