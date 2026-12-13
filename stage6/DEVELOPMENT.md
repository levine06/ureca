# Stage 6 development: how the method was reached

[METHOD.md](METHOD.md) describes the final guided sampler. This document records how it got there: the checks that the
hook and gradient are correct, the six pilots, and the measurements behind each design choice. The numbers here are the
ones [PREREGISTRATION.md](PREREGISTRATION.md) relies on.

Guidance was built in three steps, each checked before the next: log the loss without changing anything (step 1),
differentiate it without changing anything (step 2), then apply it (step 3, pilots 1–6). Pilots ran on validation
proteins 1PTF_A and 7DU6_A, normally with 2 structures per arm.

## Contents

- [Step 1: log the loss during diffusion](#step-1-log-the-loss-during-diffusion)
- [Step 2: check the gradient](#step-2-check-the-gradient)
- [Step 3: apply guidance](#step-3-apply-guidance)
  - [Pilot index](#pilot-index)
  - [What each lever moves](#what-each-lever-moves)
  - [Choosing the step size](#choosing-the-step-size)
  - [Choosing the window](#choosing-the-window)
  - [Choosing the accessibility model](#choosing-the-accessibility-model)
  - [What the pilots settled](#what-the-pilots-settled)
- [Choosing the strength on development proteins](#choosing-the-strength-on-development-proteins)

## Step 1: log the loss during diffusion

[log_access_loss.py](scripts/log_access_loss.py) attaches a forward hook to OpenFold3's `DiffusionModule`. At every
step and for every sample it takes the Cα atoms of the noisy input $x_t$ and of the denoised estimate $\hat x_0$, and
computes the Stage 5 (V1) loss

$$L_{\text{access}} = \frac{1}{N}\sum_{i=1}^{N}(\hat y_i - y_i)^2$$

against the Stage 3 reference RSA (1.4 Å probe, clipped to [0, 1]; scored on usable residues, with resolved Cα atoms as
neighbours, as in Stage 5). The hook returns nothing, so the output is unchanged. Each residue is one token with one atom
named `CA`.

```bash
python stage6/scripts/log_access_loss.py --entry 1L66_A --seeds 42 --num-diffusion-samples 5 --out stage6/runs/step1   # openfold3 env, CPU
```

Output: `results/access_loss_1L66_A.csv` (seed, step, sigma, sample, `loss_x0`, `loss_xt`).

**Check on 1L66_A** (seed 42, 5 samples, 200 steps, `cpu_inference.yml`):

- 1,000 loss values (200 steps × 5 samples), all finite. Cα count equals token count equals reference length (asserted).
- **Structures unchanged:** the same run with and without the hook (`--no-hook`) gives identical Cα coordinates (max
  difference 0.0 Å for all 5 samples).
- Loss of the denoised estimate $\hat x_0$: 0.0155 at step 0, 0.0153 at step 50, 0.0159 at the last step. It is already
  at the level of the experimental structure from the first step.
- Loss of the noisy input $x_t$: 0.485 until about step 100 (sigma > 100 Å), 0.10 at step 150 (sigma 4.3), 0.016 at step
  170 (sigma 0.4). Accessibility is only meaningful on $x_t$ late, but on $\hat x_0$ from the start. This is why guidance
  acts on $\hat x_0$.
- **Reruns are not bit-identical to Stage 3.** Structures differ from the Stage 3 candidates with the same seed and sample
  index by up to ~1.1 Å in Cα. A guided run therefore cannot be paired with the Stage 3 candidates, which is why the
  campaign regenerates its own unguided control.

## Step 2: check the gradient

`log_access_loss.py --gradient` keeps the step 1 logging. In the final 30% of the 200 steps (140–199) it also
differentiates $L_{\text{access}}$ with respect to the Cα coordinates of $\hat x_0$ for each sample, tests the gradient,
and records the result in `results/gradient_check_1L66_A.csv`. Nothing is returned to OpenFold3.

```bash
python stage6/scripts/log_access_loss.py --entry 1L66_A --seeds 42 --num-diffusion-samples 5 --gradient --out stage6/runs/step2
```

**Is the hook compatible with autograd?** Not directly (`results/hook_info.json`). Lightning predicts under
`torch.inference_mode()`: inside the hook inference mode is on, grad mode is off, and the denoised output is an inference
tensor with no `grad_fn`. That is fine, because only the accessibility function needs differentiating. The hook copies
$\hat x_0$ inside `torch.inference_mode(False)` and `torch.enable_grad()`, makes a fresh leaf tensor and differentiates
the loss with respect to it. The original tensor is not altered.

**Mapping checks** (1L66_A: 164 residues, 1,304 atoms):

- Cα token indices run 0 to 163 in order, and the tokens' residue types match the Stage 1 sequence (asserted).
- The reference has length 164. 162 resolved residues are neighbours and are scored; 2 unresolved residues are excluded.

**Gradient tests** (300 cases: 5 samples × 60 steps):

- Shape `(164, 3)` and finite in all 300.
- Residues that are not neighbours have exactly zero gradient, so the gradient reaches only residues in the loss.
- Gradient RMS is 1.6–1.7 × 10⁻⁴ per residue (loss per Å), steady over the window.
- **Direction.** Moving every Cα against the gradient by a small RMS step lowers the loss in 300/300 cases at 0.01,
  0.03 and 0.1 Å. The median change matches the first-order prediction $g\cdot\delta$ (actual/predicted 0.99, 0.98,
  0.94). A random move of the same size lowers it in only 51%, 49% and 42% of cases.
- A 0.1 Å RMS move lowers the loss by about 2.5 × 10⁻³, around 16% of its value. The loss is very sensitive to small
  moves, so guidance steps must be small.
- **Predictions preserved.** With the gradient enabled, and with no hook at all, Cα coordinates are identical (max
  difference 0.0 Å).

Caveat: one protein, one seed. This shows the gradient is correct for the surrogate, not that following it improves the
real structure.

## Step 3: apply guidance

[guide_diffusion.py](scripts/guide_diffusion.py) returns a modified denoised estimate. Each pilot's job script states in
its header what it was testing and what its result licensed. [compare_runs.py](scripts/compare_runs.py) compares runs:
RMSD to native, displacement from a reference run, geometry counts, and both losses (`L_access` from V1 and
`L_access_v2` from V2), so an arm guided on one model can be read on the other.

### Pilot index

| Pilot | Job | Question | Outcome |
| --- | --- | --- | --- |
| 1 | (before `jobs/`) | Fixed Cartesian steps 0.02–1.00 Å, guided to the final step | Backbone destroyed at every size; at 0.02 Å, 78/86 Cα distances out of tolerance and RMSD 0.61 → 0.76–2.59 Å |
| 2 | [submit_pilot.pbs](jobs/submit_pilot.pbs) | Smaller fixed steps, plus repair steps | Safe settings did nothing; settings that did something broke geometry |
| 3 | [submit_pilot_relative.pbs](jobs/submit_pilot_relative.pbs) | Step relative to the structure's own motion | Much cleaner geometry per Å moved; the window turned out to be a dead parameter |
| 4 | [submit_pilot_strong.pbs](jobs/submit_pilot_strong.pbs) | Relative fraction 1, 2, 4 | The V1 surrogate is Goodhart-able: loss 0.0189 → 0.0044 while RMSD 0.61 → 1.01 Å |
| 5 | [submit_pilot_torsion.pbs](jobs/submit_pilot_torsion.pbs) | Same, through backbone φ/ψ rotations | Zero bond damage, yet RMSD still worsens monotonically |
| 6 | [submit_pilot_chi.pbs](jobs/submit_pilot_chi.pbs) | V2 model, side-chain χ rotations | Loss falls 2.1–2.6× at no geometric cost; RMSD −0.0033 Å on 2 structures (did not replicate) |

### What each lever moves

`--lever` sets how a gradient becomes a coordinate change.

| Lever | Moves | Preserves |
| --- | --- | --- |
| `cartesian` | Translates each residue along −grad | Nothing. Bond strain is **linear** in step size: 0.737 Å of bond change per 1 Å moved, vs 0.812 ± 0.037 for an isotropic random field |
| `torsion` | Backbone φ/ψ | Every bond length and angle, **exactly** |
| `chi` | Side-chain torsions only | The above, and the backbone is not moved at all |
| `torsion-all` | φ/ψ and χ | Every bond length and angle |

Torsion moves are exact by construction, not by a repair budget. [test_torsion_lever.py](scripts/test_torsion_lever.py)
measures the residual at ~10⁻¹⁴ Å while moving Cα by 1 Å, and checks the O(N) torsion gradient against a central finite
difference (4 × 10⁻⁶ relative). Rotations are applied sequentially from the N-terminus with axes recomputed from current
coordinates, which makes the composition a genuine internal-coordinate move.

For the χ lever on a real candidate (1PTF_A, 150 χ torsions), all 655 covalent bonds and 880 bond angles are preserved to
~5 × 10⁻¹⁵ Å and the backbone moves 2.8 × 10⁻¹⁵ Å. Side-chain depth is read from the PDB atom name (`CB` → 1, `CG1` →
2, `NH1` → 6), and rotatable χ counts are capped per residue type, because the depth rule alone would "rotate" the ring
bonds of PHE/TYR/TRP/HIS and tear them open.

[bench_lever.py](scripts/bench_lever.py) ([submit_bench_lever.pbs](jobs/submit_bench_lever.pbs)) timed the χ and
`torsion-all` levers on proteins up to 363 residues before the campaign was scheduled, because `apply_general` rotates one
torsion at a time inside a scaling loop. It measures only the cost Stage 6 adds, not OpenFold3's rollout.

### Choosing the step size

**Step size is in ångströms, never a bare multiplier.** The sampler consumes $\hat x_0$ only through
$\delta = (x_{\text{noisy}} - \hat x_0)/t$ and steps $x \leftarrow x_{\text{noisy}} + s_{\text{step}}(c_\tau - t)\delta$.
Displacing $\hat x_0$ by $d$ moves the sample by $a(\tau)\,d$, with $a(\tau) = s_{\text{step}}|c_\tau - t|/t$: about
0.70 early, 0.130 at the churn-noise cutoff, 0.25 at the end. `--step-rms` is Å of *sample* movement and is divided by
$a$ before being applied.

A bare multiplier would be meaningless: the gradient RMS is about 1.6 × 10⁻⁴ per residue, so a multiplier of 0.1 would
move atoms about 1.6 × 10⁻⁵ Å per step.

**Sizing relative to the structure's own motion** (`--schedule relative`). The denoised estimate revises itself by a
median ~0.2 Å per residue per step at step 50 and ~0.002 Å at step 199, and 80% of its path is in the first half of the
rollout. One fixed distance cannot be right everywhere: 0.005 Å is 4% of the structure's own motion at step 50 and 57% at
step 175. That explains pilots 1 and 2. Pilot 1 broke the backbone because 0.02 Å late in sampling is ten times the motion
it was perturbing; pilot 2's safe settings did nothing because they were negligible wherever the structure was still
moving. `--relative-fraction f` sets $\lambda(t)$ to $f$ times the measured motion. **The fraction, not a distance, is the
hyperparameter.** `--schedule const | ramp | decay | confidence` are the plan's fixed-shape alternatives and remain in
the script.

Pilot 3 showed the gain: `rel0.50` moved 7DU6_A by 0.108 Å with 0 Cα and 0 peptide outliers, against pilot 2's fixed
0.005 Å arm, which moved it 0.121 Å with 17.5 Cα and 8 peptide outliers.

### Choosing the window

Guidance runs over the last `--guide-fraction` of the rollout, with the final `--repair-steps` left unguided.

**The window is a dead parameter.** Widening it from 40 to 180 guided steps changed results only in the fourth decimal
place: 0.0340 vs 0.0341 Å moved on 1PTF_A and 0.0430 vs 0.0431 Å on 7DU6_A for the fixed schedule, and 0.0100 vs 0.0100
Å and 0.0216 vs 0.0214 Å for the relative one. Guidance applied before the structure settles is simply forgotten, because
$\hat x_0$ travels 18–26 Å of cumulative path and the network rewrites its guess many times over. Only late guidance can
matter, so the window was fixed at 0.3 with 20 repair steps from pilot 4 onwards.

Repair steps exist because of pilot 1: the prior does repair damage, but it was outpaced. At step 170 the denoised
estimate arrived with 1 outlier after the previous step left 42; by step 190 it arrived with 80. Guidance ran to step 199,
so the last damage was never repaired.

### Choosing the accessibility model

`--model v1` is the Cα coordination surrogate; `--model v2` is [Stage 5's side-chain aware model](../stage5/README.md).
**`--lever chi` requires `--model v2`**, and the script refuses otherwise: χ angles do not move Cα, so they carry exactly
zero gradient under V1.

| | V1 | V2 |
| --- | --- | --- |
| Held-out Pearson | 0.837 | 0.964 |
| Held-out MAE | 0.101 | 0.049 |
| Median Spearman ranking a protein's own 25 candidates by true accessibility error | +0.188 (38/45 positive) | +0.725 (45/45 positive) |

On the 15 validation proteins alone the ranking lift is +0.385 [95% CI +0.148, +0.528], so it is not an artefact of
fitting. Tensors built inside the forward hook are inference tensors and cannot be saved for backward, so anything V2's
loss touches inside the autograd region is cloned out of inference mode first (`normal_tensor`).

### What the pilots settled

- **The V1 surrogate is Goodhart-able.** Driving `L_access` from 0.0189 to 0.0044, the best objective value of any pilot,
  gave a structure 1.01 Å from native instead of 0.61 Å, with 80/86 Cα and 74/86 peptide bonds out of tolerance.
- **The geometry damage was the lever, not the objective.** The torsion lever induced zero bond breaks at every fraction
  (`after − before` = 0.000 mean, 0 max, per guided step). Breakage above fraction ~1 arrived *already broken* from the
  network: per-step $\hat x_0$ displacement reached 3.5–27 Å, outside the gradient's reliable range (~2 Å, Stage 5's
  noise test), the loss stopped decreasing, and the sampler diverged.
- **Backbone guidance degrades structures; side-chain guidance does not.** With geometry exact, backbone φ/ψ guidance
  worsened RMSD monotonically on both proteins (0.6058 → 0.6501 Å; 0.3496 → 0.5885 Å). Under `--lever chi --model v2`,
  every backbone-moving arm was still worse (+0.044 to +0.239 Å) while χ-only arms were at or better than control, with
  zero outliers and zero clashes, and `L_access_v2` fell 2.1–2.6× at no structural cost.
- **Pilot 6's apparent improvement did not survive** the development selection below.
- **The noise floor was larger than pilot 6 suggested.** Its paired sd of 0.0043 Å came from 2 proteins at 2 structures
  and was optimistic by 2.7×. The measured value is **0.0117 Å** against an unpaired within-protein spread of 0.195 Å, a
  17-fold pairing gain. The campaign therefore runs a duplicate `control2` arm to measure run-to-run variation directly.

## Choosing the strength on development proteins

Pilot 6 picked `--relative-fraction 1.0` from two validation proteins at two structures per arm, and the two already
disagreed about the optimum. So the fraction was re-selected on development proteins, which never appear in the A–E
tables ([submit_fraction_select.pbs](jobs/submit_fraction_select.pbs), [select_fraction.py](scripts/select_fraction.py)):
8 proteins × 2 seeds × 2 samples, 160 structures, every other setting at its campaign value.

| Fraction | Mean paired Δ RMSD (Å) | 95% CI | `L_access_v2` | Peptide outliers |
| --- | --- | --- | --- | --- |
| control | — | — | 0.00713 | 0 |
| 0.5 | +0.00210 | [−0.00174, +0.00813] | 0.00660 | 0 |
| 1.0 | +0.00094 | [−0.00302, +0.00522] | 0.00615 | 0 |
| 1.5 | +0.00100 | [−0.00394, +0.00598] | 0.00570 | 0 |
| 2.0 | +0.00174 | [−0.00453, +0.00784] | 0.00527 | 0 |

The objective falls monotonically, 26% at 2.0, with zero outliers at every setting. But every fraction is slightly
*worse* than control and every interval spans zero, so the pre-specified null branch fired and **1.0 was carried forward
unselected**. The validation campaign that followed is in [RESULTS.md](RESULTS.md).
