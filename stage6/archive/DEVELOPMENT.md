# Stage 6 development: how the method was reached

[METHOD.md](METHOD.md) describes the final guided sampler. This document records how it was reached: the checks that
the hook and gradient behave correctly, the six pilot experiments, the design decisions they informed, and the selection
of the guidance strength. [PREREGISTRATION.md](PREREGISTRATION.md) relies on the numbers recorded here.

Pilots ran on two **validation** proteins, 1PTF_A and 7DU6_A, normally with 2 structures per arm. Their findings are
therefore preliminary, and the lever, schedule and window chosen from them were chosen on proteins that later formed
part of the validation analysis set (see [RESULTS.md](RESULTS.md#limitations)).

## Contents

1. [Implementation validation](#1-implementation-validation)
2. [Pilot experiments](#2-pilot-experiments)
3. [Design decisions](#3-design-decisions)
4. [Guidance strength selection on development proteins](#4-guidance-strength-selection-on-development-proteins)

The final configuration is listed in [METHOD.md](METHOD.md#13-parameters-and-commands).

## 1. Implementation validation

Before any structure was changed, [log_access_loss.py](scripts/log_access_loss.py) attached a hook that only observed:
first logging the V1 loss on the noisy input $x_t$ and the denoised estimate $\hat x_0$ at every step, then
differentiating it on $\hat x_0$ in steps 140–199 without returning anything to OpenFold3. Both checks ran on 1L66_A
(164 residues, 1,304 atoms; seed 42; 5 samples; 200 steps).

| Check | Result |
| --- | --- |
| Observing hook leaves predictions unchanged | Identical Cα coordinates with and without the hook, with logging and with gradients enabled (max difference 0.0 Å, all 5 samples) |
| Residue mapping | One token and one `CA` atom per residue; Cα token indices 0–163 in order; token residue types match the Stage 1 sequence (asserted) |
| Masks | 164 reference values; 162 resolved residues scored; 2 unresolved residues excluded |
| Loss values | 1,000 values (200 steps × 5 samples), all finite |
| Loss on $\hat x_0$ vs $x_t$ | On $\hat x_0$: 0.0155 at step 0, 0.0153 at step 50, 0.0159 at the last step, already near the experimental structure's level. On $x_t$: 0.485 until about step 100 (σ > 100 Å), 0.10 at step 150 (σ 4.3), 0.016 at step 170 (σ 0.4). Guidance therefore acts on $\hat x_0$. |
| Gradient shape and support | `(164, 3)` and finite in all 300 cases (5 samples × 60 steps); exactly zero for residues outside the loss |
| Gradient magnitude | RMS 1.6–1.7 × 10⁻⁴ per residue (loss per Å), stable across the window |
| Gradient direction | A move against the gradient lowered the loss in 300/300 cases at 0.01, 0.03 and 0.1 Å RMS; median actual/predicted change 0.99, 0.98, 0.94. A random move of the same size lowered it in 51%, 49% and 42% of cases. |
| Sensitivity | A 0.1 Å RMS move lowered the loss by about 2.5 × 10⁻³, roughly 16% of its value, so guidance steps must be small |
| Reproducibility against Stage 3 | Reruns differed from the Stage 3 candidates with the same seed and sample index by up to ~1.1 Å in Cα, so guided runs cannot be paired with Stage 3 candidates and the campaign regenerates its own controls |

These checks establish that the gradient of the surrogate is computed correctly on one protein and seed. They do not
show that following it improves the real structure. The autograd handling inside OpenFold3's inference mode is
described in [METHOD.md](METHOD.md#6-the-gradient).

## 2. Pilot experiments

[guide_diffusion.py](scripts/guide_diffusion.py) returns a modified denoised estimate. Each pilot's job script states in
its header what it tested and what its result implied. [compare_runs.py](scripts/compare_runs.py) compares runs: RMSD to
native, displacement from a reference run, geometry counts, and both losses (`L_access` from V1 and `L_access_v2` from
V2).

| Pilot | Job | Investigated | Observed | Consequence |
| --- | --- | --- | --- | --- |
| 1 | (before `jobs/`) | Fixed Cartesian steps of 0.02–1.00 Å, guidance to the final step | Substantial backbone distortion at every size; at 0.02 Å, 78/86 consecutive Cα–Cα distances out of tolerance and RMSD 0.61 → 0.76–2.59 Å | Add unguided repair steps; try smaller steps |
| 2 | [submit_pilot.pbs](jobs/submit_pilot.pbs) | Smaller fixed steps, with repair steps | Settings small enough to keep geometry had little measurable effect; larger ones distorted geometry | Size steps relative to the structure's own motion |
| 3 | [submit_pilot_relative.pbs](jobs/submit_pilot_relative.pbs) | Relative schedule; window length | Much less distortion per Å moved; window length had little influence | Adopt the relative schedule; fix the window at 0.3 |
| 4 | [submit_pilot_strong.pbs](jobs/submit_pilot_strong.pbs) | Relative fraction 1, 2, 4 (Cartesian, V1) | V1 loss 0.0189 → 0.0044 while RMSD rose 0.61 → 1.01 Å, with 80/86 Cα–Cα and 74/86 peptide C–N distances out of tolerance | Test whether the lever or the objective caused the damage |
| 5 | [submit_pilot_torsion.pbs](jobs/submit_pilot_torsion.pbs) | Same, through backbone φ/ψ rotations | No lever-induced bond changes, but RMSD still increased with strength on both proteins | Move to a side-chain-aware model and lever |
| 6 | [submit_pilot_chi.pbs](jobs/submit_pilot_chi.pbs) | V2 model, side-chain χ rotations | `L_access_v2` fell 2.1–2.6× with no geometry outliers or clashes; RMSD −0.0033 Å on 2 structures per arm | Re-select the strength on development proteins (§4); the RMSD change did not replicate there |

The measured paired standard deviation in pilot 6 (0.0043 Å) came from 2 proteins at 2 structures and was 2.7× lower
than the value later measured on development proteins (0.0117 Å). The campaign therefore added a duplicate `control2`
arm to measure run-to-run variation directly rather than assume it.

## 3. Design decisions

### Lever: from Cartesian to side-chain rotations

`--lever` sets how a gradient becomes a coordinate change.

| Lever | Moves | Preserves |
| --- | --- | --- |
| `cartesian` | Translates each residue along −grad | Nothing; bond strain grows linearly with step size |
| `torsion` | Backbone φ/ψ | Bond lengths and angles |
| `chi` | Side-chain torsions only | Bond lengths and angles; the backbone is not moved by the correction |
| `torsion-all` | φ/ψ and χ | Bond lengths and angles |

**Cartesian guidance was abandoned** because bond strain was linear in step size: 0.737 Å of bond-length change per 1 Å
moved, against 0.812 ± 0.037 for an isotropic random displacement of the same size. The distortion is therefore a
property of translating residues, not of the gradient direction, and clipping would not prevent it.

**Backbone torsion guidance was tested** to separate the effect of the lever from that of the objective. Torsion moves
preserve geometry by construction: [test_torsion_lever.py](scripts/test_torsion_lever.py) measures the bond residual at
~10⁻¹⁴ Å while moving Cα by 1 Å, and checks the O(N) torsion gradient against a central finite difference
(4 × 10⁻⁶ relative). Rotations are applied sequentially from the N-terminus with axes recomputed from current
coordinates. With geometry preserved, φ/ψ guidance still increased RMSD on both pilot proteins (0.6058 → 0.6501 Å;
0.3496 → 0.5885 Å), and distortion seen at fractions above ~1 was already present in the network's output (per-step
$\hat x_0$ displacement of 3.5–27 Å, beyond the ~2 Å range where Stage 5 found the gradient reliable). Optimising the V1
surrogate could therefore reduce its loss while degrading structural accuracy.

**Side-chain χ rotations were selected** because they change accessibility without moving the backbone and have no long
lever arm. On a real candidate (1PTF_A, 150 χ torsions), all 655 covalent bonds and 880 bond angles were preserved to
~5 × 10⁻¹⁵ Å and the backbone moved 2.8 × 10⁻¹⁵ Å. Side-chain depth is read from the PDB atom name, and rotatable χ
counts are capped per residue type so that ring bonds in PHE, TYR, TRP and HIS are never rotated. Under `--lever chi`,
every backbone-moving arm in pilot 6 still increased RMSD (+0.044 to +0.239 Å), while χ-only arms were at or slightly
better than control. [bench_lever.py](scripts/bench_lever.py) confirmed the χ lever's added cost is small (6.7 s per
run at 363 residues).

### Model: from V1 to V2

`--lever chi` requires `--model v2`, and the script refuses otherwise: χ rotations do not move Cα, so they carry exactly
zero gradient under V1.

| | V1 | V2 |
| --- | --- | --- |
| Held-out Pearson | 0.837 | 0.964 |
| Held-out MAE | 0.101 | 0.049 |
| Median Spearman ranking a protein's own 25 candidates by true accessibility error | +0.188 (38/45 positive) | +0.725 (45/45 positive) |

On the 15 validation proteins alone the ranking improvement is +0.385 [95% CI +0.148, +0.528].

### Step size: relative to OpenFold3's own motion

A guidance distance must be set in ångströms of sample movement, not as a gradient multiplier: with gradient RMS around
1.6 × 10⁻⁴ per residue, a multiplier of 0.1 would move atoms about 1.6 × 10⁻⁵ Å per step. The sampler amplification
that converts between denoised-estimate and sample movement is derived in
[METHOD.md](METHOD.md#9-compensating-for-the-sampler).

A fixed distance was unsuitable because the denoised estimate's own per-step motion falls about 100-fold over the
rollout (median ~0.2 Å at step 50, ~0.002 Å at step 199), with 80% of its path in the first half. This accounts for
pilots 1 and 2: 0.02 Å late in sampling is about ten times the motion it perturbs, while steps small enough to be safe
late are negligible early. The relative schedule sets the step to a fraction of the measured motion. In pilot 3,
`rel0.50` moved 7DU6_A by 0.108 Å with no Cα–Cα or peptide outliers, against pilot 2's fixed 0.005 Å arm, which moved it
0.121 Å with 17.5 Cα–Cα and 8 peptide outliers. The `const`, `ramp`, `decay` and `confidence` schedules remain in the
script.

### Window: late guidance with repair steps

Guidance window length had limited influence under the tested configurations. Widening the window from 40 to 180 guided
steps changed displacement only in the fourth decimal place: 0.0340 vs 0.0341 Å (1PTF_A) and 0.0430 vs 0.0431 Å
(7DU6_A) under the fixed schedule, and 0.0100 vs 0.0100 Å and 0.0216 vs 0.0214 Å under the relative one. Early guidance
had little lasting effect, consistent with $\hat x_0$ travelling 18–26 Å of cumulative path before settling. The window
was therefore fixed at 0.3 with 20 repair steps from pilot 4 onwards.

Repair steps address pilot 1's observation that OpenFold3 corrects distortion but was outpaced: at step 170 the
denoised estimate arrived with 1 outlier after the previous step left 42, but by step 190 it arrived with 80, and
guidance continued to step 199.

## 4. Guidance strength selection on development proteins

Pilot 6 chose `--relative-fraction 1.0` from two validation proteins, which already disagreed about the optimum. The
fraction was therefore re-selected on development proteins, which never appear in the A–E tables
([submit_fraction_select.pbs](jobs/submit_fraction_select.pbs), [select_fraction.py](scripts/select_fraction.py)):
8 proteins × 2 seeds × 2 samples (160 structures), all other settings at their campaign values.

| Fraction | Mean paired Δ RMSD (Å) | 95% CI | `L_access_v2` | Peptide outliers |
| --- | --- | --- | --- | --- |
| control | — | — | 0.00713 | 0 |
| 0.5 | +0.00210 | [−0.00174, +0.00813] | 0.00660 | 0 |
| 1.0 | +0.00094 | [−0.00302, +0.00522] | 0.00615 | 0 |
| 1.5 | +0.00100 | [−0.00394, +0.00598] | 0.00570 | 0 |
| 2.0 | +0.00174 | [−0.00453, +0.00784] | 0.00527 | 0 |

`L_access_v2` fell monotonically with strength, by 26% at 2.0, with no peptide outliers. No fraction improved RMSD on
control, and every interval spans zero, so the predefined fallback was applied and 1.0 was carried forward. It was not
shown to be an optimal or even beneficial strength.
