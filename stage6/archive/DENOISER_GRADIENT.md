# Gradient through the denoiser — Phase 1 feasibility

Status: **Phase 1 passes.** This is a statement about plumbing and cost, **not** about benefit.
Phase 2 is not authorised by this result alone — see §5.

## 1. What was computed

The implemented guidance (METHOD.md §6) differentiates the accessibility loss with respect to the
**detached** clean estimate, `∇_{x0} L(x0)`. This probe computes instead

    g_t = ∇_{x_t} L_access( D_θ(x_t, t, conditioning) )

so the gradient passes through the accessibility model **and** the denoiser. All weights frozen;
inference-time only; nothing updated. Conditioning (`si_input`, `si_trunk`, `zij_trunk`) stays
detached, so only the diffusion module enters the graph — the trunk is passed in precomputed.

**This is the exact derivative of the implemented V2-composed denoiser.** It is not a true-SASA
gradient (V2 is the Stage 5 learned surrogate) and it is not an exact posterior score — no Σ_t
scaling and no likelihood term. Sampler integration was deliberately not attempted.

## 2. Setup

| | |
|---|---|
| Protein | `2YWZ_A` (development split; 111 residues, 2.21 Å, fully resolved) |
| State | step 160 of 200, σ = 1.0170, sample 0, seed 42 |
| Trajectory | **unguided** (`--step-rms 0`): the parent hook records, applies nothing |
| Loss | existing V2, existing reference and masks — gradient plumbing only, objective unchanged |
| Hardware | 8 CPU cores |

Step 160 was chosen as late-but-nonfinal with 40 steps remaining, and because γ = 0 there, so the
sampler injects no noise and the finite differences are exactly reproducible. Random rigid-body
augmentation runs in the sampler loop *before* the denoiser call, so every finite difference
perturbs the same already-augmented `x_noisy` and augmentation is held fixed by construction.

## 3. Result

**Correctness.**

| check | result |
|---|---|
| Re-forward reproduces the sampler's own output | **exactly** — composed loss 0.01408158994860741 equals the detached-x0 loss to all printed digits |
| Gradients finite | yes |
| Atoms with nonzero gradient | **850 / 850** real atoms (padded atoms masked out of every statistic) |
| Best central-difference relative error | **2.6×10⁻⁴** at ε = 0.05 |
| Agreement across ε = 10⁻³ … 0.5 | every value within 4×10⁻³ |
| −g lowers the composed loss | at **every** ε tested |

The reproduction is exact rather than within a tolerance, which settles the state-restoration
question without needing one to be argued for.

**Cost.** Forward 0.33 s, backward 0.19 s. Peak process RSS 4472 MB, of which the probe itself
accounts for **156 MB** — the marginal cost of the backward pass is small; the 4.5 GB is the model.

**The informative numbers.**

| quantity | value |
|---|---|
| cos(composed, detached) | **+0.267** |
| ‖composed‖ / ‖detached‖ | **0.138** |

## 4. What those two numbers mean

The composed gradient is a **genuinely different direction**, not a rescaling of the one in use:
a cosine of +0.267 is far from aligned. The denoiser Jacobian redirects the correction
substantially. That is the mechanism the proposal was built on, and it is real.

It is also **~7× weaker in norm**. Delivered correction size at a fixed λ would be correspondingly
smaller, so any pilot must either scale λ or report delivered displacement separately from
requested displacement.

**A prediction of mine that this refutes.** Before running, I argued that at low σ the denoiser
approaches the identity, so the composed gradient would approach the detached one — cosine near
+1, ratio near 1. At σ = 1.02 the measured values are **+0.267 and 0.138**. The denoiser still
strongly attenuates and redirects this late in the trajectory.

Withdrawn, with its scope stated: the measurement contradicts the identity argument **at σ ≈ 1**.
It says nothing about the σ → 0 limit, which was not probed and where the argument may still hold.
What is retired is the use of that argument at the noise levels this project actually guides in.

## 5. What this does NOT establish

Finite, nonzero, FD-verified gradients are a **software-correctness** result, for this protein and
this state. They are not evidence that guidance helps, and Phase 1 was pre-registered as unable to
provide such evidence. The +0.267 cosine confirms a substantially different *local direction*; it
does not make it a useful *structural* direction.

### Correction (2026-12-27): −0.0075 Å is a comparison, not a ceiling

An earlier version of this section called §2.16's oracle result "the standing bound" and argued the
only escape was for the denoiser prior to "collapse the effective degrees of freedom enough to
invalidate that comparison — which is a hypothesis, not a measurement".

**That inverted the burden of proof, and is withdrawn.** The −0.0075 Å [−0.0122, −0.0029] measures
one particular update rule: true-SASA descent in **torsion space on finished structures**. A perfect
accessibility calculation does not make that particular optimisation procedure optimal. This method
changes the **noisy state** and acts through the denoiser's response — a different procedure in a
different space. The upper-bound relationship between the two was never established, so nothing
needs to be proved to escape it.

−0.0075 Å is retained as a **useful comparison**: a measured effect size from a related experiment,
against which a pilot result can be read. It is not a theoretical limit on this method.

A null in the bounded pilot would justify stopping investment in **this formulation within the
tested budget**. It would not prove gradient guidance impossible, and it is not a licence to
escalate to a stronger optimiser pointed at the same signal without a new argument.

## 6. Proposed pilot budget

Measured marginal cost at one state: +0.52 s (0.33 s forward, 0.19 s backward). Over a 40-step
window that projects to +21 s per rollout against ~51 s unguided, i.e. **≈1.4×**.

**That 1.4× is an extrapolation from a single state, not a measurement.** It assumes the per-step
cost is flat across the window and that integration adds nothing further. It is replaced by the
integrated run's measured wall time before the pilot budget is committed.

Proposed: 6 development proteins × 3 seeds × [1 unguided + 3 guided arms × 4 strengths including
zero] = 234 runs ≈ **4.7 CPU-hours**, trivially parallel by protein. Arms: unguided control;
gradient-through-denoiser against the correct reference; shuffled-reference control; existing
detached guidance as the mechanistic comparator.

No native RMSD may determine updates, acceptance or stopping. Test A and Test B are not used.
A lower accessibility loss alone is not success — final Cα RMSD, conventional SASA agreement,
geometry, diversity and delivered correction size all get reported, as do all attempted settings.

## 7. Reproduce

```
qsub /home/mlee116/stage6-runs/gpu/denoiser_probe.pbs     # job 4238712, 3m08s wall, 8 cores
```

Script: `stage6/scripts/denoiser_gradient_probe.py` (subclasses the existing hook; `guide_diffusion.py`
is unmodified and no existing result changes). Output: `stage6/results/denoiser_gradient/probe_2YWZ_A_step160.json`.

## 8. Integration check (2026-12-27) — passes, after two defects of mine

The correction is applied to the **noisy input** `x_t` in a forward **pre**-hook, and the sampler's ordinary
forward then runs on the corrected input. Nothing is added to the output: the denoiser's response to the
corrected input *is* the correction. The parent hook runs at `--step-rms 0` and its output displacement is
**asserted exactly zero at every guided step**, so double application cannot happen silently.

### Defects found and fixed

1. **Missing re-entry guard.** The pre-hook calls `module(...)` itself to obtain the gradient, which fires the
   same pre-hook again. The first version guarded only the forward hook and died with `maximum recursion
   depth exceeded` at the first guided step; every nonzero-strength run wrote no structure.
2. **Two of my own checks reported failures as passes.** The hash comparison computed
   `h[tag] != h["baseline"]` with `h[tag] = "MISSING"` for runs that produced nothing, so three crashed runs
   were reported as "differs from baseline". And the end-of-run message hardcoded `input_rms = 0`, so a
   silent failure at nonzero strength printed as a successful zero-strength control. Both fixed; the
   comparison now requires a structure to exist before comparing anything.

### Criterion 1 — zero strength reproduces the original continuation

**Passes within a measured tolerance, not bit-for-bit.** Max |ΔL_access| over all 200 steps against the
baseline is **5.16×10⁻⁸**, uniform from step 0.

An earlier criterion of mine demanded SHA equality of the output structure and reported this as a failure.
That was too strict and is withdrawn. Controls run for the purpose: `base1 == base2` and `zero1 == zero2`
bit-for-bit, so each configuration is internally deterministic; the two differ only by float32 round-off
from a different allocation and op-ordering path caused by the extra registered hook. The documented
tolerance is **10⁻⁶ on the step-wise loss**, three orders above the measured 5.2×10⁻⁸ floor.

### Criteria 2 and 3 — the correction acts, at the documented boundary, and is fully logged

60 guided steps (140–199), all runs completing with 200 step records and zero failed queries.

| requested input RMS | actual | capped atoms/step | clean-prediction shift/step | L_access start → end | mean per-step ΔL |
|---|---|---|---|---|---|
| 0 | — | — | — | — | — (zero-strength control) |
| 0.05 Å | 0.0423 Å | 16.1 | 0.0418 Å | 0.012144 → 0.005657 | −6.33×10⁻⁴ |
| 0.10 Å | 0.0812 Å | 16.0 | 0.0826 Å | 0.012144 → 0.001705 | −9.31×10⁻⁴ |
| 0.20 Å | 0.1614 Å | 16.1 | 0.1481 Å | 0.012144 → 0.000226 | −1.13×10⁻³ |

Delivered displacement is a consistent **81–85% of requested**, the shortfall being the per-atom cap at 3×
the target RMS, which binds on ~16 of 850 atoms per step. Requested and actual are logged separately, as are
capped-atom counts, so delivered correction size is never inferred from the requested value.

### Cost, now measured rather than extrapolated

**136.3 s against 99.5 s for the matched zero-strength control = 1.37×.** Peak RSS 5.49 GB against 4.52 GB.
The §6 extrapolation of ≈1.4× is confirmed by measurement; it is no longer an estimate.

### The result that must not be misread

L_access falls by 2.1×, 7.1× and **54×** across the strength grid, monotonically. **That is the objective
being optimised, and it is not evidence of anything.** No structural accuracy has been measured. A lower
accessibility loss alone is not success, and a 54× reduction in the guided objective with unknown Cα RMSD is
exactly the observation that would look like success and not be. Final Cα RMSD, conventional SASA agreement,
geometry and diversity decide, and none of them is measured here.

**Status: the integration gate is passed. The bounded pilot in §6 may proceed.**


## 9. Verification gaps closed before the pilot (2026-12-28)

**Coordinates and geometry, not just loss.** §8 established that baseline and zero-strength agree in
L_access to 5.16e-8 and inferred structural equivalence from it. That inference is now replaced by a
measurement on the written structures (850 atoms, identical atom order, same frame, no superposition):

| quantity | baseline vs zero strength |
|---|---|
| all-atom RMSD | **2.01e-5 A** |
| all-atom maximum deviation | **4.55e-5 A** |
| Calpha RMSD | 1.95e-5 A |
| atoms differing by > 1e-3 A | **0 / 850** |
| Calpha-Calpha adjacent | 3.813870 +/- 0.081601 A both |
| radius of gyration | 14.409944 A vs 14.409945 A |

The structures are equivalent, with a **documented coordinate tolerance of 4.6e-5 A maximum deviation**.

*Mechanism, stated as the hypothesis it is:* §8 attributed the residual to a different allocation and
op-ordering path from the extra registered hook. That was never tested and is **not** claimed here. What
is established is the magnitude, which is what the gate needs; the cause is unproven and nothing rests
on it.

**The failure checks are tested deliberately, not assumed.** `denoiser_guide.py --test-failure-checks`
exercises each path and asserts it reports failure:

| case | result |
|---|---|
| suppressed nonzero correction (`input_rms` > 0, no guided steps) | PASS — reports FAILURE |
| genuine zero-strength control (`input_rms` == 0) | PASS — reports a control, not a failure |
| no guidance object built | PASS — reports FAILURE |
| missing output file | PASS — "run failed, not a difference" |
| failed run leaving an empty output | PASS — "run failed, not a difference" |

The second row is the discrimination the earlier code collapsed: a suppressed correction and a genuine
zero-strength control must not print the same message. The reporting and structure-gate logic were
separated into `report_run()` and `check_structure()` so these paths are reachable without running a
prediction.
