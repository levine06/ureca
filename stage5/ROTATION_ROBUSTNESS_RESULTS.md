# Rotation robustness of frozen affine V3 — RESULTS (job 4244368, 2 h 35 m, 6.4 core-h)

Criteria pre-registered in `ROTATION_ROBUSTNESS_PREREG.md` **before** this run and **not revised after
it**. Scope: detached Cartesian lever, per-residue rigid translation, gradient = sum of the residue's
atom gradients. Panel: 6 `model_selection` proteins, 207-363 residues, clusters disjoint from the fitting
panel and the checkpoint set. 8 rotations. `internal_eval` CLOSED. 0 step failures.
Machine-readable: `stage5/results/rotation_robustness.csv` (54 rigid rows + 18 continuity rows).

## Verdict

| criterion | result |
|---|---|
| **C-A** (0 resolved sign flips) | **PASS** at all three displacements; 0 resolved, 0 unresolved |
| **C-B** (worst-structure rel. spread <= 0.25) | **PASS** at 0.15 A (worst 0.213); **FAIL** at 0.40 A (0.259) and 0.75 A (0.378) |

**C-B failed. Per the pre-registration, that is reported as a limitation and nothing is changed in
response** — not the model, not the panel, not the criteria.

## 1. The C-B failures are denominator-driven, not spread-driven

Only **2 of 54** rows fail, and both have a near-zero canonical outcome:

| entry | kind | step | dMAE_canon | abs_spread | rel_spread | delta_ref |
|---|---|---|---|---|---|---|
| 6SRL_A | predicted | 0.75 A | **+0.00467** | 1.77e-03 | 0.378 | 2.94e-04 |
| 6F4C_A | predicted | 0.40 A | **+0.00233** | 6.03e-04 | 0.259 | 2.61e-04 |

The absolute rotation-induced variation in the failing rows is **not** large — median 1.18e-03 against
1.39e-03 in the passing rows, i.e. slightly *smaller*. What differs is the denominator: median |dMAE| of
**3.50e-03** in failing rows against **1.59e-02** in passing ones.

C-B floors the denominator at `delta_ref`, which is reference-scorer noise (~2.6e-04 here) and sits
roughly an order of magnitude below the scale at which `dMAE` stops being practically meaningful, so a
row can be "resolved" by that floor and still produce a large ratio.

**This does NOT make the two failures numerical artefacts, and the floor is not being changed.** A small
absolute variation **matters more, not less, when the intended benefit is also small**: at 6SRL_A/0.75 A
the step achieves +0.00467 (already the wrong sign) and rotation moves that by 1.77e-03 — more than a
third of the whole effect. A criterion that excused this by noting the absolute number is small would be
excusing exactly the regime where the update is least trustworthy. C-B failed, and the sensitivity of its
denominator is a property of the measurement worth recording, **not** a reason to discount the result.

Absolute and relative are therefore reported together throughout: rotation-induced variation in the
achieved MAE change is **1.46e-04 to 6.15e-03** across all 54 rows, against canonical outcomes of order
1e-02. Whether `delta_ref` is the right floor is a question for a separate, separately pre-registered
decision — not one to settle by re-flooring after seeing which rows fail.

## 2. A SCHEDULE RISK at larger corrections — not demonstrated in-sampler harm

This was not what the check was designed to measure. It is a **snapshot** result: a single step taken
from a finished structure, not from a partially denoised sample followed by further sampler updates.

| x0 displacement | improves (predicted + perturbed) | mean dMAE |
|---|---|---|
| 0.15 A | **12 / 12** | -0.01104 |
| 0.40 A | 10 / 12 | -0.01647 |
| **0.75 A** | **6 / 12** | **-0.00392** |

At 0.75 A the step **worsens** 6SRL_A (+0.0047 / +0.0078), 6YZE_A (+0.0085 / +0.0072) and 6F4C_A
(+0.0271 / +0.0265) — half the structures. The mean benefit collapses by 4x from its peak at 0.40 A.

**0.75 A is a displacement the detached formulation requests, not an extrapolation.** Section 2.1 of the
pre-registration establishes `x0_rms = lam / amp`, with `amp` ~ 0.13-0.25 once churn noise switches off,
so at the `--step-rms` default the late-window x0 displacement is **0.40-0.77 A**. The earlier
0.05-0.20 A measurements sat entirely inside the benign region and could not have shown this.

**What the 1/amp scaling is for, and what the actual risk is.** For a fixed direction, an exact finite
correction to the clean prediction contributes `amp x correction` to the next sample, so dividing by
`amp` is a deliberate compensation for that attenuation, not an error in the schedule. The question this
result raises is narrower: whether the resulting **large clean-coordinate excursion remains locally
valid** — whether a 0.75 A rigid translation per residue is still in the regime where the local
accessibility model and the first-order argument hold. These data say the accessibility benefit
deteriorates there; they do not say the compensation is wrong.

**Scope of the warning.** This is a substantive caution about amplification-compensated, fixed-distance
corrections. It is **not** a demonstration of in-sampler harm: partially denoised states, and the sampler
updates that follow a correction, differ from these finished-structure tests. The rotation question is
answered within its scope (absolute variation ~1e-03), and this result identifies a separate risk that
would need an in-sampler measurement to confirm.

## 3. A prescribed step at experimental coordinates worsens the reference error — which is NOT the same
as a substantial raw gradient

**Measured:** on all 6 experimental structures the prescribed step moves AWAY from the reference at every
displacement, **+0.0137 to +0.0154 at 0.15 A**, rising to +0.064 to +0.072 at 0.75 A.

**What that does not show.** At experimental coordinates the conventional-reference error starts at
essentially zero, so *any* non-trivial accessibility change must worsen it. The step here is also
**normalised to a prescribed distance** — it is forced to move 0.15 A regardless of how small the
gradient is. A prescribed-displacement test therefore cannot establish that the raw gradient is
substantial, and an earlier draft of this section wrongly concluded "the gradient at the truth is not
small" from exactly that.

**The informative measurement, which this run did NOT make:** whether the **V3 loss decreases** while the
conventional-reference error increases (a genuine surrogate-objective mismatch), together with **raw
gradient norms** at the experimental coordinates and the **geometry** of the resulting structure. None of
those three were recorded here; `rotation_robustness.csv` has no gradient-norm column. They would need
their own run.

Related behaviour is recorded for V2 in `stage6/DENOISER_PILOT_RESULTS.md` §12, but the comparison is not
exact: that diagnostic and this one differ in movement space and normalisation. This is **not** a
rotation finding and appears here only because this run happened to measure it.

## 4. Separating reference-scorer noise from V3 sensitivity was necessary

| structure class | `delta_ref` (scorer, rotation) | V3's own value variation |
|---|---|---|
| experimental | **2.29e-03** | 1.29e-03 |
| predicted | 3.23e-04 | **1.28e-03** |
| perturbed | 2.92e-04 | **1.27e-03** |

The two differ by ~4x in **opposite directions** depending on structure class. On predicted and perturbed
structures V3 is the limiting factor (4x the scorer's noise); on experimental structures the scorer is
(1.8x V3's). An earlier draft used a single conflated quantity as both baseline and floor, which would
have misattributed ~2.3e-03 of scorer noise to V3 on experimental structures and understated V3's
sensitivity on the others.

## 5. What this does and does not establish

**Establishes**, for the detached Cartesian per-residue-rigid-translation lever on 6 proteins of 207-363
residues: no resolved sign flips under rotation (C-A); absolute frame-induced variation ~1e-03; C-B fails
at 0.40 and 0.75 A on near-zero-outcome rows; and the step ceases to help on half the panel at the
displacements the guided window actually reaches.

**Does not establish**: anything about composed-input guidance, torsion or chi levers, or the
`confidence` gate; anything about a step taken from a partially denoised sample mid-trajectory rather
than from a static structure; anything about trajectory-level or structural outcomes.

## 6. Consequence under the pre-registered outcome rule

C-B failed, so **the candidate is NOT frozen, A1-A3 on `internal_eval` are NOT run, and no Stage 6
campaign follows.** The model, panel and criteria are unchanged.

### Defensible conclusion

> Affine-calibrated V3 improved local accessibility modelling on the development panel, but did not
> satisfy the declared rotation-robustness criterion. Snapshot tests additionally exposed deterioration
> at larger corrections relevant to the detached sampler schedule.

### The remaining question (a SEPARATE experiment, not a route to passing this candidate)

The specific open question is whether a **loss-sensitive, bounded correction that may shrink to zero** —
rather than a mandatory target displacement — avoids this failure. Every step in this test was forced to
a prescribed distance regardless of how little the loss asked for; a correction allowed to vanish where
the gradient is small would behave differently at both ends (the near-zero-outcome rows of SS1 and the
large-excursion rows of SS2).

**That is a separate development experiment requiring its own pre-registration.** It is explicitly **not**
grounds to pass the current candidate, and no architecture or threshold revision is started on the basis
of this result.
