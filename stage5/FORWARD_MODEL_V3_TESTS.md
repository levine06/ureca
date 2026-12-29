# Stage 5 — v3 differentiable forward model: prototype test record

Status: **prototype implemented and unit-tested; model selection and advancement evaluation pending.**
The *plan* in `FORWARD_MODEL_PLAN.md` stays **PROPOSED**, but the implementation itself is no longer merely
proposed. None of the plan's advancement criteria (A1–A3) has been evaluated. Nothing here is a comparison against v2 on the
dataset splits, and nothing here was measured on `internal_eval` or on Test A/B.

Code: `forward_model_v3.py` (743 parameters), `test_forward_model_v3.py`. Final run: PBS job 4242081.
All results below are on 1AYD_A (development set), 256 probe points, nothing fitted unless stated.

## 1. What the suite establishes

| | result |
|---|---|
| T1 translation invariance | 0.000e+00 |
| T3 permutation invariance | 0.000e+00 |
| T4 analytic gradient vs finite difference | 6.8e-09 rel. err (h=1e-4) |
| T5 cutoff step | 6.68e-07 A^2 = 5.5e-09 of a full sphere |
| T6 analytic unit cases | all within quadrature (see 1.2) |
| T7 hard indicator vs conventional SASA | MAE 0.873 -> 0.443 A^2 as K 256 -> 1024 |
| T8 chunked == unchunked | value 0.00e+00, gradient 2.18e-14 |
| T9 head monotone in exposure | 0 decreasing steps / 2000 |
| T10 tiny-subset overfit (2 proteins) | 0.0594 -> 0.0012 (**sum of 2 per-protein MSE**) |

### 1.1 Geometry is correct
Against accessfold's own Shrake-Rupley, absolute residue area, matched Bondi radii:

| K | MAE (A^2) | mean ratio | slope | Pearson |
|---|---|---|---|---|
| 256 | 0.873 | 0.9995 | 0.9983 | +0.99956 |
| 512 | 0.704 | 1.0008 | 1.0000 | +0.99976 |
| 1024 | 0.443 | 0.9999 | 0.9995 | +0.99990 |

The residual is quadrature and falls with K. **This agreement is close to tautological** — a direct numerical
Shrake-Rupley reproducing Shrake-Rupley — and must NOT be reported as an improvement over v2, which
*approximates* the same target from neighbour density. The open questions are generalisation to predicted
structures and gradient quality, neither of which this shows.

### 1.2 Analytic unit cases (hard indicator vs spherical-cap formula, quadrature tolerance)
isolated atom 120.76 vs 120.76; one occluder 91.04 vs 89.60 (1.6%); two opposite 59.44 vs 58.43 (1.7%);
same-side 76.89 > opposite 59.44 (responds to direction, not count); distant neighbour |d| = 0.000e+00;
16 **exactly duplicated** occluders == 1 occluder, |d| = 0.00e+00.

### 1.3 The smoothing bias is the main open design question
Sigmoid assigns a fractional value to points near the boundary. This **adds** exposure at buried points
(gap < 0 gives a positive value instead of 0) and **subtracts** it at exposed points (gap > 0 gives less
than 1); the net sign and size depend on the geometry's distribution of near-boundary gaps. On this
structure the net is upward. **This is an observation on 1AYD_A, not a universal property of the
parameterisation:**

| width w (A) | soft - hard bias | soft MAE vs conventional |
|---|---|---|
| 0.35 | +0.1660 | 0.1658 |
| 0.20 | +0.0480 | 0.0478 |
| 0.10 | +0.0104 | 0.0102 |
| 0.05 | +0.0026 | 0.0032 |
| *hard* | — | 0.0043 (bias -0.0002, slope 0.996) |

At the current default w = 0.35 the net bias measured here (+0.166) is **larger than v2's entire MAE
(0.049)**, on this protein. Small w buys
accuracy and moves the model toward the step function, where gradient quality should degrade. **w has not
been chosen on evidence**, and fitting at w = 0.35 would require the head to absorb a systematic offset —
exactly the arrangement in which a flexible head conceals a physics defect.

### 1.4 Value accuracy and gradient fidelity are not the same property
T2 (rotation, approximate by construction): values converge cleanly, gradients lag.

| K | max value dev. | max gradient dev. |
|---|---|---|
| 64 | 6.9e-03 | 2.8e-02 |
| 512 | 4.3e-04 | 8.2e-03 |

For guidance the gradient is what is consumed, so K must be chosen on the right-hand column.

## 2. What the suite does NOT establish
* Nothing about predicted (non-experimental) structures.
* Nothing about accuracy on `train`, `model_selection` or `internal_eval` — T7 is one protein.
* T10 is overfitting 2 proteins. It shows the head has capacity, **not** that it generalises. Its reported
  figure is the **sum of two per-protein MSE values**, so it cannot be set against an MAE such as 0.166 to
  argue one model is better than another. Geometry-only and fitted predictions must be reported in
  **identical metrics** before any such claim; see §2.1.
* **No added value has been shown for the learned head.** At w = 0.05 the geometry-only model already
  reaches MAE 0.0032 on this protein. The head must earn its place against that unfitted baseline rather
  than receive credit for the geometric calculation underneath it.
### 3.4a What the finite-difference finding does and does NOT cover (2026-12-29)

The result below is **specific to the reference construction used in job 4242134**: an infinitesimal
per-coordinate central difference of conventional SASA error at h = 1e-4 to 1e-2 A, on a 256-point probe
set. At those offsets and that point density the reference is unusable. It was recorded here as though it
condemned finite differences on this objective generally. It does not.

* **Finite differences at a deliberately LARGER offset remain a valid way to measure finite-scale
  response.** That is precisely what the replacement finite-step measure is. The failure is of the
  *infinitesimal* limit on a piecewise-constant function, not of difference methods.
* **This does not transfer to the earlier torsion benchmarks** (Stage 6 §2.9.3, §2.16 and the
  finite-difference torsion descent). Those used their own offsets, point densities and convergence
  checks, in torsion space rather than Cartesian. Whether they are sound is a question about *their*
  numbers, to be settled by inspecting those offsets and stability — not by extension from this one.
* The grid cosines are therefore labelled **invalid under their specific reference construction**, not
  "cosines are meaningless on this objective".

### 3.4 The finite-difference gradient reference was invalid — every cosine VOID (2026-12-29)

`verify_gradient.py` checked the two sides of the grid's cosine column separately, which is the only way
to tell which one is wrong.

**The model's analytic gradient is correct.** Against a directional central difference of its own loss, on
1PTF_A, best relative error **3.26e-10** (predicted) and **2.61e-09** (perturbed), with the expected error
curve: truncation falling as h^2 from h=1e-2 to h=1e-5, round-off rising again at h=1e-6.

**The reference gradient was numerical noise.** A directional central difference of the TRUE objective gave:

| h (A) | predicted | perturbed |
|---|---|---|
| 1e-2 | -3.140e-05 | +1.598e-04 |
| 1e-3 | +1.112e-03 | -3.311e-04 |
| 1e-4 | **+0.000000000000e+00** | **+0.000000000000e+00** |

against assembled per-coordinate values of +4.671e-04 and +2.634e-04. Sign flips between step sizes, and an
**exact zero** at h=1e-4.

The cause is structural, not a tolerance to tune: **conventional Shrake-Rupley counts a FIXED INTEGER
number of exposed probe points, so the true objective is piecewise-constant in the coordinates.** A 1e-4 A
displacement flips no probe point, so the loss does not change at all; a larger one flips a few, giving
erratic jumps. Finite-differencing a step function returns noise.

**Therefore every cosine in job 4242134 is void under this reference construction — for v2 exactly as much
as for v3.** They measured alignment against noise. See §3.4a for the limits of that statement. The suspicious 1PTF_A pair (-0.1075 / +0.1075) resolves at full precision to
**-0.108069585694178 / +0.107266803216119**: not equal in magnitude, so a four-decimal rounding
coincidence rather than a defect, as was flagged at the time. It would have been the wrong thing to chase.

The directional measure is replaced by a **finite-step response**: step along the model's descent direction
by a realistic RMS displacement (0.05 / 0.10 / 0.20 A) and measure the ACTUAL change in conventional SASA
MAE. That is well defined for a piecewise-constant objective, where an infinitesimal derivative is not. v2
is compared at identical step sizes on CA-only steps, the one coordinate space both models share.

* **The w/K grid of 2026-12-29 (job 4242134) is NOT interpreted here.** It completed 48 rows, but it ran
  before the loader was made strict and before any gradient was independently verified. Its numbers,
  including every cosine, are held as uninterpreted pending the preflight and verification, after which the
  frozen grid is restarted from scratch.
* **Tie-routing is not isolated.** A true min is continuous but non-differentiable where the two nearest
  occluders tie, and `torch.min` routes the gradient to one index by order. The mirror-symmetry statistic
  (|g1+g2| = 4.96e-02) is CONFOUNDED: the Fibonacci grid is not symmetric under x -> -x, so it mixes grid
  asymmetry with routing. The one interpretable number: on **this test structure (1AYD_A)**, **0.174%** of
  probe points have their two nearest occluders within 1e-3 A. One protein does not establish that ties are
  rare in general, and **the effect of tie-routing on gradients remains unresolved** either way. The model
  is **not fully smooth** and should not be described as such.

## 3. Defects this suite found, and what they void

Three earlier "passes" did not test their stated property. They are recorded, not replaced silently.

1. **Residue-type indexing (found by T7).** `load()` zipped `residue_index` (per ATOM, 784) with
   `residue_names` (per RESIDUE, 101). `zip` truncated to 101, covering only residues 0–13 and leaving
   **87 of 101 residues defaulted to ALA** (max_asa 129 vs true mean ~190). This inflated every relative
   value by ~1.4x and produced the observed calibration slope of 1.374. **Voids** the first T10 result
   (0.409 -> 0.029): that fit used wrong residue types for 86% of residues.
2. **T6 count-independence tested the wrong thing.** It used `0.001*j` offsets — near-identical occluders,
   which legitimately change the covered area — against a 5% tolerance. Its pass did **not** validate
   count-independence. Now exact duplicates with a numerical tolerance.
3. **T7's criterion was Pearson > 0.95**, which is not a correctness test. Now absolute discrepancy against
   conventional SASA with a quadrature tolerance that must fall with K.
4. **Head initialisation (found by T10's implausible numbers, not by a check).** The monotone head sums 32
   strictly positive terms and so cannot emit 0 without a compensating bias; `b2` started at 0, giving
   delta ~ +1.13 and pinning every prediction above rel ~ 0.37 at the 1.5 clamp before the first step. The
   run then "passed" (2.651 -> 0.274) by climbing out of that hole, **ending worse than the unfitted
   geometry** (soft MAE 0.166 at w=0.35). Fixed to a near-identity init (delta ~3e-4). **Voids** that run.

Pattern worth keeping: in each case the threshold was satisfied by an artefact rather than by the property.
A passing check is evidence only to the extent its criterion names the thing it claims to test.

### 3.1 Correction (2026-12-29): "MAE equal to bias means a uniform offset" — WITHDRAWN

T10 at w = 0.35 gave geometry-only MAE 0.1704 and signed bias +0.1704, which was read here as the error
being "entirely a uniform positive offset". That does not follow. **MAE equal to bias means the errors are
almost entirely NON-NEGATIVE — their magnitudes can still vary substantially across residues.** A uniform
offset is a much stronger claim and is not established by these two numbers.

What the fitted head achieved (MAE 0.1704 -> 0.0193) is therefore a correction of substantial error, and
whether it is *mostly* subtracting a constant is an open question answerable only against a **constant-bias
baseline fitted on the same training subset** — a one-parameter model that can only subtract a scalar. That
baseline has not been run. Until it is, the head's contribution is not decomposed into "constant" and
"structured", in either direction.

Separately, the two-protein overfit remains a **capacity check**. It is not evidence of generalisation, and
it is not evidence that the head is necessary.

### 3.2 Correction (2026-12-29): what the unresolved-terminus bug did — NARROWED

Recorded above as having made "every per-residue array downstream off by one at the tail". That overstates
it: taking `n_res` from the per-atom array truncates the output or raises a shape mismatch, and **whether
targets actually shift depends on the indexing code**. In this case the structures load with an explicit
`residue_index` that is a 0-based index into the per-residue arrays, so positions were not silently
renumbered — the array was short, not shifted.

The correct defence is not a bounds check. It is to carry **explicit residue IDs and masks and verify
correspondence**, which a length check cannot do: an internal unresolved residue preserves length while
changing which positions carry atoms. `panel_io.py` now does this, and `test_loader_regressions.py` holds
permanent cases for an unresolved terminal residue, an **internal** unresolved residue, modified residues,
and unsupported elements (which must fail explicitly rather than disappear).

### 3.3 Correction (2026-12-29): selenomethionine needs a policy, not an exclusion

4DXZ_A's deposited chain carries 2 SE atoms where its OpenFold3 prediction carries S. SE has been added to
the model's radii table at Bondi 1.90, matching the reference scorer — this **preserves the reference
scorer's chemistry** and is not a relabelling of Se as S. The mismatch between deposited and predicted
chemistry is **labelled** on each loaded record (`semet_residues`), not removed.

Masking the modified residue's own target would NOT be a fix: selenium changes the exposure of its
**neighbouring** residues too, so the effect survives any per-residue mask. Before final evaluation a
consistent policy must be chosen — chemically matched references, exclusion of affected structures, or
separate reporting — with consistent residue and normalisation handling. That decision belongs to the
evaluation, not to a loader, and is **not yet made**.

## 4. Design decisions taken, with their reason
* **True min, not log-sum-exp softmin.** The softmin was count-dependent (shift = -tau*log N): 16 identical
  neighbours at clearance 0.5 A took exposure from 0.807 to 0.207, rebuilding v2's radial-density defect.
* **`compute_mode="donot_use_mm_for_euclid_dist"` is required, not a preference.** The default
  matrix-multiply path loses ~6.7e-7 under translation, flipping the hard neighbour mask and breaking
  translation invariance (max |dy| 0.185 -> 1.1e-13).
* **Normalisation must use accessfold's own Gly-X-Gly reference table**, not published Tien et al. values;
  the two differ by ~2% per residue type, and the target is normalised by the former.
* **Head monotone by construction**: non-negative weights (softplus-parameterised) on the entire
  exposure-dependent path plus a monotone activation. A non-negative output layer alone is NOT sufficient,
  and the previous SiLU activation is itself non-monotone (minimum at x = -1.278). T9 is kept as a
  regression check regardless: the constraint is easy to break silently in a later edit.

## 5. Next, in order
1. **Choose w and K together, before substantial fitting**, on a small fixed development panel of
   experimental structures, predicted candidates and geometry-preserving perturbations, over a declared
   grid, measuring: conventional-SASA MAE **and signed bias**; directional response to coordinate changes;
   rotation sensitivity of **values and gradients**; runtime and memory. **Not on MAE alone** — a narrow
   sigmoid can give accurate values with poorly resolved gradients at finite probe density, and that
   trade-off is to be measured rather than assumed in either direction.
2. Fit on `train`, select on `model_selection`, and **only if the learned component has a clear role over
   the geometry-only baseline**. Keep `internal_eval` closed during these choices.
3. Review the 516 FLAG proteins (262 unused clusters) before freezing a final model.
4. Evaluate A1–A3 as a **paired** cluster-bootstrap against v2 recomputed in the same run.
