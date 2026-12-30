# Rotation robustness of the frozen affine V3 — PRE-REGISTRATION

**SCOPE LABEL (binding).** This tests ONE formulation: the **detached Cartesian sampler update with
per-residue rigid translation**. It does **not** test composed-input guidance, torsion/chi levers, or the
`confidence` gate. Results may not be generalised to those. Earlier finite-step V3 findings remain valid
for **their** stated movement space (free per-atom); they simply do not establish behaviour under this
sampler update.

**Status: criteria declared BEFORE measurement. Nothing in this document may be revised after the run.**

Written because the numbers already in hand (relative gradient error **0.309**, worst-case response
variation **5.1%**) create an obvious hazard: a threshold written afterwards would be a description of
the result, not a test of it. §0 states what was already visible; §3 flags where that visibility may have
leaked into a choice.

---

## 0. What was already seen when these criteria were written

Relative gradient error 0.304-0.309 and worst-case response variation 5.1% at (0.10, 256), on a panel of
**4 proteins of 88-123 residues** (the shortest available). Also: the mean/worst ratio is ~3x, and a
single-rotation estimate understated the tail. These are the numbers the criteria below must not be
reverse-engineered from.

## 1. Why the model is frame-dependent at all

**CORRECTED (v1 of this document was wrong here).** v1 claimed the model is "exactly rotation-equivariant
in exact arithmetic" and then called the observed effect an artefact. That is self-contradictory and the
first half is false.

The implemented model is **NOT rotation-equivariant, even in exact arithmetic.** Atom-atom distances
alone would be invariant, but the computation also uses probe points built as
`x_a + (r_a + probe) * u_j`, where `u_j` are **fixed lab-frame Fibonacci offsets**. Rotating the molecule
without rotating `u_j` changes which directions are sampled on each atom's sphere, and therefore changes
the computed value at finite K. This is a real property of the implemented function, not a floating-point
effect.

The distinction that does hold: the **continuous** surface integral that soft Shrake-Rupley approximates
IS rotation-invariant; its **fixed-grid approximation is not**. So this is quadrature error. But
quadrature error is still a limitation of the implemented values and gradients, and a user of the model
experiences it exactly as a defect would be experienced.

Two consequences for this test:
- The error is **not guaranteed to fall monotonically with K on every structure.** Part A shows it
  falling in the panel aggregate (1.181 -> 0.626 -> 0.304), which is consistent with quadrature
  convergence, but per-structure non-monotonicity is possible and is not excluded by that aggregate.
- It will not vanish at any finite K.

## 2. Frozen configuration (no part of this may change during the run)

| item | value |
|---|---|
| width w | **0.10** |
| probe points K | **256** |
| probe radius | 1.4 A |
| radii | bondi (accessfold `RADII_TABLES["bondi"]`) |
| affine coefficients | **a = 0.98688, b = -0.00677** (fitted previously on 5 `train` proteins; NOT refitted) |
| movement space | **per-residue rigid translation**, detached Cartesian lever only |
| per-residue gradient | **sum of the residue's atom gradients** (the true derivative of the allowed movement) |
| displacement | **x0-space per-residue RMS of 0.15, 0.40, 0.75 A** (see SS2.1); 0.10 A free per-atom retained for continuity |
| rotations | 8, seeded 20261229 (same draws as the completion study) |
| `internal_eval` | **CLOSED** |
| cost budget | <= 4 wall-hours, CPU |

### 2.1 What displacement guidance actually applies — checked, not assumed

v1 asserted that 0.10 A is "the displacement guidance actually applies" from the `--step-rms` default.
That was not sufficient justification, and checking `guide_diffusion.py` shows it was **wrong in two
ways**:

### Which gradient a rigid translation actually uses

For a rigid translation of residue `i` by `d_i`, the loss derivative is
`dL/dd_i = SUM over atoms a in residue i of dL/dx_a` — the **sum of that residue's atom gradients**. This
test uses that sum.

The existing Stage 6 Cartesian lever drives `d_res` from a **C-alpha-level** gradient, because V2 is a
C-alpha-only model and has no other atoms to sum over. For an all-atom model like V3, **C-alpha alone is
a different heuristic, not the derivative of the movement**, and would be labelled as such if used. It is
not used here. Any later comparison against the V2 lever must not treat the two as the same quantity.

**Movement space.** The default lever applies
`d_res = -x0_rms * g / rms` (line 462) - a **per-residue RIGID translation**, with `rms` taken over
residues from the C-alpha-level gradient, then broadcast to atoms via `d_res[self.tok_all]`. The forward-
model tests so far instead moved **every atom freely** along its own gradient, normalised over atoms.
These are different movement spaces, and robustness in one does not imply robustness in the other.

**Magnitude.** `--step-rms` (`lam`) is the per-residue RMS translation of the **SAMPLE**, *after* sampler
amplification. The coordinate-space step is `x0_rms = lam / amp` (line 441), with
`amp(tau) = step_scale * |c_tau - t| / t` ~ 0.70 while churn noise is on and ~0.13-0.25 after it switches
off. So at the 0.10 A default the **x0 displacement spans roughly 0.14 A to 0.77 A** across the guided
window - not 0.10 A, and extending well beyond the 0.05-0.20 A range tested so far.

Accordingly this test uses **x0-space per-residue RMS displacements of 0.15, 0.40 and 0.75 A**, spanning
the amplification range, in the **per-residue rigid translation** space. The previously used 0.10 A free
per-atom step is retained only as a secondary continuity measurement.

**Residual limitation, stated now:** this still tests a single step from an experimental or predicted
structure, not a step from a partially denoised sample mid-trajectory, and it does not model the
`confidence` gate or the torsion levers. It does not establish trajectory-level behaviour.

## 3. Acceptance criteria — declared now

Judged on the **update outcome** (what the step does to the structure), not on gradient-vector
reproducibility, and on **adverse cases**, not averages. A relative-gradient-error threshold alone is
explicitly rejected: Part A shows the two can diverge badly (at (0.05, 64) the direction is off ~70
degrees while the aggregate step is stable to ~9%).

### C-A. Sign agreement (conservative advancement rule, resolution-aware)
For every (structure, rotation) pair where the canonical-frame step **improves** MAE by more than the
measurement resolution `delta` defined below, the rotated-frame step must also improve it.
**Required: 0 resolved sign flips.**

**Every MAE change is computed against its OWN same-frame, no-step baseline:**

    dMAE_R = MAE(R.x + step_R) - MAE(R.x)        <- same frame on both terms

NOT against the canonical-frame baseline. The conventional reference scorer is itself a finite-point
Shrake-Rupley calculation and **changes under rotation on its own**; differencing within a frame cancels
that offset instead of charging it to V3.

**`delta_ref` (per structure), measured and reported SEPARATELY:**

    delta_ref = max over rotations |MAE(R.x) - MAE(x)|     <- no step taken, reference scorer only

This is **reference-scorer rotation noise, not a V3 property.** It is reported in its own column and used
only as the **resolution floor** for judging dMAE. v1 used this same quantity as the dMAE baseline, which
would have let scorer noise be misattributed to V3 and could have masked genuine model sensitivity.

**A flip with |dMAE| <= delta on either side is NOT counted as a failure.** It is reported separately as
"unresolved". v1 called any flip a software-correctness failure; that was an overstatement - a sign change
in a quantity indistinguishable from zero is a resolution limit, not a defect.
**Absolute changes are reported alongside every ratio**, so a reader can see whether a flip is
consequential or numerical.
*Why keep a zero-tolerance rule at all:* for an advancement decision it is a deliberately conservative
convention - a resolved flip means guidance helps in some arbitrary frames and harms in others.

### C-B. Per-structure outcome spread (worst case, with an explicit near-zero rule)

Per structure and displacement, with `dMAE_canon` the canonical step's MAE change:

    abs_spread = max over rotations |dMAE_rot - dMAE_canon|          [always reported]
    rel_spread = abs_spread / max(|dMAE_canon|, delta)               [gated only where resolved]

**The denominator is floored at `delta`** (C-A's measured resolution). Without that floor, a structure
whose canonical step happens to achieve nearly nothing produces an enormous ratio from a trivial absolute
difference - **the same unstable-ratio defect as the withdrawn rule R2**, which normalised by the model's
own MAE and thereby rewarded bias. Declared before measurement:

- Where `|dMAE_canon| > delta` (**resolved**): require `rel_spread <= 0.25`.
- Where `|dMAE_canon| <= delta` (**unresolved**): the ratio is **not evaluated**. Require instead
  `abs_spread <= 2 * delta`, and report the case as unresolved. A structure the model barely moves cannot
  be judged by a ratio.

**Required on the WORST structure at each displacement**, reported per protein, **never averaged across
proteins.**

*Status of the 0.25 figure:* **a disclosed engineering convention, not a derived bound.** v1 justified it
from `amp(tau)` varying 3-5x across the guided window; that argument does not hold - variation in the
sampler's *intended* amplification says nothing about tolerance to *arbitrary frame dependence*, which is
error rather than design. The honest statement is: 0.25 is a round number chosen as a usability
convention, with no derivation behind it, disclosed as such.
*Prior-exposure flag, unchanged:* the observed value on the OLD panel was 5.1%, so 0.25 is ~5x looser
than what has been seen. A new, longer panel reduces reuse but **does not make the threshold
independently justified**, and no claim is made that it does.

### C-C. No aggregation across proteins
Every response figure is reported per protein. Cross-protein means may be shown as context but are not
criteria.

### C-D. Reported but not gated

- **`delta_ref` per structure** — reference-scorer rotation variation, reported on its own so a reader can
  see how much of the measurement floor is the scorer rather than the model.
- **V3's own value variation under rotation** per structure, reported beside `delta_ref` for direct
  comparison: if V3's variation is at or below the scorer's, the model is not the limiting factor.
Geometry (bond lengths, clashes) before and after the step; seconds per structure; per-protein gradient
diagnostics (relative error, cosine) as a secondary comparison with Part A.

## 4. Evaluation panel — additional, cluster-disjoint, longer chains

The previous panel was 88-123 residues, the four shortest available. This panel is drawn from
`model_selection` entries whose clusters are disjoint from **both** the previous evaluation panel and the
checkpoint-selection set, and whose control and torsion pools both exist:

| entry | length | cluster |
|---|---|---|
| 6SRL_A | 207 | seq30_000877 |
| 7EHF_A | 217 | seq30_010828 |
| 5BOI_A | 246 | seq30_047647 |
| 5JJO_A | 273 | seq30_026516 |
| 6YZE_A | 336 | seq30_004982 |
| 6F4C_A | 363 | seq30_002326 |

6 proteins, 6 distinct clusters, **207-363 residues** — roughly 2-3x the previous panel, addressing the
objection that robustness was established only on the shortest chains. Each contributes an experimental
structure, a predicted structure and a torsion-perturbed structure.

## 5. Outcome handling, declared in advance

- **All criteria met:** freeze the candidate (V3 at (0.10, 256) + affine) and proceed to A1-A3 **once**
  on `internal_eval`, paired against V2.
- **Any criterion failed:** report the limitation. Do **not** modify the model, the panel or the criteria
  in response. A failure is a finding about V3's usability, and the response to it is a separate,
  separately pre-registered decision.
- **Failed or invalid step responses** are reported with counts and reasons, never dropped into a smaller
  sample.

No Stage 6 campaign is authorised by this document.
