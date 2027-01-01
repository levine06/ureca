# SUPERSEDED - v1, preserved unchanged for the record

**This version is WRONG on two premises and must not be used to run anything.** It is kept because the
amended version (`ROTATION_ROBUSTNESS_PREREG.md`) must be readable against what it replaced.

1. SS1 ... it claims the model is "exactly rotation-equivariant in exact arithmetic". It is not: the probe
   points are built from FIXED lab-frame offsets, so rotating the molecule without rotating them changes
   the computed distances at finite K. Quadrature error, in exact arithmetic.
2. SS2 ... it asserts 0.10 A is "the displacement guidance actually applies", from the `--step-rms`
   default. That default is the per-residue RMS translation of the SAMPLE, after amplification; the
   coordinate-space displacement is `lam / amp`, and the movement space is a per-residue RIGID
   translation, not the free per-atom step this test used.

---

# Rotation robustness of the frozen affine V3 — PRE-REGISTRATION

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

The forward model is built from `torch.cdist` on pairwise distances and is therefore **exactly
rotation-equivariant in exact arithmetic**. The observed frame-dependence is a **quadrature artefact**:
the Fibonacci probe grid is generated once in a fixed lab-frame orientation, so rotating the molecule
changes which probe directions sample which parts of each atom's sphere. This predicts the error should
fall with K, which Part A confirms (rel. err 1.181 -> 0.626 -> 0.304 for K = 64, 256 at the two widths).

This matters for interpretation: the instability is **not** a defect in the gradient derivation, and it
is **not** expected to vanish at any finite K. It is a numerical-integration error with a known cause.

## 2. Frozen configuration (no part of this may change during the run)

| item | value |
|---|---|
| width w | **0.10** |
| probe points K | **256** |
| probe radius | 1.4 A |
| radii | bondi (accessfold `RADII_TABLES["bondi"]`) |
| affine coefficients | **a = 0.98688, b = -0.00677** (fitted previously on 5 `train` proteins; NOT refitted) |
| displacement | **0.10 A** per-residue RMS, the `guide_diffusion.py --step-rms` default; 0.05 and 0.20 reported as context |
| rotations | 8, seeded 20261229 (same draws as the completion study) |
| `internal_eval` | **CLOSED** |
| cost budget | <= 4 wall-hours, CPU |

The displacement is **derived from intended use, not chosen here**: `--step-rms` defaults to 0.10 A and
the composed pilot applied guidance for **60 of 200** diffusion steps.

## 3. Acceptance criteria — declared now

Judged on the **update outcome** (what the step does to the structure), not on gradient-vector
reproducibility, and on **adverse cases**, not averages. A relative-gradient-error threshold alone is
explicitly rejected: Part A shows the two can diverge badly (at (0.05, 64) the direction is off ~70
degrees while the aggregate step is stable to ~9%).

### C-A. Sign agreement (hard criterion, no tolerance)
For every (structure, rotation) pair where the canonical-frame step at 0.10 A **improves** MAE, the
rotated-frame step must also improve it. **Required: 0 sign flips.**
*Rationale, independent of any observed magnitude:* a flip means guidance actively harms the structure in
some frames and helps in others, with the frame being an arbitrary convention. That is a correctness
failure, not a tolerance question, so no threshold is appropriate.

### C-B. Per-structure outcome spread (worst case)
Per structure, with dMAE_canon the canonical step's MAE change at 0.10 A:
    spread = max over rotations |dMAE_rot - dMAE_canon| / |dMAE_canon|
**Required: spread <= 0.25 on the WORST structure.** Reported per protein; **never averaged across
proteins.**
*Rationale from intended use:* the sampler's own amplification `amp(tau)` varies from ~0.70 to ~0.13-0.25
across the guided window (`guide_diffusion.py` lines 16-18) — a factor of 3-5 that the method already
tolerates by design. Frame-induced variation should be small relative to the variation the method is
built to absorb; 25% is well inside that.
*Honesty flag:* the observed value on the OLD panel is 5.1%, so 0.25 is ~5x looser than what has been
seen. The amplification argument is genuine and was not derived from 5.1%, but a reader cannot verify
that this threshold would have been chosen without 5.1% visible. The mitigation is that **the panel below
is new and untested**, so C-B is predictive rather than descriptive for it.

### C-C. No aggregation across proteins
Every response figure is reported per protein. Cross-protein means may be shown as context but are not
criteria.

### C-D. Reported but not gated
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
