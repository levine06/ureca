# Stage 5: evaluation criteria for a richer differentiable forward model (PROPOSED, 2026-12-28)

**Status: proposed. Nothing is implemented, fitted or tested.** "Proposed" stays until a model exists and has
been scored against the criteria below. This document fixes how such a model would be judged, written before
any model exists so the criteria cannot be chosen around a result.

## 1. What this is, and what authorises it

The brief's Stage 5, under *Validation*, says:

> "If necessary, train a small differentiable network to approximate conventional SASA more accurately."

So a richer forward model is **within the brief**, not an extension of scope. Its inputs may include
atom-level geometry while its output stays **one accessibility value per residue**, so it needs **no
atom-level experimental measurements** — the targets remain conventional per-residue SASA computed from
structures, exactly as Stage 3 already computes them.

**Two things this is not.**

- **The README did not define a formal pass/fail trigger.** Its earlier note that the optional network "has
  not been needed so far" was an observation, not a pre-registered gate, and the diagnostic does not "fire" a
  trigger that was never specified. What the diagnostic does is **motivate using the option**.
- **Missing directional occlusion is a hypothesis, not an established cause.** v2 is a sum of radial kernels
  and represents no solid-angle occlusion; that is a true description of the model and a plausible account of
  why it carries a nonzero gradient at experimental structures. It is **not** demonstrated that this absence
  caused the behaviour in `stage6/DENOISER_PILOT_RESULTS.md` §12, nor that it caused any Stage 6 result.

**Being a neural network supplies nothing by itself.** Directional information has to enter through the
**features**. A network over the same radial-distance summaries v2 uses would inherit the same blindness. Any
proposal must state explicitly which geometric features carry directional or occlusion information (for
example per-atom unit vectors to neighbours, solid-angle or cone occupancy terms, or a differentiable
Shrake–Rupley-style ray or sphere-point construction), and that choice is part of what is being tested.

## 2. Primary criteria

Advancement rests on these two, in this order.

**P1. Held-out conventional-SASA prediction accuracy.** Pearson, Spearman, MAE and balanced
exposed/buried accuracy against conventional Shrake–Rupley relative SASA (probe 1.4 Å), on proteins not used
to fit the model.

**P2. Correctly measured response to coordinate changes.** The model must respond to realistic structural
perturbation the way conventional SASA does. `backbone_sensitivity.py` measures the reference behaviour by
φ/ψ perturbation of experimental structures, which carries side chains rigidly and preserves every bond
length and angle. **The measured slope is a benchmark under that particular perturbation family, not a
universal target**: a model matching it there has not thereby been shown to respond correctly to arbitrary
coordinate changes, and the comparison must be stated with the perturbation family named.

## 3. Secondary criteria

Reported always; not sufficient for advancement on their own.

**S1. Gradient behaviour at experimental structures** (`stage6/scripts/v2_at_truth.py`). Smaller
residual-driven drift than v2: less conventional-SASA degradation at a matched Cα displacement when
descending the model's own gradient from the experimental structure.

> **Do not require a zero gradient at experimental structures.** An imperfect surrogate need not achieve
> that, and demanding it would select for a degenerate model. The requirement is *smaller drift than v2 and
> more reliable conventional-SASA changes*, not perfection.

**S2. Between-candidate discrimination.** Spearman correlation between the model's estimate of each
candidate's accessibility error and the true error, within each protein's own candidates — the quantity
guidance and selection actually need, which across-residue validation metrics do not measure.

**S3. Loss ratio at truth versus at a candidate.** Reported **only alongside the absolute losses on both
sides**, and **not** used as a headline advancement metric: it depends on the candidate set and can be
improved by *inflating* candidate loss rather than by lowering loss at truth. Absolute numbers govern.

**S4. Cosine against the true accessibility gradient** (`gradient_probe_v2`, §2.9.4 of
`stage6/RESULTS.md`). Cheap — 45 candidates, minutes, no generation — and the most direct figure of merit
for guidance.

## 4. Comparison protocol

Any comparison with v2 must use **identical proteins, identical candidates, identical perturbations and
identical coordinate metrics**, computed in the same run. Differences in panel or metric convention have
already produced misleading comparisons in this project and are not acceptable here.

## 5. Split discipline

- **Validation is spent.** Both Stage 6 campaigns scored there, and the v2 numbers below were inspected
  while developing Stage 6. Results on those proteins are **development evidence**, not fresh confirmation,
  and must be labelled as such.
- A genuinely held-out claim therefore needs proteins not used in any Stage 1 split already consumed — the
  spare screened set is the natural source.
- **Test A and Test B are not used for the new forward-model development.** They are *not* untouched
  overall: `stage4/rerank_candidates.py:38-40` discloses that they were **inspected in Stage 3** (per-protein
  correlations, controls and selection plots of accessibility error against structural error) and so are
  **not blind to the accessibility signal**, and Stage 4's `evaluate` step scored them. No λ was tuned on
  them. Nothing here fits, selects or tunes on them.

## 6. v2's measured baseline

The numbers any proposal is compared against. Sources: this README (§ *v2*), `stage6/RESULTS.md` §2.9.2 and
§2.9.4, and `stage6/results/v2_at_truth/`.

| quantity | v2 | source |
|---|---|---|
| Pearson / Spearman (validation) | 0.964 ± 0.007 / 0.963 ± 0.006 | README |
| MAE / balanced accuracy | 0.049 ± 0.005 / 0.927 ± 0.030 | README |
| between-candidate ρ (median, all 45) | +0.725, 45/45 proteins > 0 | README |
| `L_access_v2` at experimental structures (mean) | **0.003774** | §12.1 |
| `L_access_v2` at matched candidates (mean) | **0.008825** | §12.1 |
| ratio of the two | 0.428 *(secondary, see S3)* | §12.1 |
| gradient per-atom RMS at truth / at candidate | 2.2e−5 / 3.0e−5 | §12.1 |
| conventional SASA error after 0.218 Å descent from truth | 0.0089 | §12.2 |
| cosine against the true gradient | +0.4405 | §2.9.4 |
| ∂(rel SASA MAE)/∂(Cα RMSD) under φ/ψ perturbation | +0.0246 Å⁻¹ [+0.0211, +0.0283] | §2.9.2 |

## 7. What passing would and would not license

Meeting P1 and P2 with better S1–S4 establishes **a better forward model and better local gradient
behaviour**. That is the Stage 5 deliverable and it stands on its own under the brief.

It would **not** establish that guided prediction improves. Clearing these criteria would justify **one
bounded, separately pre-registered Stage 6 test** with a declared structural effect size — not a campaign,
and not a resumption of any closed formulation. `stage6/RESULTS.md` §2.16 measured a *perfect* forward model
buying −0.0075 Å under one torsion-descent procedure; that constrains the route it tested, and a better
surrogate has no answer to it yet.

**The Stage 6 stopping decision (`stage6/DENOISER_PILOT_RESULTS.md` §11.5) is unchanged by this document and
does not depend on how this work goes.**
