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

## 5. Dataset manifest

Frozen protein-level assignment: **`stage5/datasets/forward_model_splits.csv`** (entry, sequence_cluster,
role, provenance, length). Generated before any model exists.

**Partition is by sequence cluster, not by protein.** Every version of a protein — experimental structure,
predicted candidates, controlled perturbations — stays in its cluster's split, and a cluster never spans two
roles (verified: 0 of 160 clusters span roles).

| role | proteins | clusters | what it is |
|---|---|---|---|
| `train` | 39 | 30 | fit the model |
| `model_selection` | 24 | 15 | architecture and hyper-parameter choice |
| `internal_eval` | 175 | 75 | compare against v2 on the frozen harness |
| `excluded_test` | 57 | 40 | Test A / Test B clusters — **not used at any stage of this work** |

The 295 filter-passing proteins sit in 160 clusters. 160 were named by the Stage 1 splits (85) and the spare
set (75); the remaining **135 are cluster-mates** of those and inherit their cluster's role, which is what
prevents leakage.

### 5.1 No blind evaluation set currently exists

This is the gap that matters, and it is worse than "the spares were inspected".

- The spare set is **not fresh**: all **75** spare proteins were used in the oracle ceiling experiment
  (`stage6/RESULTS.md` §2.16) and the checkpoint analyses. `internal_eval` is therefore **development
  evidence**, and results on it must be labelled as such — never as blind confirmation.
- The **filter-passing pool is fully consumed**. All 160 clusters of `filtered_candidates.csv` are named by
  a split or the spare set; **zero** filter-passing proteins sit in an unused cluster.
- `all_candidates.csv` holds 2502 proteins in 1151 clusters, of which **991 clusters are unused** — but
  **none of their 2039 proteins passes the standard filters**: 1523 are `EXCLUDE` and 516 are `FLAG`.

So a genuinely blind set has to be **created**, not selected. The only in-repo source is the **516 FLAG
proteins across 262 unused clusters**, which need manual review first — their commonest flag reasons are
reviewable rather than fatal ("confirm not required for folding" ×303, poly-His terminal tag ×125,
soluble domain of a transmembrane protein ×129). Re-screening those, or a fresh RCSB query, is a
**prerequisite for any blind claim** and is not part of prototype development.

**Both facts must be stated together, and neither alone.** `internal_eval` is cluster-disjoint from `train`
and `model_selection` and is excluded from fitting, so results on it **are held out from training** — that
is a real and reportable property. But those same 75 proteins were used in the oracle ceiling experiment and
the checkpoint analyses, so their results **already informed this project**, and they are **not a fresh,
blind confirmation set**. An earlier draft said no result "may be described as held-out or blind"; that was
too absolute and is withdrawn. The accurate form is: *held out from training, not an independent
confirmation set.*

A **confirmatory** claim needs the independent set of §5.1 and is the only claim blocked until it exists.

### 5.2 Test A and Test B

Not used for the new forward-model development. They are *not* untouched overall:
`stage4/rerank_candidates.py:38-40` discloses that they were **inspected in Stage 3** (per-protein
correlations, controls and selection plots of accessibility error against structural error) and so are
**not blind to the accessibility signal**, and Stage 4's `evaluate` step scored them. No λ was tuned on them.
Nothing here fits, selects or tunes on them.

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

## 7. Advancement criteria — what counts as passing

**Frozen before any model is trained**, so "better" cannot be chosen retrospectively. All figures are
computed on `internal_eval` (75 clusters) by the comparison protocol of §4, against v2 in the same run.

**A1 — main accuracy metric: MAE of predicted per-residue relative SASA** against conventional
Shrake–Rupley (probe 1.4 Å). Single, named, primary.

**The comparison is paired.** v2 is **recomputed on the exact evaluation proteins in the same run**, and the
decision quantity is the **paired difference `MAE(new) − MAE(v2)` with a cluster-bootstrap 95% CI**
(resampling the 75 `internal_eval` clusters, protein values averaged within cluster first).
**Pass: the CI lies entirely below zero.** Comparing a new model against the historical figure 0.049 would
mix panels and discard the pairing, and is not acceptable — an earlier draft of this criterion did exactly
that and is superseded.

*Separately labelled absolute goal (not a pass condition):* MAE ≤ 0.039, a ≥20% reduction on v2's published
validation figure of 0.049 ± 0.005. Reported as a goal met or missed, never as the decision.

Pearson, Spearman and balanced accuracy are reported alongside but do not decide A1, and **must not
regress**, also paired against v2 recomputed on the same proteins.

**A2 — coordinate-response test.** Under the φ/ψ perturbation family of `backbone_sensitivity.py`, the
model's predicted relative-SASA MAE must track the conventional calculation's response across the
0.25–4.0 Å ladder. v2's reference slope is ∂(rel SASA MAE)/∂(Cα RMSD) = **+0.0246 Å⁻¹**
[+0.0211, +0.0283] for the *conventional* calculation.
**Pass: the model's own slope within ±25% of the conventional slope, and monotone across all seven rungs.**
This is a benchmark under that perturbation family only (§2), and the pass statement must name it.

**A3 — gradient behaviour at experimental structures** (`v2_at_truth.py`, identical panel and ε ladder).
**Pass: strictly less conventional-SASA degradation than v2 at matched Cα displacement**, at every ε. v2's
value at 0.218 Å is **0.0089**. **A zero gradient is not required** (§3, S1).

**Both A1 and A2 must pass, and A3 must not regress, for the model to be called better than v2.**
Any single criterion passing is reported, not advanced on.

**Reported, never decisive:** between-candidate ρ (v2 +0.725), cosine against the true gradient (v2
+0.4405), and the loss-at-truth ÷ loss-at-candidate ratio **with both absolute losses** (§3, S3).

**If a criterion is missed**, the result is reported as a miss. Thresholds are not renegotiated after the
fact; a changed threshold is an appended, dated deviation naming what it superseded and why.

## 8. What passing would and would not license

Meeting P1 and P2 with better S1–S4 establishes **a better forward model and better local gradient
behaviour**. That is the Stage 5 deliverable and it stands on its own under the brief.

It would **not** establish that guided prediction improves. Clearing these criteria would justify **one
bounded, separately pre-registered Stage 6 test** with a declared structural effect size — not a campaign,
and not a resumption of any closed formulation. `stage6/RESULTS.md` §2.16 measured −0.0075 Å using the
**conventional (true) Shrake–Rupley gradient under finite-difference torsion descent**. That is a
**numerical benchmark for that update procedure**, not an upper bound on what a forward model can buy:
calling it a "perfect forward model" result overstates it, because the result is a property of the probe
and the lever as much as of the accessibility signal. It constrains the route it tested, and a better
surrogate has no answer to it yet.

**The Stage 6 stopping decision (`stage6/DENOISER_PILOT_RESULTS.md` §11.5) is unchanged by this document and
does not depend on how this work goes.**
