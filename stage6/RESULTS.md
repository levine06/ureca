# Stage 6 results: accessibility-guided OpenFold3 diffusion

**Summary.** Across 15 validation proteins and 1,500 generated structures, guided diffusion reduced the V2
accessibility loss by 10.7%, against 0.3% under shuffled guidance. No peptide C–N outliers occurred in any structure,
and Cα–Cα outlier and clash counts were comparable to the unguided control. No statistically significant change in Cα
RMSD was observed in any comparison. Under the pre-registered decision rule this is the negative outcome: the tested
configuration did not improve structural accuracy. Test A and Test B have not been evaluated under Stage 6 guidance.

How the sampler works is in [METHOD.md](METHOD.md); the design and decision rules, fixed before the campaign ran, are
in [PREREGISTRATION.md](PREREGISTRATION.md).

## Contents

1. [Experimental design](#1-experimental-design)
2. [Results](#2-results)
3. [Discussion](#3-discussion)
4. [Conclusion](#4-conclusion)
5. [Tabulation and the Stage 4 baseline](#5-tabulation-and-the-stage-4-baseline)
6. [Appendix: sensitivity of the Stage 4 reranking weight](#appendix-sensitivity-of-the-stage-4-reranking-weight)

---

## 1. Experimental design

### Validation dataset

| | |
| --- | --- |
| Proteins | The 15 validation proteins. Development proteins were used to fit V2 and select the strength; Test A/B were not used. |
| Seeds and samples | Seeds 42, 7, 123, 2024, 31337 × 5 samples = **25 candidates per protein per arm** |
| Arms | `control`, `control2`, `chi`, `shuffled`: 375 structures each, 1,500 in total |
| Pairing | Each (protein, seed) ran as one job: all four arms on the same node, with the same checkpoint, MSA and seed |
| Guidance | `--model v2 --lever chi --schedule relative --relative-fraction 1.0 --guide-fraction 0.3 --repair-steps 20` |

### Arms and conditions

| Arm | Settings | Purpose |
| --- | --- | --- |
| `control` | Same code path, zero displacement | The unguided pool, regenerated within this campaign |
| `control2` | Identical to `control` | Measures run-to-run variation |
| `chi` | Guidance as above | The guided pool |
| `shuffled` | As `chi`, with the reference permuted among scored residues | Same lever and magnitude without correct residue assignments |

The unguided pool was regenerated rather than reused from Stage 3, because reruns differ from the Stage 3 candidates even
at the same seed (up to ~1.1 Å in Cα). All five conditions therefore come from one campaign with the same code, checkpoint,
MSAs and seeds, so only the guidance hook differs between them.

A condition is a candidate pool plus a selection rule:

| Condition | Pool | Selection rule |
| --- | --- | --- |
| A: normal OpenFold3 | `control` | Highest OpenFold3 confidence |
| B: normal + reranking | `control` | Highest $S = Z(\text{confidence}) - 0.1\,Z(\text{accessibility MAE})$, with $Z$ the within-protein z-score (Stage 4's frozen rule) |
| C: guided | `chi` | Highest confidence |
| D: guided + reranking | `chi` | Highest $S$, as B |
| E: shuffled guidance | `shuffled` | Highest confidence |

### Evaluation

Two kinds of comparison are reported. Both use Cα RMSD to the experimental structure, average within each protein, and
bootstrap over the 15 proteins (10,000 resamples, 95% percentile intervals), because structures within a protein are not
independent. Negative differences favour the first-named arm or condition.

- **Selected-structure comparisons** (the condition tables) compare the structure each condition's rule selects. Tied
  winners are averaged; a difference of at most 0.01 Å counts as unchanged.
- **Paired per-structure contrasts** compare every structure with the structure of the same protein, seed and sample in
  another arm. They measure whether guidance moves structures, independent of any selection rule.

Pre-registered decision rule: guidance is judged to improve structures only if both `chi − control` and `chi − shuffled`
exclude zero in the improving direction.

## 2. Results

### 2.1 Reproducibility check

`control2 − control`: mean +0.00000 Å, 95% CI [+0.00000, +0.00000], n = 15.

The duplicate control was identical to `control` on every reported metric: RMSD to 4 decimal places, `L_access_v2` to
5, and outlier and clash counts. Coordinate-level identity was not checked separately. No run-to-run variation was
detectable within a job on one node, so the paired contrasts below have no measurable noise floor. Reproducibility across
nodes was not tested and no comparison relies on it.

### 2.2 Selected structure accuracy

| Condition | n | Mean selected RMSD (Å) | 95% CI |
| --- | --- | --- | --- |
| A: unguided, confidence | 15 | 1.5737 | [0.8106, 2.7844] |
| B: unguided, reranked | 15 | 1.5473 | [0.7868, 2.7594] |
| C: guided, confidence | 15 | 1.5596 | [0.7895, 2.7888] |
| D: guided, reranked | 15 | 1.5584 | [0.7902, 2.7819] |
| E: shuffled guidance, confidence | 15 | 1.5648 | [0.8074, 2.7656] |

These intervals reflect differences between proteins, not the precision of any comparison.

### 2.3 Pairwise comparisons

| Comparison | Question | Mean diff (Å) | 95% CI | Median | Better / unchanged / worse | Selection changed |
| --- | --- | --- | --- | --- | --- | --- |
| B − A | Does reranking help on a fresh pool? | −0.0264 | [−0.0679, +0.0032] | +0.0000 | 3 / 11 / 1 | 6 |
| D − C | Does reranking help on a guided pool? | −0.0012 | [−0.0125, +0.0102] | +0.0000 | 2 / 12 / 1 | 5 |
| C − A | Does guided generation beat unguided? | −0.0141 | [−0.0451, +0.0104] | +0.0002 | 5 / 6 / 4 | 4 |
| D − B | Does guidance plus reranking beat reranking alone? | +0.0112 | [−0.0375, +0.0591] | −0.0002 | 2 / 7 / 6 | 6 |
| E − A | Does uninformative perturbation change anything? | −0.0089 | [−0.0302, +0.0079] | +0.0015 | 2 / 11 / 2 | 5 |
| C − E | Is any gain due to correct accessibility? | −0.0052 | [−0.0503, +0.0365] | −0.0013 | 4 / 7 / 4 | 5 |

Every interval spans zero.

### 2.4 Paired contrasts, accessibility loss and geometry

| Arm | `L_access_v2` | `L_access` (V1) | Cα–Cα outliers per structure | Cα clashes per structure |
| --- | --- | --- | --- | --- |
| `control` | 0.00882 | 0.01799 | 0.39 | 1.55 |
| `control2` | 0.00882 | 0.01799 | 0.39 | 1.55 |
| `chi` | 0.00788 | 0.01794 | 0.42 | 1.57 |
| `shuffled` | 0.00879 | 0.01801 | 0.34 | 1.56 |

| Paired contrast | n | Mean Δ RMSD (Å) | 95% CI |
| --- | --- | --- | --- |
| `chi − control` | 15 | +0.00382 | [−0.00361, +0.01554] |
| `chi − shuffled` | 15 | +0.00433 | [−0.00678, +0.02103] |
| `shuffled − control` | 15 | −0.00051 | [−0.00566, +0.00364] |

No structure out of 1,500 had a peptide C–N outlier (the pre-registered geometry gate).

### 2.5 Best-of-25 structural accuracy (pending)

The research plan's central test is whether the guided pool *contains* a more accurate structure than the unguided pool,
regardless of which one a selection rule picks:

$$
\Delta\mathrm{RMSD}_{\mathrm{best}} = \min_{j=1,\dots,25}\mathrm{RMSD}_{C,j} \;-\; \min_{j=1,\dots,25}\mathrm{RMSD}_{A,j}
$$

per protein, summarised over proteins. **This has not been computed.** The condition tables record the best-of-25 only
for the baseline pool of each comparison (`rmsd_oracle`), not for the guided pool.
[followup_pools.py](scripts/followup_pools.py) computes it from the three scored pools, together with real-SASA
accessibility error for each arm, without generating new structures. Its results will be added here.

## 3. Discussion

### Effect of guidance on accessibility agreement

Guidance reduced `L_access_v2`, the V2 accessibility MSE it optimises, by 10.7% (0.00882 → 0.00788). The shuffled arm,
with the same lever and magnitude but a permuted target, reduced it by 0.3%. The correction therefore responded to the
correct residue assignments rather than acting as generic side-chain perturbation. The V1 loss, which reads Cα only,
changed little (0.01799 → 0.01794), as expected for a correction that does not move Cα. Whether accessibility computed
by conventional SASA, or measured experimentally, improved by a similar amount has not been established; the real-SASA
comparison in §2.5 addresses the former.

### Effect of guidance on structural accuracy

No statistically significant change in Cα RMSD was observed. The paired `chi − control` contrast was +0.0038 Å, in the
unfavourable direction, with an interval spanning zero; C − A was −0.0141 Å, also spanning zero, with 5 proteins better,
6 unchanged and 4 worse. Improved agreement with the accessibility model did not translate into improved Cα RMSD under
the tested configuration.

One likely contributor is the mismatch between what guidance changes and what is measured: χ rotations do not move Cα, so
any RMSD change must arise indirectly through later denoising steps. Side-chain accuracy has not been evaluated.

Reranking (B − A, −0.0264 Å) was the largest effect in the table but also spans zero. It changed the selected structure
for 6 of 15 proteins while leaving 11 within 0.01 Å.

### Statistical resolution

The pre-registration estimated, from development data, that the campaign could resolve a paired effect of about
0.0035 Å (standard error near 0.0009 Å over 15 proteins). The realised `chi − control` interval has a half-width of about
0.0096 Å, roughly five times wider, so the campaign was less sensitive than planned. Effects of the size seen in pilot 6
(about 0.003 Å) could not have been detected. Both values are below the 0.01 Å threshold at which Stage 4 treats an RMSD
change as meaningful.

### Limitations

- **Small sample.** 15 validation proteins; intervals are wide.
- **Design choices made on validation proteins.** The lever, schedule and window were chosen in pilots on 1PTF_A and
  7DU6_A, both in the validation set. Only the strength $f$ was selected on development proteins. The pre-registration's
  statement that no validation protein informed a generating parameter applies to $f$ but not to these choices.
- **Validation reused.** The validation set was also used for Stage 4's reranking weight and Stage 5's V1 metrics.
- **Synthetic target.** The reference is RSA computed from the experimental structure, not CpK/tetrazine labelling data.
- **One configuration.** A single strength ($f = 1.0$, the unselected fallback) and a single lever were evaluated.
- **Evaluation mismatch.** Guidance acts on side chains; the evaluation is Cα RMSD. Side-chain accuracy and real-SASA
  agreement have not yet been measured.

## 4. Conclusion

The guided sampler behaves as designed: it lowers its accessibility objective specifically in response to the correct
profile, while preserving the measured backbone geometry. At the tested configuration this did not produce a detectable
improvement in Cα RMSD, either in the selected structure or per structure. Under the pre-registered rule the outcome is
negative, so Test A and Test B, the only splits not yet used in Stage 6, remain reserved: the pre-registration evaluates
them only to confirm a positive validation result. Test A and Test B were inspected in Stage 3 and evaluated for
reranking in Stage 4. The best-of-25 comparison (§2.5) is outstanding.

## 5. Tabulation and the Stage 4 baseline

All condition tables are built by [build_condition_tables.py](scripts/build_condition_tables.py), so A–E differ only in
pool and selection rule. Ranks are competition ranks (tied scores share a rank), winners are all candidates within
10⁻⁹ of the best score, and a protein's outcome is the mean RMSD over its tied winners. Each pool is scored separately by
[score_pools.py](scripts/score_pools.py), which runs the unmodified Stage 3 scorer. The accessibility input to reranking
is the scorer's `ac_error` column, not `ac_rel_mae_1.4`; `rmsd_ca` is used for evaluation only.

Stage 4's reranking weight (0.1) is a selection weight applied to B and D. Stage 6's guidance strength ($f$, and the
resulting displacement in Å) applies during generation to C, D and E. The two are unrelated.

The committed tables in [results/](results/) re-tabulate Stage 4's 85-protein A/B baseline with the shared code. Before
building C–E, [submit_condition_tables.pbs](jobs/submit_condition_tables.pbs) reproduced them exactly (2,125 candidate
rows, 85 selections and the comparison summary). They serve as a consistency check and wider baseline, not as the control
for guided runs. The Stage 4 results themselves are documented in [Stage 4](../stage4/README.md); the baseline figure is
[stage6_baseline.png](results/B_normal_reranked/plots/stage6_baseline.png).

---

## Appendix: sensitivity of the Stage 4 reranking weight

*Exploratory, on already-used splits, and separate from the pre-registered Stage 6 conclusions. Nothing here changes the
frozen rule ([frozen_rule.json](../stage4/results/frozen_rule.json)); Test A and Test B were not read.*

**Motivation.** Stage 4 froze the reranking weight at λ = 0.1 by a one-standard-error rule on 15 validation proteins. Its
development curve suggested much larger gains at larger λ, so the question was whether the freeze was too conservative.

**Findings.** Mean (and median) change in selected RMSD relative to confidence-only selection, Å:

| λ | Development (30 proteins) | Validation, Stage 6 pools (15 proteins) |
| --- | --- | --- |
| 0.1 | +0.033 [−0.033, +0.136]; median +0.000 | — |
| 1.0 | −0.283 [−0.688, +0.012]; median −0.013 | −0.036 [−0.069, −0.008]; median −0.003 |
| 2.0 | −0.593 [−1.364, −0.031]; median −0.017 | −0.038 [−0.073, −0.008]; median −0.003 |
| 4.0 | −0.591 [−1.362, −0.029]; median −0.019 | +0.040 [−0.070, +0.223]; median −0.024 |
| 8.0 | — | +0.042 [−0.069, +0.226]; median −0.026 |

As λ grows, accessibility increasingly dominates the combined score, although confidence still contributes at any finite
λ. On development, the mean at λ = 2 equalled that of accessibility-only ranking (−0.593 Å), about 82% of the mean
oracle gain (−0.725 Å), while shuffled accessibility gave +0.053 Å. On validation pools generated after the rule was
frozen, the pattern was not replicated: at λ = 4–8 the mean was positive, recovering −20.9% of the available oracle
gain.

**Sensitivity to individual proteins.** Each split's mean is dominated by one protein, in opposite directions: 2H36_A on
development (−9.62 Å; without it the λ = 2 mean halves to −0.282 Å) and 3T6P_A on validation (+1.228 Å, which makes the
mean positive). The effect appears as occasional rescue of a badly wrong selection rather than a consistent shift, so
the development improvement is sensitive to influential proteins and was not consistently replicated. Medians are stable
near −0.02 Å on both splits, but the validation intervals touch zero.

**Decision.** λ = 0.1 is retained, and Test A is not used to evaluate a revised weight. The validation means at λ = 1–2 (−0.036 Å, with
intervals excluding zero) are exploratory: they were found by examining several λ values on a split already used twice,
they do not follow the development curve, and 0.036 Å is within the range this design cannot distinguish from noise.
