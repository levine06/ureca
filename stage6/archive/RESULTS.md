# Stage 6 results: accessibility-guided OpenFold3 diffusion

**Summary.** Stage 6 ran two guided-diffusion campaigns on the 15 validation proteins, each of 1,500 structures in the
same A–E design.

- **χ lever (pre-registered).** Guidance reduced the V2 accessibility loss by 10.7% (shuffled guidance: 0.3%), and
  accessibility error computed by conventional SASA fell 5–7% in all 15 proteins. Cα RMSD did not improve in any
  comparison, including the best-of-25 test (−0.0006 Å, 13 of 15 unchanged). The correction rotated χ₁ by about 1° on
  average and moved the backbone 0.056 Å, the same as shuffled guidance, so this campaign could not have detected a
  backbone effect.
- **φ/ψ lever (not pre-registered, same decision rule).** With the dose calibrated per protein to about 0.3 Å of backbone
  displacement, best-of-25 was +0.023 Å [−0.013, +0.057], worse on 10 of 15 proteins. Across all proteins, shuffled
  guidance cost as much accuracy as V2-aimed guidance. In a post-hoc split, V2-aimed guidance was worse than shuffled on
  the 10 well-predicted proteins and neutral on the 5 with baseline error ≥ 1 Å.
- **Why the effect is small.** About 4–9% of the accessibility gain applied during guidance reaches the final structure
  (§2.14), and V2's gradient agrees with the true accessibility gradient at cosine 0.44 (§2.9.4).

No peptide C–N outliers occurred in either campaign. Under the pre-registered decision rule both outcomes are negative.
Validation has now been used by both campaigns; Test A and Test B have not been evaluated under Stage 6 guidance.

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

This section describes the pre-registered χ campaign (§2.1–§2.8). The φ/ψ campaign reuses the same proteins, seeds,
arms, conditions and tables with a different lever and a per-protein strength; its differences are in §2.10–§2.11.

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

### 2.5 Real-SASA accessibility agreement

Guidance optimises V2's own output, so a drop in `L_access_v2` is close to circular. The scored pools also carry
accessibility error computed by conventional SASA (Stage 3's scorer, 1.4 Å probe), against the experimental structure's
own values. Paired per structure on (protein, seed, sample), averaged per protein, bootstrapped over the 15 proteins:

| Metric | Arm means (control / chi / shuffled) | `chi − control` | 95% CI | Proteins better |
| --- | --- | --- | --- | --- |
| Relative SASA MAE | 0.04572 / 0.04275 / 0.04612 | **−0.00296 (−6.5%)** | [−0.00374, −0.00224] | 15 / 15 |
| Side-chain relative SASA MAE | 0.05751 / 0.05349 / 0.05800 | **−0.00402 (−7.0%)** | [−0.00509, −0.00304] | 15 / 15 |
| `ac_error` (Stage 4's reranking input) | 0.03586 / 0.03402 / 0.03626 | **−0.00184 (−5.1%)** | [−0.00233, −0.00140] | 15 / 15 |

The improvement is not an artefact of V2: it holds under an independent SASA calculation, in every one of the 15
proteins, with intervals well clear of zero. The shuffled arm moved the other way (+0.9%, and for `ac_error` its
interval [+0.00010, +0.00071] excludes zero), so permuting the reference makes accessibility agreement slightly *worse*
rather than leaving it unchanged. The effect is therefore specific to correct residue assignments, not to side-chain
motion as such.

### 2.6 Best-of-25 structural accuracy

The research plan's central test is whether the guided pool *contains* a more accurate structure than the unguided pool,
regardless of which one a selection rule picks:

$$
\Delta\mathrm{RMSD}_{\mathrm{best}} = \min_{j=1,\dots,25}\mathrm{RMSD}_{C,j} \;-\; \min_{j=1,\dots,25}\mathrm{RMSD}_{A,j}
$$

This is an oracle comparison: it uses the experimental structure to pick, so it measures what the pool contains, not
what any selection rule would find. Per protein, over the 15 validation proteins:

| Metric | Mean best (control / chi) | `chi − control` | 95% CI | Counts |
| --- | --- | --- | --- | --- |
| Cα RMSD (Å), lower better | 1.3730 / 1.3724 | −0.00060 | [−0.00461, +0.00402] | 1 better / 13 unchanged / 1 worse |
| lDDT-Cα, higher better | 0.94699 / 0.94720 | +0.00022 | [+0.0000025, +0.00044] | 10 better / 4 worse |
| TM-score, higher better | 0.94488 / 0.94520 | +0.00032 | [−0.00003, +0.00089] | 7 better / 8 worse |

**The best-of-25 test is negative.** The Cα RMSD interval spans zero and 13 of 15 proteins are unchanged within the
0.01 Å tolerance: the guided pool does not contain a structure the unguided pool lacks. The lDDT interval nominally
excludes zero, but the effect is +0.0002 lDDT units — 0.02% of a mean of 0.947, far below any threshold of structural
relevance — and it is one of 18 contrasts reported here with no multiplicity correction, so it is not treated as a
finding. TM-score spans zero and splits 7/8.

This resolves the question the condition tables could not answer. Guidance is not producing better candidates that the
selection rule fails to find; the candidates themselves are not better.

### 2.7 How far the lever actually moved the side chains

Cα RMSD cannot see what the χ lever does, and `L_access_v2` is the quantity guidance descends by construction, so
neither establishes how large the applied correction was. [chi_displacement.py](scripts/chi_displacement.py) measures
it directly, in degrees, using the same χ conventions the lever itself used (`torsion_lever.py`: depth from the PDB
atom name, rotatable counts capped per residue type). χ angles are frame-invariant, so no superposition is involved.

| Displacement vs `control` | `chi` | `shuffled` |
| --- | --- | --- |
| Mean \|Δχ₁\| | **1.16°** | 1.09° |
| Median \|Δχ₁\| | 0.32° | 0.35° |
| 90th percentile \|Δχ₁\| | 2.08° | 2.03° |
| Maximum \|Δχ₁\| | 45.3° | 39.3° |
| Fraction of χ₁ moved > 10° | **0.80%** | 0.76% |
| Fraction of χ₁ moved > 30° | 0.35% | 0.26% |
| Side-chain heavy-atom RMSD (after N/CA/C superposition) | 0.288 Å | 0.272 Å |
| Backbone RMSD | 0.056 Å | 0.056 Å |

**The applied correction was approximately one degree.** Over 99% of χ₁ angles moved less than 10°, against rotamer
wells separated by roughly 120°. The `shuffled` arm is statistically indistinguishable from `chi` on every displacement
measure, so the *magnitude* of motion carries no information about the reference; only its direction does. The backbone
and Cartesian side-chain figures are likewise identical between the two arms, which identifies them as the sampler's
non-specific response to perturbation rather than an effect of the lever — χ rotations cannot move Cα at all.

### 2.8 Did the side chains move towards the experimental rotamers?

| Metric | `control` | `chi` | `chi − control` | 95% CI |
| --- | --- | --- | --- | --- |
| Mean χ₁ error (deg) | 30.716 | 30.558 | **−0.158** | [−0.284, −0.061] |
| Mean χ₁–χ₄ error (deg) | 40.409 | 40.296 | −0.113 | [−0.210, −0.019] |
| χ₁ rotamer recovery (±40°) | 0.7792 | 0.7797 | +0.0006 | [−0.0006, +0.0018] |
| Side-chain RMSD to experimental (Å) | 2.747 | 2.728 | −0.019 | [−0.033, −0.0009] |

The direction is correct and specific — `shuffled − control` is **+0.112°** [+0.031, +0.196], significantly *worse* — but
the magnitude is 0.5% of a 30.7° baseline error, and rotamer recovery is unchanged.

The decisive breakdown is by how far each angle was rotated. Restricting to the χ₁ angles guidance actually moved:

| \|Δχ₁\| threshold | Angles (% of 62,650) | `chi`: mean change in error | 95% CI | Moved closer | `shuffled`: mean | 95% CI | Moved closer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| > 0° | 62,650 (100%) | −0.16° | [−0.28, −0.06] | 50.8% | +0.11° | [+0.03, +0.20] | 48.0% |
| > 10° | 431 (0.69%) | −14.57° | [−23.51, −5.90] | 58.2% | +8.14° | [−2.03, +19.31] | 38.3% |
| **> 30°** | **201 (0.32%)** | **−27.24°** | **[−44.00, −10.51]** | **68.7%** | +1.00° | [−28.62, +30.65] | 49.0% |
| > 90° | 154 (0.25%) | −29.54° | [−52.79, −5.95] | 68.8% | +0.98° | [−30.66, +32.09] | 48.9% |

**Where the lever fires, it is right.** A χ₁ angle rotated past 30° ends on average 27° closer to its experimental
value, and does so 69% of the time. The same analysis on `shuffled` gives +1.0° and 49.0% — indistinguishable from a
coin flip, which is what an uninformative reference should produce. This also rules out regression to the mean as an
explanation: if large moves improved simply because they start from large errors, `shuffled`'s large moves would improve
too, and they do not.

**It fires on 0.32% of angles.** That is the whole result. The guidance direction is accurate and specific; the dose is
far too sparse for it to matter. The negative outcome in §2.2–§2.6 is therefore dose-limited, not
direction-limited — a distinction the condition tables, `L_access_v2` and Cα RMSD could not have made.

### 2.9 Is the objective coupled to accuracy, and does its gradient point the right way?

Sections 2.2–2.8 show that χ guidance improved accessibility without improving Cα RMSD. Before changing the lever, four
analyses on existing structures asked whether a backbone-moving lever could help in principle: whether accessibility
error ranks a protein's own candidates by accuracy (§2.9.1), whether the backbone alone carries accessibility signal
(§2.9.2), whether a step down the true objective's gradient improves a finished structure (§2.9.3), and whether V2's
gradient points the same way (§2.9.4). None of them generates new structures.

#### 2.9.1 Is accessibility coupled to backbone accuracy within a protein's candidates?

A correction can only help if the quantity it descends is coupled to the quantity being judged.
[sensitivity_observational.py](scripts/sensitivity_observational.py) measures that coupling over the errors
OpenFold3 actually makes, within each protein's own 25 candidates — the comparison a selection rule or a guidance
signal has to win.

**All statistics here are within-protein.** Absolute Cα RMSD cannot be averaged across these proteins: the available
gain (pool mean − best of 25) spans 0.018 Å to 4.445 Å, a factor of 244, because `3T6P_A` is a failed fold (12.4 Å mean
pool RMSD) and alone carries 72% of the total; the top three carry 84%. Any mean of absolute gains is a statement about
`3T6P_A`. The same failure mode governed the λ replication check in the appendix (`3T6P_A`, +1.228) and the development
λ curve (`2H36_A`, −9.62).

| Arm | Spearman(`ac_rel_mae_1.4`, `rmsd_ca`) | 95% CI | Proteins positive |
| --- | --- | --- | --- |
| `control` | +0.193 | [−0.005, +0.382] | 11 / 15 |
| `chi` | +0.178 | [−0.033, +0.373] | 11 / 15 |
| `shuffled` | +0.219 | [+0.028, +0.409] | 10 / 15 |

Rank correlation is scale-free by construction, which is why it is stable across arms while absolute-gain statistics
are not. Selection quality is reported the same way: where the accessibility-chosen candidate sits among its own 25 by
true RMSD (50 = no better than random, 0 = always the best), and what share of its own protein's available gain the
pick captures.

| Arm | Metric | Percentile of pick | 95% CI | Share of own gain | 95% CI |
| --- | --- | --- | --- | --- | --- |
| `control` | `ac_rel_mae_1.4` | 36.7 | [21.1, 54.2] | 0.189 | [−0.169, +0.497] |
| `control` | `ac_sc_rel_mae_1.4` | **35.3** | **[21.7, 48.9]** | **0.314** | **[+0.111, +0.520]** |
| `control` | `ac_error` | 41.9 | [27.5, 57.2] | 0.138 | [−0.153, +0.389] |
| `chi` | `ac_sc_rel_mae_1.4` | 38.9 | [24.7, 53.1] | 0.245 | [+0.037, +0.462] |
| `shuffled` | `ac_sc_rel_mae_1.4` | 32.8 | [18.9, 47.2] | 0.339 | [+0.121, +0.555] |

**Accessibility is not uninformative about backbone accuracy, but the effect is modest.** The side-chain relative SASA
metric is the one clearly separated from chance: it picks at the 35th percentile and captures about 31% of a protein's
own available gain, with intervals excluding 50 and 0 respectively. `ac_rel_mae_1.4` and `ac_error` point the same way
with intervals that include chance. The three arms differ only in how their candidates were generated — accessibility
is scored against the true reference in all of them — so the spread across arms (29.7 to 46.4) indicates the noise on
these estimates at n = 15.

**The headroom is the more important number.** Excluding `3T6P_A`, across the remaining 14 proteins:

| | |
| --- | --- |
| Mean pool Cα RMSD | 1.0201 Å |
| Mean best of 25 | 0.8996 Å |
| **Total available gain, any selector** | **0.1205 Å** (median 0.0890 Å) |

For a well-predicted protein the entire oracle gain is about a tenth of an Ångström. No selection rule — accessibility,
confidence, or an oracle with the answer key — can do better than that, because the pool does not contain anything
better. This is the simplest explanation of §2.2 through §2.6 taken together: reranking (B − A, −0.0264 Å), guided
selection (C − A, −0.0141 Å) and the best-of-25 contrast (−0.0006 Å) are all small because the quantity they compete
for is itself small. The one protein with real headroom is the one the predictor failed on entirely.

That shifts where effort is worth spending. Selection is close to exhausted on this kind of target; the pool is what
would have to change, which is what guidance was meant to do and did not (§2.7–§2.8).

Two limits on the coupling reading. It measures *ranking*, which is necessary for guidance but not sufficient:
guidance needs the local gradient to point uphill at every step, while ranking needs only the endpoint ordering to be
right on average. And candidates differ in backbone and side chains simultaneously, so this cannot attribute the
coupling to the backbone alone — [backbone_sensitivity.py](scripts/backbone_sensitivity.py) isolates that by
perturbing φ/ψ on the experimental structures, which carries side chains rigidly and leaves every χ unchanged.

#### 2.9.2 Does the backbone alone carry the signal?

The ranking result above cannot separate backbone from side chains, because candidates differ in both.
[backbone_sensitivity.py](scripts/backbone_sensitivity.py) isolates the backbone: each experimental structure's φ/ψ
torsions are perturbed by a controlled amount and real SASA is recomputed. Rotating φ/ψ carries each side chain
rigidly, so every χ angle and every bond length and angle is preserved exactly — the only thing that changes is where
the backbone puts the side chains. 15 proteins × 5 replicates × 7 magnitudes = 525 perturbations.

| Target Cα RMSD (Å) | Achieved | RMS φ/ψ angle | Relative SASA MAE | Side-chain MAE |
| --- | --- | --- | --- | --- |
| 0.25 | 0.250 | 0.14° | 0.00642 | 0.00794 |
| 0.50 | 0.500 | 0.27° | 0.01238 | 0.01534 |
| 1.00 | 0.999 | 0.54° | 0.02553 | 0.03135 |
| 1.50 | 1.500 | 0.81° | 0.03975 | 0.04812 |
| 2.00 | 1.996 | 1.08° | 0.05297 | 0.06347 |
| 3.00 | 2.998 | 1.63° | 0.07548 | 0.08950 |
| 4.00 | 3.996 | 2.17° | 0.09337 | 0.11054 |

$$
\frac{\partial(\text{relative SASA MAE})}{\partial(\text{C}\alpha\ \text{RMSD})} = +0.0246\ \text{Å}^{-1}
\quad [+0.0211, +0.0283]
$$

**The backbone carries accessibility signal, and the curve is steep, monotonic and tight.** Moving the backbone 1 Å —
which takes only 0.54° RMS of φ/ψ rotation, the lever arm doing the work — changes relative SASA MAE by 0.0246, over
half the total error a real candidate shows. The response is slightly sublinear (4 Å gives 0.0934 rather than the
0.0982 a straight line through 1 Å would predict), consistent with saturation as buried residues become exposed. A
backbone-moving lever therefore has a real gradient to follow; the earlier φ/ψ failures are not explained by an
absence of signal.

**Realistic anchor.** Real candidates sit at 1.782 Å mean Cα RMSD with 0.04572 relative SASA error, while this curve
predicts 0.02571 at the same RMSD — a ratio of 1.78. Two contributions are confounded in that excess: a real candidate
also has wrong χ angles, which this perturbation holds correct by construction, and real backbone errors may be more
accessibility-disruptive than uniform φ/ψ noise of the same magnitude. Read as a rough decomposition, roughly half of
a candidate's accessibility error is attributable to backbone displacement and the remainder to side chains and
everything else. It is only indicative: mean absolute errors do not add.

**The scale that matters for guidance.** Improving Cα RMSD by 0.1 Å corresponds to a relative SASA change of
0.1 × 0.0246 ≈ 0.0025. The within-protein standard deviation of `ac_rel_mae_1.4` across a protein's own candidates is
0.00212. The signal at the scale worth chasing is therefore about one standard deviation of the candidate-to-candidate
spread — detectable, but not comfortably so, and that is before the forward model's own error is included. V2's
held-out per-residue MAE is 0.049; averaged over a few hundred residues this would fall to the same order as the
signal if its errors were independent, which they are not. Guidance at this target is operating close to its
resolution limit, which is a quantitative reason to expect small effects even from a well-aimed lever.

**Caveat on realism.** Uniform φ/ψ noise perturbs helices and sheets as readily as loops, whereas a predictor's errors
concentrate in loops and in the relative placement of well-formed secondary structure. The slope above is therefore a
statement about generic backbone displacement, not specifically about the errors OpenFold3 makes.

One artefact is recorded so it is not rediscovered as a finding. Picking by `ac_error` on the `chi` pool gives
1.7865 Å, no better than random, while `ac_rel_mae_1.4` on the same structures gives −0.195 Å. This is not a property
of the guided pool: `ac_error`'s rank correlation with RMSD is +0.171 there against +0.194 on `control`, its
within-protein spread falls only 7.3%, and its rank agreement with `ac_rel_mae_1.4` is unchanged (0.846 vs 0.851). The
argmin of a metric is a single extreme order statistic, and when one protein holds 72% of the available gain a single
mispick there moves the average by more than every other protein combined. Rank-based measures are the reliable
summary; absolute-gain argmin statistics are not.

#### 2.9.3 Does descending the true objective move a structure the right way?

The coupling results above establish that accessibility error and backbone accuracy are related. They do not establish
that the *gradient* points anywhere useful, which is what guidance requires.
[gradient_probe.py](scripts/gradient_probe.py) tests that directly, on finished structures with no sampler involved:
take a candidate, compute the φ/ψ gradient of the true accessibility objective by central finite differences, step
downhill, and measure Cα RMSD to the experimental structure. A random φ/ψ direction of identical magnitude is the
control, because any displacement changes RMSD and the change is not symmetric near an optimum.

The test is deliberately easier than guidance: the structure is final, the gradient is exact, and nothing competes
with the step. Passing is necessary, not sufficient. 15 proteins × 3 candidates × 6 step sizes × 2 directions.

| Step (Å) | Oracle Δ RMSD | Random Δ RMSD | Oracle − random | 95% CI | Proteins better |
| --- | --- | --- | --- | --- | --- |
| 0.05 | −0.0047 | +0.0013 | **−0.0060** | [−0.0108, −0.0013] | 12 / 15 |
| 0.10 | −0.0066 | +0.0054 | **−0.0121** | [−0.0218, −0.0026] | 11 / 15 |
| 0.25 | +0.0037 | +0.0338 | **−0.0301** | [−0.0545, −0.0066] | 10 / 15 |
| 0.50 | +0.0657 | +0.1248 | **−0.0591** | [−0.1069, −0.0142] | 10 / 15 |
| 1.00 | +0.2974 | +0.4081 | **−0.1107** | [−0.2001, −0.0279] | 10 / 15 |
| 2.00 | +0.9625 | +1.1462 | **−0.1838** | [−0.3292, −0.0479] | 10 / 15 |

**The objective points the right way.** Every interval excludes zero. As a sanity check on the gradient and the step
scaling, all 45 candidates reduced their own objective under the oracle step (−3.3 × 10⁻⁴) while the random step
raised it (+8.3 × 10⁻⁵), so this measures the objective rather than an arithmetic error.

The effect splits sharply by how good the starting structure is:

| Group | Step 0.05 | 0.10 | 0.25 | 0.50 | 1.00 | 2.00 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline ≥ 1.0 Å (5 proteins) | −0.0134 | −0.0261 | −0.0589 | **−0.0952** | −0.0945 | +0.1569 |
| | 5/5 | 5/5 | 5/5 | **5/5** | 3/5 | 1/5 |
| Baseline < 1.0 Å (10 proteins) | −0.0004 | +0.0031 | +0.0349 | — | — | — |
| | 4/10 | 4/10 | 1/10 | | | |

For proteins with real error the step improves them unanimously up to **0.50 Å, where a single gradient step gains
0.095 Å** [−0.160, −0.030]; beyond that it overshoots, flattening at 1 Å and reversing at 2 Å. For already-accurate
proteins the same step does nothing small and does harm large (+0.0349 Å at 0.25 Å, 1/10 better, interval excluding
zero).

Three consequences for any future campaign.

**The step size was wrong by an order of magnitude.** The optimum for structures with room to improve is ~0.5 Å of
backbone motion per application. The χ campaign moved the backbone 0.056 Å in total, and non-specifically — `shuffled`
moved it the same 0.056 Å (§2.7).

**Guidance should be gated, not uniform.** Applying one strength everywhere buys ~0.095 Å on proteins with error and
costs ~0.035 Å on proteins without, so a uniform campaign partly cancels itself. The accessibility residual is a gate
available at inference without knowing the answer: guide where the structure disagrees with the measurement, stand
down where it already agrees. This is the behaviour the research plan's Stage 8 anticipates under "baseline
accessibility violation".

**A campaign should be powered on proteins with baseline error.** The effect lives entirely in the ≥ 1 Å group, which
is 5 of these 15. Testing it properly means selecting such proteins from the spare screened set rather than reusing
this validation split.

#### 2.9.4 Does V2 preserve the direction?

Everything above uses true accessibility, with no forward model in the way. Guidance cannot: it has to use V2. The
same probe was therefore re-run with a third arm whose direction is V2's analytic gradient, built from exactly the
inputs [guide_diffusion.py](scripts/guide_diffusion.py) builds (same side-chain centroid map, same GLY fallback, same
clipped reference over resolved residues) and projected onto the same rotation axes, so it is the quantity a campaign
would really descend. Results in [results/gradient_probe_v2/](results/gradient_probe_v2).

The direct measurement is the cosine between V2's descent direction and the oracle's, in the torsion space the lever
moves. It needs no step size and no RMSD outcome.

| Protein | Baseline (Å) | cos | | Protein | Baseline (Å) | cos |
| --- | --- | --- | --- | --- | --- | --- |
| 3T6P_A | 14.70 | +0.730 | | 3DLT_A | 0.80 | +0.465 |
| 6YZE_A | 0.90 | +0.710 | | 5JJO_A | 2.83 | +0.446 |
| 6SRL_A | 0.84 | +0.641 | | 1JN3_A | 1.28 | +0.441 |
| 7DU6_A | 0.34 | +0.641 | | 8PAZ_A | 0.70 | +0.399 |
| 5BOI_A | 1.55 | +0.617 | | 6F4C_A | 0.42 | +0.256 |
| 1PTF_A | 0.60 | +0.598 | | 4DXZ_A | 0.55 | +0.209 |
| 2NVH_A | 0.97 | +0.515 | | 7EHF_A | 1.61 | +0.126 |
| | | | | 2A4V_A | 0.65 | **−0.187** |

**Mean +0.4405, 95% CI [+0.312, +0.556], 14 of 15 positive.** Chance agreement in a space of this dimension (median
434 torsions) is 0 ± 0.048, so the mean is roughly nine standard deviations from chance. V2 is genuinely tracking the
true gradient while keeping under half of it.

The outcome arm then does something the cosine predicts in advance. If the benefit of a step is first-order in the
component along the true descent direction, a direction with cosine *c* should retain a fraction *c* of the oracle's
margin over random. It retains 0.44, at every step:

| Step (Å) | Oracle − random | V2 − random | Ratio |
| --- | --- | --- | --- |
| 0.05 | −0.0074 | −0.0034 | 0.46 |
| 0.10 | −0.0148 | −0.0068 | 0.46 |
| 0.25 | −0.0369 | −0.0163 | 0.44 |
| 0.50 | −0.0719 | −0.0310 | 0.43 |
| 1.00 | −0.1295 | −0.0545 | 0.42 |
| 2.00 | −0.2009 | −0.0862 | 0.43 |

A measured cosine of 0.4405 and a measured benefit ratio of 0.44, agreeing across a 40-fold range of step size, is a
strong joint check: two independent quantities, computed from different parts of the data, landing where the
first-order argument says they should.

**The V2 arm is not individually significant.** Every interval above spans zero (0.05 Å: [−0.0086, +0.0014]; on the
five high-error proteins at the 0.50 Å optimum: −0.0893, [−0.1884, +0.0211], 3/5 better). This is a power statement,
not a negative result: the point estimates are negative at every step, ordered correctly, and consistent with the
cosine. Keeping 44% of an oracle effect that is itself ~0.095 Å leaves ~0.042 Å to detect, and 15 proteins — only 5
of them with room to improve — cannot resolve that.

**V2's reliability does not track baseline accuracy.** The worst structure in the set has the *best* agreement
(3T6P_A, 14.70 Å, +0.730) while a well-predicted one has among the best (7DU6_A, 0.34 Å, +0.641) and a high-error one
is nearly orthogonal (7EHF_A, 1.61 Å, +0.126). The one negative protein, 2A4V_A (−0.187), is unremarkable at 0.65 Å.
Whatever determines V2's fidelity is not the quantity the gating rule above keys on, so the two criteria are
independent and a campaign cannot use baseline error as a proxy for "V2 works here".

The honest verdict is neither "go" nor "stop". The mechanism is intact — the objective points the right way (oracle
arm) and the forward model points roughly the same way (cosine +0.44) — but a V2-driven campaign at this scale is
underpowered by construction. Two routes follow, and they are not exclusive: raise the number of proteins with real
baseline error until ~0.04 Å is resolvable, or raise the cosine by improving the forward model. The cosine is now a
cheap, direct figure of merit for Stage 5 work: any V2 revision can be scored by it on these 45 candidates in minutes,
without running a campaign at all.

**Note on the random arm's seed.**

The first probe run seeded the random direction with Python's `hash()`, which is salted per process, so its random arm
was not reproducible across runs. Seeding is now deterministic. Re-running reproduced the oracle arm **exactly** (all
six steps identical to four decimals) while drawing a fresh random arm, and every conclusion held — a free robustness
check that the result does not depend on the particular random directions drawn.

### 2.10 Calibrating the φ/ψ lever: how strength converts to displacement

The probe says a V2-driven step should move a structure ~0.3 Å, and must not exceed ~1.0 Å. Neither number is a
parameter: displacement is what emerges from strength, schedule, lever and protein. The χ campaign's 0.056 Å gives
no guide, because χ rotates 1–8 atoms while φ/ψ swings the whole downstream chain. So the conversion was
measured, on seven validation proteins, by generating guided structures and pairing them against the existing
control pool from the χ campaign: `displacement = Cα RMSD(guided sample i, control sample i)`. That contrast
uses no experimental structure, so the calibration leaks no accuracy information into the campaign it configures.

Scripts: [pilot_displacement.py](scripts/pilot_displacement.py), [submit_pilot_displacement.pbs](jobs/submit_pilot_displacement.pbs).
Results: [results/pilot_displacement/](results/pilot_displacement).

| Protein | n_res | Baseline (Å) | loss0 | 0.1 | 0.25 | 0.5 | 1.0 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1PTF_A | 88 | 0.60 | 0.0040 | 0.016 | 0.041 | 0.084 | 0.213 | 9.39 |
| 2NVH_A | 153 | 0.97 | 0.0076 | 0.037 | 0.083 | 0.177 | 0.466 | 10.68 |
| 6F4C_A | 363 | 0.42 | 0.0015 | 0.034 | 0.085 | 0.179 | 0.461 | 11.43 |
| 5BOI_A | 246 | 1.55 | 0.0088 | 0.106 | 0.266 | 0.564 | 1.469 | 13.85 |
| 7EHF_A | 217 | 1.61 | 0.0109 | — | 0.112 | 0.241 | — | — |
| 5JJO_A | 273 | 2.83 | 0.0162 | — | 0.169 | 0.340 | — | — |
| 3T6P_A | 345 | 14.70 | 0.0270 | — | 1.397 | 3.017 | — | — |

**There is an instability between fraction 1.0 and 2.0.** Scaling is linear to within a few percent up to 0.5 and
runs ~30% superlinear at 1.0; at 2.0 every protein is destroyed (2.9–16.5 Å). The mechanism is visible in the
schedule itself: `relative` sets each step to `fraction × (the sampler's own motion that step)`, so below 1.0
guidance perturbs a trajectory the prior keeps repairing, while above 1.0 guidance outruns the prior and ~60
applications compound into a runaway. **The campaign must stay below 1.0**, and the cliff's exact location is
unmapped.

**One global strength cannot serve a campaign.** Fitting `displacement = k × fraction` through the origin on the
arms at or below 0.5:

| Protein | k | fraction for 0.3 Å |
| --- | --- | --- |
| 1PTF_A | 0.167 | 1.795 (past the cliff) |
| 2NVH_A | 0.350 | 0.857 |
| 6F4C_A | 0.353 | 0.849 |
| 7EHF_A | 0.474 | 0.632 |
| 5JJO_A | 0.679 | 0.442 |
| 5BOI_A | 1.113 | 0.270 |
| 3T6P_A | 5.944 | 0.050 |

k spans **35.6×**. At a single fraction of 0.25, displacement would run from 0.04 Å to 1.40 Å — some proteins
untouched, others already past the ceiling. Since k is stable per protein and the relation is linear below the
cliff, the fix is one calibration arm per protein at a low fraction, then `fraction = 0.3 / k`: about 60 extra
predictions on a 30-protein campaign, under 3% overhead.

Only the near-perfect proteins need strengths approaching the cliff, and those are exactly the ones the probe says
to leave alone (§2.9), so the constraint binds nowhere that matters. Every protein with baseline error ≥ 1 Å
calibrates to 0.05–0.65.

**What drives k is not settled.** Spearman of k against baseline accuracy and against accessibility loss is +0.786
for both (identical, because the two have the same rank order across these seven); against chain length, +0.607.
Error ranks ahead of length, but with n = 7 the standard error on a rank correlation is roughly 0.41, so the gap is
well inside noise and this data cannot separate the two — nor separate baseline accuracy from accessibility loss.
The campaign does not depend on resolving it: per-protein calibration is robust to whichever drives it.

If error is the driver, guidance self-gates — proteins that disagree with the measurement get a large gradient and
move far, proteins that already agree barely move — which is the residual gate §2.9 recommends, arriving for free
from the geometry rather than as an added rule. That would be a convenient result, which is reason to hold it
loosely until a campaign's worth of proteins tests it.

**3T6P_A should be reported separately, not pooled.** At 14.70 Å probe baseline and k = 5.9 it is an outlier on every
axis, and it is the same protein that holds 72% of all available oracle gain in the χ control pool (§2.9.1). Pooling it
lets one failed fold drive the headline number.

### 2.11 The φ/ψ regeneration: design

[submit_campaign_torsion.pbs](jobs/submit_campaign_torsion.pbs) re-runs the A-E design with the lever changed and
nothing else. Same conditions, same selection rules, same shuffled control, same best-of-25 endpoint, so the result
is directly comparable to the χ campaign's null.

**Split: validation, not development.** V2 is fitted on the 30 development proteins
([fit_accessibility_v2.py](../stage5/fit_accessibility_v2.py) trains its loss over `dev`), so a V2-guided campaign
scored there would be measuring the forward model on its own training data. The 15 validation proteins are never
optimised against in that fit. This reverses an earlier intention to use development on the grounds that it was the
"method development" split: the contamination argument outranks the split's nominal purpose. Validation now carries
two campaigns, so it is spent twice over and the final performance claim must come from Test A/B, not from here.

**Strength: per protein**, `fraction = 0.30 / k` from §2.10, capped at 0.80 to stay below the instability. Three of
the seven calibrated proteins hit the cap (1PTF_A, 2NVH_A, 6F4C_A, baselines 0.60/0.97/0.42 Å) and so receive less
than the target dose; every protein with baseline error ≥ 1 Å calibrates below the cap and gets the full dose. The
cap therefore binds only where §2.9 says guidance cannot help anyway. The job fails loudly when a protein has no
calibration row rather than falling back to a default, since a silent default would reintroduce the single-global-
strength error the calibration exists to remove.

**All four arms are regenerated**, including the unguided control and the duplicate `control2` that measures
run-to-run nondeterminism. Reusing the χ campaign's control pool would have been defensible and saved 375
predictions, but it would have left every contrast depending on structures produced in a different run, months
earlier, on different nodes; regenerating keeps the whole A-E comparison internal to one campaign. The
nondeterminism floor has to be measured inside this campaign for the same reason. Cost: 1500 predictions.

### 2.12 The φ/ψ regeneration: result

Everything below comes from one campaign of 1500 predictions (15 validation proteins x 5 seeds x 5 samples x 4
arms), scored by Stage 3's scorer and tabulated by the same `build_condition_tables.py` that produced the committed
A/B tables. Step 1 of [submit_condition_tables.pbs](jobs/submit_condition_tables.pbs) rebuilt those committed tables
from the Stage 3 scores and matched them cell for cell (2125 rows identical), so the C-E numbers here are on the
same footing as A/B and not the product of a parallel code path.

**The instrument works this time.** The χ campaign's null was uninterpretable because its lever moved the backbone
0.056 Å and its shuffled control moved it the same 0.056 Å: neither arm could register the quantity under test. The
three checks that failed there all pass here.

| check | χ campaign | φ/ψ campaign |
|---|---|---|
| guided backbone displacement | 0.056 Å | 0.152–0.338 Å, per protein |
| calibration transferred from pilot to full run | not calibrated | every uncapped protein within 0.23–0.34 Å of the 0.30 Å target |
| shuffled arm displaced equally | yes (both negligible) | yes, median ratio 1.008 |
| run-to-run nondeterminism floor | assumed | measured: 8.8e-14 Å, i.e. exactly zero |

The calibration is the load-bearing one. `k` was fitted on a single seed per protein and spans 35.6× across the set;
the campaign ran five seeds, and the delivered displacement still landed on target across a 4× range of sequence
length. The nondeterminism result is worth stating plainly: `control` and `control2` were generated with identical
settings and seed, in separate processes within the same job, and agree to within 10⁻¹³ Å over all 375 pairs. The
sampler is reproducible to floating-point precision on one node, so there is no noise floor for any contrast to clear.

**Condition tables, 15 validation proteins.** Positive = higher RMSD = worse.

| contrast | isolates | median | mean | better/unchanged/worse |
|---|---|---|---|---|
| B : A | the rule, on the control pool | +0.000 | −0.026 | 3/11/1 |
| D : C | the rule, on the guided pool | +0.000 | −0.017 | 5/9/1 |
| C : A | the pool, guided vs control | +0.054 | +0.030 | 4/1/10 |
| D : B | the pool, both reranked | +0.034 | +0.039 | 4/1/10 |
| E : A | shuffled vs control | +0.007 | −0.002 | 7/1/7 |
| C : E | guided vs shuffled | −0.009 | +0.032 | 6/3/6 |

The C:A mean carries a bootstrap interval of [−0.041, +0.090], so the selection-level harm is not significant
either; the 10/15 split is the more informative part of that row. For scale, perfect oracle selection from the
control pool would gain 0.201 Å (mean oracle RMSD 1.373 Å against 1.574 Å selected), which is the headroom any
selection rule is competing for and roughly 7× the size of the guidance effect being argued about.

**Mechanism and containment**, paired on (protein, seed, sample), bootstrapped over proteins:

| contrast | pooled mean | 95% CI | best-of-25 mean | 95% CI | better/unchanged/worse |
|---|---|---|---|---|---|
| control2 − control | +0.00000 | [+0.00000, +0.00000] | +0.00000 | [+0.00000, +0.00000] | 0/15/0 |
| torsion − control | +0.02919 | [−0.01095, +0.06570] | +0.02266 | [−0.01320, +0.05705] | 3/2/10 |
| shuffled − control | +0.02877 | [+0.00245, +0.05726] | −0.00060 | [−0.03223, +0.03374] | 7/4/4 |
| torsion − shuffled | +0.00043 | [−0.05480, +0.04177] | | | |

**The answer to the Stage 6 question is no, and this time the instrument could have said yes.** Best-of-25 is the
endpoint that asks what the pool *contains* rather than which member a rule *selects*, and guided generation put a
worse best structure in the pool than unguided generation did, on 10 of 15 proteins. The interval spans zero, so the
honest statement is "no improvement, with a point estimate in the wrong direction" rather than "harm".

**On the full set, the damage is dose, not direction** (§2.13 qualifies this by subgroup). This is the finding that
makes the null interpretable instead of merely negative. `shuffled − control` is +0.0288 Å with a confidence interval that *excludes* zero: perturbing the backbone
by 0.3 Å costs about 0.03 Å of pooled accuracy no matter where you aim it. And `torsion − shuffled` is +0.0004 Å —
V2's direction is indistinguishable from a scrambled one. The entire cost of guidance is accounted for by having
moved the structure at all; nothing is attributable to having moved it towards higher predicted accessibility
agreement. Note that the condition tables disagree about `shuffled` (E:A is a 7/7 wash) because selection is a
different endpoint from the pooled mean: the frozen rule largely rescues the shuffled pool by picking its least
damaged member. The pooled contrast is the one that speaks to mechanism.

**The objective did move.** Mean V2 accessibility loss: control 0.00882, torsion 0.00873, shuffled 0.00880. Guidance
lowered the quantity it was descending, by about 1%, and backbone accuracy did not follow. That is the failure stated
at its sharpest — not that the lever was too weak or the gradient absent, but that moving this objective does not
move the structure towards the truth.

**Geometry is not the confound.** None of the 1,500 structures has a peptide C–N outlier. Consecutive Cα–Cα distance
outliers are 0.39 (control) vs 0.42 (torsion) and clashes 1.55 vs 1.76 — the guided arm is marginally worse on clashes,
far too little to explain 0.03 Å.

[PREREGISTRATION.md](PREREGISTRATION.md)'s decision rule, applied mechanically by
[analyse_campaign.py](scripts/analyse_campaign.py), returns the negative outcome (`decision.json` records it as "FALSIFIED at
this parameterisation"): no improvement over control, with no geometry confound.

**What this does and does not license.**

- It is a result about *V2-guided* φ/ψ diffusion at a verified 0.3 Å dose, not about accessibility guidance in
  general. §2.9 measured V2's direction at cosine +0.44 against the true gradient and found V2's own optimum at
  0.25–0.50 Å with harm by 1.0 Å. A forward model with a sharper gradient is a Stage 5 question and remains open.
- The decision rule was pre-registered for the **chi** campaign. Reusing it unchanged is the right direction to err
  in, but this campaign was not itself pre-registered, and no number here was chosen after seeing the outcome;
  the subgroup analysis in §2.13 is the exception and is labelled post hoc there.
- n = 15, and only 5 of those proteins have baseline error ≥ 1 Å, the regime where §2.9 says guidance has any
  headroom at all. The negative is not powered to exclude a small benefit confined to high-error proteins.
- 3T6P_A was going to be reported separately because its best-of-25 RMSD of 8.0 Å makes it unpoolable on absolute RMSD. It
  needs no such treatment here: the bootstrap is over per-protein *deltas*, and its delta is +0.019 Å, unremarkable
  against the set. The exclusion would have been a mistake.
- **Validation is now spent twice.** Both campaigns scored there. Any final performance claim has to come from Test
  A or Test B, neither of which has been touched.

### 2.13 Was the null caused by a lack of headroom?

The obvious objection to §2.12 is that the set was stacked against a positive: only 5 of the 15 validation proteins
have baseline error ≥ 1 Å, and §2.9 found that even the oracle gradient cannot help a structure that is already
close — on a well-predicted protein a 0.3 Å push is pure cost. [headroom_subgroup.py](scripts/headroom_subgroup.py)
tests that reading. The split is on `rmsd0` from the gradient probe, measured on a different structure set before
this campaign ran, so it is not a split on this campaign's own outcome.

**Best-of-25, by subgroup:**

| subgroup | contrast | mean | 95% CI | better/unchanged/worse |
|---|---|---|---|---|
| high headroom, n=5 | torsion − control | −0.0223 | [−0.0929, +0.0492] | 3/0/2 |
| high headroom, n=5 | shuffled − control | −0.0163 | [−0.0844, +0.0743] | 4/0/1 |
| high headroom, n=5 | torsion − shuffled | −0.0061 | [−0.1586, +0.1140] | 2/0/3 |
| low headroom, n=10 | torsion − control | **+0.0452** | **[+0.0202, +0.0759]** | 0/2/8 |
| low headroom, n=10 | shuffled − control | +0.0072 | [−0.0183, +0.0356] | 3/4/3 |
| low headroom, n=10 | torsion − shuffled | **+0.0379** | **[+0.0012, +0.0844]** | 2/3/5 |

**The objection is half right, and the half that is wrong is the important half.**

Half right: the harm is confined to the low-headroom proteins. On the 5 with real baseline error, torsion is not
harmful at all (−0.022 Å, 3 of 5 better). Pooling the two subgroups mixes a harmful regime with a neutral one and
reports their average, which describes neither.

The half that is wrong: on those same 5 proteins, **shuffled guidance does equally well** (−0.016 Å, 4 of 5
better), and torsion − shuffled is −0.006 Å with an interval spanning [−0.159, +0.114]. Whatever helps on
high-error proteins is not accessibility. The likeliest explanation is a best-of-N diversity effect — any
perturbation widens the pool, and a wider pool wins more often when every member is bad — which is exactly the
mechanism a shuffled control exists to expose.

**This refines §2.12's claim that the cost is dose rather than direction.** On the full set that was right, because
`torsion − shuffled` averaged +0.0004 Å. Split by headroom it is wrong: V2's direction does something specific, and
what it does is damage well-predicted structures. `torsion − shuffled` on the low-headroom subgroup is +0.0379 Å
with an interval excluding zero, and torsion is worse than control on 8 of 10 with 0 better (sign test p ~ 0.008
on the 8 untied proteins, independent of the bootstrap). Aiming the push at higher predicted accessibility
agreement is actively worse than aiming it at random, when the structure was already close.

**What a high-error-only dataset could and could not settle.** It would remove the regime where guidance is known
to be harmful, so it is the right design. It would not supply the missing evidence on its own, because the quantity
that has to come out positive is `torsion − shuffled`, and nothing in these data constrains it: the point estimate
on the high-headroom subgroup is −0.006 Å against a per-protein standard deviation of 0.179 Å. Detecting the
~0.03 Å benefit that §2.9's probe predicts for V2 in this regime, at 80% power and alpha 0.05, needs

    n = (1.96 + 0.84)^2 * 0.179^2 / 0.03^2  ~=  280 proteins

against the 75 proteins actually available: Stage 1's filtered pool holds 295 candidates, 210 of which are in no
split, falling to 175 in 75 clusters that no split touches, and to 75 once one protein per cluster is taken. The
standard deviation is itself estimated from 5 proteins and so is uncertain by roughly a factor of two either way,
putting the requirement somewhere between ~100 and ~2000. Even at the optimistic end, and even if every one of the
75 were hard, the set is short by a factor of at least 1.5 and more likely 4. It is adequately powered only for an
effect the size of the oracle's own (−0.072 Å, n ~= 48), which is the ceiling of the approach rather than anything
V2 delivers. Curating a harder dataset cannot rescue the predicted effect size within this project.

Two design cautions for any such attempt. Selecting proteins on *measured* control RMSD selects on the outcome
variable, so regression to the mean will make any re-draw look better — the selector has to be something known
before the comparison, such as MSA depth, predicted disorder, or OpenFold3's own pLDDT, which is free and requires
no experimental structure. And the subgroup analysis above is post-hoc, twelve tests, two of which exclude zero. It
is the weakest evidence in Stage 6 and is recorded as a direction to test, not as a result.

> **Superseded by [§2.16](#216-the-oracle-ceiling-what-a-perfect-forward-model-buys).** That direction was
> tested, on 75 proteins split by pLDDT exactly as recommended two paragraphs above, with the endpoints
> pre-registered. The headroom hypothesis does not survive: the low- and high-pLDDT groups respond to a
> perfect oracle gradient almost identically (S1 = −0.0052 Å, 95% CI [−0.0499, +0.0389]), and the n=5
> subgroup effect tabulated here was noise. The power calculation below is also moot — it sizes the
> dataset needed to detect the ~0.03 Å benefit §2.9's probe predicted, and §2.16 finds the true ceiling
> is −0.0075 Å, so no feasible dataset would reach it.

### 2.14 Does a guidance correction survive the next denoising step?

§2.9's single-step probe predicted that a V2-driven push should beat a random one by about −0.031 Å of Cα
RMSD at this dose. §2.12 measured `torsion − shuffled` at +0.0004 Å. The interval spans the prediction, so the two
are not in contradiction, but the readings diverge: either the benefit is real and 15 proteins cannot resolve it, or
each correction is erased by the next denoising step. [guidance_persistence.py](scripts/guidance_persistence.py)
separates them from logs already on disk. `guide_diffusion.py` records `loss_before` and `loss_after` at every
guided step, and the control arm — same seed, same sample, sampler reproducible to floating-point precision (§2.12) — supplies the
trajectory that rollout would have taken untouched. For each of the 375 guided rollouts, over its 40 guided steps:

    applied_total = sum over guided steps of (loss_after - loss_before)     what guidance bought
    realised      = loss_guided(final) - loss_control(final)                what reached the final structure
    retention     = realised / applied_total

| quantity | mean over 15 proteins | 95% CI |
|---|---|---|
| applied_total | −0.002300 | [−0.003627, −0.001131] |
| realised | −0.000090 | [−0.000161, −0.000024] |
| retention | **+0.094** | [−0.001, +0.235] |

**About 90–96% of the accessibility gain is erased before the structure is finished.** Guidance pushes the V2 loss
down by 0.0023 in total and delivers 0.00009 of it. The two weightings disagree a little — the per-protein mean
retention is 9.4%, the ratio of the means 3.9% — and the interval on retention touches zero.

The number is confirmed independently: §2.12's final-structure V2 losses are control 0.00882 against torsion
0.00873, a gap of 0.00009, which is `realised` to the digit. Two calculations over different files — one summing
per-step logs during the rollout, the other evaluating finished mmCIFs — agree exactly.

**The time course, over all 375 rollouts.** Guidance runs steps 140–179 of 200; the final 20 are `repair_steps`,
left unguided so the sampler can restore geometry. Averaging within each protein first, then over the 15
([persistence_trace_mean.csv](results/campaign_torsion/persistence_trace_mean.csv)):

| guided step | cumulative applied | realised | 95% CI on realised | applied, % of final | realised, % of final |
|---|---|---|---|---|---|
| 140 | −0.000065 | 0.000000 | [0, 0] | 2.8% | 0.0% |
| 152 | −0.000862 | −0.000012 | [−0.000031, +0.000006] | 37.5% | 14.3% |
| 161 | −0.001468 | −0.000029 | [−0.000061, +0.000004] | 63.9% | 33.6% |
| 170 | −0.002018 | −0.000054 | [−0.000104, −0.000006] | 87.8% | 62.0% |
| 176 | −0.002232 | −0.000076 | [−0.000139, −0.000016] | 97.1% | 87.8% |
| 179 | −0.002300 | −0.000086 | [−0.000155, −0.000021] | 100% | 100% |

First step reaching 50% of its own final value: applied 157, **realised 167**. At 90%: applied 172, **realised 177**.

**This corrects an earlier reading of this section.** A single example rollout showed the realised gain flattening
around step 170 while corrections kept being applied, and that was described here as saturation. Averaged over all
375 rollouts it is false, and the truth is the opposite: the realised curve *lags* the applied curve throughout and
is still accelerating at the last guided step. The example chosen was 1JN3_A, whose `applied_total` of −0.000101 is
the smallest magnitude in the set — an unrepresentative rollout, generalised from. The mean trace settles it.

**So the losses fall on the early corrections, not the late ones.** A correction applied at step 145 has 35 guided
steps plus 20 repair steps in which to be undone; one applied at step 178 has almost none. Retention therefore rises
monotonically through the window, and the last few applications are the most efficient ones, not wasted ones. The
20 unguided repair steps do not erode further: `realised` measured at step 180 (−0.000090) matches the gap in the
finished structures (0.00009).

This rules out the most obvious schedule fix. **Moving guidance earlier would lower retention, not raise it** — the
early part of the window is exactly where corrections already fail to survive. If the window is the lever at all, it
points the other way: guidance currently stops 20 steps before the end, and those last steps are where corrections
stick best. Shortening `repair_steps` is the cheap test, with the geometry counters (currently 0 peptide C–N
outliers in 1500 structures) as the stopping criterion. That test was run: §2.15.

Four proteins have negative retention (5JJO_A, 2A4V_A, 7EHF_A, 6F4C_A): their accumulated gain left the final
structure *worse* on the objective than the matched control. 3T6P_A's retention of +0.94 should be ignored — its
`applied_total` is +0.000032, a near-zero denominator of the wrong sign.

**This changes what is worth doing next.** §2.12 and §2.13 leave the forward model as the obvious suspect: V2's
gradient agrees with the oracle at cosine +0.4405, and a sharper model would deliver a better-aimed push. That
reasoning assumes the push arrives. It does not. A forward model with perfect direction would still have ~90% of
what it delivers absorbed by the prior, so the ceiling on forward-model work is roughly a tenth of what §2.9's
single-step probe suggests. This suggests the binding constraint is the delivery mechanism — the schedule, the guidance window,
or the fact that guidance and the denoiser are pulling against each other at every step — not the accuracy of
the gradient being delivered. **§2.15 tests that suggestion directly and refutes it**: placement improves delivery by
about 30%, and the better-delivering arm is the less accurate one.

Two cautions. This measures retention of the **accessibility loss**, not of structural accuracy; a correction could
in principle be absorbed in the objective while leaving a structural trace, though §2.12 gives no sign of one. And
"erased" is operational, not mechanistic: the data show the gain does not reach the final structure, not whether the
sampler reverses the specific atoms that moved or settles into a nearby conformation with similar accessibility.
Distinguishing those needs a per-residue trace, which these logs do not carry.

### 2.15 Is delivery the binding constraint? The late-window experiment

§2.14 left one hypothesis standing: guidance fails because only ~4–9% of what it applies reaches the final structure,
and marginal retention rises sharply through the window (1.2% at steps 140–147, 12.6% at 172–179). If delivery is the
constraint, moving the same calibrated dose into the high-retention band should deliver more of the objective, and the
accuracy effect should follow. [submit_delivery_placement.pbs](jobs/submit_delivery_placement.pbs) generates two new
arms on the same 15 validation proteins, seed 42 only, written beside the control arm already on disk so every
comparison is paired per structure:

| arm | guidance window | repair steps | guided steps |
|---|---|---|---|
| `torsion` (§2.12) | 140–179 | 20 | 40 |
| `late_extend` | 140–194 | 5 | 55 |
| `late_shift` | 165–194 | 5 | 30 |

Both ran clean: 15/15 array elements, no failed arms, 75 structures per arm.

**Delivery did improve, by about a third.** Pooled realised ÷ pooled applied, seed 42, per-protein means
([delivery/](results/delivery/)):

| arm | applied | realised | pooled retention | mean displacement |
|---|---|---|---|---|
| `torsion` | −0.002417 | −0.000099 | 4.1% | 0.281 Å |
| `late_extend` | −0.002557 | −0.000130 | **5.1%** | 0.344 Å |
| `late_shift` | −0.001118 | −0.000125 | **11.2%** | 0.170 Å |

`late_extend` delivers 31% more of the objective at essentially the same applied dose, and does so in 11 of 15
proteins. `late_shift` delivers 26% more from less than half the applied dose — per unit applied, late corrections
survive about 2.7× better, exactly as §2.14's marginal-retention curve predicted. The mechanism is confirmed.

**The predicted magnitude was not.** §2.14's marginal retention implied overall retention near 30% for a window moved
into the late band; the measured value is 11.2%, and for the arm that holds dose constant, 5.1%. The reason is visible
in the displacement column: under the relative schedule guidance scales with the sampler's own motion, and from σ ≈
0.57 Å down to 0.02 Å there is almost none left to scale against. `late_shift` is therefore not the same guidance
applied later but much weaker guidance applied later, with per-protein displacement collapsing to 0.015 Å (3T6P_A),
0.066 Å (7DU6_A) and 0.070 Å (1JN3_A) against a 0.30 Å target. Its favourable retention ratio is partly a small
denominator.

**Accuracy moved the wrong way, in proportion to delivery.** Paired Cα RMSD, per-protein mean, bootstrapped over the
15 proteins (positive = worse):

| contrast | mean | 95% CI | better/unchanged/worse |
|---|---|---|---|
| `late_extend − control` | **+0.0526** | [+0.0045, +0.0948] | 3/1/11 |
| `late_extend − torsion` | **+0.0215** | [+0.0112, +0.0321] | 0/6/9 |
| `late_shift − control` | **+0.0233** | [+0.0068, +0.0387] | 2/4/9 |
| `late_shift − torsion` | −0.0077 | [−0.0329, +0.0184] | 5/7/3 |

Best-of-5 within seed 42 agrees throughout (`late_extend − control` +0.0495 [+0.0076, +0.0869]), so this is not a
selection artefact. Three of the four intervals exclude zero, and all three that do are unfavourable. **The arm that
delivered the most objective is the arm that damaged accuracy most, and it is significantly worse than the campaign's
own guided arm, in 0 of 15 proteins better.**

**It is not geometry damage.** The concern that a correction surviving at step 190 might be an unrepaired distortion
rather than a better structure is not borne out: 0 peptide C–N outliers in every arm, Cα adjacent-distance deviation
0.2859 (control) against 0.2868 (`late_extend`), radius of gyration unchanged to three figures. Cα clashes rise
slightly, 1.55 → 2.05 per structure. Cutting `repair_steps` from 20 to 5 cost nothing measurable in geometry.

**What governs the damage is displacement, not delivered objective.** Across the 45 (protein, arm) cells of the three
guided arms, Spearman(displacement, RMSD penalty) = **+0.354, p = 0.017**. Meanwhile the delivered objective barely
varies: −101.6, −129.7 and −125.0 × 10⁻⁶ of V2 loss for `torsion`, `late_extend` and `late_shift`, a 1.3× range,
against a 2.3× range in the RMSD penalty that tracks the 2.0× range in displacement. `late_shift` delivers 23% more
objective than `torsion` from 60% of the displacement and is the only guided arm not clearly worse than `torsion`.

**This closes the delivery hypothesis.** §2.14 concluded that the binding constraint was delivery rather than gradient
accuracy, and that the schedule was the next thing to test. It has now been tested. Delivery is improvable by roughly
30% through placement alone, and improving it makes structures worse, monotonically. The campaign's realised −0.000090
against an applied −0.0023 means perfect delivery would be ~11× more; placement buys 1.3×, and the sign of what it buys
is wrong. Scheduling is not the lever.

The cleanest statement of the Stage 6 negative is this table read as one row: `late_extend` achieves the lowest V2
accessibility loss of any arm (0.008665, against control's 0.008824) and the worst Cα RMSD of any arm (+0.0526 Å
against control). Optimising the objective harder, with the geometry intact and the dose verified, moves the structure
further from the experimental one.

Two cautions. This is one seed per protein in the new arms, so the per-structure pairing is five samples deep rather
than twenty-five; the intervals that exclude zero do so comfortably, but a single seed cannot separate window placement
from seed-specific behaviour. And both new arms also changed `repair_steps` (20 → 5) alongside the window, so the two
factors are confounded; the geometry counters argue the repair change was inert, but it was not varied alone.

### 2.16 The oracle ceiling: what a perfect forward model buys

Every negative up to §2.15 is compatible with one benign explanation: V2 is simply not a good enough
accessibility predictor, and a better forward model would rescue the approach. This section removes that
explanation. It replaces V2's learned gradient with the gradient of the real Shrake–Rupley accessibility
that Stage 1 computes from the experimental structure — the quantity the whole programme is trying to
exploit, with no model error at all — and measures what it buys.

The experiment was **pre-registered before the data were looked at**
([ORACLE_PREREGISTRATION.md](ORACLE_PREREGISTRATION.md)): endpoints, subgroup split, step sizes, bootstrap
seed and the decision rule were all fixed in advance, in direct response to §2.13's two design cautions.
The split is on OpenFold3's own mean pLDDT, which is known before any comparison and requires no
experimental structure — exactly the selector §2.13 recommended — frozen by
[oracle_subgroups.py](scripts/oracle_subgroups.py) from control rollouts alone, with no probe output in
scope. 75 proteins, one per cluster, none in any Stage 1 split; 3 candidates each; 225 candidates.

**The headroom guard passes.** 38 of 75 proteins have baseline Cα RMSD ≥ 1.0 Å against the 15 required.
§2.13's objection — that only 5 of 15 proteins had room to improve — does not apply to this set.

| subgroup | n | mean pLDDT | median rmsd0 | IQR | ≥ 1.0 Å |
|---|---|---|---|---|---|
| low pLDDT | 37 | 85.35 | 1.604 Å | 1.183–3.438 | 31/37 |
| high pLDDT | 38 | 92.83 | 0.682 Å | 0.418–0.918 | 7/38 |

**Pre-registered endpoints, at the registered 0.50 Å step:**

| | quantity | mean | 95% CI | result |
|---|---|---|---|---|
| **P1** | oracle `d_rmsd`, low pLDDT | **+0.0213** | [−0.0035, +0.0453] | **fail** (12/37 better) |
| **P2** | oracle − random, low pLDDT | **−0.0494** | [−0.0861, −0.0150] | **pass** (24/37 better) |
| **S1** | (oracle − random), low minus high | −0.0052 | [−0.0499, +0.0389] | fail |
| **S2** | oracle `d_rmsd`, high pLDDT | +0.0267 | [+0.0128, +0.0397] | pass (predicted positive) |

**S3, the step response on the low-pLDDT group**, is where the registered 0.50 Å choice turns out to have
been the wrong one:

| step (Å) | P1: oracle `d_rmsd` | 95% CI | P2: oracle − random | 95% CI |
|---|---|---|---|---|
| 0.05 | **−0.0045** | [−0.0068, −0.0022] | −0.0048 | [−0.0086, −0.0013] |
| 0.10 | **−0.0075** | [−0.0122, −0.0029] | −0.0098 | [−0.0174, −0.0028] |
| 0.25 | −0.0076 | [−0.0195, +0.0039] | −0.0249 | [−0.0438, −0.0079] |
| 0.50 | +0.0213 | [−0.0035, +0.0451] | −0.0494 | [−0.0863, −0.0158] |
| 1.00 | +0.1711 | [+0.1128, +0.2257] | −0.0882 | [−0.1515, −0.0271] |
| 2.00 | +0.6916 | [+0.5465, +0.8240] | −0.1359 | [−0.2352, −0.0396] |

The probe is not broken: at 0.25 Å the oracle arm reduced *its own objective* on 222 of 225 candidates
(−3.60 × 10⁻⁴ of accessibility MSE) while random increased it (+9.95 × 10⁻⁵). The gradient is computed
correctly and the move follows it. The structures still get no closer to truth beyond the smallest doses.

**The reading.** P2 passes at every step and P1 passes only at 0.05 and 0.10 Å. The direction carries real
information — moving along the oracle gradient beats moving at random by a margin that excludes zero
everywhere — and that information converts into accuracy only in a dose window so narrow that the benefit
at its best is **−0.0075 Å, or 0.47% of the 1.604 Å median baseline error of the subgroup it was measured
on**. Beyond ~0.25 Å the displacement cost overwhelms the directional gain and the sign flips. The
pre-registered verdict stands as written: *the information exists; the lever cannot exploit it.*

**This corrects three earlier claims.**

1. **§2.13's headroom hypothesis is refuted.** S1 is −0.0052 Å [−0.0499, +0.0389]: low- and high-pLDDT
   proteins respond to the oracle gradient almost identically at every step (0.50 Å: −0.0494 vs −0.0442;
   0.10 Å: −0.0098 vs −0.0100). The subgroup effect §2.13 recorded on n=5 was noise, and it is now tested
   on 37 against 38 with the selector §2.13 itself proposed. Note the caveat that pLDDT and baseline error
   are strongly coupled here — Spearman(pLDDT, rmsd0) = −0.724 — so S1 is not the fully independent test of
   headroom it was registered as; it splits on a proxy that is highly correlated with the thing of interest.

2. **The −0.0952 Å oracle ceiling reported in §2.9 does not replicate.** At the same step size on 37
   low-pLDDT proteins it is +0.0213 Å, a sign flip. The honest ceiling is −0.0075 Å at 0.10 Å, **13× smaller
   than the figure §2.9 quoted** and small enough that no downstream stage can be built on it.

3. **S4 reverses in V2's favour.** cosine(V2 gradient, oracle gradient) = **+0.4865 [+0.4232, +0.5476]**,
   positive on 70 of 75 proteins, against a chance level of 0 ± 0.047 at ~460 torsions. The
   pre-registration predicted this would fall *below* the in-distribution +0.4405; it came in above, on 66
   of 75 proteins post-dating the training cutoff. V2 generalises out of distribution at least as well as
   in. **V2 was never the bottleneck**, which is the same conclusion P1 reaches from the other direction.

**What this closes.** §2.14 pointed at delivery, and §2.15 closed delivery. This section closes forward-model
quality, the last remaining benign explanation. A perfect, noise-free, experimentally-derived accessibility
signal, delivered at its optimal dose to the proteins with the most room to improve, with no sampler prior
competing and nothing to attenuate it, buys half a percent of the baseline error. The φ/ψ lever cannot convert
accessibility information into backbone accuracy at a useful rate, and the limit is the lever, not the signal.

**What this does not close.** The probe takes a *single* step from a finished structure. It is an upper bound
only on single-step guidance, not on repeated small steps that recompute the gradient — the regime the campaign
itself ran in, over 40 guided sampler steps. The docstring of
[gradient_probe.py](scripts/gradient_probe.py) overstates this, claiming no schedule or dose can work inside
the sampler; that does not follow from one step and the claim is withdrawn here.
[iterated_descent.py](scripts/iterated_descent.py) tests the iterated case directly, including the Cartesian
∇_X formulation the research plan specifies and which no experiment in Stage 6 has used.

## 3. Discussion

### Effect of guidance on accessibility agreement

In the χ campaign, guidance reduced `L_access_v2`, the V2 accessibility MSE it optimises, by 10.7% (0.00882 → 0.00788). The shuffled arm,
with the same lever and magnitude but a permuted target, reduced it by 0.3%. The correction therefore responded to the
correct residue assignments rather than acting as generic side-chain perturbation. The V1 loss, which reads Cα only,
changed little (0.01799 → 0.01794), as expected for a correction that does not move Cα. Whether accessibility computed
by conventional SASA improved by a similar amount is answered in §2.5: it did, by 5–7%, in every protein, and the
shuffled arm moved the other way. The improvement is a property of the structures, not of V2's parameterisation.
In the φ/ψ campaign the V2 loss fell by about 1% (0.00882 → 0.00873), most of the applied reduction being lost before
the final structure (§2.14). Whether *measured* accessibility would improve remains untested, and cannot be tested
while the reference is itself computed from the experimental structure.

### Effect of guidance on structural accuracy

Neither campaign improved Cα RMSD. In the χ campaign the paired `chi − control` contrast was +0.0038 Å and C − A
−0.0141 Å, both spanning zero, and the best-of-25 result (§2.6) rules out the explanation that guidance produced better
candidates the selection rule failed to find. In the φ/ψ campaign every contrast against control was in the
unfavourable direction or null.

The two campaigns fail for different reasons, which is what makes them informative together.

- **χ: too small a dose to test the question.** The correction rotated χ₁ by about 1°, with over 99% of angles moving
  less than 10°, and moved the backbone no more than shuffled guidance did (§2.7). Where it did fire, past 30°, it moved
  angles 27° closer to the experimental rotamer 69% of the time, against 49% for shuffled (§2.8). The direction was
  informative; the dose was not large enough to change a structure.
- **φ/ψ: a measurable dose with no benefit.** At a verified 0.3 Å of backbone displacement, moving the structure cost
  accuracy whether V2 or a shuffled reference aimed it (§2.12). Split by baseline error, V2's direction was harmful on
  well-predicted proteins and no better than shuffled on poorly predicted ones (§2.13). That split is post hoc and
  needs testing on independent proteins.

Two mechanisms were candidates for the binding constraint. The delivery experiment (§2.15) settles which:

- **Delivery is real but is not the constraint.** Only about 4–9% of the V2 loss reduction applied during guidance
  survives to the final structure (§2.14), and the realised gain lags the applied gain throughout the window. Moving
  the window into the high-retention band raises delivery by about 30% (§2.15) — and makes accuracy significantly
  worse, with the best-delivering arm the worst-performing one. Across the three guided arms the RMSD penalty tracks
  displacement (Spearman +0.354, p = 0.017), not delivered objective, which varies by only 1.3×. Scheduling is not
  the lever.
- **Direction.** V2's gradient agrees with the true accessibility gradient at cosine 0.44 (§2.9.4), and even the exact
  gradient helps only structures with baseline error ≥ 1 Å (§2.9.3). Moving the backbone 0.1 Å changes relative SASA
  error by about one within-protein standard deviation (§2.9.2), so guidance operates close to its resolution limit.

Reranking (B − A, −0.0264 Å) was the largest effect in the χ tables but also spans zero. Within a protein's own pool,
the available gain for any selector is small: excluding 3T6P_A, the oracle best of 25 is only 0.12 Å better than the
pool mean (§2.9.1).

### Statistical resolution

For the χ campaign, the pre-registration estimated, from development data, that the campaign could resolve a paired effect of about
0.0035 Å (standard error near 0.0009 Å over 15 proteins). The realised `chi − control` interval has a half-width of about
0.0096 Å, roughly five times wider, so the campaign was less sensitive than planned. Effects of the size seen in pilot 6
(about 0.003 Å) could not have been detected. Both values are below the 0.01 Å threshold at which Stage 4 treats an RMSD
change as meaningful.

### Limitations

- **Small sample.** 15 validation proteins, only 5 with baseline error ≥ 1 Å; intervals are wide, and a benefit
  confined to poorly predicted proteins cannot be excluded.
- **Validation used repeatedly.** Both campaigns, the φ/ψ calibration (§2.10) and the probes (§2.9) used the validation
  proteins, which were also used for Stage 4's reranking weight and Stage 5's V1 metrics.
- **Design choices made on validation proteins.** The χ campaign's lever, schedule and window were chosen in pilots on
  1PTF_A and 7DU6_A, both validation proteins. The pre-registration's statement that no validation protein informed a
  generating parameter applies to the strength $f$ but not to these choices.
- **Second campaign not pre-registered.** The φ/ψ campaign reused the χ campaign's decision rule unchanged but was
  designed after the χ result was known.
- **Post-hoc analyses.** The headroom subgroup (§2.13) is one of twelve tests, two of which exclude zero.
- **Persistence measured on the loss.** §2.14 measures retention of the V2 loss, not of structural accuracy; its time
  course is shown for one rollout only.
- **Synthetic target.** The reference is RSA computed from the experimental structure, not CpK/tetrazine labelling data.
- **Three windows, one schedule.** All runs used the relative schedule. Windows 140–179, 140–194 and 165–194 were
  tested (§2.12, §2.15); absolute and step-RMS schedules were not evaluated at campaign scale.
- **Delivery arms are single-seed.** §2.15's `late_extend` and `late_shift` ran seed 42 only, so window placement and
  seed-specific behaviour are not separable, and the window change is confounded with `repair_steps` 20 → 5.

## 4. Conclusion

The guided sampler works as an instrument: it lowers accessibility error specifically in response to the correct
profile, under an independent SASA calculation as well as its own objective, without breaking peptide geometry. It does
not make structures more accurate. Two campaigns on the 15 validation proteins found no improvement in Cα RMSD, in the
selected structure or in the best of 25:

- with the χ lever, because the applied correction was too small to move the backbone (§2.7–§2.8);
- with the φ/ψ lever, at a verified 0.3 Å dose, where displacement cost accuracy regardless of aim and V2's direction
  was harmful on well-predicted proteins in a post-hoc split (§2.12–§2.13).

The result applies to V2-guided diffusion with the relative schedule and a late guidance window. One of the two
open questions is now closed. Delivery was the leading suspect — most of each correction does not reach the final
structure (§2.14) — but moving the window into the band where corrections survive best raises delivery by about 30%
and makes accuracy significantly worse (§2.15). The arm with the lowest accessibility loss of any run (0.008665) has
the worst Cα RMSD of any run (+0.053 Å against control). Optimising the objective harder, at verified dose and intact
geometry, moves structures further from the experimental ones; what governs the damage is how far the structure moves,
not how much objective is delivered.

What remains open is direction. A forward model whose gradient tracks the true one more closely than cosine 0.44
(§2.9.4) is Stage 5 work, and §2.15 removes the delivery ceiling that §2.14 placed on it — but it also raises the
prior question of whether this objective, pursued accurately, points towards the native structure at all. §2.9.3's
oracle arm says it does for structures with baseline error ≥ 1 Å and not otherwise, and §2.13 says the same split
holds for V2. Testing that needs proteins selected for baseline error, on an independent set.

Under the pre-registered rule the outcome is negative, so Test A and Test B remain reserved: the pre-registration
evaluates them only to confirm a positive validation result. They were inspected in Stage 3 and evaluated for reranking
in Stage 4. Validation has now carried two campaigns, so any future performance claim must come from Test A or Test B.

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
for guided runs. The Stage 4 results themselves are documented in [Stage 4](../../stage4/README.md); the baseline figure is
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
