# Bounded pilot — results (2026-12-28)

Results for the pilot frozen in `DENOISER_PILOT.md`. That file is the pre-registration and is not edited
here; this file holds every number. The spec as frozen hashes to
`a3e267d24acdf47bb52afcf852d268b1ea4162656a3e1e466d890a5d90b5a001` (`DENOISER_PILOT.sha256`); with the
§7–§7d amendments appended, all written before any result was read, to
`7b7230761b304d72ce66b777f90a2753563d6bffd93da98d206b6f9096564d02` (`DENOISER_PILOT_AMENDED.sha256`).

Code: `fa97cc0185c3dc71d2e0e31fd55fbca79371642a`, recorded into every run directory as `GIT_COMMIT`.

## 0. Corrections to the first version of this file (2026-12-28, same day, on review)

Four claims in the first draft were wrong. All four are corrected in place below; they are listed here so the
superseded version is on the record rather than silently overwritten.

| # | superseded claim | what killed it |
|---|---|---|
| 1 | Confidence intervals and tests computed over **18 protein–seed pairs** (e.g. ΔRMSD at 0.05 Å = −0.0398 Å, 95% CI [−0.0752, −0.0101]) | Three seeds of one protein are repeated measurements, not independent examples. Averaging within protein first, **n = 6**: the same mean carries CI **[−0.0983, +0.0010]** — it includes zero. The primary result does not survive the correct unit of inference. |
| 2 | "`detached` drives the guided objective roughly **20×** lower than the best `composed` setting"; "`composed` 0.20 reaches a **29×** lower objective than `composed` 0.05" | Both ratios were taken against the **unguided** control, not the stated baseline. 0.00278/0.00033 = **8.4×**; 0.00278/0.00023 = **12.3×**. The 20× and 29× figures are unguided-versus-detached-0.05 and unguided-versus-composed-0.20. |
| 3 | "`detached` … produces the **worst structures in the pilot**"; "a lower guided objective **predicts** worse structures" | `shuffled` 0.20 has mean ΔRMSD **+0.574 Å** against `detached` 0.20's **+0.349 Å**, so `detached` is not worst everywhere. And `composed` 0.05 lowers the objective 2.4× *and* improves SASA agreement, so the objective does not generally anti-predict accuracy. The supported claim is a dose–response one, restated in §4. |
| 4 | "**§6 does not cover the observed outcome** … no outcome branch is claimed" | §6's fourth branch reads "**Null or geometry damage**: this formulation stops within the tested budget." Geometry damage was observed at every setting (§5). The branch fires. The advancement criterion is conjunctive and failed on both conjuncts. Declaring the rule ambiguous because a *secondary* measure improved was reading the rule to suit the result. |

A fifth wording change, not an error of fact: `composed` 0.05 Å is described throughout as the **least
damaging** setting tested, never a "usable" one — geometry defects are present there (§5).

**A sixth correction, added on the second review.** The first draft presented the unanimous SASA improvement
as this pilot's new finding. It is not new. **§2.5 already established it**, two campaigns earlier and at
larger scale: conventional relative SASA MAE −0.00296 (−6.5%), **15/15 proteins**, 95% CI
[−0.00374, −0.00224], with the shuffled arm moving the *other* way. This pilot's −0.00455 (−12%), 6/6
proteins, CI [−0.00682, −0.00254] is a **re-demonstration of a known result on a smaller panel with a
different lever**, not a discovery. It is still the pilot's firmest internal result, and the information-
specificity it shows is real — but §8 overstated its novelty, and the correct reading is in §11.

---

## 1. Completeness

**180/180 runs completed with a written structure.** No `FAIL_RC`, no `FAIL_NO_STRUCTURE`. Six proteins ×
three seeds (42, 7, 31337) × ten configurations, exactly as frozen. Scoring: `stage6/scripts/pilot_score.py`,
output `/home/mlee116/stage6-runs/pilot/scores.csv` and `scores_diversity.csv`.

Statistics below are over the **18 (protein, seed) pairs**, each guided run compared to the `unguided` run of
the **same protein and the same seed**. RMSD is never averaged across proteins in the primary table; the
pooled figures are of *paired differences*, which are within-protein by construction.

## 2. Primary — final Cα RMSD to the experimental structure (Å)

Mean over the three seeds, within each protein. Lower is better.

| entry | unguided | comp .05 | shuf .05 | det .05 | comp .10 | shuf .10 | det .10 | comp .20 | shuf .20 | det .20 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1KN3_A | 0.829 | **0.807** | 0.841 | 1.034 | 0.828 | 0.920 | 1.085 | 0.897 | 1.314 | 1.180 |
| 1L66_A | 1.409 | **1.229** | 1.756 | 1.548 | **1.093** | 1.836 | 1.567 | **0.833** | 2.125 | 1.635 |
| 1WHP_A | 1.189 | **1.153** | 1.199 | 1.389 | 1.210 | 1.257 | 1.421 | 1.288 | 1.589 | 1.484 |
| 1XVO_A | 0.424 | 0.428 | 0.457 | 0.789 | 0.521 | 0.604 | 0.830 | 0.684 | 1.105 | 0.925 |
| 2ID7_A | 0.507 | 0.528 | 0.580 | 0.844 | 0.641 | 0.714 | 0.859 | 0.701 | 1.157 | 0.901 |
| 3V68_A | 0.794 | **0.767** | 0.811 | 0.983 | 0.800 | 0.914 | 1.011 | 0.874 | 1.307 | 1.119 |

Paired against the matched control. **The unit of inference is the protein, n = 6**: seed differences are
averaged within each protein first, because three seeds of one protein are repeated measurements, not three
independent examples. Seed-level counts are descriptive only.

| arm | strength | proteins better | mean Δ (Å) | 95% CI (bootstrap, n=6) | Wilcoxon p (n=6) | seed-level, descriptive |
|---|---|---|---|---|---|---|
| composed | 0.05 | **4/6** | **−0.0398** | [−0.0983, +0.0010] | 0.156 | 12/18 better |
| composed | 0.10 | 2/6 | −0.0096 | [−0.1381, +0.0842] | 0.562 | 7/18 |
| composed | 0.20 | 1/6 | +0.0212 | [−0.2307, +0.1875] | 0.438 | 4/18 |
| shuffled | 0.05 | 0/6 | +0.0822 | [+0.0160, +0.1902] | 0.031 | 3/18 |
| shuffled | 0.10 | 0/6 | +0.1823 | [+0.1027, +0.2890] | 0.031 | 2/18 |
| shuffled | 0.20 | 0/6 | +0.5744 | [+0.4802, +0.6606] | 0.031 | 0/18 |
| detached | 0.05 | 0/6 | +0.2394 | [+0.1780, +0.3057] | 0.031 | 0/18 |
| detached | 0.10 | 0/6 | +0.2703 | [+0.2064, +0.3399] | 0.031 | 0/18 |
| detached | 0.20 | 0/6 | +0.3489 | [+0.2865, +0.4196] | 0.031 | 0/18 |

**No setting improves the primary measure by a margin the six proteins support.** The best, `composed` at
0.05 Å, has a mean of −0.0398 Å with a **95% CI of [−0.0983, +0.0010] that includes zero** and Wilcoxon
p = 0.156. (The earlier interval [−0.0752, −0.0101] was computed over 18 protein–seed pairs and overstated
the number of independent examples; it is withdrawn — see §0.)

**What little effect there is sits in one protein.** Per-protein seed-averaged ΔRMSD at 0.05 Å: 1L66_A
−0.1801, 1WHP_A −0.0355, 3V68_A −0.0267, 1KN3_A −0.0220, 1XVO_A +0.0042, 2ID7_A +0.0214. 1L66_A keeps
improving with strength (−0.180 → −0.316 → −0.576 Å; seed 31337 alone reaches −1.010 Å) while the other
five degrade. Excluding it, n = 5: **3/5 better, mean −0.0117 Å, 95% CI [−0.0293, +0.0083]** — consistent
with no effect. At 0.10 and 0.20 Å the five-protein mean is positive and its CI excludes zero in the wrong
direction (+0.0517 [+0.0066, +0.1010]; +0.1406 [+0.0794, +0.2113]): away from 1L66_A, more guidance is
reliably worse.

The `shuffled` and `detached` arms are harmed at every strength with CIs excluding zero at n = 6.

## 3. Conventional SASA agreement — the measure outside the guided surrogate

Mean absolute error of Shrake-Rupley relative SASA (probe 1.4 Å) against the Stage 3 reference. This is
computed with the conventional, non-differentiable calculation, so it is not the quantity that was optimised.

| entry | unguided | comp .05 | shuf .05 | det .05 | comp .10 | comp .20 |
|---|---|---|---|---|---|---|
| 1KN3_A | 0.0368 | **0.0327** | 0.0445 | 0.0460 | 0.0352 | 0.0402 |
| 1L66_A | 0.0352 | **0.0310** | 0.0417 | 0.0441 | 0.0355 | 0.0383 |
| 1WHP_A | 0.0522 | **0.0427** | 0.0570 | 0.0512 | 0.0421 | 0.0479 |
| 1XVO_A | 0.0252 | **0.0247** | 0.0306 | 0.0536 | 0.0338 | 0.0421 |
| 2ID7_A | 0.0324 | **0.0287** | 0.0386 | 0.0486 | 0.0341 | 0.0405 |
| 3V68_A | 0.0401 | **0.0348** | 0.0431 | 0.0452 | 0.0366 | 0.0402 |

`composed` at 0.05 Å improves conventional SASA agreement in **6/6 proteins** (all 18 protein–seed pairs,
descriptively): mean Δ MAE **−0.00455, 95% CI [−0.00682, −0.00254] at n = 6**, Wilcoxon p = 0.031 — about
**12% of the control's mean MAE of 0.0370**. Spearman ρ against the reference rises in **6/6** (mean +0.0100,
CI [+0.0054, +0.0170]). **This is the one result that survives the protein-level correction with an interval
excluding zero**, and it is unanimous across proteins, unlike the primary measure.

At higher strength it fades: 0.10 Å gives 3/6 proteins better, mean −0.00077, CI [−0.00529, +0.00369]; 0.20 Å
gives 1/6, mean +0.00455 — i.e. worse than the control on average.

`shuffled` worsens MAE in 6/6 proteins at every strength (CIs exclude zero). `detached` worsens it in 5/6,
6/6 and 6/6.

## 4. More optimisation of the objective does not buy better structures

Means over all 18 runs per setting; ΔRMSD and ΔMAE are seed-averaged within protein, then averaged over the
six proteins.

| arm | strength | mean L_access_v2 | ×lower than unguided | mean SASA MAE | mean ΔRMSD (Å) |
|---|---|---|---|---|---|
| unguided | 0 | 0.00660 | 1.0× | 0.0370 | — |
| composed | 0.05 | 0.00278 | 2.4× | 0.0324 | −0.040 |
| composed | 0.20 | 0.00023 | 29.1× | 0.0415 | +0.021 |
| detached | 0.05 | 0.00033 | 19.9× | 0.0481 | +0.239 |
| detached | 0.20 | 0.00052 | 12.6× | 0.0509 | +0.349 |
| shuffled | 0.20 | 0.03393 | 0.2× (worse) | 0.0976 | +0.574 |

Ratios are stated against the **unguided** control throughout. Against `composed` 0.05 instead, `detached`
0.05 is 8.4× lower and `composed` 0.20 is 12.3× lower.

The supported claim: **within the settings tested, pushing the objective harder reduced V2 loss while
worsening conventional SASA agreement, geometry and structural accuracy.** `composed` 0.20 reaches a 12.3×
lower objective than `composed` 0.05 and is worse on both external measures; `detached` 0.05 reaches an 8.4×
lower objective than `composed` 0.05 and is worse still. That is a dose–response observation across these
nine settings, **not** a demonstration that the objective generally anti-predicts accuracy: `composed` 0.05
both lowers the objective (2.4×) and improves SASA agreement relative to the control.

It is recorded because the pilot produced it, not because it was predicted, and it is a concrete instance of
§5's rule that a falling `L_access` is not success.

(`shuffled` *raises* the true-reference loss, as expected: it optimises a permuted target.)

## 5. Geometry — the correction is not free

Pooled mean over all 18 runs per setting. Ideal: Cα–Cα adjacent 3.80 Å, peptide C–N 1.329 Å.

| arm | strength | Cα adj mean | max dev | Cα bond outliers | C–N mean | peptide outliers | Cα clashes |
|---|---|---|---|---|---|---|---|
| unguided | 0 | 3.830 | 0.459 | **0.7** | 1.331 | **0.0** | 1.0 |
| composed | 0.05 | 3.822 | 0.580 | 29.1 | 1.336 | 3.3 | 1.0 |
| composed | 0.10 | 3.838 | 0.870 | 84.2 | 1.351 | 21.3 | 1.6 |
| composed | 0.20 | 3.851 | 1.427 | 103.9 | 1.372 | 38.2 | 3.5 |
| shuffled | 0.20 | 3.701 | 2.041 | 144.9 | 1.264 | 59.8 | 19.1 |
| detached | 0.05 | 3.908 | 2.051 | 130.2 | **1.552** | **121.3** | 6.4 |
| detached | 0.20 | 3.929 | 2.654 | 129.4 | 1.550 | 116.7 | 11.9 |

Even the least damaging setting, `composed` at 0.05 Å, raises Cα bond outliers from 0.7 to 29.1 and peptide
outliers from 0 to 3.3. Clash count is unchanged (1.0). **No tested setting is geometrically clean**, so
0.05 Å is the least damaging setting, not a usable one.

`detached` stretches the peptide bond to 1.55 Å on average — 0.22 Å past ideal, with ~121 outliers per
structure — which is covalent-geometry damage, not a conformational difference, and is the likeliest reason
its RMSD is worse than the control for all six proteins at all three strengths. `detached` is the worst arm
at 0.05 and 0.10 Å (ΔRMSD +0.239, +0.270), but **`shuffled` at 0.20 Å is the worst setting in the pilot**
(+0.574, and the five largest single-run RMSDs are all `shuffled` or `detached` on 1L66_A). The earlier claim
that `detached` "produces the worst structures in the pilot" was wrong and is withdrawn (§0).

## 6. Delivered correction, displacement and diversity

| arm | strength | delivered input RMS (Å) | atoms capped (60 steps) | Cα RMSD moved from control (Å) |
|---|---|---|---|---|
| composed | 0.05 | 0.0416 (83% of request) | 1314 | 0.212 |
| composed | 0.10 | 0.0827 (83%) | 1307 | 0.439 |
| composed | 0.20 | 0.1614 (81%) | 1313 | 0.706 |
| shuffled | 0.05 | 0.0429 | 1267 | 0.258 |
| shuffled | 0.20 | 0.1684 | 1409 | 1.095 |
| detached | 0.05 | 0.0500 (per-residue *sample* RMS) | n/a | 0.685 |
| detached | 0.20 | 0.2000 (per-residue *sample* RMS) | n/a | 0.839 |

**The strength numbers are not comparable across arms** (`DENOISER_PILOT.md` §7). `composed` 0.05 moves the
structure 0.212 Å from its control; `detached` 0.05 moves it 0.685 Å — 3.2× further at the same nominal
label, because `detached` divides by the sampler amplification so the *sample* moves the requested amount
while `composed` displaces the *noisy input* directly and has a per-atom cap. The `detached` arm therefore
received a substantially larger dose at every label, and the comparison in §2–§5 is between **two guidance
formulations at their declared settings**, not an isolated measurement of the denoiser Jacobian's effect.

Diversity across the three seeds falls under `composed` as strength rises (1L66_A: 0.873 → 0.798 → 0.699 →
0.397 Å; 1KN3_A: 0.703 → 0.637 → 0.584 → 0.403 Å) and rises under `detached` (1L66_A 0.895 → 0.948).
Guidance is pulling seeds toward a common answer; `detached` is scattering them.

## 7. Read against the pre-registered outcomes (§6)

The frozen §6, quoted:

> - **Structural benefit without geometry damage**, with `composed` beating both `unguided` and `shuffled`,
>   and distinguishable from `detached`: the method is worth a larger, pre-registered campaign.
> - **`composed` ≈ `shuffled`**: the effect is perturbation, not accessibility information. The line closes.
> - **`composed` ≈ `detached`**: differentiating through the denoiser adds nothing over the gradient already
>   implemented, at this cost. The line closes.
> - **Null or geometry damage**: this formulation stops **within the tested budget**.

Taken in order:

1. **Advancement criterion — NOT MET.** It is conjunctive and requires *structural benefit without geometry
   damage*. Geometry damage is present at every guided setting including the least damaging (§5), and the
   structural benefit is not supported at n = 6 (§2). The criterion fails on both conjuncts independently.
2. **`composed` ≈ `shuffled`? No.** Separated decisively at every strength on every measure, CIs excluding
   zero at n = 6. The perturbation explanation is ruled out.
3. **`composed` ≈ `detached`? No.** Also separated — but §7 of the spec established the doses are not
   equivalent (`detached` 0.05 moves the structure 0.685 Å against `composed` 0.05's 0.212 Å), so this
   clause does not fire partly for reasons of dose, not mechanism.
4. **Null or geometry damage — FIRES.** Geometry damage was observed at every setting tested.

**The frozen rule therefore covers this outcome: branch 4 applies and this formulation stops within the
tested budget.** An earlier version of this section claimed "§6 does not cover the observed outcome" and
declined to name a branch. That was wrong, and it is withdrawn (§0). The unanimous SASA improvement is a
secondary result; §6 nowhere makes an accessibility improvement capable of overriding a failed structural or
geometry criterion, and reading it as an ambiguity that licenses continuation was reading the rule to suit
the result.

Failure to meet the advancement criteria and the interesting secondary result are separate findings and are
recorded separately below.

## 8. What this establishes

1. The formulation **does transfer accessibility information into generated coordinates**: 6/6 proteins
   improve conventional SASA agreement against the matched control at 0.05 Å (mean −0.00455, CI
   [−0.00682, −0.00254]), while `shuffled` worsens it 6/6. The signal-versus-perturbation question is
   answered, and this is the pilot's firmest result.
2. **That improvement does not convert into backbone accuracy.** The best setting's ΔRMSD CI includes zero
   at n = 6, and excluding 1L66_A it is −0.0117 Å [−0.0293, +0.0083].
3. **Geometry damage is present at every strength tested**, including the lowest. There is no clean setting
   in this pilot.
4. **Within the tested range, more aggressive optimisation made everything except the objective worse.**
5. Consequently: **no demonstrated useful, geometrically acceptable improvement in prediction**, and §6
   branch 4 applies.

## 9. What this does not establish

- Nothing about the denoiser Jacobian's specific contribution. The doses are unmatched (`DENOISER_PILOT.md`
  §7) and the resulting sample displacement was never logged (§7c).
- Nothing about 1L66_A. Why one protein improves monotonically to −0.576 Å (seed-averaged) while five
  degrade is unexplained, and with n = 1 it is a lead, not a finding. It is **not** a licence to re-select
  the panel, and any follow-up must evaluate accuracy without selecting proteins around it.
- Nothing about Test A or Test B, which this pilot did not use. (They are not untouched overall: Stage 3
  inspected them and Stage 4 evaluated on them — see `stage4/rerank_candidates.py:38-40`.)
- Nothing about whether a geometry-preserving variant would do better. Constraining or preserving covalent
  geometry **changes the effective correction direction**, so that is a different method requiring its own
  pre-registration, not a repair of this one.
- That gradient guidance is impossible. §6 branch 4 stops *this formulation within the tested budget*, and
  §6 explicitly refuses to license escalating to a stronger optimiser aimed at the same signal.

## 10. Defect in the run harness

The per-step input-correction JSON is written to
`stage6/results/denoiser_gradient/integration_<entry>_rms<R>.json`, a path keyed only by entry and strength.
The three seeds therefore overwrote each other: **18 files survive where 54 were produced.** The per-run
`guided_steps_<entry>.csv` and `run.out` inside each run directory are intact and are where every delivered-
correction figure in §6 comes from, so no frozen measure is affected. The surviving JSONs are last-seed-wins
and must not be read as seed-averaged. Fixing the path is a change for a later run.

## 11. Closure, and this result's place in the Stage 6 record (2026-12-28)

### 11.1 The formulation is closed

Under `DENOISER_PILOT.md` §6 branch 4 — *"Null or geometry damage: this formulation stops within the tested
budget"* — **gradient-through-denoiser guidance as specified is closed.** Geometry damage at every tested
strength (§5); no structural benefit the six proteins support (§2). The advancement criterion is conjunctive
and failed on both conjuncts. No further runs of this formulation are licensed by the frozen spec, and §6
explicitly withholds a licence to escalate to a stronger optimiser aimed at the same signal.

### 11.2 Three complementary experiments, not three independent replications

| campaign | lever | what the lever preserves | conventional SASA agreement | information-specific? | structural benefit |
|---|---|---|---|---|---|
| χ (§2.5, §2.6) | side-chain χ torsions, 15 proteins, 1500 structures | Cα untouched by the correction | **−6.5%, 15/15 proteins**, CI [−0.00374, −0.00224] | yes — shuffled moved the *other* way | no |
| φ/ψ (§2.12) | backbone φ/ψ torsions, 15 proteins, 1500 structures | bond lengths/angles under its rotation masks | **not measured** | **no** at pooled level: `torsion − shuffled` = +0.0004 Å, CI **[−0.0548, +0.0418]** | no: +0.029 Å, CI spanning zero |
| this pilot | composed Cartesian input correction, 6 proteins, 180 structures | nothing — geometry damaged at every strength | −12%, 6/6 proteins, CI [−0.00682, −0.00254] | yes — shuffled worse 6/6 | no |

**These are not independent routes to the same negative**, and an earlier version of this section called them
that. They share the V2 objective, the same Stage 3 reference, the same sampler and an overlapping
development history. They are *complementary* experiments probing different levers against a common
objective, and their agreement is correspondingly weaker evidence than three independent replications would
be. The claim is withdrawn.

**The χ and φ/ψ rows must not be read across.** §2.5's conventional-SASA improvement is a result about the
**χ** lever. §2.12 reports only a ~1% V2-loss reduction for φ/ψ and **never measured conventional SASA**.
Whether a retained accessibility improvement survives a *backbone* geometry-preserving correction is
therefore **open**, not answered. An earlier version of §11.3 combined the two as though one experiment had
shown both; that is withdrawn.

**"Exactly preserved" was too strong.** The φ/ψ lever preserves the local geometry supported by its rotation
masks — it rotates rigid groups, so bond lengths and angles within what it moves are invariant to floating
point. It does **not** certify the final structure: the sampler continues to change coordinates after every
correction, and the lever's own docstring predicts the failure mode shifts from broken bonds to **steric
clashes**. §2.12 measured exactly that — zero peptide C–N outliers in 1500 structures, but Cα–Cα outliers
0.39 → 0.42 and clashes **1.55 → 1.76**, the guided arm marginally worse. Zero peptide outliers does not
establish that every bond, angle, ring closure and contact is correct.

**A null contrast is not equivalence.** `torsion − shuffled` = +0.0004 Å carries CI [−0.0548, +0.0418], which
permits effects of either sign up to ~0.05 Å. The supported statement is **"no demonstrated benefit at the
tested configuration"**, not that geometry-preserving guidance is refuted. §2.13's subgroup split sharpens
this rather than softening it: on the low-headroom subgroup `torsion − shuffled` is **+0.0379 Å, CI
[+0.0012, +0.0844]** — V2's direction does something specific, and what it does is damage well-predicted
structures.

### 11.3 What a composed-gradient constrained method would have to be

The generic proposal — protect covalent geometry and retry the same gradient — is already addressed for
structure by §2.12 at its tested configuration, and does not need rerunning on that argument alone.

The composed (through-denoiser) direction driving a constrained move is a **distinct candidate**, but it is
not obtained by plugging the new gradient into the existing torsion function, and the first draft of this
section implied it was. Three specific problems:

1. **Which geometry is guaranteed.** Rotating the *noisy input* `x_t` about torsions preserves **that noisy
   input's** geometry. It says nothing about the covalent geometry of the final clean structure, which is
   produced by the denoiser and the remaining sampler steps.
2. **Mixing coordinate spaces.** Taking the composed Cartesian gradient `Jᵀ∇_{x₀}L` and applying it as a
   torque on the clean prediction mixes a gradient taken in one space with a move made in another. That needs
   a mathematical justification, not an implementation.
3. **The cleaner formulation** is to parameterise the allowed move explicitly — `x_t(θ) = R(θ)·x_t` — and
   differentiate the composed loss with respect to `θ`. But this is **not a different first-order direction**:

       ∇_θ L(D(x_t(θ))) = J_{x_t(θ)}ᵀ · J_Dᵀ · ∇_{x̂₀}L

   At the unperturbed state that is exactly the composed Cartesian gradient **projected onto the correctly
   defined input-movement Jacobian**. Differentiating through the parameterisation is a clean implementation,
   not a new object. An earlier version of this section called it "a different object from projecting a
   Cartesian gradient onto torsions" — **withdrawn**. The real error it fixes is narrower: the earlier
   proposal projected an **input-space** gradient onto **clean-coordinate** torsions. Torsions defined on the
   input, with axes and masks taken from that same input, are mathematically consistent. They still do not
   guarantee valid final geometry.

   `R(θ)` must mean **articulated internal rotations**, not one global rigid rotation — a global rotation is
   degenerate here, since the accessibility loss is rotation-invariant and would carry no gradient.

**What does not justify it.** The cos(composed, detached) = **+0.267** figure is **one Phase 1 case** — one
protein, one step, σ = 1.0170 (`DENOISER_GRADIENT.md` §3) — not a panel measurement. And this pilot's
composed-beats-detached comparison is **dose-confounded**: `detached` 0.05 moved structures 0.685 Å against
`composed` 0.05's 0.212 Å (§6). Neither establishes that composed torsion guidance would outperform the
existing lever.

**What any pre-registration must declare in advance.** Preserved geometry and a retained accessibility
improvement are **necessary and insufficient**: §2.5 and §2.12 together show both can hold while structure
does not move. A declared, practically meaningful structural effect size is required before any expansion,
with a fixed compute budget, no post-result strength escalation, a panel fixed independently of 1L66_A,
protein-level inference, and intervals labelled **exploratory** at n = 6. The "excluding 1L66_A" dose-response
figures in §2 are **sensitivity analyses**, not general proof of harm.

### 11.4 The cheaper test, run first: does the accessibility benefit survive the backbone lever?

§11.2 left this open: §2.5's conventional-SASA improvement is a **χ** result, and the φ/ψ campaign never
measured conventional SASA. It needed no new structures. All 1500 φ/ψ campaign structures survive in
`/home/mlee116/stage6-runs/pools_torsion/`, and Stage 3's scorer had **already** computed conventional SASA
agreement for them (`ac_rel_mae_1.4`, `ac_sc_rel_mae_1.4`, `ac_error` in each arm's
`scores/candidate_scores.csv`). The question was answerable by reading files that already existed.

Paired per (protein, seed, sample), averaged per protein, bootstrapped over the 15 proteins — §2.5's method
exactly. **Pipeline validation:** this agrees with §2.12's Cα RMSD contrasts to three decimal places —
`torsion − control` **+0.029243** here against **+0.02919** reported, `torsion − shuffled` +0.00046 against
+0.00043 — and `control2 − control` is identically 0.00000.

The residual ~5×10⁻⁵ Å is **not** rounding or aggregation, and an earlier draft wrongly called this
agreement "to four decimals". The two figures come from **different RMSD computations**: §2.12's
`analyse_campaign.py:93-107` pairs on its own `rmsd` column over an intersected candidate index, while the
figures here read Stage 3's scorer column `rmsd_ca` from `candidate_scores.csv`. The two implementations use
different superposition and residue-mask conventions. Aggregation is ruled out as the cause: the pooled mean
over all 375 pairs and the mean of 15 per-protein means are **identical to six decimals** (0.029243, 25
candidates per protein, no missing rows, `coverage_ca` equal across arms). No further audit is warranted —
the discrepancy is ~0.2% of the value and ~0.1% of the contrast's own CI width (≈0.08 Å), and two
independent RMSD implementations agreeing to 5×10⁻⁵ Å is a stronger check than a single-path reproduction.

| metric | control | torsion | shuffled | torsion − control | 95% CI | proteins better |
|---|---|---|---|---|---|---|
| Relative SASA MAE | 0.04572 | 0.04558 | 0.04589 | **−0.00014 (−0.3%)** | [−0.00031, +0.00003] | 8/15 |
| Side-chain relative SASA MAE | 0.05751 | 0.05752 | 0.05773 | **+0.00001 (+0.0%)** | [−0.00032, +0.00033] | 6/15 |
| `ac_error` | 0.03586 | 0.03579 | 0.03595 | **−0.00007 (−0.2%)** | [−0.00023, +0.00009] | 9/15 |

**No demonstrated conventional-SASA improvement over control at this configuration.** Against §2.5's χ
result on the identical metric and panel:

| | χ lever (§2.5) | φ/ψ lever (here) |
|---|---|---|
| Relative SASA MAE | **−0.00296 (−6.5%)** | −0.00014 (−0.3%) |
| 95% CI | [−0.00374, −0.00224] | [−0.00031, **+0.00003**] |
| proteins better | **15/15** | 8/15 |

The χ effect is ~21× larger; the φ/ψ interval includes zero and the per-protein split is a coin toss. On
side-chain relative SASA the φ/ψ lever shows nothing measurable (+0.0%).

**Three limits on how far this carries.** The conclusion is narrower than the explanation:

1. It shows **no demonstrated improvement at the tested configuration** — not that an accessibility benefit
   *cannot* survive backbone guidance. The interval permits small effects of either sign.
2. It tested the **detached** gradient. It does **not** directly test composed-gradient torsions; it weakens
   the motivation for that experiment without settling it.
3. §11.3's chain-rule equivalence removes a claimed **mathematical novelty**. It does **not** make the
   composed and detached *directions* equivalent — they are measurably different.

**One caveat against reading this as a complete null.** `torsion − shuffled` on relative SASA MAE is
**−0.00031, CI [−0.00061, −0.00003]**, excluding zero, 10/15 proteins. So the correct reference direction
does carry *some* information the scrambled one does not — about **10× smaller** than χ's, and not enough to
separate the guided arm from the unguided control. Information-specificity and a useful improvement are
different claims, and only the first is supported here.

A plausible reading — **not established by these data** — is that conventional relative SASA is dominated by
side-chain packing, which the χ lever moves directly and a backbone-torsion lever reaches only indirectly.
Testing that is a separate question.

**Consequence for the proposed method.** The case for composed-gradient torsion guidance rested on carrying
the composed formulation's accessibility improvement onto a geometry-preserving lever. That improvement is
now measured on the backbone lever and is −0.3% with an interval spanning zero. Since §11.3 also establishes
that differentiating through the parameterisation yields the **same first-order direction** as projection,
the remaining argument is that a *better-aimed* gradient would do what a differently-aimed one did not —
which this project has no measurement supporting, and which the dose-confounded composed-versus-detached
comparison (§6) cannot supply.

### 11.5 Stopping decision (2026-12-28)

**Across the tested configurations, accessibility guidance sometimes improved agreement with the target
profile but did not demonstrate useful structural improvement with acceptable geometry. Further formulations
remain possible, but are not pursued within this project's current budget.**

No pilot specification and no technical-gate specification is drafted. The expected return is uncertain, the
structural benefits across χ, φ/ψ and composed formulations are unconvincing, and geometry remains
problematic in the one formulation that moved conventional SASA agreement most.

**A method can remain untested without being worth testing.** Composed-gradient constrained guidance is not
refuted by anything above — §11.4's three limits say precisely what is and is not settled. It is set aside
on expected return, not on impossibility.

**This is a budget decision, not a proof that residue-level accessibility guidance is impossible.** Nothing
here bounds what a different forward model, a different objective, or a different movement parameterisation
could achieve, and `DENOISER_PILOT.md` §6 already refused to license escalation toward the same signal on
the strength of a negative. Test A and Test B were not used in any Stage 6 run, though they are not blind
to the accessibility signal (`stage4/rerank_candidates.py:38-40`).

### 11.6 What the stopping decision does NOT rest on (2026-12-28)

Four arguments were offered in support of stopping that overreach. The decision in §11.5 stands on cost and
accumulated disappointing results; it does **not** stand on any of these, and they are corrected here so the
record does not carry them as settled.

| overreaching claim | correction |
|---|---|
| §2.16 "removes the surrogate-mismatch explanation" | It measures **finite-difference true-SASA descent under one torsion update procedure** on finished structures. It is a useful benchmark and a strong constraint on *that* route; it is **not a universal ceiling** on what a better forward model could buy under a different procedure. (Already recorded in `DENOISER_GRADIENT.md` §5 and `DENOISER_PILOT.md` §6.) |
| The 0.1205 Å pool gap (§2.9.1) bounds what guidance can achieve | It bounds **selection from an existing pool**, not **generation** of new structures — and generation is what guidance attempts. It also does not establish that only one protein in the set has a packing error; it shows one protein dominates the *available selection gain*. |
| The deterministic tail rules out particle steering | It rules out **ordinary stochastic branching at two of the three tested checkpoints** (σ≈1.0 and σ≈0.1, which have zero remaining noise injections). **Step 139 (σ≈10) retains 20 injections** and remains available under the existing sampler. Whether branching there is worthwhile is **untested**. |
| §2.16's S1 "refutes" pLDDT gating | S1 = −0.0052 Å, CI [−0.0499, +0.0389]. That is **no demonstrated subgroup interaction**, not a refutation. The interval permits effects of either sign. |

**Stopping can be justified by cost and accumulated disappointing results without proving every alternative
impossible.** That is the basis here. Each of the four alternatives surveyed — a geometric differentiable
SASA forward model, uncertainty-aware (tolerance-band) restraints, coordinated helix/domain movement, and
gradient-free particle steering at step 139 — remains **possible and untested or under-tested**. None is
pursued within this project's budget.

## 12. Diagnostic: does V2 produce a corrective gradient at the experimental structure? (2026-12-28)

Run as a **bounded diagnostic**, not a restart of Stage 6. It generates no structures and runs no sampler:
15 validation proteins already used by this project, their experimental structures, V2 as guidance builds it.
Script `stage6/scripts/v2_at_truth.py`; data in `stage6/results/v2_at_truth/`. **Interpretation was fixed
before the run** and is stated in the script's docstring.

Masks and preprocessing are those of `guide_diffusion.loss_atoms`: clipped `rel_1.4` reference,
`m = lmask & cmask`, side-chain centroid over non-backbone heavy atoms with a CA fallback for glycine.

**Two validity checks, of unequal strength.**

- *Zero-target identity (part 4).* Replacing the reference with **V2's own prediction at the experimental
  structure** gives loss **0.000e+00** and gradient **0.000e+00** in **15/15**. This validates a **limited
  identity** — that the loss and its gradient vanish when prediction equals target, as `2(out − target)·∂out/∂x`
  requires. It does **not** validate the implementation as a whole: the side-chain centroid map, the glycine
  fallback, the reference construction and the masks are all untested by it, because they cancel when the
  target is the model's own output. An earlier draft of this section called it validation of "the
  implementation"; that is withdrawn.
- *Reference-pipeline consistency.* Conventional SASA MAE of the experimental structure against the reference
  is **exactly 0**. This is the stronger check: it supports consistency with the reference pipeline, since
  residue indexing, masks and the probe radius must all align for an exact reproduction.

### 12.1 V2's loss and gradient at truth

| quantity | experimental structure | matched predicted candidate | ratio |
|---|---|---|---|
| `L_access_v2` | **0.003774** | 0.008825 | **0.428** |
| gradient, per-atom RMS of ‖∂L/∂x‖ | **2.2 × 10⁻⁵** | 3.0 × 10⁻⁵ | **0.730** |

Per protein the loss ratio averages **0.531** (range 0.125–0.823, 13/15 above 0.3) and the gradient-norm
ratio averages **0.740** (range 0.286–0.982). Per-residue residual MAE at truth is **0.048** with a small,
mixed-sign bias (−0.009 to +0.016) and Spearman **0.956–0.974**.

**V2's gradient at the experimental structure is not small, and it is not zero.** The direction is the
finding. The **0.730 norm ratio must not be read as a "73%-sized correction"**: guidance normalises the
gradient and prescribes a target displacement, so the applied correction's size is set by the strength
schedule, not by ‖g‖. What the ratio does show is that the gradient at truth is of the same order as the
gradient at a structure that is genuinely wrong — there is no vanishing of the correction where none is
needed. An earlier draft implied a correction "of comparable magnitude"; the comparable quantity is the raw
gradient, not the delivered correction.

(`3T6P_A`, the failed fold, is the clean counter-case: its *candidate* loss is 0.0279 against 0.0035 at
truth — an 8× separation. V2 does detect gross error; the issue is the residual it reports when there is
none.)

### 12.2 Stepping along −g from the experimental structure

Steps are per-atom RMS displacements along the normalised negative gradient. The structure starts **at**
truth, so any Cα displacement is movement away from it.

| ε (Å, per-atom RMS) | Cα displacement (Å) | Δ`L_access_v2` | conventional SASA MAE | proteins worse | Δ Cα bond outliers | Δ peptide outliers |
|---|---|---|---|---|---|---|
| 0.01 | 0.022 | −2.71 × 10⁻⁴ | **0.00110** | **15/15** | +2.1 | 0.0 |
| 0.02 | 0.044 | −5.21 × 10⁻⁴ | **0.00200** | **15/15** | +7.9 | 0.0 |
| 0.05 | 0.109 | −1.14 × 10⁻³ | **0.00465** | **15/15** | +37.5 | 0.0 |
| 0.10 | 0.218 | −1.80 × 10⁻³ | **0.00886** | **15/15** | +81.9 | 0.0 |

**Read this correctly.** Conventional SASA error starts at **exactly zero**, so any displacement whatever can
only leave it unchanged or worsen it. "15/15 worse" is therefore **not** evidence of a bad direction — it is
near-automatic. The "proteins worse" column is reported for completeness and carries little weight.

**The informative observation is the pairing**: V2's loss **decreases monotonically** while agreement with
the reference it is supposed to approximate **deteriorates monotonically**. Descending the surrogate moves
away from the quantity the surrogate exists to predict. At 0.218 Å of Cα movement that costs 0.0089 of
conventional SASA error, roughly 19% of the ~0.0457 total a typical predicted candidate carries.

**Two limits on how far these perturbations transfer.** They are unconstrained Cartesian steps, so they
damage covalent geometry (Cα bond outliers +81.9 at the largest step); real guidance operates inside the
sampler, which continues to act on the structure afterwards. These steps therefore demonstrate a property of
the **loss surface**, not a prediction of in-sampler behaviour.

### 12.3 What this does and does not show

**Shows: local surrogate inconsistency, directly.** V2's minimum is not at the experimental structure, and
its descent direction there points away from both the truth and from better conventional accessibility
agreement. Exact matching of every predicted accessibility value therefore has a built-in incentive to
distort structures that are already correct — the mechanism §2.9.3 inferred from outcomes (the oracle step
harming accurate proteins, +0.0349 Å, 1/10 better) measured here at its source.

**Does not show** that uncertainty-aware or tolerance-band guidance would improve predictions. A nonzero
gradient at truth identifies a defect in the loss; it does not establish that removing the defect produces
better structures. That is a separate empirical question, and the three campaigns in §11.2 are a standing
caution against assuming the answer.

**Does not explain §2.16's oracle harm.** That experiment descended the **true** Shrake–Rupley gradient with
**no V2 surrogate in the loop**, and still degraded structures beyond ~0.25 Å. Its finite-step degradation
and V2's local inconsistency are **distinct mechanisms**, and this diagnostic does not unify them.

**Does not certify V2 anywhere else.** This is one panel of 15 proteins at their experimental structures.

### 12.4 Conclusion

**V2 retains substantial residual error and a nonzero coordinate gradient at experimental structures.
Unconstrained descent reduces its own loss while worsening conventional SASA agreement and geometry. This
demonstrates local surrogate inconsistency, but does not establish that correcting it would improve guided
prediction.**

The practical value is narrower than a route forward: it gives a concrete, measured reason **not to read a
falling V2 loss as better structural accuracy** — the rule §5 states and §4 observed across arms, now with a
mechanism behind it.

**No campaign follows from this result.** The stopping decision in §11.5 stands. A nonzero gradient at truth
is not by itself a reason to resume: it motivates a *specific* experiment that would need separate approval,
pre-registration and a declared structural effect size, and it does not change the fact that §2.16 measured
§2.16's −0.0075 Å, which is a **conventional-SASA numerical benchmark under finite-difference torsion
descent** — not an upper bound on what any forward model can buy.
