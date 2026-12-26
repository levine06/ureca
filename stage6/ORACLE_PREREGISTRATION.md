# Stage 6, oracle-ceiling experiment: does the accessibility objective carry enough information to improve a structure?

**Pre-registration.** Written and committed **before** any structure, MSA or probe output for this experiment exists.
Everything below is fixed in advance: the proteins, how they were chosen, the structures, the probe parameters, the
subgroup split, the endpoints, the tests, and what each outcome means.

If anything here has to change once data exist, the change goes in a dated section at the bottom saying what changed
and why, rather than being edited silently into the text above.

## 1. Why this experiment

Stage 6 ran two guided-diffusion campaigns and both were negative. The write-up ([RESULTS.md](RESULTS.md))
closes one of the two explanations and leaves the other open.

**Closed: delivery.** Only 4–9% of the accessibility gain guidance applies survives to the final structure (§2.14).
That looked like the binding constraint, so §2.15 moved the guidance window into the band where corrections survive
best. Delivery rose about 30% and accuracy got significantly *worse* (`late_extend − torsion` = +0.0215 Å
[+0.0112, +0.0321], better in 0 of 15 proteins). Across the three guided arms the RMSD penalty tracks **displacement**
(Spearman +0.354, p = 0.017), not delivered objective. Scheduling is not the lever.

**Open: whether the objective is worth descending at all.** Stage 6's guidance used V2, a learned forward model whose
φ/ψ gradient agrees with the true one at cosine +0.4405. A natural reading of the negative is "V2 is too blunt, improve
the forward model" — which is Stage 5 work with an obvious path. But that reading is only worth acting on if a
*perfect* forward model would have worked.

§2.9.3 tested exactly that on the 15 validation proteins, using real SASA and a finite-difference gradient (the
"oracle"), and found the objective does point the right way — but weakly, and only where the structure has room to
improve. That result is the entire basis for any further work on this programme, and it rests on 15 proteins that
had already been used to fit the guidance fraction, build the Stage 4 reranking weight, and run two campaigns.

**This experiment re-tests it once, properly, on 75 proteins that no previous stage has touched.**

## 2. What is already settled, and what is not

Settled, and used here to fix the design rather than to be re-derived:

| finding | source | value |
| --- | --- | --- |
| oracle − random, all proteins, 0.50 Å step | §2.9.3 | −0.0719 Å, sd 0.1190 over 15 proteins |
| oracle − random, baseline error ≥ 1 Å | §2.9.3 | −0.1563 Å (n=5) against −0.0297 Å (n=10) |
| oracle alone, baseline error ≥ 1 Å, 0.50 Å step | §2.9.3 | −0.0952 Å [−0.160, −0.030], 5/5 proteins |
| oracle alone, baseline error < 1 Å, 0.25 Å step | §2.9.3 | +0.0349 Å, 1/10 better — harm |
| cosine(V2 direction, oracle direction) | §2.9.4 | +0.4405, range −0.187 to +0.730 |
| the step optimum, and overshoot beyond it | §2.9.3 | best at 0.50 Å; flat at 1 Å, reverses at 2 Å |

Not settled, and what this experiment decides: whether any of the above survives on proteins chosen without reference to
them. §2.9.3's subgroup split was five proteins. §2.13's headroom analysis, which depends on the same split, is
recorded in Stage 6 as "the weakest evidence in Stage 6 ... a direction to test, not a result".

**This is a confirmation experiment, not an exploration.** All 75 proteins are spent in one run. Nothing is held back,
because nothing remains to be tuned: the threshold rule, the endpoints, the step ladder, the direction of every
predicted effect and its approximate magnitude are all fixed above, from data that is already spent.

## 3. Question

On proteins never used in this project, does descending the **true** accessibility objective in φ/ψ space move a
predicted structure closer to the experimental one — and does the benefit depend on how wrong the structure was to
begin with?

The oracle is a **ceiling experiment, not a candidate method.** It is unusable in practice: real SASA is not
analytically differentiable, so its gradient costs 2 × n_torsions full SASA evaluations (~1,000 for a 250-residue
protein), and the target is computed from the experimental structure. Its purpose is to bound what any forward model
could achieve, including one far better than V2.

## 4. Design

### 4.1 Proteins

[datasets/spares.csv](datasets/spares.csv), **75 proteins**, built by [build_spares.py](scripts/build_spares.py) from
`stage1/datasets/filtered_candidates.csv` with no reference to any outcome:

1. Start from the 295 filtered Stage 1 candidates.
2. Drop the 85 in development, validation, test A or test B → 210 remain.
3. Drop any protein in a sequence cluster that any split touches → **175 in 75 clusters**.
4. Take **one protein per cluster**, preferring (a) memorisation-resistant status, (b) best resolution, (c) shortest.

| property | value |
| --- | --- |
| n | 75, one per sequence cluster |
| length | 93–376 residues, median 230 |
| resolution | median 1.76 Å |
| released after the 2021-09-30 training cutoff | 66 of 75 |
| `no_similar_hit` (post-cutoff, no near-identical pre-cutoff homolog — Test B-like) | 14 |
| `not_applicable_pre_cutoff` (pre-cutoff, plausibly in training — like validation) | 9 |
| `similar_hit` (post-cutoff but with a pre-cutoff homolog — Test A-like) | 52 |

Memorisation status is **recorded, not selected on**. It is a covariate for the Section 6 descriptive analysis. It
cannot confound the primary endpoint, because every contrast is paired within a protein: the oracle and random arms
act on the *same* candidate structure, so anything about how that structure was obtained cancels.

Test A and Test B remain untouched and are not used here.

### 4.2 Structures

One unguided OpenFold3 rollout per protein, `--step-rms 0`, seed 42, 5 diffusion samples, same checkpoint and code
revision as Stage 6's campaign. MSAs from the ColabFold server, cached by sequence SHA-256, one request per protein.

Truth accessibility (`rel_1.4`) and the experimental coordinates come from
`stage3/truth_accessibility/compute_truth_accessibility.py` run on `datasets/spares.csv`, with the same probe radius
(1.4 Å), point count (1000), and masking rules as every earlier stage.

### 4.3 The probe

[scripts/gradient_probe.py](scripts/gradient_probe.py), unchanged except for a `--truth-dir`
argument so it can read this experiment's truth files. Per protein:

- the **first 3 candidates** by sorted filename, as in §2.9;
- the φ/ψ gradient of the true objective by central finite differences, ±0.5°;
- three directions: `oracle` (−g/|g|), `random` (seeded from the candidate filename), and `v2`;
- six step sizes: **0.05, 0.10, 0.25, 0.50, 1.00, 2.00 Å** of Cα displacement, each reached by bisection on the
  torsion scale to within 3%;
- endpoint: `d_rmsd = rmsd_after − rmsd_before`, Cα RMSD to the experimental structure, Kabsch-superposed.

Negative `d_rmsd` means the step improved the structure.

### 4.4 The subgroup split

Declared here, computed from predictions **before** any probe runs, and frozen in
`datasets/subgroups.csv` with a git commit that precedes the first probe output.

> **Split variable: mean pLDDT** of the protein's 5 control samples, as reported by OpenFold3.
> **Primary split: the median** over the 75 proteins → two groups of 37 and 38.
> Low pLDDT = "hard" = predicted to have headroom. High pLDDT = "easy".

pLDDT is used rather than measured baseline RMSD for the reason §2.13 gives: it is available at inference without an
experimental structure, so it is the criterion a deployed system could actually use, and it is not the outcome
variable. A median split is used rather than an absolute threshold because the pLDDT distribution of these 75
proteins is unknown, and a fixed cut could produce a badly lopsided split and lose the power this design depends on.

**Pre-specified guard.** If fewer than 15 of the 75 proteins turn out to have baseline Cα RMSD ≥ 1.0 Å, the set
failed to supply headroom, the primary endpoint is reported as **uninformative rather than negative**, and the
conclusion is about the dataset, not the hypothesis.

## 5. Endpoints, tests and predictions

All contrasts are **paired within a protein**: per protein, average over its 3 candidates, then bootstrap over
proteins (percentile, 10,000 resamples, seed 0), exactly as §2.9.3. No absolute RMSD is averaged across proteins.

### Primary

> **P1. Does a perfect gradient improve hard structures?**
> `oracle d_rmsd` on the low-pLDDT group, at the **0.50 Å** step.
> **Predicted: negative.** §2.9.3 gives −0.0952 Å [−0.160, −0.030] on its 5 high-headroom proteins.
> **Passes** if the 95% CI lies entirely below 0.

> **P2. Is the improvement specific to accessibility, not to displacement?**
> `oracle − random` on the low-pLDDT group, at the **0.50 Å** step.
> **Predicted: negative,** around −0.156 Å.
> **Passes** if the 95% CI lies entirely below 0.

P1 and P2 are **co-primary and both must pass.** P1 alone would not distinguish a real gain from regression to the
mean; P2 alone could be satisfied while the oracle step still makes structures worse in absolute terms, which would
be useless for guidance.

### Secondary

> **S1. The headroom interaction.** `(oracle − random)` on low-pLDDT minus the same on high-pLDDT, at 0.50 Å.
> **Predicted: negative,** around −0.127 Å. This is the first independent test of the §2.13 headroom claim.

> **S2. Harm on well-predicted structures.** `oracle d_rmsd` on the high-pLDDT group at the **0.25 Å** step.
> **Predicted: positive** (around +0.035 Å), replicating §2.9.3's finding that a push costs accuracy when the
> structure is already close.

> **S3. Step response.** P1 and P2 repeated at all six steps. **Predicted:** `oracle − random` grows monotonically in
> magnitude with step size, while `oracle` alone is best near 0.50 Å and reverses by 2.00 Å.

> **S4. V2's direction out of distribution.** cosine(V2 gradient, oracle gradient) over all 75. **Predicted: positive
> and below +0.4405.** V2 was fitted on the 30 development proteins; every protein it has been measured on so far is
> pre-cutoff and from the same screening round. 66 of these 75 are post-cutoff. Descriptive — no decision rides on it.

### Not endpoints

Guided diffusion is **not** run in this experiment. No campaign, no condition tables, no reranking. The probe acts on
finished structures with no sampler involved, as in §2.9.

## 6. Decision rules

| outcome | reading | what follows |
| --- | --- | --- |
| **P1 and P2 both pass** | The objective carries real information about structure, confirmed out of sample. Stage 6's negative is attributable to the forward model and the delivery mechanism, not to the premise. | Forward-model work (Stage 5) has a defined ceiling worth aiming at. S1 then says whether gating by predicted confidence is required. |
| **P2 passes, P1 fails** | The oracle direction beats random, but a step of this size still makes structures worse. The information exists; the lever cannot exploit it. | The programme needs a different lever or a smaller dose, not a better forward model. Re-examine the step response (S3) before anything else. |
| **P1 passes, P2 fails** | Indistinguishable from regression to the mean. | Treat as a null. |
| **Both fail, and the headroom guard is satisfied** | **A perfect forward model does not help.** No amount of Stage 5 work can rescue accessibility-guided diffusion as formulated. | The programme ends on a strong, general negative: the objective, not our approximation of it, is the limit. Write up and stop. |
| **Fewer than 15 proteins with baseline RMSD ≥ 1 Å** | The set has no headroom. | Uninformative. Report as a dataset failure; do not read it as evidence either way. |

A result that lands between these — for instance P1 passing with a CI that touches zero — is reported as the number
it is, with the interval, and is not rounded into a verdict.

## 7. Power

Per-protein standard deviations measured from the existing 15-protein probe
(`stage6/results/gradient_probe_v2/`), so these are this probe's own variances, not borrowed:

| endpoint | effect | per-protein sd | n needed, 80% power, α = 0.05 | n available |
| --- | --- | --- | --- | --- |
| oracle − random, all (0.50 Å) | −0.0719 | 0.1190 | **21** | 75 |
| oracle − random, all (0.25 Å) | −0.0369 | 0.0617 | **22** | 75 |
| interaction, hard vs easy (0.50 Å) | −0.1266 | 0.1055 pooled | **11 per group** | ~37 per group |
| interaction, hard vs easy (0.25 Å) | −0.0605 | 0.0562 pooled | **14 per group** | ~37 per group |

The requirement is near-constant across step sizes because the effect and its spread scale together.

Two caveats kept deliberately in view. These sd estimates come from 15 proteins, so each is uncertain by roughly a
factor of two, putting the requirement somewhere between ~6 and ~90; 75 covers that range. And the subgroup sds come
from groups of 5 and 10, so the interaction estimate is the softest number in the table.

This is the design's main advantage over the alternative of another V2 campaign on the same proteins, which
[RESULTS.md §2.13](RESULTS.md) shows would need ~280 proteins against the 75 that exist.

## 8. Known limitations, fixed in advance

- **Synthetic target.** `rel_1.4` is computed from the experimental structure, not measured by CpK/tetrazine
  labelling. This experiment bounds what perfect accessibility *information* buys; real measurements carry noise, partial
  coverage and chemistry-specific biases that would reduce it further. The ceiling measured here is optimistic.
- **Single seed, 3 candidates.** Matches §2.9 for comparability. Within-protein sampling noise is not characterised.
- **One lever.** φ/ψ torsions only. χ was disqualified for backbone work in Stage 6 (§2.7); Cartesian strains bonds.
- **Static structures.** The probe takes one step on a finished structure. It is deliberately easier than guidance:
  no sampler competes with the step, and the gradient is exact. **Passing is necessary, not sufficient**; failing is
  close to decisive, which is why this is the experiment worth running.
- **pLDDT is an imperfect proxy for headroom.** It is chosen for being available at inference, not for being the best
  available predictor of error. The rmsd0 split is reported alongside as a secondary, for comparability with §2.9.3.
- **Three memorisation regimes mixed.** 52 of 75 have a near-identical pre-cutoff homolog. Paired contrasts make this
  harmless for the endpoints, but it means the baseline error distribution is not that of a clean post-cutoff set.

## 9. Deviations

**2026-12-25 — analysis script written after the data landed.** The 75-element probe array finished
sooner than projected, so `oracle_analysis.py` was written after the probe output existed on disk rather
than before. It was written from Sections 5 and 6 of this document and the known column schema of
`gradient_probe.py`, without inspecting any value in the output; the endpoints, subgroup split, step
sizes, bootstrap seed and decision rule it implements are those registered above and were not altered.
This is nonetheless a weaker guarantee than a script frozen before the run, and it is recorded as such.

**2026-12-25 — S3 under-implemented, then corrected.** The first version of `oracle_analysis.py`
bootstrapped only `oracle − random` (P2) at each of the six steps. Section 5 defines S3 as *"P1 and P2
repeated at all six steps"*, so the P1 half was missing. The script was corrected to bootstrap both and
the analysis rerun (PBS jobs 4226591, then 4226594). The correction materially changed the conclusion:
P1 passes at 0.05 Å and 0.10 Å, which the first run could not have shown. No endpoint definition was
changed — the fix brought the implementation into line with the registration.

**2026-12-25 — S1's independence is weaker than registered.** Section 5 describes S1 as the first
independent test of §2.13's headroom claim. With the split frozen, Spearman(mean pLDDT, baseline RMSD) on
these 75 proteins is −0.724, so the pLDDT split is close to a split on baseline error itself and S1 is not
independent of the quantity it tests. This is a property of the dataset, not a change to the design; it is
recorded because the registered description of S1 overstates its independence.

**2026-12-25 — the registered primary step was a poor choice, and the registration is honoured anyway.**
P1 and P2 were registered at 0.50 Å. The step response (S3) shows the sign of P1 flips between 0.25 and
0.50 Å, so the primary endpoint sits past the useful dose window. The pre-registered P1/P2 results are
reported as the primary outcome regardless, with S3 reported alongside as the registered secondary that
locates the window. The −0.0075 Å figure quoted in RESULTS.md §2.16 comes from S3, a secondary endpoint,
and is labelled as such.
