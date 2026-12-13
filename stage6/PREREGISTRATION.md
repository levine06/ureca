# Stage 6 validation campaign: pre-registration

Written **before** the campaign is run, and committed before any of its results exist. Everything below is fixed in
advance: the arms, the pools, the parameters, the analysis set, the endpoints, the tests and the decision rules.

Two things are being decided here and they have different standards of evidence, so they are stated separately.

1. **The deliverable** — the A-E condition tables and the comparisons between them. This is what Stage 6 is for.
2. **The mechanism question** — whether any difference between the guided and unguided pools is attributable to
   accessibility *information*. This rides on an effect of about 0.003 A against a paired noise level of 0.004 A,
   small enough that choosing the analysis after seeing the data would decide the outcome, which is why it is fixed
   here too.

If anything here has to change once the data exist, the change goes in a dated section at the bottom saying what
changed and why, rather than being edited silently into the text above.

## Question

Does accessibility-guided generation (C) beat normal OpenFold3 (A), and does guided-plus-reranking (D) beat
reranking alone (B)? And if any of those differences are real, are they attributable to accessibility information
rather than to side-chain perturbation of any kind (E)?

## What is already settled, and what is not

Pilots 1-6 established (see [DEVELOPMENT.md](DEVELOPMENT.md) for the numbers): the Cartesian lever strains bonds linearly and is
disqualified; backbone phi/psi guidance preserves geometry exactly yet degrades structures monotonically on both pilot
proteins; the v1 surrogate gives side-chain torsions exactly zero gradient; the v2 model halves the validation MAE and
raises between-candidate ranking from +0.19 to +0.73 median Spearman; and under `--lever chi --model v2` the objective
falls 2.1-2.6x at zero geometric cost while RMSD improves by 0.0033 A on both pilot proteins.

That last number is **not** a result. It rests on 2 structures per arm on 2 proteins. This campaign exists to decide it.

## Design

| | |
| --- | --- |
| Proteins | the 15 **validation** proteins (`stage1/datasets/validation.csv`). Development was used to fit v2 and to select the guidance fraction; test A/B remain untouched. |
| Seeds | 42, 7, 123, 2024, 31337 — the five Stage 3 seeds |
| What one element fixes | node and CPU model, code revision, checkpoint, MSA file, thread count, environment, seed |
| What it does **not** fix | threaded floating-point reduction order, allocation, per-process state — measured by `control2` |
| Samples | 5 per seed, so **25 candidates per pool per protein**, matching Stage 3's pool size |
| Arms | `control`, `control2`, `chi`, `shuffled` (below) |
| Sharding | one array element per (protein, seed): all four arms run in the **same job on the same node**, as every pilot since pilot 4 |

### Arms, and the conditions they feed

- **`control`** — `--model v2 --step-rms 0`. Identical code path, zero displacement. This is the **regenerated
  unguided pool**, and it supplies **both A and B** of the deliverable: A is that pool under the confidence rule, B is
  the same pool under the combined rule. Nothing is generated for B.

  It is regenerated rather than reused because the committed A/B tables are Stage 4's candidates, and [DEVELOPMENT.md](DEVELOPMENT.md#step-1-log-the-loss-during-diffusion)
  records that reruns differ from those originals even at the same seed — different code revision, different
  checkpoint load, different MSA. Reusing them would mean C was compared against a pool produced under conditions that
  no longer exist, so any difference would confound guidance with everything else that changed in between. Regenerating
  makes all five conditions come out of **one campaign, one code revision, one checkpoint, the same MSAs, the same five
  seeds and the same 25 samples per pool**, so the only thing that differs between A/B and C/D/E is the guidance hook.

  The committed 85-protein A/B tables are kept and reported as the wider baseline; they are not the control.
- **`chi`** — `--model v2 --lever chi --schedule relative --relative-fraction <selected> --guide-fraction 0.3
  --repair-steps 20`. Feeds **condition C** (confidence rule) and **condition D** (combined rule, same pool).
- **`control2`** — byte-identical settings and seed to `control`, contributing to **no condition table**. It measures
  what running in one element does *not* control. Same node, same checkpoint, same MSA, same seed, so any difference
  between the two controls is irreducible run-to-run nondeterminism rather than an experimental effect, and
  `control2 − control` is the floor that `chi − control` has to clear to mean anything. Measured, not assumed.

- **`shuffled`** — identical to `chi` plus `--shuffle-seed <sampling seed>`, which permutes the reference accessibility
  among scored residues. The gradient then carries no real accessibility signal while every other part of the run is
  unchanged. Feeds **condition E**.

The shuffled arm is what makes a positive result interpretable. Without it, a small improvement cannot be
distinguished from what any mild side-chain perturbation would do.

### Fixed parameters, and why they are fixed

`--relative-fraction` is **selected on development proteins** by `stage6/jobs/submit_fraction_select.pbs` and
`stage6/scripts/select_fraction.py`, under the rule stated in that script's docstring, before this campaign is submitted. The
campaign reads the chosen value from `chosen_fraction.json` rather than having it retyped, and refuses to start if the
selection has not been made. Development was already spent fitting the v2 model and never appears in the A-E tables, so
this leaves **all 15 validation proteins clean** — which is why there is no excluded subset in this version of the
protocol. Pilot 6's fraction, chosen on two validation proteins, is not used.

`--guide-fraction 0.3` and `--repair-steps 20` carry over unchanged from pilots 4-6. Lambda in
`build_condition_tables.py` stays at the frozen 0.1 — a *selection* weight, unrelated to guidance step size.

### What the development selection actually found

Run before this campaign, on 8 development proteins x 2 seeds x 2 samples (160 structures). Recorded here because it
changes what this campaign should be expected to show, and because writing it down afterwards would be worthless:

| fraction | mean paired delta RMSD | 95% CI | `L_access_v2` | peptide outliers |
| --- | --- | --- | --- | --- |
| control | — | — | 0.00713 | 0 |
| 0.5 | +0.00210 | [−0.00174, +0.00813] | 0.00660 | 0 |
| 1.0 | +0.00094 | [−0.00302, +0.00522] | 0.00615 | 0 |
| 1.5 | +0.00100 | [−0.00394, +0.00598] | 0.00570 | 0 |
| 2.0 | +0.00174 | [−0.00453, +0.00784] | 0.00527 | 0 |

Three things follow.

1. **The lever and the objective both work.** `L_access_v2` falls monotonically with the fraction, 26% at 2.0, with
   zero geometry outliers at every setting. Guidance is doing exactly what it was built to do.
2. **It does not improve structures.** Every fraction is slightly *worse* than control in mean paired delta, and every
   interval spans zero. Pilot 6's −0.0033 A on two validation proteins does not reproduce on eight development
   proteins. The pre-specified null branch fired: fraction 1.0 is carried forward **unselected**, not chosen.
3. **Pilot 6's noise estimate was optimistic by 2.7x.** The measured paired within-protein sd is **0.0117 A**, not the
   0.0043 A that two proteins at two structures suggested. The pairing gain is real and large (17-fold against an
   unpaired spread of 0.195 A),
   but the absolute noise floor is higher than planned against.

**Power, restated with measured numbers.** At 25 paired structures per protein the per-protein mean has sd about
0.0023 A; the between-protein component, after subtracting sampling noise from the development spread, is about
0.0025 A, giving roughly 0.0034 A per protein and a standard error near 0.0009 A over 15 proteins. The campaign can
therefore resolve an effect of about **0.0035 A** — close to the size pilot 6 reported, so the test is not hopeless,
but any effect it can detect is well inside the 0.01 A tolerance at which Stage 4 calls an RMSD change "unchanged".

This is stated in advance so that a null mechanism result is read as what it is — the expected outcome of a
well-powered test of a small effect — and not as a campaign that went wrong.

## Analysis set

**All 15 validation proteins.** No protein in this set informed any parameter used to generate it.

## Endpoints

### Primary: the condition tables

Built by `stage6/scripts/build_condition_tables.py`, the same code path as the committed A and B tables, so any difference
between conditions is a difference in the experiment and not in the tabulation. Per-protein outcome is the mean RMSD
over the tied winners under that condition's rule, exactly as for A and B.

Reported comparisons, each as a per-protein difference over the 15 proteins with a bootstrap interval on the median
and the mean, using Stage 4's estimator:

| comparison | asks |
| --- | --- |
| B − A | does accessibility reranking help, on a freshly generated pool? (the Stage 4 question, re-asked under current conditions) |
| C − A | does guided generation beat unguided generation under the confidence rule? |
| D − B | does guidance plus reranking beat reranking alone? |
| D − C | does reranking still add anything once the pool is already guided? |
| E − A | does perturbation carrying no accessibility signal change anything? |
| C − E | is any gain attributable to accessibility *information* rather than to perturbation? |

All five conditions come from the same campaign, so every one of these is a within-run comparison. A and B here are
the **regenerated** tables; the committed 85-protein A/B remain as the wider baseline and `B − A` is also a check that
the regenerated pool reproduces Stage 4's qualitative finding.

`|RMSD difference| <= 0.01 A` counts as **unchanged**, Stage 4's tolerance. Counts of better / unchanged / worse are
reported alongside every interval, because the Stage 4 baseline showed a mean that moved while the median did not.

### Secondary: the paired mechanism contrast

`stage6/scripts/analyse_campaign.py`. Paired delta = `rmsd(chi) − rmsd(control)` on `(protein, seed, sample)` — the same seed
and sample index generated in the same job — averaged per protein, bootstrapped over **proteins**, 10,000 resamples,
95% percentile interval. Pairing is what makes an effect this small measurable at all: the measured paired standard
deviation is 0.0117 A against an unpaired within-protein spread of 0.195 A, a 17-fold reduction. Negative means
guidance helps.

This is a per-structure measurement, not a per-condition one: it asks whether guidance moves structures towards the
truth, independently of whether any selection rule then picks them.

Four contrasts are computed, and **`control2 − control` is evaluated first** because it decides whether the others can
be read at all:

| | contrast | asks |
| --- | --- | --- |
| 0 | `control2 − control` | **the noise floor.** Two runs identical in every setting and seed. |
| 1 | `chi − control` | does guidance change structures? |
| 2 | `chi − shuffled` | is any change attributable to accessibility information? |
| 3 | `shuffled − control` | does mere perturbation change structures? |

Proteins are the unit of replication because structures within a protein are not independent.

## Decision rules

Stated in advance, with every outcome named.

**Deliverable.** The A-E tables and their comparisons are reported whatever they show. A null result is a result: the
tables are the Stage 6 output either way, and "guidance changes nothing a selection rule can exploit" is a finding
about the method, not a failure to produce one.

**Mechanism.**

- **Read the floor first.** If `control2 − control` does not span zero, run-to-run nondeterminism is on the scale of
  the effect under test. In that case the paired design does not measure what it was built to measure, and contrasts
  1-3 are reported as **uninterpretable** rather than presented anyway. That is a finding about the measurement, and
  it is stated here so that an inconvenient floor cannot be discovered and then left out.
- **Guidance works** only if the paired `chi − control` interval excludes zero in the improving direction **and**
  `chi − shuffled` excludes zero in the improving direction. Both are required.
- If the first holds but the second does not, the effect is **perturbation, not accessibility** — the objective is not
  doing the work, and the honest conclusion is negative.
- If the first does not exclude zero, guidance does not improve structures at this parameterisation, and the campaign
  is the falsification: best available model, best available lever, no geometry confound, a step size chosen on
  independent data.

A result that is statistically clear but smaller than 0.01 A is reported as statistically detectable and practically
negligible, not as an improvement.

**Test A/B stay untouched.** They are run only as a single confirmatory campaign with every parameter frozen as above,
and only if this campaign is positive. If it is negative there is nothing to confirm, and spending the only clean
held-out split on a negative result would remove the one way left to check a later positive one.

## Scoring the generated pools

`build_condition_tables.py` consumes a `candidate_scores.csv` with `rank_score` (OpenFold3 confidence), `ac_error`
(accessibility error, the reranking input) and `rmsd_ca` (evaluation only). Those columns do not come out of the
generation run; each pool must be passed through `stage3/scoring/score_candidates.py`, the same scorer that produced
the committed A/B tables, so the three pools are scored by the same code as the baseline and no condition gets a
scoring path of its own.

Each of the three pools is scored separately and independently by `stage6/scripts/score_pools.py`
(`stage6/jobs/submit_score_pools.pbs`), producing three `candidate_scores.csv` files, which are then the pools A/B, C/D and
E are built from. That script only collates and dispatches: it symlinks each arm into the layout the scorer expects
and runs the committed Stage 3 scripts unmodified, so the scorer reads the exact bytes the campaign produced and no
metric is recomputed with new code.

## Secondary measures

Reported for completeness, not used for any decision: `L_access_v2` and `L_access` (v1) per arm, so it is visible
whether guidance reduced the objective it was given; Ca-Ca and peptide C-N outlier counts and clash counts; radius of
gyration; and the achieved displacement from control.

**Geometry gate, fixed in advance:** any structure with a non-zero peptide C-N outlier count is flagged in the output
and reported, never silently dropped. Pilot 6 produced zero such outliers under the chi lever, so this is expected to be
vacuous; it is stated so that a change in that behaviour cannot be quietly absorbed.

## Known limitations

- **v2's type parameters were fitted on development proteins**, and the guidance fraction was selected there too.
  Validation is held out for both, but v2 is not a blind model with respect to the broader dataset.
- **Validation has been used before** in this project, for Stage 4's lambda and Stage 5's v1 metrics. A genuinely clean
  confirmation needs test A or B, which is why they remain untouched.
- **15 proteins is a small sample for a bootstrap** and the intervals will be wide. This is a property of the split,
  not a choice made here.
- **The mechanism contrast is expected to be null.** Development found no fraction that improves on control, and the
  effect size the campaign can resolve sits below the tolerance at which an RMSD change is called meaningful. The
  campaign is still run because the A-E tables are the deliverable and the selection-rule questions (does reranking
  help on a guided pool?) are not the same question as per-structure RMSD.
- **One unexplained timing outlier.** 5JJO_A's staging rollout took 6467 s against the ~400 s its size predicts, not
  explained by MSA size. It is a cost anomaly, not a correctness one; the walltime is set to absorb it.
- The chi lever cannot move the backbone, so it cannot fix a wrong fold. This campaign tests refinement, not folding.

## Commands

```bash
qsub stage6/jobs/submit_stage_dev_msas.pbs                # development MSAs for the fraction selection
qsub stage6/jobs/submit_fraction_select.pbs               # 16 elements: 8 proteins x 2 seeds, 5 arms each
python stage6/scripts/select_fraction.py                     # writes chosen_fraction.json

qsub stage6/jobs/submit_stage_msas.pbs                    # validation MSAs (already staged)
qsub stage6/jobs/submit_campaign.pbs                      # 75 elements: 15 proteins x 5 seeds, 4 arms each
qsub stage6/jobs/submit_score_pools.pbs                   # one candidate_scores.csv per pool (control, chi, shuffled)
python stage6/scripts/analyse_campaign.py --runs <dir> --out <dir>/analysis       # mechanism contrast
python stage6/scripts/build_condition_tables.py ...          # the A-E deliverable, all five from this campaign
```
