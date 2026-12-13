# Stage 6 results: accessibility-guided OpenFold3 diffusion

**Verdict: guidance works on its own objective but does not improve structures.** On the 15 validation proteins, the
side-chain lever lowered the accessibility loss by 10.7% (a shuffled reference lowered it by 0.3%) at no geometric
cost, but Cα RMSD did not change. Every comparison between conditions has a 95% interval spanning zero. By the
pre-registered rule this falsifies guidance **at this parameterisation**. Test A and Test B have not been used.

How the sampler works is in [METHOD.md](METHOD.md); what was fixed before the campaign ran is in
[PREREGISTRATION.md](PREREGISTRATION.md).

## Contents

1. [What was compared](#1-what-was-compared)
2. [What we got](#2-what-we-got)
3. [What it means](#3-what-it-means)
4. [How the tables are built](#4-how-the-tables-are-built)
5. [The 85-protein A/B baseline from Stage 4](#5-the-85-protein-ab-baseline-from-stage-4)
6. [Appendix: should Stage 4's frozen lambda be reopened?](#appendix-should-stage-4s-frozen-lambda-be-reopened)

---

## 1. What was compared

### The question

The research plan asks whether guidance changes the structures OpenFold3 *generates*, not only which existing
structure gets selected. Stage 6 asks this in two ways:

- **Condition tables (the deliverable).** Does each combination of pool and selection rule pick a more accurate
  structure?
- **Mechanism contrast.** Does guidance move individual structures towards the truth, and if so, is that due to the
  correct accessibility profile rather than to side-chain perturbation of any kind?

### Design

| | |
| --- | --- |
| Proteins | The 15 **validation** proteins. Development was used to fit V2 and to choose the strength; Test A/B untouched. |
| Seeds | 42, 7, 123, 2024, 31337 (the Stage 3 seeds) |
| Samples | 5 per seed, so **25 candidates per pool per protein** (Stage 3's pool size) |
| Arms | `control`, `control2`, `chi`, `shuffled`: 375 structures each, 1,500 in all |
| Pairing | Each (protein, seed) is one job: all four arms run on the same node, with the same checkpoint, MSA and seed |
| Guidance settings | `--model v2 --lever chi --schedule relative --relative-fraction 1.0 --guide-fraction 0.3 --repair-steps 20` |

The relative strength $f = 1.0$ was carried forward **unselected**: no strength beat control on development proteins, so
the pre-specified fallback was used ([DEVELOPMENT.md](DEVELOPMENT.md#choosing-the-strength-on-development-proteins)).

### The four arms

| Arm | Settings | Purpose |
| --- | --- | --- |
| `control` | Same code path, zero displacement (`--step-rms 0`) | The unguided pool, regenerated in this campaign |
| `control2` | Identical to `control` | Measures run-to-run variation, the floor any effect must clear |
| `chi` | The guidance settings above | The guided pool |
| `shuffled` | As `chi`, with the reference permuted among scored residues (`--shuffle-seed`) | Same lever and magnitude, but no real accessibility information |

The unguided pool is regenerated rather than reused from Stage 3 because reruns differ from those candidates even at the
same seed (up to ~1.1 Å in Cα). Regenerating means all five conditions come from one campaign, one code revision, one
checkpoint and the same MSAs and seeds, so the only difference between A/B and C/D/E is the guidance hook.

### The five conditions

A condition is a candidate pool plus a selection rule.

| Condition | Pool | Selection rule | Stands for |
| --- | --- | --- | --- |
| A | `control` | OpenFold3 confidence | Normal OpenFold3 |
| B | `control` | Confidence − 0.1 × accessibility error (Stage 4's frozen rule) | OpenFold3 + accessibility reranking |
| C | `chi` | Confidence | Guided OpenFold3 |
| D | `chi` | Combined, as B | Guided + reranking |
| E | `shuffled` | Confidence | Guided by a scrambled profile |

### The comparisons

Per-protein differences in the RMSD of the selected structure, over 15 proteins, with bootstrap intervals. Negative is
better.

| Comparison | Asks |
| --- | --- |
| B − A | Does reranking help on a freshly generated pool? (Stage 4's question, asked again) |
| D − C | Does reranking still help once the pool is guided? |
| C − A | Does guided generation beat unguided generation? |
| D − B | Does guidance plus reranking beat reranking alone? |
| E − A | Does perturbation with no accessibility signal change anything? |
| C − E | Is any gain due to accessibility *information* rather than perturbation? |

### The mechanism contrasts

Per structure rather than per selection: `rmsd(arm) − rmsd(control)`, paired on (protein, seed, sample), averaged per
protein and bootstrapped over proteins (10,000 resamples). Pairing cuts the noise from 0.195 Å to 0.0117 Å.

| Contrast | Asks |
| --- | --- |
| `control2 − control` | The noise floor. Read first: if it does not span zero, the others are uninterpretable. |
| `chi − control` | Does guidance change structures? |
| `chi − shuffled` | Is any change due to accessibility information? |
| `shuffled − control` | Does mere perturbation change structures? |

**Decision rule** (fixed in advance): guidance works only if both `chi − control` and `chi − shuffled` exclude zero in
the improving direction. If `chi − control` does not, guidance does not improve structures at this parameterisation.

## 2. What we got

### Noise floor

    control2 - control    n=15   mean +0.00000 A   [95% CI +0.00000, +0.00000]

`control2` is bit-identical to `control`: the same RMSD to 4 dp, the same `L_access_v2` to 5 dp, the same outlier and
clash counts. Within one job on one node the sampler is deterministic given its seed, so the paired contrasts have no
noise floor under them and can be read directly. This is not a claim of reproducibility across nodes, which no
comparison here relies on.

### Conditions

    condition                        n   mean selected RMSD (A)   95% CI
    A  unguided, confidence         15          1.5737           [0.8106, 2.7844]
    B  unguided, reranked           15          1.5473           [0.7868, 2.7594]
    C  guided, confidence           15          1.5596           [0.7895, 2.7888]
    D  guided, reranked             15          1.5584           [0.7902, 2.7819]
    E  shuffled-guided, confidence  15          1.5648           [0.8074, 2.7656]

These intervals are wide because they reflect how different the 15 proteins are from each other, not the precision of
any comparison. The paired differences below are the test.

### Comparisons

    comparison     mean diff (A)        95% CI        median   better/unchanged/worse   choice changed
    B - A            -0.0264      [-0.0679, +0.0032]  +0.0000        3/11/1                  6
    D - C            -0.0012      [-0.0125, +0.0102]  +0.0000        2/12/1                  5
    C - A            -0.0141      [-0.0451, +0.0104]  +0.0002        5/6/4                   4
    D - B            +0.0112      [-0.0375, +0.0591]  -0.0002        2/7/6                   6
    E - A            -0.0089      [-0.0302, +0.0079]  +0.0015        2/11/2                  5
    C - E            -0.0052      [-0.0503, +0.0365]  -0.0013        4/7/4                   5

Every interval spans zero. "Unchanged" means within 0.01 Å. "Choice changed" counts proteins where the two conditions
selected different structures.

### Mechanism

    arm        L_access_v2   L_access   Ca outliers   clashes
    control      0.00882      0.01799      0.39        1.55
    control2     0.00882      0.01799      0.39        1.55
    chi          0.00788      0.01794      0.42        1.57
    shuffled     0.00879      0.01801      0.34        1.56

    chi - control        n=15   mean +0.00382 A   [95% CI -0.00361, +0.01554]
    chi - shuffled       n=15   mean +0.00433 A   [95% CI -0.00678, +0.02103]
    shuffled - control   n=15   mean -0.00051 A   [95% CI -0.00566, +0.00364]

Geometry gate: 0 of 1,500 structures have a non-zero peptide C–N outlier count.

## 3. What it means

**The mechanism does what it was built to do.** Guidance lowered its own objective (`L_access_v2`) by 10.7%, from
0.00882 to 0.00788. The shuffled arm, with the same lever and the same magnitude but a scrambled target, lowered it by
only 0.3%. So the side-chain changes are steered towards the correct accessibility profile, not merely perturbed. They
cost nothing in geometry: no broken peptide bonds, and outlier and clash counts at control levels. V1's loss, which reads
Cα only, barely moves (0.01799 → 0.01794), as expected for a correction that does not move Cα.

**Structures do not get more accurate.** `chi − control` is +0.0038 Å, slightly in the wrong direction, with an
interval spanning zero. By the pre-registered rule, guidance does not improve structures at this parameterisation. At
the condition level, C − A is −0.0141 Å but spans zero, with 5 proteins better, 6 unchanged and 4 worse. Even its point
estimate is under 1% of the typical selected RMSD (~1.56 Å).

**Reading this against the research plan.** The plan's strongest hoped-for result was that guided generation produces
better structures, not just better choices. This campaign does not show that. Accessibility agreement improves, Cα
accuracy does not, so at this setting the accessibility signal V2 is steered by does not carry Cα RMSD information. This
is a working mechanism attached to a signal that does not move the backbone, not a broken mechanism.

Some reasons this setup could not have shown much, which are also what any next attempt would change:

- **χ rotations cannot fix a wrong fold.** They never move Cα. Any RMSD change has to come indirectly, through later
  denoising steps. This campaign tests side-chain refinement, not folding.
- **Backbone levers were worse.** Backbone φ/ψ guidance made structures worse in every pilot
  ([DEVELOPMENT.md](DEVELOPMENT.md#what-the-pilots-settled)), so the lever that could change RMSD directly has so far
  only hurt it.
- **The reference is synthetic RSA.** Real CpK/tetrazine labelling would measure something related but different.
- **15 proteins, one strength.** The strength was the unselected fallback, and intervals over 15 proteins are wide.
  The design could resolve an effect of about 0.0035 Å, which is itself inside the 0.01 Å "unchanged" tolerance.

**Reranking is still the largest effect.** B − A (−0.0264 Å) is the biggest difference in the table, but its interval
spans zero too. It changes the selected structure for 6 of 15 proteins while leaving 11 of 15 within 0.01 Å.

**What is not yet reported.** The plan's headline test is whether the *best* of the 25 guided candidates beats the best
of the 25 unguided ones. The comparisons above use the *selected* structure, and the mechanism contrast uses every
structure. `build_condition_tables.py` already computes each condition's best-of-25 RMSD (`rmsd_oracle`) in its
comparison output, so a C-best minus A-best comparison needs only the campaign tables, which are still on the cluster
under `/home/mlee116/stage6-runs/` and not yet committed.

**Test A and Test B remain unspent.** The pre-registration runs them only to confirm a positive validation result.
With a negative result there is nothing to confirm, and spending the only clean held-out split on it would remove the
one way left to check a later positive result.

## 4. How the tables are built

Every condition's tables come from [build_condition_tables.py](scripts/build_condition_tables.py), so A–E differ only in
their pool and selection rule, never in how a rank, a tie or an averaged outcome is computed. Before building C–E, the
script reproduced the committed A/B tables over all 85 proteins: 2,125 candidate rows, 85 selections and the comparison
summary, all identical.

**Conventions**

- **Rank** is a competition rank, `1 + (number of candidates scoring strictly higher)`, so tied scores share a rank.
- **Winners** are all candidates within `TIE = 1e-9` of the best score. A protein's outcome is the mean RMSD over its tied
  winners, never a new structure.
- **Unchanged** means `|RMSD difference| <= 0.01 Å`.
- **Lambda and scaling** come from Stage 4's [frozen rule](../stage4/results/frozen_rule.json). Nothing is hardcoded.

**Where each column comes from** (`candidate_scores.csv` from Stage 3 scoring):

| Column | Source | Note |
| --- | --- | --- |
| `rank_score` | `rank_score` | OpenFold3 confidence |
| `accessibility_mae` | `ac_error` | **Not** `ac_rel_mae_1.4`, which is a different quantity |
| `rmsd_ca` | `rmsd_ca` | Evaluation only; never an input to any rule |

**Two different lambdas.** Stage 4's reranking `lambda = 0.1` is a weight in a *selection* score and applies to B and
D. Stage 6's guidance strength is a *distance in ångströms* applied during generation, and applies to C, D and E. They
share a letter and nothing else.

**Scoring the pools.** Each of the three pools (`control`, `chi`, `shuffled`) is scored separately by
[score_pools.py](scripts/score_pools.py) ([submit_score_pools.pbs](jobs/submit_score_pools.pbs)), which runs the
unmodified Stage 3 scorer, so no condition gets a scoring path of its own.

**Rebuilding and checking.** `--verify <dir>` rebuilds the tables and compares them cell by cell with those already
committed:

```bash
python stage6/scripts/build_condition_tables.py \
  --condition "A=stage3/scoring/results/development_validation/candidate_scores.csv+stage3/scoring/results/test/candidate_scores.csv,confidence,A_normal_openfold" \
  --condition "B=stage3/scoring/results/development_validation/candidate_scores.csv+stage3/scoring/results/test/candidate_scores.csv,combined,B_normal_reranked" \
  --compare B:A --structures-prefix A_normal_openfold/structures --verify stage6/results
```

The campaign's own tables are built by [submit_condition_tables.pbs](jobs/submit_condition_tables.pbs), which runs this
verification first. The mechanism contrast comes from [analyse_campaign.py](scripts/analyse_campaign.py).

## 5. The 85-protein A/B baseline from Stage 4

The committed tables in [results/](results/) are Stage 4's candidates (85 proteins, 25 original candidates each),
re-tabulated with the shared code. They are the wider baseline and the fixed point the code had to reproduce. They are
**not** the control for the guided runs, which is the regenerated `control` arm above.

| Condition | Files | Selection |
| --- | --- | --- |
| A: normal OpenFold3 | `A_normal_openfold/candidate_rankings.csv`, `selected_candidates.csv` | Highest `rank_score` |
| B: normal + reranking | `B_normal_reranked/candidate_rankings.csv`, `selection_comparison.csv`, `comparison_summary.csv` | Highest `z(confidence) − 0.1 × z(accessibility MAE)` |

A's table includes every original confidence score and rank, `is_rank_1` for the supplied rank-1 candidate, and
`is_A_winner` for all candidates tied within the tolerance. B records every combined score, rank and winner flag. Both
point to the same original CIFs (kept locally, not committed); no structure is regenerated for B. `B_minus_A < 0`
means reranking improves selection; the oracle is the best of the 25.

[Baseline figure](results/B_normal_reranked/plots/stage6_baseline.png): one dot per protein, black bar = median with
bootstrap interval, negative favours B, symmetric-log axis. On Test A/B: 3 better, 35 unchanged, 2 worse; median change
0; mean −0.164 Å with a 95% interval spanning zero. Improvement is not established for the typical protein or
conclusively for the average. Lambda was selected on validation only, and Test A/B were inspected in earlier stages.
See [Stage 4](../stage4/README.md).

To redraw it (needs the Stage 3 `accessfold` package, NumPy, SciPy and Matplotlib), from the repository root:

```bash
python stage6/scripts/plot_stage6_baseline.py --results stage4/results/rerank_per_protein.csv --expect-lambda 0.1 --out <local_plot_folder>
```

Keep CIFs, confidence JSONs, full run outputs and SVG copies local; commit compact tables and PNG figures only.

---

# Appendix: should Stage 4's frozen lambda be reopened?

Exploratory, on already-spent splits only. Nothing here selects a lambda, evaluates a held-out split or
touches `stage4/results/frozen_rule.json`. Test A and Test B were not read.

Stage 4 froze lambda = 0.1 by a one-standard-error rule on 15 validation proteins. Its tuning curve suggested
much larger effects at large lambda, so the question was whether the freeze had been too conservative.

## Development (30 proteins, the split the curve came from)

    lambda   mean (A)              median (A)             better/unch/worse
    0.1      +0.033 [-0.033,+0.136] +0.000                 3/24/3
    1.0      -0.283 [-0.688,+0.012] -0.013                15/12/3
    2.0      -0.593 [-1.364,-0.031] -0.017 [-0.032,-0.003] 17/8/5
    4.0      -0.591 [-1.362,-0.029] -0.019 [-0.048,-0.006] 18/7/5

The curve plateaus at lambda >= 2 because it converges on `delta_access_alone` exactly (-0.593): at that point
OpenFold3 confidence contributes nothing and candidates are ranked purely by accessibility agreement. On
development that captured 82% of the mean oracle gain (-0.593 of -0.725) while the shuffled-accessibility
control gave +0.053, i.e. nothing. That looked like a strong result.

## Validation, replicated on the Stage 6 pools (structures generated after the rule was frozen)

    lambda   mean (A)              median (A)
    1.0      -0.036 [-0.069,-0.008] -0.003 [-0.067,+0.000]
    2.0      -0.038 [-0.073,-0.008] -0.003 [-0.067,+0.000]
    4.0      +0.040 [-0.070,+0.223] -0.024 [-0.067,+0.000]
    8.0      +0.042 [-0.069,+0.226] -0.026 [-0.067,+0.000]

It does not replicate. At the plateau the mean has the WRONG SIGN and captures -20.9% of the available oracle
gain, against +82% on development.

## Why the development result was an artifact

Both splits' means are carried by one protein, in opposite directions:

    development  2H36_A  -9.62 A   drop it and the mean halves, -0.593 -> -0.282
    validation   3T6P_A  +1.228 A  it is what turns the validation mean positive

The mechanism is not a mean shift. It is an occasional rescue of a catastrophically wrong pick, and whether a
split contains such a protein decides the sign of its mean. Thirty proteins is not enough to average that out.
The median is stable at about -0.02 A on both splits but its validation CI touches zero, and -0.02 A is not a
practically meaningful improvement.

## Decision

Do NOT re-freeze and do NOT spend Test A on reranking. The large-lambda effect that motivated reopening is a
development artifact. lambda = 0.1 was conservative, and correctly so.

Note that lambda = 1-2 on validation does show mean -0.036 A with a CI excluding zero. That is not a basis for
anything: it was found by scanning six lambda values on a split that is already twice spent (lambda selection
in Stage 4, then the Stage 6 campaign), it is not where the development curve pointed, and 0.036 A is within
the range this design cannot distinguish from noise.

Test A and Test B remain unspent.
