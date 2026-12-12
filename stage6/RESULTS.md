# Stage 6 results: accessibility-guided OpenFold3 diffusion

15 validation proteins x 5 seeds x 5 diffusion samples = 375 structures per arm, 1500 in all.
Guidance fraction 1.0, carried forward UNSELECTED from pilot 6 (see `PREREGISTRATION.md`): no fraction
improved on control in development, so the null branch of the selection rule fired.

Tabulation: `build_condition_tables.py`, verified first against the committed A/B tables over all 85
proteins (2125 candidate rows identical, 85 selections identical, comparison summary identical). The
A-E tables therefore differ only in candidate pool and selection rule, never in how a rank, a tie or an
averaged outcome is computed.

## Noise floor

    control2 - control    n=15   mean +0.00000 A   [95% CI +0.00000, +0.00000]

`control2` repeats `control` at identical settings in the same element. It is bit-identical: same RMSD
to 4 dp, same L_access_v2 to 5 dp, same outlier and clash counts. The sampler is deterministic given its
seed, so the paired contrasts below have no noise floor under them and are interpretable. This measures
determinism within one process on one node, which is the relevant comparison because every arm of a given
protein-seed ran in the same element; it is not a claim of reproducibility across nodes.

## Conditions

    condition                        n   mean selected RMSD (A)   95% CI
    A  unguided, confidence         15          1.5737           [0.8106, 2.7844]
    B  unguided, reranked           15          1.5473           [0.7868, 2.7594]
    C  guided, confidence           15          1.5596           [0.7895, 2.7888]
    D  guided, reranked             15          1.5584           [0.7902, 2.7819]
    E  shuffled-guided, confidence  15          1.5648           [0.8074, 2.7656]

The per-condition CIs are wide because they are between-protein spread, not the precision of a contrast.
A and C share no structures but the same 15 proteins, so the paired differences below are the test.

## Comparisons

    comparison     mean diff (A)        95% CI        median   better/unchanged/worse   choice changed
    B - A            -0.0264      [-0.0679, +0.0032]  +0.0000        3/11/1                  6
    D - C            -0.0012      [-0.0125, +0.0102]  +0.0000        2/12/1                  5
    C - A            -0.0141      [-0.0451, +0.0104]  +0.0002        5/6/4                   4
    D - B            +0.0112      [-0.0375, +0.0591]  -0.0002        2/7/6                   6
    E - A            -0.0089      [-0.0302, +0.0079]  +0.0015        2/11/2                  5
    C - E            -0.0052      [-0.0503, +0.0365]  -0.0013        4/7/4                   5

Every interval spans zero. Negative is better.

## Mechanism

    arm        L_access_v2   L_access   Ca outliers   clashes
    control      0.00882      0.01799      0.39        1.55
    control2     0.00882      0.01799      0.39        1.55
    chi          0.00788      0.01794      0.42        1.57
    shuffled     0.00879      0.01801      0.34        1.56

    chi - control        n=15   mean +0.00382 A   [95% CI -0.00361, +0.01554]
    chi - shuffled       n=15   mean +0.00433 A   [95% CI -0.00678, +0.02103]
    shuffled - control   n=15   mean -0.00051 A   [95% CI -0.00566, +0.00364]

Geometry gate: 0 of 1500 structures have a non-zero peptide C-N outlier count.

## Conclusion

FALSIFIED at this parameterisation. The chi lever reduces its own objective by 10.7% (0.00882 -> 0.00788)
while the shuffled control, same lever and same magnitude against a scrambled target, moves it by 0.3%.
So the guidance steers toward the accessibility target specifically rather than merely perturbing the
structure, and it does so at no geometric cost. Backbone accuracy does not follow. This is a working
mechanism attached to a signal that does not carry Ca-RMSD information, not a broken mechanism.

Reranking (B - A, -0.0264 A) is the largest effect in the table and still spans zero. It changes the
chosen structure for 6 of 15 proteins while leaving 11 of 15 outcomes within the 0.01 A tolerance.

Test A and Test B remain unspent.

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
