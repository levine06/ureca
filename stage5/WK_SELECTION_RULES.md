# Stage 5 — declared rules for choosing w and K

**Declared 2026-12-29, while job 4243836 was running and before its table was read.**

## 0. Honest status of these rules

These are **post-hoc relative to some evidence and pre-registered relative to the rest**, and the
difference matters:

* **Already seen** when these rules were written: the smoke point (w=0.10, K=128) on the full panel; the
  accuracy and rotation columns of the VOID grid (job 4242134), whose cosine column was invalid but whose
  MAE/bias/rotation/cost columns were computed by the same code paths; T7b's width sweep on 1AYD_A.
  So the broad shape of the accuracy-versus-width curve was known. Thresholds below that depend on
  accuracy are therefore **not** blind.
* **Not yet seen**: the full 16-point table on the strict loader, every finite-step column, and all v2
  comparisons beyond the smoke point.

The study's own docstring declared the four *measures* in advance but no *thresholds*. That was a gap. It
is recorded rather than papered over.

## 1. The three questions, kept separate

| | question | answered by |
|---|---|---|
| **A. Value accuracy** | does v3 reproduce conventional SASA for the conformation being evaluated? | MAE / signed bias / MSE against **this structure's own** conventional values |
| **B. Local guidance response** | does an MSE-descent step improve agreement with the **experimental** accessibility target? | finite-step response, 0.05 / 0.10 / 0.20 A RMS |
| **C. Structural benefit** | does guidance improve predicted structures? | **NOT ANSWERED BY THIS GRID.** Needs a Stage 6 run; none is warranted on this evidence. |

A and B use different references and different losses (gradient descends MSE; step response is reported in
MAE). An answer to one is not an answer to another.

## 2. Requirements. A setting must satisfy ALL of them.

**R1 accuracy.** Geometry-only MAE on the panel <= 0.010 and |signed bias| <= 0.010, on all three structure
types. Rationale: v2's published validation MAE is 0.049; a forward model that computes the target rather
than approximating it should be several times better, and T7b showed w >= 0.20 carries a bias of >= 0.048,
i.e. no better than v2's entire error. This threshold is informed by evidence already seen (see §0).

**R2 orientation stability of values.** `rot_val` < the setting's own MAE. A model whose predicted values
change more under a rigid rotation than its own error budget is reporting molecular orientation, not
structure. Rotation invariance is approximate by construction here, so the requirement is that the
approximation be smaller than the quantity it perturbs.

**R3 gradient stability.** `rot_grad` must (a) fall monotonically with K, showing it is quadrature-limited
and controllable, and (b) be small compared with the gradient's own magnitude.
**KNOWN MEASUREMENT GAP:** the frozen grid logs `rot_grad` as an absolute max component deviation and does
**not** log the gradient norm, so (b) cannot be evaluated from the table alone. The grid will not be
modified to add it. If (b) cannot be established from the table plus the verification run, then **R3 is
not demonstrated and no setting may be declared to satisfy the rules** — see §3.

**R4 guidance response.** The finite-step response must be an improvement (negative dMAE) at **all three**
step sizes, for both predicted and perturbed structures. A direction that helps at one displacement and
harms at another is not a usable descent direction. All-atom and CA-only are judged **separately**; the
CA-only comparison with v2 answers a restricted movement question and is not a verdict on either model
under every lever.

**R5 cost.** Guidance requires a forward+backward at every sampler step. Stage 6's sampler runs **200
steps**, and its pilot ran 6 proteins x 3 seeds x 10 arms = 180 structures. Per-structure cost is
200 x `sec_per_struct`. A setting is feasible if a pilot-scale campaign fits in **under 24 h** of
aggregate compute, i.e. `sec_per_struct` <= 2.4 s. Settings above that are recorded as accurate but
**not deployable for guidance at pilot scale**, which is a selection criterion, not a footnote.

## 3. If nothing qualifies

If no (w, K) satisfies R1-R5 together, the finding is reported as **"no setting meets the declared
requirements"**, together with which requirement each candidate fails. The least-bad setting is **not**
selected by relaxing a threshold after the fact. A trade-off that cannot be met is a result about the
parameterisation — most likely that accuracy and gradient stability pull in opposite directions across w,
or that the K needed for stability is too expensive for guidance — and it is more useful recorded than
hidden behind a choice.

---

# Outcome (job 4243836, 48 rows, 47 min walltime, peak 14.5 GB)

## **No setting satisfies the declared requirements.**

Reported under §3 rather than selecting the least problematic setting.

| w | K | max MAE | max abs bias | R1 | max rot_val/MAE | R2 | rot_grad | s/str | R5 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 64 | 0.0088 | 0.0024 | ok | **10.4** | FAIL | 1.12e-03 | 1.77 | ok | fails R2 |
| 0.05 | 128 | 0.0055 | 0.0024 | ok | **6.7** | FAIL | 4.95e-04 | 3.64 | FAIL | fails R2, R5 |
| 0.05 | 256 | 0.0036 | 0.0028 | ok | **5.0** | FAIL | 2.88e-04 | 7.29 | FAIL | fails R2, R5 |
| 0.05 | 512 | 0.0031 | 0.0027 | ok | **2.0** | FAIL | 2.52e-04 | 14.94 | FAIL | fails R2, R5 |
| 0.10 | 64 | 0.0114 | 0.0108 | FAIL | 4.9 | FAIL | 3.98e-04 | 1.77 | ok | fails R1, R2 |
| 0.10 | 256 | 0.0110 | 0.0110 | FAIL | 0.8 | ok | 1.39e-04 | 7.66 | FAIL | fails R1, R5 |
| 0.10 | 512 | 0.0110 | 0.0110 | FAIL | 0.2 | ok | 1.12e-04 | 15.40 | FAIL | fails R1, R5 |
| 0.20 | 64 | 0.0509 | 0.0509 | FAIL | 0.5 | ok | 2.27e-04 | 1.91 | ok | fails R1 |
| 0.35 | 64 | 0.1747 | 0.1747 | FAIL | 0.1 | ok | 3.16e-04 | 1.83 | ok | fails R1 |

(rows at w=0.10/128, 0.20/128-512, 0.35/128-512 omitted; all fail R1 and most also R5.)

**R1 passes only at w = 0.05. R5 passes only at K = 64. Their intersection, (0.05, 64), fails R2 by a
factor of 10.4.** R2 passes only where w >= 0.20, or w = 0.10 with K >= 256 — settings that fail accuracy,
cost, or both.

## Why this is structural, not a tuning accident

A sharper sigmoid resolves the surface better, so **MAE falls with w**. But it also makes the output more
sensitive to exactly where the finite probe points land, so **the orientation sensitivity rises relative to
the now-smaller error**. The two requirements move in opposite directions in w. This is the trade-off that
was predicted before the run: accurate values and well-resolved behaviour at finite probe density are in
tension, and here the tension is quantified rather than assumed.

Increasing K attacks it from the other side — at w = 0.05 the ratio falls 10.4 -> 6.7 -> 5.0 -> 2.0 across
K = 64 -> 512 — but never reaches 1.0 inside the declared grid, and the extrapolated K (order 1024-2048,
~30-60 s/structure) exceeds the R5 guidance budget by 10-25x.

## R3 and R4

* **R3(a) holds**: `rot_grad` falls monotonically with K at every w. **R3(b) remains undemonstrated** — the
  frozen grid logs no gradient norm, exactly as flagged when the rules were declared. R3 is therefore not
  established for any setting, independently of R1/R2/R5.
* **R4 passes everywhere**: the finite-step response is an improvement at all three displacements, for both
  predicted and perturbed structures, at all 16 settings. No sign reversals.

## A caveat against my own rule R2

`rot_val` is a **maximum** over residues; `mae` is a **mean**. R2 compares a max to a mean, which is
conservative and may be too harsh. The rule was declared before the table was read and is **not relaxed
here**. But the verdict "fails R2" should be read as *fails this particular max-versus-mean criterion*, and
a properly matched comparison (RMS or mean rotation deviation against MAE) could change it. That
measurement has not been made; it is not assumed to go either way.

## What the grid does support

**Local guidance response (question B) favours v3 over v2 at matched dose**, and this is genuine Stage 5
evidence, not a tautology — smoothing, quadrature and nearest-occluder switching could each have produced
a poor update direction while values stayed accurate:

| CA-only step | 0.05 A | 0.10 A | 0.20 A |
|---|---|---|---|
| v3 (w=0.05, K=64) | -0.00060 | -0.00104 | -0.00150 |
| v3 (w=0.10, K=256) | -0.00121 | -0.00223 | -0.00340 |
| **v2** | -0.00015 | -0.00028 | **+0.00009** |

v3 improves monotonically with displacement at every setting; **v2 improves at 0.05 and 0.10 A and HARMS
at 0.20 A**. Judged on the restricted CA-only movement question only — all-atom results are kept separate,
and the all-atom response is 6-9x larger (e.g. -0.01388 at 0.10 A for w=0.05, K=512).

**This says nothing about question C (structural benefit).** No Stage 6 run is warranted on this evidence.

## Next

The parameterisation as it stands cannot meet accuracy, orientation stability and guidance cost together.
Options, none yet chosen:
1. resolve the max-versus-mean asymmetry in R2 and re-judge;
2. attack rotation sensitivity directly rather than through K — e.g. averaging over rotated probe sets, or
   a probe construction less dependent on orientation — which would change the cost curve;
3. revisit whether the R5 budget is right, since it assumes guidance at every one of 200 sampler steps.

---

# Corrections to these rules (2026-12-29, after the grid was read)

The outcome above stands as recorded — "no setting meets **these declared rules**" — but three of the
rules were themselves defective. That is a different finding from "v3 cannot meet the project's needs",
and the distinction is the point.

## C1. R2 rewarded bias as well as stability — the rule is unsound as written

R2 compared rotation error against **the setting's own MAE**. That makes the requirement *easier* the less
accurate the model is: w=0.35 carries MAE 0.1747 and so is allowed a rotation discrepancy of 0.17, while
w=0.05 at MAE 0.0031 is allowed only 0.003. A biased model gets a larger allowance; an accurate one gets a
smaller one. The rule therefore partly measured inaccuracy, not stability, and its verdict ordering across
w is contaminated by that.

The original failure is **kept on the record**. A separately labelled exploratory follow-up measures
instead, with matched reductions and an absolute tolerance justified by intended use:
  * mean and RMS rotation discrepancy, and a high percentile (p95, p99), not a bare maximum;
  * relative gradient error after rotation, ||g_rot - R g|| / ||g||, and the gradient cosine;
  * sensitivity of the actual **finite-step response** to rotation — the quantity guidance consumes.

**R3 is UNMEASURED, not demonstrated to fail.** The grid logged no gradient norm; nothing in it licenses a
claim either way about gradient stability.

## C2. R5 assumed work the method does not perform — corrected

Gradient guidance does **not** require an accessibility backward pass at all 200 sampler steps.
`guide_diffusion.py` applies guidance over the last `--guide-fraction` of the rollout, **default 0.3**, so
the composed pilot used **60 guided steps**, not 200. The deterministic tail is irrelevant here:
stochasticity does not determine whether guidance is applied. A pilot-scale campaign is also 6 x 3 x **9
guided arms** = 162 runs, not 180 — the unguided control evaluates nothing.

| setting | s/structure | aggregate **wall**-hours | **core**-hours (16 cores) |
|---|---|---|---|
| w=0.05, K=64 | 1.77 | **4.8** | 76 |
| w=0.05, K=128 | 3.64 | **9.8** | 157 |
| w=0.05, K=256 | 7.29 | **19.7** | 315 |
| w=0.10, K=256 | 7.66 | **20.7** | 331 |
| w=0.05, K=512 | 14.94 | **40.3** | 645 |

The earlier figures (72.9 wall-hours at K=256; 17.7 at K=64) were inflated by assuming 200 evaluations and
180 runs. Corrected: **19.7** and **4.8**. The 24-wall-hour budget is NOT raised; recomputed against the
actual schedule it admits **s/structure <= 8.89 s**, i.e. **K up to 256 at any w**.

**Caveat on these timings.** They were measured on the panel's small chains (88-123 residues) on 16 cores.
Cost scales with the atom count, so a campaign on larger proteins will exceed them, and wall-hours assume
the same 16-core node. These are a screening estimate, not a quote.

**Consequence: R1 and corrected-R5 are now jointly satisfiable** at (0.05, 64), (0.05, 128) and
(0.05, 256). The deadlock reduces entirely to R2, which C1 shows is the rule that needs replacing.

## C3. Geometry-only MAE is not the final criterion for a network

R1 screened settings on **geometry-only** accuracy, before the learned correction the project proposed was
ever fitted. That is the wrong gate for a model whose design includes a correction. A modest, reproducible
smoothing bias is **not automatically a physics defect**: correcting it is legitimate if held-out values
*and* gradients improve. The follow-up therefore compares, on held-out proteins:
  1. geometry-only;
  2. a simple bias correction (scalar offset, and affine scale+offset) fitted on `train`;
  3. the small learned head.
Neither assumption is made in advance — that fitting will fix it, or that any correction merely conceals a
defect. Note a structural fact to be measured, not asserted: a constant offset has **zero gradient**, so it
can change values without changing descent directions at all; an affine scale changes gradient magnitude
but not direction.

## C4. R4's strict rule is not a universal definition of usability

R4 required improvement at **all three** displacements. Kept on the record, but it is not a general
criterion: **overshooting can occur with a correct gradient**, so harm at the largest step does not by
itself show the direction is unusable. Read R4 as the strict screen it was declared to be, not as a
definition.

## Standing conclusion

The tested v3 settings show **better local conventional-SASA response than v2** at matched dose. That is
genuine Stage 5 progress. The open questions are **rotation robustness, calibration, and realistic cost**
— not structural prediction, which nothing here addresses.

---

# Measurement-completion study (job 4243882, 29 min) — EXPLORATORY, separately labelled

Three settings only. Calibration fitted on **5 train-role proteins** (1WHP_A, 1AYD_A, 3RNT_A, 2YWZ_A,
2H36_A; 9EH9_A skipped, no cached mmCIF — 509 residues total) and evaluated on the **held-out**
model_selection panel. Fitting used *experimental* structures; evaluation used *predicted and perturbed*
ones, so transfer is across conformational regime as well as across proteins.

## Part A — rotation robustness (absolute units, 8 rotations x 8 structures)

| w | K | value mean | value p99 | **grad rel. err** | **grad cosine** (mean / min) | response \|d(dMAE)\| @0.10 (mean / p95 / max) |
|---|---|---|---|---|---|---|
| 0.05 | 64 | 1.17e-02 | 4.48e-02 | **1.181** | **+0.335 / +0.233** | 8.89e-04 / 1.94e-03 / **2.80e-03** |
| 0.05 | 256 | 2.74e-03 | 1.09e-02 | 0.626 | +0.804 / +0.722 | 4.35e-04 / 1.06e-03 / 1.42e-03 |
| 0.10 | 256 | 1.36e-03 | 4.99e-03 | **0.304** | **+0.954 / +0.933** | 2.12e-04 / 5.95e-04 / **7.15e-04** |

**Response figures CORRECTED (2026-12-29).** The first version of this table computed response stability
from a SINGLE rotation while values and gradients used all eight, and reported it as an eight-rotation
estimate. Recomputed over all eight (job 4243929). Machine-readable: `stage5/results/measure_completion.csv`.

**This is R3(b), measured at last, and it disqualifies the cheap setting.** At (0.05, 64) the
rotation-induced change in the gradient is **larger than the gradient itself** (relative error 1.18) and
the gradient computed in a rotated frame points about **70 degrees** away from where it should
(cosine +0.335). That is not a usable descent direction, and no amount of accuracy in the values
compensates for it. The frozen grid could not have revealed this: it logged no gradient norm.

**Gradient stability improves with BOTH larger K and larger w.** A sharper sigmoid resolves the surface
better and is correspondingly more sensitive to where the finite probe points fall.

**Values and response are NOT the same property, and the difference is large.** Relative to the size of
the step each produces, response instability is:

| setting | mean | **worst case** |
|---|---|---|
| 0.05, 64 | 9.0% | **28.3%** |
| 0.05, 256 | 3.2% | 10.4% |
| 0.10, 256 | **1.5%** | **5.1%** |

Directional instability at the per-atom level partly averages out over many atoms, so even (0.05, 64) —
whose gradient direction is badly unstable — delivers a step stable to ~9% on average. But its **worst
case is 28%**, which the single-rotation version of this table (7.8%) concealed entirely. The ordering of
the three settings is unchanged; the spread is much wider than one rotation showed. Neither values nor
response substitutes for the other, and selecting on either alone would have given a different answer.

## Part B — calibration transfers, and does NOT change descent directions

| w | K | corrector | held-out MAE | held-out bias | step dMAE @0.10 |
|---|---|---|---|---|---|
| 0.05 | 64 | geometry-only | 0.00848 | +0.00213 | −0.00991 |
| | | offset (b=−0.00311) | 0.00865 | −0.00098 | −0.00991 |
| | | affine (a=0.991) | 0.00840 | −0.00073 | −0.00992 |
| 0.05 | 256 | geometry-only | 0.00346 | +0.00275 | −0.01363 |
| | | offset (b=−0.00277) | 0.00288 | −0.00002 | −0.01371 |
| | | affine (a=0.995) | 0.00274 | +0.00010 | −0.01368 |
| **0.10** | **256** | geometry-only | 0.01093 | +0.01093 | −0.01390 |
| | | offset (b=−0.01111) | 0.00437 | −0.00018 | −0.01436 |
| | | **affine (a=0.987)** | **0.00355** | **+0.00018** | **−0.01434** |

**The smoothing bias at w=0.10 is a reproducible calibration error, not a physics defect.** Two scalars
fitted on five *different* proteins — and on experimental rather than predicted structures — cut held-out
MAE **3.1x**, from 0.01093 to 0.00355. A defect in the geometry would not transfer across proteins and
conformational regimes like that.

**And calibration leaves the descent direction essentially untouched**, exactly as the structure predicts:
a constant offset has zero gradient, an affine scale changes gradient magnitude but not direction. The
step response moves only from −0.01390 to −0.01434. So correcting the values here neither conceals nor
repairs anything about guidance — the two are separable, measured rather than assumed.

## Consequence for selection: C3 was the binding error

R1 screened on **geometry-only** accuracy and rejected (0.10, 256) for MAE 0.0110. After calibration
fitted on held-out proteins its MAE is **0.00355**, and it is simultaneously the setting with by far the
best gradient stability and within the corrected cost budget:

| | (0.05, 64) | (0.05, 256) | **(0.10, 256)** |
|---|---|---|---|
| calibrated held-out MAE | 0.00840 | 0.00274 | **0.00355** |
| gradient cosine under rotation | +0.335 | +0.804 | **+0.954** |
| response stability | 7.8% | 4.4% | **1.5%** |
| cost (wall-h, pilot scale) | 4.8 | 19.7 | **20.7** |

**(0.10, 256) with affine calibration is the defensible choice** under the corrected requirements: accuracy
comparable to the best setting, the best gradient stability by a wide margin, and inside budget.

Residual caveats, not resolved: gradient relative error under rotation is still **0.304** at that setting
— 30% — even though the step response varies only 1.5%; an absolute tolerance for that has not been
justified from intended use, only compared across settings. The panel is 4 proteins / 8 structures and the
fit 5 proteins; nothing here is a confirmation set. And the learned head has still **not** been fitted: it
must beat a two-scalar corrector that already reaches 0.00355 to be worth its 745 parameters.

---

# Corrections to the measurement-completion study (2026-12-29)

## M1. "Calibration does not change the descent direction" — WRONG as stated

Claimed above: a constant offset has zero gradient, so calibration leaves the descent direction untouched.
That confuses the derivative of the *prediction* with the derivative of the *loss*. Guidance differentiates
a loss against a target. For calibrated predictions y' = a*f(x) + b,

    grad_x L_MSE = (2a/N) * J_f^T ( a*f(x) + b - y_ref )

The offset b does not appear in J_f, but it **shifts every residue-wise residual**, which reweights how the
per-residue columns of J_f combine. **Changing b can therefore change the direction of the coordinate
gradient**, not merely its scale. The scale factor a multiplies the whole gradient twice over (once in the
prefactor, once inside the residual) and so is not a pure rescaling either.

What was actually measured is that the **finite-step response barely moved** (-0.01390 -> -0.01434 at
w=0.10, K=256). That is a reassuring **empirical** result on this panel. It is **not** a mathematical
guarantee, and it was presented as one. The direct test -- cosine between calibrated and uncalibrated loss
gradients -- has **not** been run and is added to the fitting comparison below.

## M2. Transfer does not establish that the geometry is defect-free

Claimed above: because two scalars fitted on different proteins cut held-out MAE 3.1x, "the smoothing bias
is a reproducible calibration error, not a physics defect". The transfer result supports a **transferable
correction on this small panel**. It does not separate calibration error from a systematic approximation or
implementation error that happens to be similar across proteins — a consistent quadrature or radius
convention error would also transfer. The narrower statement is: *a two-scalar correction fitted on five
other proteins transfers to the held-out panel.* What remains of the error after correction, and what it
is, is not characterised.

## M3. Status of (w=0.10, K=256)

**Provisional development choice, not an accepted guidance model.** Its absolute gradient-stability
requirement is unresolved: relative gradient error under rotation is 0.304, compared across settings but
never justified against a tolerance derived from intended use. It is the best of three tested settings, on
4 proteins, under corrected rules — nothing stronger.

## M4. Status of the 20.7-hour figure

That is **forward-model overhead only**, measured on 16 cores on a panel of 88-123 residue chains. It is
not the total campaign cost — it excludes OpenFold3's own sampling, I/O and scoring — and it is not a
runtime guarantee on other hardware or longer chains, where cost grows with atom count.

---

# Three-arm fitting comparison (job 4243960, 43 min) — `stage5/results/fit_comparison.csv`

Setting fixed at (w=0.10, K=256). Geometry **frozen and asserted** (max |d log_w| = 0, max |d dr| = 0), so
both correctors act on identical geometric estimates. Fit on 5 train proteins (509 residues); checkpoints
selected on 5 model_selection proteins in clusters **disjoint from the evaluation panel**; evaluated on 4
held-out panel proteins / 8 structures. Seed 20261229, 400 epochs, lr 5e-3, checkpoint every 10.
(9EH9_A and 2WBZ_A skipped: no cached mmCIF.)

| arm | held-out MAE | bias | val rot RMS | grad rel.err | grad cos | dMAE .05 | .10 | .20 |
|---|---|---|---|---|---|---|---|---|
| geometry-only | 0.01093 | +0.01093 | 1.77e-03 | 0.304 | 0.9536 | −0.00919 | −0.01390 | −0.01298 |
| **affine** | **0.00355** | +0.00018 | 1.75e-03 | 0.309 | 0.9519 | −0.00927 | **−0.01434** | **−0.01397** |
| learned head | 0.00342 | +0.00034 | 1.75e-03 | 0.309 | 0.9520 | −0.00925 | −0.01431 | −0.01397 |

## Outcome: retain affine calibration as the simpler development candidate

**The head performed similarly to affine under this fitting protocol.** Held-out MAE differs by
**0.00013** (3.7% relative), and the measured gradient behaviour is essentially unchanged: rotation RMS
1.75e-03 for both, relative gradient error 0.309 for both, gradient cosine 0.9519 vs 0.9520, step
responses equal to three decimals. The head's fitted slope **s = 0.9867** sits close to the affine
**a = 0.98688**. On this panel, 746 parameters showed no worthwhile added benefit over two scalars, so the
simpler model is retained.

**Stated carefully.** Train MSE fell 0.000152 -> 0.000017 and plateaued by epoch 100; the checkpoint rule
selected epoch 120 (ckpt-set MSE 0.000019 against a final 0.000020), so the fit did not visibly diverge or
overfit within this budget. But **matching slopes and a training plateau do not establish global
convergence, nor that the head and the affine map are equivalent functions.** A single optimiser, seed,
budget and panel cannot show that; they show that under THIS protocol the head found nothing better. The
capacity objection is separately answered — a contraction is representable (slope 0.9877 realisable,
monotone) — so the similarity is not an artefact of the old slope >= 1 parameterisation. Per the brief, a
small network is permitted, not required; nothing here warrants one.

## The withdrawn claim is now settled empirically: calibration DOES change the descent direction

| arm | \|g_arm\| | \|g_geom\| | relative difference | cosine |
|---|---|---|---|---|
| geometry-only | 1.503e-03 | 1.503e-03 | **0.000e+00** | 1.000000 |
| affine | 1.432e-03 | 1.503e-03 | **1.584e-01** | 0.988014 |
| learned head | 1.432e-03 | 1.503e-03 | 1.582e-01 | 0.988100 |

The relative difference is **15.8%**, and both gradients have meaningful norms (~1.4-1.5e-03), so the
cosine of 0.988 reflects a **genuine direction change** rather than round-off. The earlier claim that a
constant offset leaves the descent direction untouched was wrong, as the algebra said, and this is direct
evidence rather than the earlier indirect "step responses barely moved" observation.

**The geometry-only row (0.000e+00) is an IDENTITY CHECK, not a numerical-error floor.** It compares a
gradient with itself, so exact zero only confirms the comparison is wired correctly and deterministic; it
says nothing about how much round-off a *different* computation would accumulate. A genuine error floor
would need repeated perturbed evaluations of distinct-but-equivalent computations. The case for 15.8%
being real rests on its size relative to float64 conditioning, not on that zero.

**On this panel the direction change was also beneficial, which the value metrics alone would not have
shown.** Calibration improved the measured finite-step response at all three displacements. But it did
**NOT** remove the non-monotonicity: every arm degrades from 0.10 A to 0.20 A. Geometry-only goes
−0.01390 -> −0.01298 (worse by 0.00092); affine goes −0.01434 -> −0.01397 (worse by 0.00037). Affine
degrades LESS and is better than geometry-only at both displacements — it does not keep improving, and an
earlier draft of this section wrongly described it that way.

**This does not establish that calibration "fixes overshoot" in general.** These are panel averages over 8
structures at three fixed displacements; they do not show the behaviour holds per-structure, at other step
sizes, or under the rotations Part A shows perturb the gradient. The defensible statement is the measured
one: on this panel, at these displacements, the calibrated response was better at every displacement and
degraded less with step size.

## What this does and does not establish

Establishes, on 4 held-out proteins / 8 structures: at (0.10, 256), **affine calibration is the model to
keep**, and a 746-parameter monotone head shows **no worthwhile added benefit on this panel**.
An MAE difference of 0.00013 WAS measured; what is unresolved is whether it has any practical value.

Does **not** establish: that (0.10, 256) is an acceptable guidance model — its absolute gradient-stability
requirement (relative error 0.304 under rotation) is still unjustified against intended use; that the
residual error is calibration rather than approximation (M2 stands); or anything about structural
prediction, which needs a Stage 6 run that is still not warranted.

---

# Rotation-robustness requirement — TO BE SPECIFIED BEFORE ANY FURTHER MEASUREMENT

**Status: NOT YET DEFINED. This section is a placeholder recording what the requirement must satisfy, so
that it cannot later be written to fit the numbers already in hand.**

The observed relative gradient error at (0.10, 256) is **0.309** and the worst-case response variation is
**5.1%**. Neither is a threshold. Declaring a threshold now, with those numbers visible, would reproduce
exactly the failure corrected in C1-C4: a rule shaped to admit the setting already preferred.

What the requirement must do:

1. **Not be a relative-gradient-error threshold alone.** Relative error on the gradient vector is a proxy.
   Part A already shows the two can diverge: at (0.05, 64) the gradient direction is off by ~70 degrees
   (cosine +0.335, rel. err 1.181) while the aggregate step it produces is stable to ~9% on average.
   A bound on one does not bound the other.
2. **Judge the practical update outcome**, i.e. whether rotating the input changes what the guided step
   actually does to the structure — not whether the gradient vector is numerically reproducible.
3. **Address adverse cases, not averages.** The mean/worst gap measured in Part A is roughly 3x (e.g.
   2.12e-04 vs 7.15e-04 at (0.10, 256)); the single-rotation version of this table understated the tail
   entirely. A mean-based criterion would have passed a setting whose worst case is 28% (0.05, 64).
   The 5.1% worst case observed here is over 8 rotations x 8 structures and is **not a universal bound**.
4. **Be derived from intended use** — the displacement magnitudes and structure classes guidance will
   actually encounter — and written down, with its rationale, BEFORE the measurements that test it.

Until this exists, V3 at (0.10, 256) with affine calibration remains a **provisional development
candidate**. No Stage 6 run is warranted.
