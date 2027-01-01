# Bounded, gradient-sensitive corrections — PRE-REGISTRATION

**Status: declared before any run. A new development experiment. It is NOT a route to retrospectively
passing the V3 candidate that failed C-B in `stage5/ROTATION_ROBUSTNESS_RESULTS.md`, and nothing here
revises that result.**

## 0. What motivates this, and what does not

**Motivates it (measured, this project):** a dose-response. In the snapshot check the per-residue rigid
step improved **12/12** structures at 0.15 A, **10/12** at 0.40 A and **6/12** at 0.75 A, with mean
benefit collapsing ~4x from its peak — across the range `lam/amp` actually reaches late in the guided
window. Every step there was forced to a prescribed distance regardless of how little the loss asked for.

**Does NOT motivate it.** The two-protein iterated-descent observation (17-20% reduction in independently
measured conventional SASA loss alongside -0.003 to -0.005 A RMSD, and torsion arms with loss down and
RMSD up) is an **observation, not a ceiling**. Those arms descended `loss_v2`; the conventional scorer was
measured afterwards and did not drive the updates. A prior draft of this reasoning called that an
"oracle forward-model test" and squared a Spearman coefficient to claim a variance-explained figure.
**Both were wrong and are withdrawn.** They do not bound this or any other update procedure.

**The hypothesis remains unproven in the direction that matters:** useful accessibility information does
not guarantee a structural improvement. The method must exploit it while preserving the structural prior.

## 1. The loss and the gradient (corrected)

A residue's movement changes **other** residues' accessibility. Driving residue `i` from
`d(y_i - t_i)^2 / dx_i` alone would drop those cross terms and **is not in general a descent direction
for the total loss.** An earlier draft of this design proposed exactly that; it is withdrawn.

Declared:

    L_sum = SUM over scored residues j of ( a * f_j(x) + b - t_j )^2         <- SUM, not mean
    G_i   = SUM over atoms a in residue i of  dL_sum / dx_a                  <- all cross terms retained

`G_i` is the derivative of the **total** loss with respect to residue `i`'s rigid-translation parameter,
which is what a rigid translation is allowed to move. Using the sum removes the explicit `1/N` factor
that would otherwise make step magnitude depend on protein size.

**This does not guarantee size-independence**, only that no explicit `1/N` is introduced: environments,
burial and interaction counts still vary with size and composition. Per-protein `||G_i||` distributions
are therefore reported, and `g_ref` is calibrated across a size range (SS4).

**Affine calibration stays INSIDE the loss**, with `a = 0.98688, b = -0.00677` frozen. It cannot be
absorbed into `g_ref`: `b` shifts every residual rather than scaling the gradient, and was measured to
rotate the coordinate gradient by **15.8%** (`stage5/results/fit_comparison.csv`).

## 2. The update rule, stated completely

For each scored residue `i`:

    dx_i = -c * min( ||G_i|| / g_ref , 1 ) * G_i / ||G_i||        and  dx_i = 0 when G_i = 0

- **`c` caps the CLEAN-COORDINATE (x0) per-residue displacement**, not the sample displacement. This is
  deliberate: the failure this experiment targets is the large clean-coordinate excursion at
  `x0_rms = lam / amp`, so the bound must act where that excursion occurs.
- **Amplification handling is IDENTICAL in both guided arms: none.** `c` is the x0 cap directly in both.
  An earlier draft gave the bounded arm no `1/amp` compensation while leaving the mandatory arm on the
  historical `lam/amp` behaviour — that would have changed **two** things at once and could not have
  isolated the update rule. Corrected: `mandatory` normalises every nonzero gradient to a fixed
  clean-coordinate RMS of `c`; `bounded` scales it by `min(||G_i||/g_ref, 1)` with the same cap and the
  same convention. **The only difference between them is whether magnitude is mandatory-fixed or
  gradient-proportional.**
- The cap is a **bound, never a target**: residues with small `||G_i||` move proportionally less, and
  zero gradient gives zero movement. No renormalisation restores a fixed RMS.
- **`c = 0.40 A`.** *Disclosed:* chosen from the development dose-response above, where benefit peaked
  near 0.40 A and degraded by 0.75 A. This is legitimate use of development data for a design constant
  and is **not** independent justification; the evaluation panel is separate (SS5).

## 3. Arms

| arm | update |
|---|---|
| `unguided` | identical code path, zero displacement |
| `mandatory` | `-c * G_i/||G_i||` — every nonzero gradient normalised to the SAME clean-coordinate magnitude `c` |
| `bounded` | SS2: `-c * min(||G_i||/g_ref, 1) * G_i/||G_i||`, zero where `G_i = 0` |
| `shuffled` | the `bounded` rule against a residue-shuffled target vector — **REQUIRED, not optional** |

All four arms share: V3 + affine, the **summed** loss of SS1, per-residue rigid translation on the
detached Cartesian lever, the same guidance window, the same clean-coordinate cap convention and the
same amplification handling (none). Not composed-input, not torsion/chi, not the `confidence` gate.

**`shuffled` uses the SAME frozen `g_ref`** as `bounded`. Because shuffled targets produce different
residuals and therefore different gradients, the two arms will generally produce **different movement
magnitudes**. They are therefore **NOT dose-matched**, and are not described as such anywhere. Achieved
per-residue displacement and cumulative movement are logged for every arm (SS7) so the realised doses can
be compared directly rather than assumed equal.

**`shuffled` is required because of what the experiment claims.** The claim is information-specific — that
*correct* accessibility assignments help. Without a shuffled-reference arm, any improvement could come
from displacement alone, and the result would not support that claim. If budget is tight, **reduce panel
size or seeds, never drop this arm.**

**The historical compensated formulation (`lam/amp`, fixed sample RMS) is NOT an arm here.** Comparing
against it would be a comparison of *complete formulations*, not an isolated update-rule test, and would
be labelled as such if ever run.

## 4. Calibration of `g_ref`

**No structural outcome enters this calibration.** `g_ref` is a function of gradient magnitudes only; no
RMSD, no guided run and no evaluation-panel structure is used. It is computed and written to
`stage6/results/g_ref.json` **before the first evaluation run** and not recomputed afterwards.

Computed once, on **development** proteins only, before any evaluation run, then **frozen**:
`g_ref` = the median over development structures of the **75th percentile** of `||G_i||` at the first
guided step. So at the start of the window roughly a quarter of residues sit at the cap and the rest
move proportionally less — the rule is exercised, not saturated. The chosen value, and the per-protein
`||G_i||` distributions it came from, are recorded before the evaluation runs begin.

## 5. Panel, and disclosure of prior inspection

**Selection rule, outcome-independent and deterministic:** `model_selection` entries with a cached MSA and
both pools present, cluster-disjoint from the forward-model `train` and checkpoint sets, sorted by
cluster id ascending, first 8 taken. No outcome enters the rule.

**Prior inspection, disclosed in full.** Many `model_selection` entries have been inspected on
**forward-model** metrics (accessibility MAE, gradient stability, finite-step response): 1PTF_A, 4DXZ_A,
7DU6_A, 8PAZ_A, 1JN3_A, 2A4V_A, 2NVH_A, 3DLT_A, 3T6P_A, 6SRL_A, 7EHF_A, 5BOI_A, 5JJO_A, 6YZE_A, 6F4C_A.

> **CORRECTION, 2026-12-30.** This section previously claimed that **"none has been inspected on the
> outcome this experiment measures (guided structural accuracy)"**. **That was false.** All eight panel
> proteins appear in the phi/psi torsion campaign with guided structural outcome recorded per protein
> (`stage6/results/campaign_torsion/best_of_n.csv`), and all eight also appear in the unguided and
> accessibility-reranked campaigns (`stage6/results/A_normal_openfold/selected_candidates.csv`,
> `stage6/results/B_normal_reranked/selection_comparison.csv`). The accurate statement is: **none has
> been inspected under THIS bounded-update formulation.**

**Guided structural outcomes already seen on this panel**, best-of-N RMSD (A), phi/psi torsion guidance
with the V2 forward model -- a **different movement space and a different forward model** from the
Cartesian bounded update tested here, so these do not predict its result, but they are prior exposure
and are disclosed rather than concealed:

| entry | control | shuffled | torsion-guided | guided - control |
|---|---|---|---|---|
| 6SRL_A | 0.8275 | 0.9111 | 0.8764 | +0.0489 |
| 6F4C_A | 0.4050 | 0.4888 | 0.4768 | +0.0718 |
| 1PTF_A | 0.5769 | 0.5701 | 0.5948 | +0.0179 |
| 7DU6_A | 0.3159 | 0.3174 | 0.3141 | **-0.0018** |
| 8PAZ_A | 0.6714 | 0.6786 | 0.7159 | +0.0445 |
| 6YZE_A | 0.8353 | 0.7915 | 1.0020 | +0.1667 |
| 7EHF_A | 1.5172 | 1.4904 | 1.6273 | +0.1101 |
| 4DXZ_A | 0.4388 | 0.4200 | 0.4570 | +0.0182 |

Torsion guidance was **worse than control on 7 of 8**, the single exception (7DU6_A, -0.0018 A) being far
below any plausible resolution.

**This does not dispose of the selection concern, and is not offered as doing so.** An earlier version of
this paragraph argued that because guidance had previously looked *bad* here, the bias that would matter
runs the other way. That reasoning is withdrawn: prior inspection can motivate a **rescue** experiment
just as readily as it can favour apparent winners, and a panel chosen -- even unconsciously -- as one
where a previous method failed is not neutral either. What carries the weight is the **outcome-independent
selection rule** stated above and the disclosure itself, not the direction the earlier numbers happened
to point. The panel remains **development evidence** and nothing more.

**4QY7_A and 7QB8_A are excluded as a disclosed precaution**: they are the two proteins inspected on
guided structural outcome in the iterated-descent pilot, and they are left out rather than reasoned about.

> **CORRECTION, 2026-12-30.** A previous version of this paragraph asserted that those two proteins
> "motivated this experiment and set the cap `c = 0.40 A`". **That is not supported by the record and is
> withdrawn.** SS0 states the opposite in terms: the iterated-descent observation is listed under
> *"Does NOT motivate it"*. One withdrawn rationale must not be replaced by another unsupported one; a
> disclosed precautionary exclusion needs no further justification and none is claimed.

**Where `c = 0.40 A` actually came from, and the overlap it carries.** The dose-response of SS0 (12/12
improving at 0.15 A, 10/12 at 0.40 A, 6/12 at 0.75 A) is the **Stage 5 rotation-robustness study**
(`stage5/ROTATION_ROBUSTNESS_RESULTS.md`), measured on 6SRL_A, 7EHF_A, 5BOI_A, 5JJO_A, 6YZE_A and 6F4C_A
in predicted and perturbed form. **Four of those six -- 6SRL_A, 6F4C_A, 6YZE_A, 7EHF_A -- are in this
evaluation panel, i.e. half of it.** So the design constant `c` was chosen on a measurement that included
half the proteins it will be evaluated on.

Two things keep this short of outcome-tuning, and neither removes it: that dose-response is a
**forward-model** quantity (change in accessibility MAE under a prescribed displacement), not a
structural outcome, and it is already covered by the forward-model inspection disclosed above. But `c` is
a tuned design constant and the overlap is real. It is **disclosed here, not defended**, and any claim
resting on this panel inherits it.
`internal_eval` stays **CLOSED**. A1-A3 are not run.

## 6. Advancement criterion

**Seed spread is context, not a threshold.** A real paired effect can be smaller than ordinary
seed-to-seed variation; requiring it to exceed that spread would confuse sampling variability with
practical importance. A prior draft proposed exactly that and it is withdrawn. The control pools (5 seeds
x multiple samples per entry, already on disk) are used **only** to estimate within-protein variability
and to plan precision.

**Declared meaningful effect, before measurement:** a per-protein reduction in C-alpha RMSD of
**>= 0.10 A** against `unguided`. *A disclosed convention, not a derived bound* — the scale at which a
structural change is worth the compute and complexity guidance adds. **Not** set from the two-protein
0.005 A observation, which is not an appropriate advancement threshold.

**Aggregation and uncertainty, defined now (an earlier draft left this ambiguous):**

1. **Within each protein**, pair `bounded` against `unguided` by seed and sample index, then average those
   seed-level differences. This gives ONE paired mean difference per protein, `D_p`, with a
   bootstrap 95% interval over its own seeds. RMSD is **never averaged across proteins.**
2. **Primary criterion (an EXPLORATORY ADVANCEMENT CONVENTION, not a significance test):**
   `D_p <= -0.10 A` in **>= 5 of the 8** proteins. Not every protein (one hard case should not veto a
   real effect) and not a pooled or median value alone (that hides heterogeneity).

   **This count is NOT confirmatory statistical significance and is not presented as such.** With only a
   few seeds per protein, a per-protein bootstrap resamples only that handful of paired differences;
   10,000 draws do not manufacture independent information, and a rule combining eight such intervals has
   **no calibrated overall error rate.** Seed-bootstrap intervals are reported and explicitly **labelled
   exploratory**. The honest unit of evidence is the raw table.

   **Every protein's individual paired seed differences are reported**, not only the per-protein mean.
3. **Information-specificity, same rule:** `bounded` must also beat `shuffled` by the same margin in
   **>= 5 of 8**. Failing this means the effect is not attributable to correct accessibility assignments,
   whatever the comparison against `unguided` shows.
4. **Seed count and attrition, declared now:** the planned seed count per protein is fixed at the
   smoke-test stage (SS9) and recorded before the run. If fewer runs finish successfully, the affected
   protein is reported **with its actual completed seed count**; intervals are withheld for any protein
   with fewer than 3 completed seeds, which is then marked **UNRESOLVED**.

   **An unresolved protein stays in the denominator.** All eight remain visible in the per-protein table
   and the advancement count stays **out of 8**: an unresolved protein counts as *not meeting* the
   criterion, never as removed. Shrinking the denominator to the proteins that happened to finish would
   let attrition inflate the success rate. Attrition is reported as a count and a reason, exactly as step
   failures are.
5. **Separate advancement checks, not folded into the above:**
   - **worsening count** — the number of proteins with `D_p >= +0.10 A`, reported in its own right;
   - **geometry** (SS7), which can fail a run independently of RMSD.
   A result that meets (2) and (3) while worsening several proteins or failing geometry is **not** an
   advancement.

## 7. Also reported, not gated

Backbone geometry (bond lengths, angles, clashes, peptide outliers) before and after; conventional SASA
agreement against the experimental reference; **actual achieved movement** per residue and cumulative
displacement, since the point of the rule is that movement should vary; wall and core hours.

**Geometry safeguard:** a run whose peptide-bond outlier count exceeds the `unguided` arm's maximum on
the same protein is reported as a geometry failure regardless of its RMSD. Backtracking on accessibility
loss alone is explicitly insufficient — lower accessibility loss has already been observed alongside
worse structures.

## 8. Budget and outcome handling

Budget: **<= 24 aggregate wall-hours** across all arms, measured and reported. Exceeding it stops the
experiment and reports what completed; it does not license a larger run.

- **Criterion met:** a bounded, gradient-sensitive rule is a viable update for this lever. That is a
  development finding and still does not authorise a Stage 6 campaign.
- **Criterion not met:** reported as a limitation. The model, rule, panel and criteria are not revised in
  response; any follow-up needs its own pre-registration.
- Failed or invalid updates are reported with counts and reasons, never dropped into a smaller sample.

## 9. Scope and execution

**V3 at (0.10, 256) + affine remains a candidate that FAILED its declared robustness gate (C-B).** This
experiment is an **exploratory test of a new update formulation**, run with that model held fixed and its
unresolved orientation sensitivity disclosed. It is **not** advancement under that gate, and no outcome
here retrospectively passes it. If the bounded rule succeeds, the orientation question is still open and
still requires its own resolution.

**GPU use is an execution choice, not a mathematical requirement.** The 24 wall-hour figure is
extrapolated from short-chain (88-123 residue) CPU timings and is **not informative** for this panel
until measured. Available here: project `gs_ccds_taisp` with GPU queues (`gpu_a40` verified working in
`stage6-runs/gpu/bench_sasa.pbs`), alongside `as_sbs_richard.she` on CPU queues.

**Order of execution, declared:**
1. A **runtime/memory smoke test** on the actual environment and panel sizes, measuring cost only. **No
   structural outcome is computed or used.**

   **What it MAY settle, and by what rule** (an earlier draft said "nothing may change on this basis",
   which contradicted the test's purpose):

   | choice | rule |
   |---|---|
   | device (CPU / GPU) | the cheapest configuration that passes the precision gate below |
   | dtype | float64 by default; a lower precision ONLY if it passes the precision gate |
   | chunking / batch size | whatever fits memory; no effect on computed values |
   | seed count | the largest `s` in (5, 4, 3) whose projected total fits the frozen budget |

   **Panel size is NOT a budget lever.** An earlier draft allowed reducing the panel to 4, which directly
   contradicts an advancement rule requiring **5 of 8** — a 4-protein run cannot satisfy it at all. The
   advancement experiment is **eight proteins or it is not the advancement experiment.**

   **What it may NOT settle, under any outcome:** the arms (all four run, none dropped), the cap `c`, the
   loss, `g_ref` or its calibration, the movement space, the panel's membership *order* or selection
   rule, the declared effect size, or any advancement criterion.

   **If 8 proteins x 3 seeds x all four arms does not fit the budget, the advancement experiment is not
   run** and the budget constraint is reported as the result.

   A smaller run may still be performed, but it is labelled **TECHNICAL FEASIBILITY ONLY**: it cannot
   satisfy the 5/8 rule, it is not evidence for or against advancement, and **the count is not
   rescaled to a percentage or a fraction of whatever ran.** Controls are never dropped, and per-protein
   uncertainty is never claimed more precisely than the seeds support.

   ### Precision gate (declared BEFORE any timing is seen)

   A dtype below float64 is admissible **only** if, on the panel's experimental structures, against a
   float64 CPU reference:
   - maximum relative per-residue **value** error <= **1e-4**;
   - **gradient** cosine (per-residue translation gradient `G_i`) >= **0.9999**;
   - relative error in `||G_i||` <= **1e-3**.

   **Near-zero regime, declared explicitly.** Relative error and cosine are unstable or undefined as the
   reference approaches zero, so they are not evaluated there:
   - a residue with `|y_ref| < 1e-3` (relative-accessibility units) is judged by **absolute** value error
     `<= 1e-5` instead;
   - a residue with `||G_ref,i|| < 1e-3 * max_j ||G_ref,j||` has **no cosine evaluated** and is judged by
     `||G_i - G_ref,i|| <= 1e-3 * max_j ||G_ref,j||`. Scaling to the structure's largest gradient is
     deliberate: under the bounded rule such a residue moves essentially not at all, so its direction is
     not what matters.
   - **The number of residues falling into each regime is reported**, so a configuration cannot pass by
     having most of its residues excluded from the strict test.

   Speed is **not** a criterion for this choice and cannot override a failed check. The model uses a
   `sigmoid(gap / w)` with `w = 0.10` and a true `min` over probe-point gaps, both of which can lose
   resolution in reduced precision, so this is a correctness question rather than a performance one. The
   gate is measured by `stage6/precision_gate.py` and its result recorded before the main run.
2. `g_ref` calibration, frozen and written to disk.
3. The complete experiment, with **all four arms**, on a panel and seed count sized to the measured cost
   and the frozen budget.

**Nothing is submitted without explicit approval.**

---

## Addendum, 2026-12-30 — smoke-test result: the experiment does not fit the frozen budget

> **Partly superseded by the amendment at the end of this document (same date).** The cost
> measurements below stand. The conclusions drawn from them — that the experiment "does not run"
> and that the budget constraint "is the result" — do not: the 24-wall-hour limit they are measured
> against has since been explicitly superseded, and the correct accounting unit is core-hours, not
> aggregate wall-hours. Read both.

**Superseded:** §9's statement that the 24 wall-hour figure "is extrapolated from short-chain (88-123
residue) CPU timings and is **not informative** for this panel until measured." It has now been measured
on the actual panel. **The number that settles it: 52.12 forward-model wall-hours at the smallest
permitted seed count, against a frozen budget of 24.**

Measured by `stage6/smoke_cost.py` (job 4244744, CPU, `as_sbs_richard.she`, 18 min wall / 33 min CPU);
raw rows in `stage6/results/smoke_cost.json`. Cost only — **no structural outcome was computed.**

Panel resolved under the frozen outcome-independent rule, 8 proteins / 8 clusters / 88-363 residues:
6SRL_A, 6F4C_A, 1PTF_A, 7DU6_A, 8PAZ_A, 6YZE_A, 7EHF_A, 4DXZ_A.

CPU float64, one forward+backward of the summed loss with the `index_add_` residue gradient:

| entry | res | atoms | s |
|---|---|---|---|
| 1PTF_A | 88 | 637 | 5.11 |
| 7DU6_A | 91 | 678 | 5.94 |
| 8PAZ_A | 123 | 933 | 10.87 |
| 4DXZ_A | 111 | 886 | 11.30 |
| 6SRL_A | 207 | 1550 | 35.65 |
| 7EHF_A | 217 | 1590 | 38.79 |
| 6YZE_A | 336 | 2575 | 104.95 |
| 6F4C_A | 363 | 2799 | 134.89 |
| **panel total** | | | **347.50** |

Cost grows roughly **quadratically in atom count** (637 -> 2799 atoms, x4.4; 5.11 -> 134.89 s, x26.4),
as expected for `cdist` between `n_atoms` centres and `n_atoms x K` probe points. The two longest chains
account for **69%** (239.8 / 347.5 s) of the panel's cost.

Projection at 60 guided evaluations per run:
- one (arm, seed) over the whole panel: 347.50 x 60 = 20,850 s = **5.79 h**
- 3 guided arms (`mandatory`, `bounded`, `shuffled`) x 3 seeds = 9 such runs = **52.12 h**
- the `unguided` arm costs no forward-model time; **sampler time is additional and was not measured**,
  so 52.12 h is a floor, not an estimate of the total.

**Against the declared rules.** Seed count is the only budget lever that applies here and it is already
at its floor (3 of the permitted 5/4/3). Panel size is explicitly not a lever. 52.12 > 24 by a factor of
**2.17**, before any sampler time. Under §9 as written: **the advancement experiment does not run on
CPU/float64, and the budget constraint is the result.**

Note on "aggregate": 24 wall-hours was declared as an *aggregate* across arms. Splitting the work into
parallel PBS jobs (e.g. one per protein x arm, the largest of which would be 3 seeds x 60 x 134.89 s =
6.75 h) shortens time-to-result but does **not** reduce aggregate hours, so it is not a route to
compliance. Recording this explicitly so it is not mistaken for one later.

**Two admissible paths remain, neither yet established:**
1. **GPU float64.** A permitted device choice, and the A40 row was never obtained: job 4244675 has sat
   in `gpu_a40` since submission with `comment = Not Running: would exceed project gs_ccds_taisp's limit
   on resour[ce]` (61 held / 6 running in that queue). It is blocked at the project level, not queued
   behind a backlog. Left queued; if it starts, the row is added here. The A40's FP64 throughput is a
   small fraction of its FP32, so a GPU win is **not** assumed — that is exactly what the unobtained
   measurement would decide.
2. **A dtype below float64**, admissible *only* through the precision gate of §9, which is a correctness
   test; speed cannot override its failure. Submitted as job 4246349 (CPU). If `cpu/float32` is rejected,
   float64 stands and path 2 closes.

If both paths close, the advancement experiment is not run. Per §9, a smaller run would be labelled
**TECHNICAL FEASIBILITY ONLY**, cannot satisfy the 5-of-8 rule, and its count is not rescaled.

### Precision gate, measured 2026-12-30 (job 4246450, CPU): `cpu/float32` **REJECTED**

`stage6/results/precision_gate.json`. Against the float64 CPU reference on the panel's experimental
structures, 1503 scored residues:

| entry | max value rel | min cosine | max \|\|G\|\| rel | near-zero v/g |
|---|---|---|---|---|
| 6SRL_A | 1.40e-05 | 1.000000 | 1.49e-04 | 6/1 |
| 6F4C_A | 1.41e-05 | 1.000000 | 1.57e-04 | 12/0 |
| 1PTF_A | 3.32e-06 | 1.000000 | 4.42e-05 | 1/0 |
| **7DU6_A** | 3.45e-06 | **0.936240** | **1.51e-01** | 0/0 |
| 8PAZ_A | 1.15e-05 | 1.000000 | 1.03e-04 | 2/0 |
| 6YZE_A | 7.72e-06 | 1.000000 | 2.04e-04 | 6/0 |
| 7EHF_A | 6.87e-06 | 1.000000 | 8.78e-05 | 4/0 |
| 4DXZ_A | 5.98e-06 | 1.000000 | 9.78e-05 | 1/0 |

Worst over the panel: value 1.41e-05 (tol 1e-4, **passes**), cosine 0.936240 (tol 0.9999, **fails**),
`||G||` relative 1.51e-01 (tol 1e-3, **fails by 151x**). Near-zero regimes are small and comfortably
inside their absolute bounds (value 32/1503 res, max 1.75e-08 vs tol 1e-05; gradient 1/1503 res, max
1.20e-08 of `gmax` vs tol 1e-03), so **the rejection is not an artefact of residues being excluded from
the strict test** — the declared reporting of those counts is what establishes this.

**The informative part is the asymmetry.** Values are essentially exact in float32 everywhere; it is the
*gradient* that fails, and it fails on exactly **one structure of eight** while the other seven are
clean to 1e-4. A speed-motivated dtype choice validated on values alone, or on a majority of
structures, would have passed this and been wrong.

**The mechanism is NOT established and is not claimed here.** Near-tie routing through the `min` over
probe-point gaps, or the sharpness of `sigmoid(gap / w)` at `w = 0.10`, are plausible candidates, but
the table above identifies neither the probe points nor the operations responsible. Diagnosing it would
need its own instrumented comparison. The gate's verdict does not depend on the cause, and **seven
structures passing is not grounds for waiving the eighth.**

**Consequence: float64 stands for this run.** What is rejected is **the tested `cpu/float32`
configuration** — not reduced precision in general. Mixed-precision schemes or a revised implementation
are **separate proposals requiring their own pre-registration**, not permitted workarounds for this
experiment. The only remaining admissible route to the frozen 24 wall-hour budget is GPU float64, which remains **unmeasured** —
job 4244675 is still queued and blocked at the project level on `gs_ccds_taisp`. Per SS9, if that path
also closes, **the advancement experiment is not run and the budget constraint is the result.**

**Code change required to measure this at all.** `stage5/forward_model_v3.py:radii()` built its van der
Waals table with `dtype=torch.float64` hardcoded, so `module.to(dtype=float32)` left the radii double
against single-precision coordinates and `cdist` raised `expected scalar type Double but found Float`.
The module had never been executed below float64; the reduced-precision lever was in this
pre-registration as admissible without ever having run. Fixed to follow `self.dr.dtype`, which is
`torch.float64` whenever `dr` is float64, so float64 behaviour is preserved **by construction**.
*No regression comparison against the pre-fix code has been run*, so bit-identity is **not claimed as
verified** — it is an argument from the construction of the change, and a float64 regression check
remains outstanding before any result is treated as confirmed unaffected.

---

## Amendment, 2026-12-30 — the inherited 24-wall-hour limit is superseded

**Recorded before any structural outcome has been examined.** The smoke test and the precision gate
computed cost and numerical agreement only; no guided sample, no RMSD, no accessibility outcome has been
produced or looked at. That is what makes this an amendment to a resource plan rather than a moved
goalpost, and it is the condition under which it is legitimate.

### What is superseded, and why

SS8's **`<= 24 aggregate wall-hours`** is withdrawn and replaced by the plan below. The reason is that it
was **inherited from a different calculation**: 24 wall-hours was set in `stage5/WK_SELECTION_RULES.md`
as a *model-selection* constraint, where it decided which `K` was admissible (recomputed there to admit
`<= 8.89 s/structure`, i.e. `K` up to 256). In this experiment the forward model is already frozen at
(0.10, 256) and the question is the update rule, so the number selects nothing. It was also measured on
**88-123 residue chains**, with an explicit caveat at `WK_SELECTION_RULES.md:198` that larger proteins
would exceed it; this panel spans 88-363 residues, cost is roughly quadratic in atom count, and the four
small chains are **9.6%** of the panel's cost (33.2 of 347.5 s) against **69%** for the two longest. The
52.12 h is what that caveat predicted.

**Two things this reasoning does NOT establish, stated so they are not read into it:**

1. **An uncertain estimate paired with a binding limit is not automatically void.** SS9 called the 24-hour
   figure "not informative for this panel until measured", and SS8 made it binding anyway; that was an
   internal inconsistency in the document, but it does not mean the limit lapsed on its own. A spending
   cap can be perfectly valid while the forecast under it is poor. The limit is being **explicitly
   superseded by this amendment**, on the record, not declared retroactively inapplicable.
2. **Aggregate resource use still matters.** Splitting the work across parallel jobs shortens
   time-to-result and changes nothing about consumption or allocation charges. The earlier addendum's
   remark that parallelism "is not a route to compliance" was right for the wrong unit: the fix is not to
   keep an aggregate *wall-hour* cap but to account in **core-hours / scheduler allocation units**
   alongside elapsed time. Measured so far, forward model only: 52.12 elapsed hours at `ncpus=8` is
   **~417 core-hours**, against 6.4 core-hours for the rotation-robustness check. That is a real cost and
   is tracked as one.

### The replacement plan

**Fixed, and not budget levers** (unchanged from SS2-SS7): 8 proteins (6SRL_A, 6F4C_A, 1PTF_A, 7DU6_A,
8PAZ_A, 6YZE_A, 7EHF_A, 4DXZ_A), 3 seeds, **all four arms** (`unguided`, `mandatory`, `bounded`,
`shuffled`), the cap `c`, the loss, `g_ref`, the movement space, and every advancement criterion.

| item | value |
|---|---|
| scheduling unit | one job per (protein x guided arm) = 24 jobs, 3 seeds each; `unguided` batched separately |
| max concurrent jobs | **8** |
| per-job walltime | **24 h**, hard |
| allocation accounting | **core-hours and GPU-hours**, reported alongside elapsed time |
| total allocation ceiling | **set from the end-to-end benchmark below x 2.0 safety factor**, and requires explicit agreement against available allocation before submission |
| calendar deadline | **2027-01-31.** Not met by then, the experiment is reported as not run |
| failure / retry policy | a job that fails on infrastructure (walltime, node, queue) may be resubmitted **unchanged, at most twice**; a job that fails on a code or data error stops the run until the cause is fixed and recorded here |
| extra runs | **none.** No additional seeds, proteins, arms or repeats may be added in response to a favourable, unfavourable or ambiguous outcome |

### Required before submission: full-pipeline cost estimate

The 52.12 h figure is **forward-model time only**. OpenFold3's own sampling time and memory were never
measured and may dominate it.

**The estimate is NOT one benchmark run multiplied by the number of runs.** Forward-model cost varies by
**26x across this panel** (5.11 s on 1PTF_A to 134.89 s on 6F4C_A) and scales roughly quadratically in
atom count, so a single configuration characterises no other protein. The total is built instead as:

> **per-protein forward-model time** (the eight measured values already in
> `stage6/results/smoke_cost.json`) **+ measured sampler overhead**, summed over the fixed 8 proteins x
> 3 seeds x 4 arms.

Sampler overhead is what the benchmark supplies, and it is assumed to scale with protein size in its own
right; if the benchmark shows it does not scale as assumed, the estimate is rebuilt rather than patched.

**Benchmark configuration, declared now, before any outcome is seen:**

| item | value | why fixed in advance |
|---|---|---|
| protein | **6F4C_A** (363 res, 2799 atoms) | the largest and most memory-demanding panel member; benchmarking a small chain would understate peak memory and could pass a configuration that later fails at scale |
| arm | **`bounded`** | the arm whose update rule carries the extra per-step work; declared now so the choice cannot follow an outcome |
| seeds | 1 | cost only |
| measured | wall-time, core-hours, GPU-hours, **peak memory** | |
| scored | **nothing** | no structural outcome is computed, written or examined |

**On the 2.0 safety factor.** It is a **resource convention for requesting an allocation, not evidence
that the estimate is conservative.** Nothing has been measured that bounds the error of extrapolating
sampler overhead across a 26x cost range. If the real total overruns it, that is a failed estimate to be
reported as such -- not a licence to continue to 2.0x and stop.

**The precision gate is unchanged.** `cpu/float32` stays rejected; float64 stands. Nothing in this
amendment touches it, and a resource argument may not reopen it.

**Status after this amendment: the bounded-update experiment is PENDING FULL-PIPELINE FEASIBILITY.** It
is not scientifically failed, nothing has been learned about whether bounded guidance works, and it is
no longer blocked by the superseded 24-hour limit.

### Implementation and technical checks, 2026-12-30 (job 4246757)

The experiment is implemented in two files, deliberately split so the checks cannot pass against a
re-implementation of the thing they are checking:

- `stage6/bounded_update.py` -- the loss of SS1, the residue gradient and the SS2 update rule, as a
  library. The runner and the checks import the **same** functions.
- `stage6/bounded_update_run.py` -- the sampler runner. The hook is attached for **every** arm,
  `unguided` included, so the code path is identical across arms and only the update differs.
  Amplification is recorded and **never applied**: `c` is the x0 cap directly in both guided arms.

`stage6/bounded_update_checks.py`, results in `stage6/results/bounded_update_checks.json`. No structural
outcome is computed, written or examined by any of it.

| check | result |
|---|---|
| **C1** zero strength reproduces the unguided path | PASS -- `c = 0` gives bitwise-zero displacement in all three guided arms; `x + dx == x` exactly |
| **C2** cross-residue terms retained | PASS -- cosine(full `G_i`, diagonal-only `G_i`) spans **0.3014-0.9953** over the probe residues, norm ratio up to **60.0x**; off-diagonal block `max abs 1.514e-04` |
| **C3** one clean-coordinate and amplification convention | PASS -- `g_ref -> 0` makes `bounded` **bitwise equal** to `mandatory`; `g_ref -> inf` drives it to `4.00e-07 A`; at the real `g_ref` directions agree to cosine `1.000000000000` |
| **C4** cap, zero gradient, logging | PASS -- max `\|dx\|` excess over `c` is **5.55e-17** against a declared `CAP_TOL = 1e-9`; 22 residues at the cap, 66 strictly below; a zeroed `G_i` gives exactly zero |
| **C5** explicit failure statuses | PASS -- `unknown_arm`, `missing_g_ref` (x2), `nonfinite_gradient`, `zero_gradient`, and `LoaderError` for a missing structure. No silent no-ops |
| **C6** element inference vs the trusted loader | PASS -- **8 panel proteins, 11,648 atoms, 38 distinct names: 0 mismatches, 0 unmapped**; elements seen `C, N, O, S, SE` |

**C2 is the substantive one.** The diagonal-only gradient is not a mild approximation: for some residues
it points in a materially different direction and is **60x smaller**. The SS1 correction that withdrew the
per-residue-local formulation was not a technicality -- that draft would have descended something other
than `L_sum`.

**On C6's scope.** Elements come from the batch's own `ref_element` (one-hot over atomic number), which is
metadata rather than inference; the atom-name inference is a **cross-check** that halts the run on
disagreement, and its scope is standard protein heavy atoms plus SE, with unsupported names rejected
rather than guessed. **SE is present in this panel and agrees**, so the selenomethionine path is covered
-- an earlier note that it was not covered was based on 1PTF_A alone and is withdrawn. Agreement on this
panel validates these inputs, not every possible input.

**What these checks do NOT establish.** They are local implementation properties measured without the
sampler. **Zero-guidance continuation through the real rollout, and sampler integration generally, remain
unverified** until the end-to-end benchmark runs. No advancement run has been performed.
