# Bounded, gradient-sensitive corrections — ACTIVE PROTOCOL

**The one authoritative plan for current Stage 6 work.** Part A is the four-arm advancement experiment;
Part B is the geometry pilot that gates it. Superseded records are in
[archive/INDEX.md](archive/INDEX.md); dated small studies and corrections are in
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), which also carries the **deviation register** (D1-D7) referenced
below.

**Status.** Part B declared, not run. Part A declared and **not approved** — its 906.8 core-hour ceiling
is unapproved and it does not run until Part B passes and approval is given.

**This is NOT a route to retrospectively passing the V3 candidate that failed C-B** in
`stage5/ROTATION_ROBUSTNESS_RESULTS.md` (deviation D5), and nothing here revises that result.

---

# PART A — The four-arm advancement experiment

## 0. What motivates this, and what does not

**Motivates it (measured, this project):** a dose-response **in accessibility agreement**. In the
snapshot check the per-residue rigid step improved `dmae_canonical` -- the change in forward-model
accessibility MAE -- on **12/12** structures at 0.15 A, **10/12** at 0.40 A and **6/12** at 0.75 A, with
mean benefit collapsing ~4x from its peak — across the range `lam/amp` actually reaches late in the guided
window. Every step there was forced to a prescribed distance regardless of how little the loss asked for.

**What this dose-response is NOT.** `stage5/results/rotation_robustness.csv` carries **no RMSD column**:
the study measured accessibility agreement only. So it motivates **testing** smaller, gradient-sensitive
corrections, and it does **not** establish that mandatory displacement caused the earlier structural
failures, nor that capping it will fix them. An earlier summary of this section said the step "improved
12/12 structures" without naming the metric, which reads as a structural claim. **That phrasing is
withdrawn**; the qualification in §5 was correct and is now carried here too.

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
are therefore reported, and `g_ref` is calibrated across a size range (§4).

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
  and is **not** independent justification; the evaluation panel is separate (§5).

## 3. Arms

| arm | update |
|---|---|
| `unguided` | identical code path, zero displacement |
| `mandatory` | `-c * G_i/||G_i||` — every nonzero gradient normalised to the SAME clean-coordinate magnitude `c` |
| `bounded` | §2: `-c * min(||G_i||/g_ref, 1) * G_i/||G_i||`, zero where `G_i = 0` |
| `shuffled` | the `bounded` rule against a residue-shuffled target vector — **REQUIRED, not optional** |

All four arms share: V3 + affine, the **summed** loss of §1, per-residue rigid translation on the
detached Cartesian lever, the same guidance window, the same clean-coordinate cap convention and the
same amplification handling (none). Not composed-input, not torsion/chi, not the `confidence` gate.

**`shuffled` uses the SAME frozen `g_ref`** as `bounded`. Because shuffled targets produce different
residuals and therefore different gradients, the two arms will generally produce **different movement
magnitudes**. They are therefore **NOT dose-matched**, and are not described as such anywhere. Achieved
per-residue displacement and cumulative movement are logged for every arm (§7) so the realised doses can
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
> withdrawn.** §0 states the opposite in terms: the iterated-descent observation is listed under
> *"Does NOT motivate it"*. One withdrawn rationale must not be replaced by another unsupported one; a
> disclosed precautionary exclusion needs no further justification and none is claimed.

**Where `c = 0.40 A` actually came from, and the overlap it carries.** The dose-response of §0 (12/12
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
   smoke-test stage (§9) and recorded before the run. If fewer runs finish successfully, the affected
   protein is reported **with its actual completed seed count**; intervals are withheld for any protein
   with fewer than 3 completed seeds, which is then marked **UNRESOLVED**.

   **An unresolved protein stays in the denominator.** All eight remain visible in the per-protein table
   and the advancement count stays **out of 8**: an unresolved protein counts as *not meeting* the
   criterion, never as removed. Shrinking the denominator to the proteins that happened to finish would
   let attrition inflate the success rate. Attrition is reported as a count and a reason, exactly as step
   failures are.
5. **Separate advancement checks, not folded into the above:**
   - **worsening count** — the number of proteins with `D_p >= +0.10 A`, reported in its own right;
   - **geometry** (§7), which can fail a run independently of RMSD.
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
job 4244675 is still queued and blocked at the project level on `gs_ccds_taisp`. Per §9, if that path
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

§8's **`<= 24 aggregate wall-hours`** is withdrawn and replaced by the plan below. The reason is that it
was **inherited from a different calculation**: 24 wall-hours was set in `stage5/WK_SELECTION_RULES.md`
as a *model-selection* constraint, where it decided which `K` was admissible (recomputed there to admit
`<= 8.89 s/structure`, i.e. `K` up to 256). In this experiment the forward model is already frozen at
(0.10, 256) and the question is the update rule, so the number selects nothing. It was also measured on
**88-123 residue chains**, with an explicit caveat at `WK_SELECTION_RULES.md:198` that larger proteins
would exceed it; this panel spans 88-363 residues, cost is roughly quadratic in atom count, and the four
small chains are **9.6%** of the panel's cost (33.2 of 347.5 s) against **69%** for the two longest. The
52.12 h is what that caveat predicted.

**Two things this reasoning does NOT establish, stated so they are not read into it:**

1. **An uncertain estimate paired with a binding limit is not automatically void.** §9 called the 24-hour
   figure "not informative for this panel until measured", and §8 made it binding anyway; that was an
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

**Fixed, and not budget levers** (unchanged from §2-§7): 8 proteins (6SRL_A, 6F4C_A, 1PTF_A, 7DU6_A,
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

- `stage6/bounded_update.py` -- the loss of §1, the residue gradient and the §2 update rule, as a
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
it points in a materially different direction and is **60x smaller**. The §1 correction that withdrew the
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

### Qualifications on the technical runs, 2026-12-30

Recorded before their results are read, so none of them is a reinterpretation after the fact.

**1. The post-step change removes one backward pass, not half the guidance cost.** An earlier note here
said the diagnostic "doubled" the forward-model cost and that making it value-only halved it. That
overstates it: what is removed is **one backward**; the post-step **forward** evaluation remains, and a
guided step still pays gradient + diagnostic. `bounded_update_run.py` now times both separately
(`sec_gradient`, `sec_diagnostic`) and `benchmark_e2e.py` reports the diagnostic's measured share. The
projection is built from the **measured per-step cost including the diagnostic**, scaled onto each
protein's own smoke-test timing -- **no 2x correction is applied anywhere.**

**2. The calibration is a seven-protein calibration, not the declared ten.** 1AYD_A, 3RNT_A and 2H36_A
have no cached MSA in either location and cannot be sampled. `g_ref.json` therefore records
`n_declared`, `n_used`, the full `failures` list and an explicit `procedure_deviation` string, and the
script **refuses to write the artifact** if any declared protein is neither a success nor a recorded
failure. The deviation is not cosmetic: a median over seven is less stable than over ten, and the
omissions are **not random with respect to size or composition** -- they are whichever proteins lack a
cached MSA. The artifact must not be described as the ten-protein calibration §4 specified. The seven
used were verified **cluster-disjoint** from the §5 evaluation panel.

**3. mmCIF coordinates cannot establish bitwise identity.** They are written to three decimals, so the
zero-guidance control establishes **agreement at serialisation resolution (1e-3 A)** and nothing
stronger. It is labelled that way in the script, in its output and in `zero_guidance_control.json`
(`claim_scope`), and the word *bitwise* is not used of it.

To give that bound a scale, the control now runs four rollouts rather than two: **A** the runner's
unguided arm, **B** the original sampler with no hook, **C** a repeat of A (the sampler's own
**reproducibility floor**), and **D** the unguided arm with `--probe-gradient`. A-vs-B is only
interpretable relative to A-vs-C, since no comparison can resolve below the floor.

**4. `--probe-gradient` is INTENDED to leave sampling unchanged; that is not established.** Returning no
correction is necessary but not sufficient -- RNG consumption or other hook side effects would not show
up as a returned displacement. Arm **D** above is what tests it. Until that comparison is read, the
calibration rollouts are described as *intended-unperturbed*, never as verified-unperturbed.

**Reporting constraints for these runs, fixed before their results are read:**

- **A-vs-C is the repeatability of the HOOKED runner, not an independent noise floor for the original
  sampler.** B is a different program. So A-vs-C is context for reading A-vs-B and **cannot by itself
  explain an A-B difference**: a difference exceeding the A-C spread is not thereby attributed to the
  hook, and one within it is not thereby excused. It will be reported as repeatability, not as a noise
  floor for B.
- **Agreement at three-decimal mmCIF precision is rounded-output agreement.** The report will give the
  **observed maximum coordinate differences** and confirm **atom correspondence** (identical atom sets,
  same order). It will not infer finer agreement than 1e-3 A, and it will not claim the internal
  trajectories were unchanged -- only the serialised output was compared.
- **The four-way control can test whether gradient probing changes the SERIALISED OUTPUT.** It cannot
  establish that every internal state is identical, and will not be reported as doing so.

### `g_ref` frozen, 2026-12-30/31 (job 4246785)

**`g_ref = 0.026849667701825404`**, median of the 75th percentile of `||G_i||` at the first guided step
over **7** development structures (`stage6/results/g_ref.json`). Every arm consumes the **full-precision
value read from that file**; `bounded_update_run.py` parses it from JSON and never rounds. The
abbreviated `0.026850` appears only in prose and is **not** the number any run uses.

| protein | n_res | p75 `\|\|G_i\|\|` |
|---|---|---|
| 1WHP_A | 96 | 0.02896 |
| 2YWZ_A | 111 | 0.02852 |
| 2NVH_A | 153 | 0.02685 *(median)* |
| 2A4V_A | 159 | 0.01583 |
| 1JN3_A | 251 | 0.01676 |
| 3DLT_A | 251 | 0.01453 |
| 3T6P_A | 345 | 0.03972 |

**CORRECTION.** The 2.73x min-max spread was described as "the measured version" of §1's caveat that the
summed loss is not size-independent. **That inference is withdrawn: these data do not show size
dependence.** Against residue count the association is negligible and not even consistent in sign --
Spearman `rho = -0.180` (p = 0.70), Pearson `r = +0.146` (p = 0.76), n = 7. The two 251-residue structures
differ from each other by 15%, while the smallest and the largest sit at opposite ends of the range. What
the spread shows is **variation in gradient scale across structures**, full stop. It does **not**
establish size dependence, and it does **not** establish that one frozen scalar is inappropriate.

**How this is checked, and how it is not.** The evaluation runs report, per protein and per step, the
**fraction of residues at the cap** and their **achieved movement** (`n_at_cap`, `dx_max`, `dx_mean`,
`dx_rms`, already logged by §7). Those are read as evidence about whether the bounded rule was exercised
or saturated. **`g_ref` is NOT recalibrated from them**, under any outcome: it is frozen before the first
evaluation run (§4) and a value re-derived from evaluation data would make the rule a function of the
data it is tested on.

### Zero-guidance control and end-to-end benchmark, 2026-12-31 (jobs 4260565, 4261075)

Both authorised technical runs are complete. **No structural scoring was performed and no advancement
run was launched.**

**Control (`stage6/results/zero_guidance_control.json`), 6F4C_A, seed 20261229, 2799 atoms.**
Atom correspondence confirmed in every comparison: identical atom sets, same order, 2799 atoms.

| comparison | what it tests | max abs delta | atoms differing |
|---|---|---|---|
| A vs C | repeatability of the **hooked runner** | 0.000 | 0 / 2799 |
| A vs B | hooked runner (unguided) vs **original sampler** `--no-hook` | 0.000 | 0 / 2799 |
| A vs D | `--probe-gradient` side effects on output | 0.000 | 0 / 2799 |

A-vs-B, which failed to run on the first attempt (`missing_msa`: `guide_diffusion.py` searches only the
Stage 3 candidate tree), now runs with the cache path supplied through the sampler's **own `--msa-glob`
option**; the reference sampler was **not edited**. With the hook attached and the arm unguided, the
runner reproduces the original sampler's serialised output.

**Scope of that claim, per the constraints fixed above.** This is agreement at **mmCIF serialisation
resolution (1e-3 A)**, not bitwise identity; differences below ~5e-4 A per coordinate are invisible to
it. A-vs-C is the **repeatability of the hooked runner**, not a noise floor for B, and is reported as
such. Only the **serialised output** was compared: the internal trajectories were not, and are not
claimed to be identical.

**Benchmark (`stage6/results/benchmark_e2e.json`), 6F4C_A / `bounded` / 1 seed, declared in advance.**

| quantity | measured |
|---|---|
| wall time | **8105.5 s = 2 h 15 m** |
| core-hours (ncpus=8) | **18.01** |
| GPU-hours | 0.0 (CPU node) |
| peak RSS | **66.0 GB** |
| guided applications | **60 / 60 expected** (200 steps, first at 140, 140 outside window) |
| max `\|dx\|` | 0.4000000000000001 |
| cap excess | **1.11e-16** vs `CAP_TOL = 1e-9` |
| residues at cap (mean/step) | 10.48 of 363 = **2.9%** |
| residues with zero gradient | 0.0 |
| outputs finite | yes |
| failures | 0 |

Forward-model cost per guided step: **125.06 s**, of which the value-only diagnostic is 5.57 s
(**4.5%**) -- consistent with the earlier correction that the optimisation removes one backward pass,
not half the guidance cost.

**The bounded rule was exercised, not saturated.** 2.9% of residues reach the cap per step and none has
a zero gradient, so the `g_ref`-scaled magnitude is doing the work for ~97% of moved residues. Per the
freeze section above, **`g_ref` is not recalibrated from this**.

**The forward-model loss falls from 0.5794 to 0.0204 (-96.5%) across the 60 guided steps.** This is the
quantity the update descends, measured on the model that defines it. It is reported here as a mechanical
check that the update acts in the intended direction. **It is not a result about structural accuracy**,
and it is not evidence that guidance improves predictions: no structure was scored against anything.

**Resource estimate, from measurement.** Per-protein cost is the smoke-test forward-model time scaled by
the measured/smoke ratio (**0.927**) plus sampler overhead measured here (0.215 s/atom).

| | |
|---|---|
| per (guided arm, seed), 8 proteins | **6.07 wall-hours** |
| 3 guided arms x 3 seeds | 54.59 wall-hours |
| unguided arm x 3 seeds | 2.09 wall-hours |
| **total** | **56.67 wall-hours = 453.4 core-hours** |
| **proposed ceiling (x2.0)** | **906.8 core-hours** |

**What the safety factor is and is not.** It is an **allocation convention**, not evidence that the
estimate is conservative. Nothing measured bounds the error of extrapolating a single protein's sampler
overhead across a panel spanning a **26x** cost range. The ceiling is a spending limit; exceeding it
stops the experiment rather than licensing a revision.

**Cost of guidance, measured.** The unguided 6F4C_A rollout through the original sampler took **370 s**;
the guided rollout took **8105 s** -- guidance costs **~22x** the rollout it guides on this protein. The
inherited 24-hour budget this supersedes was not merely optimistic; it was short by a factor of ~19 in
core-hours.

**Outstanding and unresolved**, unchanged by these runs: the float64 regression comparison for the
`forward_model_v3.radii()` dtype change; SeMet-vs-Met chemical equivalence (mapping validated,
equivalence not); the GPU route, which remains blocked by the `gs_ccds_taisp` allocation (job 4244675
still queued) and would additionally require `precision_gate.py` rerun on a GPU node.


---

# PART B — Development geometry pilot (preliminary, gates Part A)

**Status: declared, not yet run.** This pilot runs *before* the experiment above and can stop it. It was
added on 2027-01-01 after review found that every check performed to that point was an implementation or
execution check, and that the §7 geometry safeguard had never been exercised.

Scorer: `geometry_pilot.py`, unit tests `geometry_pilot_tests.py` (23/23 pass). Implementing the checker
needs no separate record; this section is its specification.

## 0. Purpose, and the gap it fills

Every check performed on the bounded update so far is an **implementation or execution** check: update
mathematics, cap handling, explicit failure statuses, zero-guidance reproduction of the original sampler,
finite outputs, runtime and memory. None of them asks whether the rule produces **acceptable structures**.

`BOUNDED_UPDATE_PREREG.md` §7 contains a geometry safeguard that can fail a run outright regardless of
RMSD. **It has never been exercised.** Of the 13 structures this work has produced, 4 are unguided
controls and 8 are probe-only rollouts that record `||G_i||` and displace nothing; **exactly one** has
atoms moved by the bounded rule, and it is 6F4C_A -- an evaluation-panel protein (§4 below).

This pilot exists to exercise that safeguard on development structures before any panel protein is run.

**This pilot is not the advancement experiment and cannot become it.** Per `BOUNDED_UPDATE_PREREG.md`
§9, the advancement experiment is eight proteins or it is not the advancement experiment; a 3-protein
run **cannot satisfy the 5-of-8 rule at all** and its count is **not carried forward** in any form.

### 1. What is fixed before running

| | |
|---|---|
| proteins | **1WHP_A (762 atoms), 2YWZ_A (850), 2NVH_A (1218)** -- development set of `results/g_ref.json`, verified cluster-disjoint from the §5 evaluation panel |
| arms | **`unguided`** and **`bounded`** only. No `mandatory`, no `shuffled` -- this is a geometry gate, not a comparison of rules |
| seeds | **20261229, 20261230, 20261231**, fixed here, identical across arms |
| `c` | **0.40 A**, the single frozen value. **No other strength is run**, so no strength can be selected |
| `g_ref` | **0.026849667701825404**, read full-precision from `results/g_ref.json`. **Not recalibrated from any pilot output** |
| model | V3 at `w = 0.10, K = 256` + affine `a = 0.98688, b = -0.00677`, summed loss, per-residue rigid translation |
| window | 200 steps, first guided step 140, 60 applications -- as measured in the benchmark |
| precision | `cpu/float64`. The float32 configuration stays **rejected**; the precision gate is unchanged |

**Not measured, by declaration:** native RMSD, conventional SASA agreement against the experimental
reference, or any other structural-accuracy quantity. This pilot reads geometry only. It therefore
cannot produce a structural-benefit result, and none will be claimed from it.

### 2. The geometry calculations, exactly

Computed in float64 on **resolved** residues. Distances in angstrom, angles in degrees.

**Sequence adjacency is defined on residue numbering, never on array position.** Two residues are
sequence-adjacent only if both are resolved **and their `label_seq_id` differ by exactly 1**. No peptide
bond, no inter-residue angle and no continuity measure is ever computed across an unresolved gap merely
because two resolved residues are consecutive in an array. Gaps are counted and reported separately.

**Chain continuity** *(its own convention, not a sigma multiple)*
- `ca_adjacent`: `|CA(i+1) - CA(i)|` over sequence-adjacent pairs, reference **3.80**, outlier `|dev| > 0.10`
- `n_chain_breaks`: sequence-adjacent pair with `ca_adjacent > 4.50`

**Backbone bond lengths** (Engh & Huber reference values; outlier at **4 sigma**)

| bond | reference | 4 sigma outlier |
|---|---|---|
| `C(i)-N(i+1)` peptide | 1.329 +/- 0.014 | `> 0.056` |
| `N-CA` | 1.459 +/- 0.020 | `> 0.080` |
| `CA-C` | 1.525 +/- 0.021 | `> 0.084` |
| `C-O` | 1.231 +/- 0.020 | `> 0.080` |

**Backbone bond angles** (Engh & Huber; outlier at **4 sigma**)

| angle | reference | 4 sigma outlier |
|---|---|---|
| `N-CA-C` | 111.0 +/- 2.7 | `> 10.8` |
| `CA-C-N` | 117.2 +/- 2.2 | `> 8.8` |
| `C-N-CA` | 121.7 +/- 2.5 | `> 10.0` |
| `CA-C-O` | 120.8 +/- 1.7 | `> 6.8` |

**Restricted heavy-atom proximity screen** *(its own convention, not a sigma multiple)*

**This is a screen, not validation.** No MolProbity, Phenix/`mmtbx` or `reduce`/`probe` is installed in
this environment (checked: only `gemmi` and `biotite` are importable). Proper clash analysis uses
nonbonded overlap with hydrogens and chemical context
([MolProbity](https://molprobity.lbl.gov/help/)); this has neither hydrogens nor a monomer library. It
is therefore named and reported as a **restricted heavy-atom proximity screen** and no result from it is
described as clash validation.

- **Overlap, not a universal cutoff.** A pair is flagged when `d < r_i + r_j - 0.40`, with `r` the
  element van der Waals radius already tabulated in `stage5/forward_model_v3.py`. A single distance
  threshold for every element pair is not used.
- **Connectivity is FIXED, never inferred from the structure under test.** An earlier draft derived the
  bond graph from interatomic distances in each output. **That was circular and is withdrawn**: a severe
  clash would be reclassified as a newly formed bond and excluded from the screen, and a grossly
  stretched genuine bond would drop out of bond-length assessment -- making the exclusions depend on the
  very damage the pilot exists to detect. Connectivity now comes from **residue templates**
  (`SIDECHAIN_BONDS`, all 20 standard residues plus MSE) plus the backbone and the peptide C(i)-N(i+1)
  of sequence-adjacent residues. A residue with no template **halts the scorer** rather than being
  guessed at.
- **Disulfide policy, documented.** The mmCIF written here carries **no `struct_conn` records**
  (checked), so SG-SG pairs are identified **once, on the matched unguided reference**, at `< 2.50 A`
  between different residues, both CYS. **That same pair set is passed unchanged to every guided
  structure**, so the exclusion cannot move with the guided coordinates. Where explicit connectivity
  exists it is preferred. Any other sulfur-sulfur approach is screened like any other pair.
- **Pairs within 3 bonds** of that fixed graph are excluded as geometrically constrained; everything
  else is screened, **including pairs inside one residue and inside adjacent residues**. Blanket
  exclusion of intra-residue or adjacent-residue pairs would hide real contacts and is not used.
- `n_ca_clashes`: retained separately at the existing convention -- CA pairs `< 4.00` with `|i - j| >= 3`
  (`scripts/guide_diffusion.py:109`) -- so the historical number stays comparable.

**Reported, never gated:** all means and maximum deviations, radius of gyration, achieved displacement
(`dx_max`, `dx_mean`, `dx_rms`, `n_at_cap`), loss trajectory, gap counts, wall and core hours, peak RSS.

**§7's safeguard is reproduced verbatim**, at its own threshold: `n_peptide_outliers` counted at
`|C(i)-N(i+1) - 1.329| > 0.10`, the exact criterion of `scripts/guide_diffusion.py:115`. It is gated in
addition to the 4 sigma peptide count, not instead of it.

### 3. The decision rule

Gating is **paired within a protein** and **never averaged across proteins**.

For each protein `p` and gated metric `m`, let `U(p,m)` be the **maximum over the three unguided seeds**
-- the same construction §7 uses. The pilot **fails on `(p, m)`** if for any seed `s`:

    count_m( bounded, p, s )  >  U(p, m)

**The 13 gated metrics, by convention -- not all are 4 sigma:**

| convention | metrics |
|---|---|
| **4 sigma** (Engh & Huber) | 4 bond lengths + 4 angles = **8** |
| peptide outlier, 0.10 A (§7) | `n_peptide_outliers` |
| CA continuity, 0.10 A | `n_ca_bond_outliers` |
| chain break, 4.50 A | `n_chain_breaks` |
| CA clash, 4.00 A | `n_ca_clashes` |
| vdW overlap, 0.40 A | `n_heavy_proximity` |

An earlier draft called all twelve additional metrics "at 4 sigma". **That was wrong**: only the bond
lengths and angles are sigma multiples; continuity and proximity are separate conventions with their own
thresholds, listed above.

**The pilot fails if it fails on any `(p, m)`.** No tolerance budget, no "2 of 3 proteins", no averaging.

**What that rule is, and is not.** "Any increase fails" is a **conservative development convention**,
not a definition of unacceptable geometry. Across 13 metrics, 3 proteins and 3 seeds, a single extra
outlier can stop the pilot on structures that are otherwise indistinguishable. The rule is retained
because a gate running ahead of a 453 core-hour experiment should err toward stopping -- but so that the
outcome stays interpretable rather than a bare verdict, the report **must** carry, for every metric:

- the **continuous change**, guided minus unguided: mean, maximum deviation, and the full per-seed values
- the **location of every new outlier**: residue numbering (`label_seq_id`), atoms involved and the
  measured value
- whether a failure rests on **one** residue or many, stated explicitly in the verdict

A verdict of "failed" that cannot say where and by how much is not an acceptable report of this pilot.

**Relation to §7.** This rule is a **strict superset** of §7's safeguard -- same construction, same
pairing, §7's exact peptide criterion included, plus twelve further metrics. The pilot therefore
**cannot clear a structure that §7 would reject**, which is the correct direction for a gate that runs
first.

### 4. Handling of missing atoms, failures and borderline values

- **Missing atoms.** A residue lacking an atom a metric needs is excluded from **that metric only**, and
  the excluded count is reported. The excluded set must be **identical between the paired guided and
  unguided structures**; if it is not, the pair is **unresolved** and recorded as a **failure**, not
  dropped. Identical sequence and sampler should make this vacuous -- it is checked, not assumed.
- **Failed runs.** Any rollout not completing with status `ok` is recorded with its status. A protein
  with any failed rollout is **unresolved and does not pass**. **No outcome-driven retries.** Exactly one
  resubmission is permitted for a documented *infrastructure* failure (node failure, walltime kill, queue
  eviction) with **no change to any script**, logged as such. A failure inside the guidance or
  forward-model code is **never retried** -- it is the result.
- **Borderline values, and the precision they actually have.** mmCIF coordinates are written to **3
  decimals**, so a coordinate carries up to **5e-4 A** of rounding and a derived distance up to ~1e-3 A.
  A 1e-9 tie-break, as an earlier draft specified, is far below that and **would have implied a precision
  the data do not have**; it is withdrawn. Geometry is computed from the written mmCIF, and any value
  within **2e-3 A** (distances) or **0.1 deg** (angles) of its threshold is reported as
  **near-threshold**, at the resolution available, with its exact value, its location, and which side it
  fell. These are listed in the verdict rather than silently resolved, so a gate decision resting on
  serialisation noise is visible.

  **Full-precision export was considered and rejected, with the reason recorded.** The runner could dump
  the hook's final coordinate tensor, but the hook's atom ordering is not guaranteed to match the written
  mmCIF, and a silent misalignment would corrupt every metric while still passing a shape check. The
  near-threshold band is the declared path instead. `geometry_pilot.py` nevertheless accepts exact
  coordinates (`--npy`) and **suppresses the band when given them**, so the route stays open if the
  ordering is ever established.

  **Measured incidence, before the pilot runs.** Across the 7 development structures already on disk
  (1366 residues, unguided), the band catches **1 case**: `1JN3_A` Ca(113)-Ca(114) at 3.8994 A, a
  deviation of 0.09944 against the 0.10 threshold -- **inside by 5.6e-4 A**, i.e. genuinely unresolvable
  at written precision. So the band is neither vacuous nor noisy at roughly **1 case per 1366 residues**.
  Continuous quantities are reported at full precision and **never gated**.
- **No tuning.** Under **any** outcome, `c`, `g_ref`, `w`, `K`, the affine constants, the window, the
  panel and the thresholds above are **not revised in response to pilot results**. A failure is reported
  as a failure. Any redesign needs its own record.

### 5. Resource ceiling

From the measured benchmark (125.06 s per guided step at 2799 atoms; 0.2151 s/atom sampler overhead),
forward cost scaled quadratically in atom count, **including the matched unguided runs and all three
seeds**:

| | guided | unguided |
|---|---|---|
| 1WHP_A | 720 s/seed | 164 s/seed |
| 2YWZ_A | 875 s/seed | 183 s/seed |
| 2NVH_A | 1683 s/seed | 262 s/seed |
| x3 seeds | **2.73 wall-h** | **0.51 wall-h** |

**Estimate: 3.24 wall-hours = 25.9 core-hours at ncpus=8. Hard ceiling: 52 core-hours.** Memory request
96 GB (the benchmark peaked at 66.0 GB on a larger chain); measured peak RSS reported. Scoring is a
parse-and-measure pass over written mmCIF, minutes, no sampler time.

**CORRECTION, recorded.** This pilot was first described as "about 7 core-hours". **That figure was
wrong by 3.7x**: it counted forward-model time for one seed with no matched unguided runs. The estimate
above is the corrected one, and it remains an **estimate** -- the quadratic scaling is extrapolated from
a single measured protein. The ceiling is a spending limit; exceeding it **stops the pilot**, which is
then reported as not completed, rather than licensing a revised ceiling.

The pilot is **5.7%** of the 453.4 core-hours the eight-protein experiment would cost.

### 6. How the outcome is read — asymmetrically

- **Fail:** escalation stops under this declared rule. The bounded update is reported as producing
  unacceptable geometry on development structures, and the eight-protein experiment does not run.
- **Pass:** means only that **these three development cases did not expose unacceptable geometry**. It
  does **not** qualify V3 against C-B, does **not** establish any structural benefit, and does **not**
  authorise the eight-protein run, which remains a separate decision requiring its own approval.

### 7. The evaluation-panel structure, disclosed

The benchmark produced a guided 6F4C_A structure, and **6F4C_A is in the §5 evaluation panel**. Its
geometry is **excluded from this pilot's gate** and will be computed **only after the pilot's verdict is
recorded**, so that it cannot influence the verdict. When reported it is disclosed as **inspection of an
evaluation-panel protein**, and it is **not** used to tune the method or to select anything. Its prior
existence is not a reason to withhold an inconvenient result, and it will not be withheld.
