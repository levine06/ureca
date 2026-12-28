# Bounded pilot — gradient-through-denoiser guidance (FROZEN 2026-12-28)

Frozen before any pilot result is generated. The sha256 of this file as frozen is recorded in
`DENOISER_PILOT.sha256`. Every run records `git rev-parse HEAD` into its output directory, so each
result is tied to the exact code that produced it.

Gates already passed: Phase 1 gradient correctness and the integration check (`DENOISER_GRADIENT.md`
§3, §8). This file freezes what is run and how it is read.

## 1. Panel — 6 development proteins, preselected

| entry | length | resolution |
|---|---|---|
| `1WHP_A` | 96 | 3.00 Å |
| `2ID7_A` | 128 | — |
| `1L66_A` | 164 | — |
| `1KN3_A` | 183 | — |
| `1XVO_A` | 224 | — |
| `3V68_A` | 252 | — |

All are in the **development** split and all have a cached MSA. Test A and Test B are not touched.

**`2YWZ_A` is deliberately excluded from the panel.** The integration was developed and debugged on it,
so it is not an independent test. Any figure quoted for it is reported separately and labelled as the
development case.

## 2. Arms

| arm | what it is | why |
|---|---|---|
| `unguided` | `--input-rms 0` | matched control; same code path, correction suppressed |
| `composed` | gradient through the denoiser, correct reference | the method under test |
| `shuffled` | same, with a shuffled reference | does the *correct* signal matter, or only perturbation? |
| `detached` | existing `guide_diffusion.py` output-path guidance | does differentiating through OpenFold add value over the gradient we already have? |

The `detached` arm is what makes this a test of the mechanism rather than of perturbation.

## 3. Settings — all declared, none tuned after seeing a result

- **Strength grid**: 0, 0.05, 0.10, 0.20 Å target per-atom RMS of the noisy input. Zero included.
- **Cap**: 3× the target RMS per atom.
- **Window**: steps 140–199 of 200, fixed.
- **Seeds**: 42, 7, 31337. One diffusion sample per run.
- **Loss / reference / masks**: unchanged from the existing V2 setup.
- Configurations: 1 unguided + 3 strengths × 3 guided arms = **10 per (protein, seed)**.
- Total: 6 × 3 × 10 = **180 runs**, ≈ 6.8 CPU-hours at the measured 136 s, parallel by protein.

The 1.37× cost figure is measured for one protein and one integration case. It is **not** established
across the panel and is re-measured here, not assumed.

## 4. Measures

Primary: **final Cα RMSD to the experimental structure.**

Also reported, every run, every setting: conventional SASA agreement; V2 loss; geometry (Cα–Cα adjacent,
peptide C–N, clashes, radius of gyration); diversity (pairwise Cα RMSD across seeds within a protein);
and **delivered correction size** (actual input RMS and capped-atom counts, separately from requested).

RMSD is kept within each protein — no averaging of RMSD across proteins.

## 5. Rules

- **Native RMSD never enters an update, acceptance or stopping decision.** It is read out only.
- A lower accessibility loss alone is **not** success. L_access falling is the objective being optimised;
  §8 already measured a 54× reduction with structural accuracy unknown.
- Every attempted setting is reported, including ones that fail.
- No setting is added, dropped or retuned after seeing a result. A change of plan is an appended, dated
  deviation naming what was superseded.

## 6. What the outcomes decide

- **Structural benefit without geometry damage**, with `composed` beating both `unguided` and `shuffled`,
  and distinguishable from `detached`: the method is worth a larger, pre-registered campaign.
- **`composed` ≈ `shuffled`**: the effect is perturbation, not accessibility information. The line closes.
- **`composed` ≈ `detached`**: differentiating through the denoiser adds nothing over the gradient already
  implemented, at this cost. The line closes.
- **Null or geometry damage**: this formulation stops **within the tested budget**. That is not a proof
  that gradient guidance is impossible, and it is **not** a licence to escalate to a stronger optimiser
  aimed at the same signal without a new argument.

§2.16's −0.0075 Å is a **comparison**, not a bound (see `DENOISER_GRADIENT.md` §5).

---

## 7. Amendment (2026-12-28, before any pilot result was read)

**Withdrawn:** that the Cartesian lever makes "the only difference from `composed` the gradient path".
That was wrong, and it is withdrawn on review. Checked against the code, the two arms differ in four
further ways, so equal numeric strengths do **not** deliver equivalent corrections.

| | `composed` (`--input-rms R`) | `detached` (`--step-rms R`) |
|---|---|---|
| what is edited | the **noisy input** `x_t` | the **clean prediction** `x0` |
| what `R` targets | per-atom RMS displacement of `x_t`, applied directly | per-**residue** RMS translation of the **sample**, after the sampler's own amplification |
| sampler scaling | none; the effect reaches the sample through the denoiser Jacobian | `x0_rms = lam / amp` (`guide_diffusion.py:441`) — divided by the sampler amplification so the sample moves `R` |
| unit basis | per atom | per residue |
| clipping | per-atom cap at 3× the target RMS | no equivalent per-atom cap on the Cartesian lever |
| gating | none | settle / `formed_threshold` machinery present |
| window | steps 140–199 | steps 140–199 (`repair_steps = 0`) — **the one thing that does match** |

**How the comparison is to be reported.** As **two guidance formulations**, with **delivered displacement
reported alongside accuracy for both arms**. It is *not* an isolated measurement of the Jacobian's effect,
and must not be written up as one unless the normalisation, clipping, gating and sampler scaling are
controlled — which this pilot does not do.

Nothing about the runs changes: the pilot was already in flight and no result has been read. This amends
how the result will be read, not what is executed. Retuning on interim results is excluded by §5.

### 7b. The edited input reaches the sample by TWO paths, not one

Also withdrawn: that the composed correction "reaches the sample through the denoiser Jacobian".
The sampler update (`diffusion_module.py:342-344`) is

    delta = (x_t - D(x_t)) / t ;   xl = x_t + S*(c_tau - t)*delta

which rearranges to `xl = (1+a)*x_t - a*D(x_t)` with `a = S*(c_tau - t)/t`. The edited input therefore
appears **twice**, and an input perturbation `d` displaces the sample by

    d(xl) = (1+a)*d  -  a*J*d          # a DIRECT path and a Jacobian path

The Jacobian describes only how the **clean prediction** responds. It is not the whole downstream
displacement. Computed from the frozen schedule over the guided window:

| tau | t | a | direct weight (1+a) | Jacobian weight (-a) |
|---|---|---|---|---|
| 140 | 9.1080 | -0.7246 | 0.2754 | **0.7246** |
| 150 | 4.2750 | -0.7310 | 0.2690 | **0.7310** |
| 160 | 1.0170 | -0.1301 | **0.8699** | 0.1301 |
| 170 | 0.3874 | -0.1485 | **0.8515** | 0.1485 |
| 180 | 0.1264 | -0.1730 | **0.8270** | 0.1730 |
| 199 | 0.0077 | -0.2515 | **0.7485** | 0.2515 |

**The split flips at step 160**, where gamma goes 0.8 -> 0 and `t` stops being inflated by 1.8x. For steps
140-159 the correction is Jacobian-dominated (~73%); for steps **160-199 it is direct-dominated (75-87%)**,
largely bypassing the denoiser. That is **40 of the 60 guided steps**.

Consequence for the write-up: in most of the guided window this method is closer to a direct displacement
of the sample than to a Jacobian-mediated one, so a `composed` effect cannot be attributed to
differentiating through the denoiser without separating the two paths. This pilot does not separate them.

### 7c. What is and is not logged

| quantity | logged? |
|---|---|
| requested input displacement | yes, per step |
| **actual** input displacement (after the per-atom cap) | yes, per step |
| clean-prediction shift, `||D(x_t') - D(x_t)||` | yes, per step (`x0_shift_rms`) |
| **resulting sample displacement** | **NO** |

The third is the one the two-path decomposition shows matters most, and it is not recorded. Results will
state this gap rather than infer sample displacement from the other two: the relation needs the relative
directions of `d` and `J*d`, which were not saved. Adding it is a change for a later run, not a retune of
this frozen pilot, which is already in flight.

**Equal numerical strengths are not equivalent doses**, within an arm across steps or between arms.

### 7d. Correction to 7b — the "direct-dominated" conclusion is withdrawn

Two errors in §7b, both on review, both in the same direction:

**1. Coefficients are not contribution fractions.** §7b wrote that steps 160-199 are "direct-dominated
(75-87%)". That assigns percentages from the coefficients `(1+a)` and `-a` alone. The actual contributions
are `(1+a)*||d||` against `|a|*||D(x_t+d) - D(x_t)||`, **and their alignment** — two terms can reinforce or
partially cancel. A coefficient of 0.87 does not make the direct path 87% of the displacement. The
percentages are withdrawn.

What the integration log does support is that the two magnitudes are **comparable**: delivered input RMS
0.0423 / 0.0812 / 0.1614 Å against clean-prediction shift 0.0418 / 0.0826 / 0.1481 Å — ratios of 0.99,
1.02, 0.92. Comparable magnitudes mean the coefficients are *indicative* of relative weight; with the
alignment unrecorded they license no percentage.

**2. The direct path still carries a Jacobian-informed direction.** This is the substantive error. The
correction is `d = -lambda * normalise(J^T grad_{x0} L)` — computed **through the denoiser**. Feeding it
into the sample update by the direct path does not make it detached guidance and does not bypass the
denoiser's influence: detached guidance steps along `grad_{x0} L`, this steps along `J^T grad_{x0} L`, and
those are different directions (Phase 1 measured the cosine between them at **+0.267**). The claim that
this method "behaves closer to a direct displacement of the sample than to a Jacobian-mediated one" is
withdrawn. What the coefficients change is how the magnitude propagates, not whether the direction was
computed through the denoiser.

**3. Exact versus first-order.** For a finite correction the exact local relation is

    dx_next = (1+a)*d  -  a*[ D(x_t + d) - D(x_t) ]

Replacing the bracket with `J*d` is a first-order approximation, valid only for infinitesimal `d`. Note
that `x0_shift_rms` as logged is the **exact bracket**, computed from two real forward passes, not a
linearisation — so the logged quantity is the right one.

**What stands.** The coefficient `a` does vary sharply across the window and flips magnitude at step 160;
that is arithmetic from the frozen schedule. The resulting **sample displacement remains unlogged**, and
no percentage will be assigned to either path in the write-up.

**What this does not mean.** The deterministic tail changes the update weights. It does not invalidate
gradient guidance, and it is not a reason to stop the pilot. The pilot remains interpretable for what it
was frozen to test: whether this complete composed-gradient formulation improves final structures against
its own controls. It cannot isolate the mechanism, and it cannot compare equivalent doses against detached
guidance — both already acknowledged in §7 and §7b.
