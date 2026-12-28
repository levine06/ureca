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
