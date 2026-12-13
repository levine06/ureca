# Stage 6: Guided OpenFold3 diffusion

Built in steps, each checked before the next. OpenFold3 is not modified.

## Step 1: log the accessibility loss during diffusion (no change to structures)

`log_access_loss.py` attaches a forward hook to OpenFold3's `DiffusionModule`. At every diffusion step and for every sample it takes the C-alpha atoms of the noisy input $x_t$ and of the denoised estimate $\hat x_0$ (the module's output), and computes the Stage 5 loss

$$L_{\text{access}} = \frac{1}{N}\sum_{i=1}^{N}(\hat y_i - y_i)^2$$

with $\hat y$ from `stage5/differentiable_accessibility.py` and $y$ the Stage 3 reference relative SASA (probe 1.4 Å, clipped to [0, 1]; scored on usable residues, resolved C-alphas as neighbours, as in Stage 5). The hook returns nothing, so the output is unchanged and the sampling loop is not copied or edited. Residue mapping: each residue is one token with one atom named `CA`.

```bash
python stage6/scripts/log_access_loss.py --entry 1L66_A --seeds 42 --num-diffusion-samples 5 --out stage6/runs/step1   # openfold3 env, CPU
```

Output: `results/access_loss_1L66_A.csv` (seed, step, sigma, sample, `loss_x0`, `loss_xt`).

### Check on 1L66_A (seed 42, 5 samples, 200 steps, `cpu_inference.yml`)

- 1,000 loss values (200 steps × 5 samples), all finite; C-alpha count equals token count equals reference length (asserted).
- **Structures unchanged:** the same run with and without the hook (`--no-hook`) gives identical C-alpha coordinates (max difference 0.0 Å for all 5 samples).
- Loss of the denoised estimate $\hat x_0$: 0.0155 at step 0, 0.0153 at step 50, 0.0159 at the last step. It is already at the level of the experimental structure from the first step.
- Loss of the noisy input $x_t$: 0.485 until about step 100 (sigma > 100 Å), 0.10 at step 150 (sigma 4.3), 0.016 at step 170 (sigma 0.4). The accessibility estimate is only meaningful on $x_t$ late, and from the start on $\hat x_0$.
- The structures are **not** identical to the Stage 3 candidates with the same seed and sample index (C-alpha differences up to ~1.1 Å), so a rerun is not a bit-exact copy of Stage 3. A guided run therefore cannot be treated as noise-paired with the Stage 3 candidates.

## Step 2: gradient of the loss with respect to the denoised estimate (still no change to structures)

`log_access_loss.py --gradient` keeps the Step 1 logging at every step. In the final 30% of the 200 steps (steps 140-199) it also differentiates $L_{\text{access}}$ with respect to the C-alpha coordinates of $\hat x_0$ for each sample, tests the gradient and records the result in `results/gradient_check_1L66_A.csv`. Nothing is returned to OpenFold3, so predictions are untouched. Guidance itself will be applied only in this window in Step 3; earlier steps are logged for diagnosis only.

```bash
python stage6/scripts/log_access_loss.py --entry 1L66_A --seeds 42 --num-diffusion-samples 5 --gradient --out stage6/runs/step2
```

### Is the hook compatible with autograd? (`results/hook_info.json`)

Not directly. Lightning predicts under `torch.inference_mode()`: inside the hook `inference_mode` is on, `grad_mode` is off, and the denoised output is an inference tensor with `requires_grad=False` and no `grad_fn`. So OpenFold3's $\hat x_0$ is detached. That is fine, because only the accessibility function needs differentiating, not the network. The hook copies the C-alpha of $\hat x_0$ inside `torch.inference_mode(False)` and `torch.enable_grad()`, makes a fresh leaf tensor and differentiates the Stage 5 loss with respect to it. The original tensor is not altered.

### Mapping checks (1L66_A: 164 residues, 1,304 atoms)

- Each residue is one token with one atom named `CA`. The C-alpha token indices are 0 to 163 in order, and the residue types of the tokens match the Stage 1 sequence (asserted).
- The reference vector has length 164, equal to the sequence length. 162 residues resolved in the experiment are neighbours and are scored; 2 are unresolved and excluded (Stage 5 convention).

### Gradient tests (300 cases: 5 samples x 60 steps)

- Shape `(164, 3)` and finite in all 300.
- Residues that are not neighbours have an exactly zero gradient (max 0.0), so the gradient reaches only residues that enter the loss.
- Gradient RMS is 1.6-1.7e-4 per residue (loss per Angstrom), steady over the window.
- **Direction.** Moving every C-alpha against the gradient by a small RMS step lowers the loss in 300/300 cases at 0.01, 0.03 and 0.1 A. The median change matches the first-order prediction $g\cdot\delta$ (actual/predicted 0.99, 0.98, 0.94). A random move of the same size lowers the loss in only 51%, 49% and 42% of cases, and the changes are tiny or of mixed sign (mean about 1e-7 to 2e-5).
- A 0.1 A RMS move lowers the loss by about 2.5e-3, around 16% of its value (about 0.016). The loss responds strongly to small coordinate changes, so guidance steps must be small.
- **Predictions preserved.** The run with the gradient enabled and a control run with no hook give identical C-alpha coordinates for all 5 samples (max difference 0.0 A).

Caveat: one protein, one seed. This shows the gradient is correct for the Stage 5 surrogate, not that following it improves the real structure.

## Step 3: guidance (`guide_diffusion.py`, `torsion_lever.py`)

The hook now *returns* a modified denoised estimate, so `x0` changes and the sampling loop is still not copied or
edited. Pilot scripts are `submit_pilot*.pbs`; each header states what the pilot was testing and what its result licensed.
Compare runs with `compare_runs.py`, which reports RMSD to native, displacement from a reference run, geometry counts,
and **both** losses (`L_access` from v1, `L_access_v2` from v2) so an arm guided on one model can be read on the other.

### Step size is in angstroms, never a bare multiplier

The sampler consumes `x0` only through `delta = (x_noisy - x0) / t`, then steps `x <- x_noisy + step_scale * (c_tau - t) * delta`.
So displacing `x0` by `d` moves the **sample** by `amp(tau) * d`, with `amp(tau) = step_scale * |c_tau - t| / t` (~0.70
early, 0.130 at the gamma cutoff, 0.25 at the end). `--step-rms` is angstroms of *sample* movement and is divided by
`amp` before being applied, so the requested distance is what the structure actually moves.

### Sizing relative to the structure's own motion (`--schedule relative`)

The denoised estimate revises itself by a median ~0.2 A per residue per step at step 50 and ~0.002 A at step 199, and 80%
of its path is in the first half of the rollout. One fixed distance therefore cannot be right everywhere: 0.005 A is 4%
of the structure's own motion at step 50 and 57% of it at step 175. `--relative-fraction f` sets lambda(t) to `f` times
that measured motion, so guidance keeps constant weight against the prior. **The fraction, not a distance, is the
hyperparameter.** `--schedule const|ramp|decay|confidence` are the plan's fixed-shape alternatives.

### Levers (`--lever`)

| | moves | preserves |
| --- | --- | --- |
| `cartesian` | translates each residue along `-grad` | nothing; bond strain is **linear** in step size (0.737 A of bond change per 1 A moved, vs 0.812 +/- 0.037 for an isotropic random field) |
| `torsion` | backbone phi/psi | every bond length and angle, **exactly** |
| `chi` | side-chain torsions only | the above, and the backbone is not moved at all |
| `torsion-all` | phi/psi and chi | every bond length and angle |

Torsion moves are exact by construction, not by a repair budget: `test_torsion_lever.py` measures the residual at ~1e-14 A
while moving C-alpha by 1 A, and checks the O(N) torsion gradient against a central finite difference. Rotations are
applied sequentially from the N-terminus with axes recomputed from current coordinates, which is what makes the
composition a genuine internal-coordinate move.

Side-chain depth is read off the PDB atom name (`CB` -> 1, `CG1` -> 2, `NH1` -> 6), so chi_k rotates about the
depth-(k-1) to depth-k bond and moves every atom at depth >= k+1. Rotatable chi counts are **capped per residue type**:
the depth rule alone would "rotate" the ring bonds of PHE/TYR/TRP/HIS and tear them open, exactly as it would in PRO.

### Models (`--model`)

`v1` is the C-alpha coordination surrogate; `v2` is [Stage 5's side-chain aware model](../stage5/README.md). **`--lever chi`
requires `--model v2`**, and the script refuses otherwise: chi angles do not move C-alpha, so they carry exactly zero
gradient under v1. Tensors built inside the forward hook are *inference tensors* and cannot be saved for backward, so
anything v2's loss touches inside the autograd region is cloned out of inference mode first (`normal_tensor`).

### Window (`--guide-fraction`, `--repair-steps`)

Guidance runs over the last `--guide-fraction` of the rollout, with the final `--repair-steps` left unguided. **The
window is a dead parameter**: widening it from 40 to 180 guided steps changed results to four decimal places, for the
fixed schedule (0.0340 vs 0.0341 A moved) and the relative one (0.0100 vs 0.0100). Guidance applied before the structure
settles is simply forgotten, because `x0` travels 18-26 A of cumulative path and the network rewrites its guess many
times over. Only late guidance can matter.

### What the pilots settled

Measurements that constrain any further work, all on validation proteins 1PTF_A and 7DU6_A, 2 structures per arm:

- **The surrogate is Goodhart-able.** Driving `L_access` from 0.0189 to 0.0044 -- the best objective value of the
  campaign -- gave a structure 1.01 A from native instead of 0.61 A, with 80/86 C-alpha and 74/86 peptide bonds out of
  tolerance.
- **The geometry damage was the lever, not the objective.** The torsion lever induced **zero** bond breaks at every
  fraction (`after - before` = 0.000 mean, 0 max, per guided step). Breakage above fraction ~1 arrives *already broken*
  from the network: per-step `x0` displacement reaches 3.5-27 A, outside the gradient's reliable range (~2 A, Stage 5's
  noise test), the loss stops decreasing, and the sampler diverges.
- **Backbone guidance degrades structures; side-chain guidance does not.** With geometry exact, backbone phi/psi
  guidance worsened RMSD monotonically on both proteins (0.6058 -> 0.6501; 0.3496 -> 0.5885). Under `--lever chi` with
  `--model v2`, every backbone-moving arm is still worse (+0.044 to +0.239) while chi-only arms are at or better than
  control, with zero outliers and zero clashes throughout, and `L_access_v2` falls 2.1-2.6x at no structural cost.
- **Pilot 6's apparent improvement did not survive.** `chi` at fraction 1.0 improved both pilot proteins by 0.0033 A,
  on 2 structures per arm. A selection run on **8 development proteins x 2 seeds x 2 samples** (160 structures) does not
  reproduce it: every fraction tried (0.5, 1.0, 1.5, 2.0) is slightly *worse* than control in mean paired delta
  (+0.0009 to +0.0021 A) and every interval spans zero, so the pre-specified null branch fired and 1.0 is carried
  forward **unselected**. See [the pre-registration](PREREGISTRATION.md) for the table.
- **The objective falls anyway, monotonically and for free.** `L_access_v2` goes 0.00713 (control) -> 0.00660 -> 0.00615
  -> 0.00570 -> 0.00527 across those fractions, a 26% reduction at 2.0, with **zero** peptide outliers at every setting.
  The lever and the forward model do exactly what they were built to do; that is simply not where the RMSD is.
- **The noise floor was smaller than measured.** Pilot 6's paired sd of 0.0043 A came from 2 proteins at 2 structures
  and was optimistic by 2.7x: the measured value is **0.0117 A** against an unpaired within-protein spread of 0.195 A,
  a 17-fold pairing gain. The campaign therefore runs a duplicate `control2` arm to measure run-to-run nondeterminism
  directly, rather than assuming it is negligible.

**Question:** does accessibility guidance improve generation beyond normal OpenFold and accessibility reranking?

## A/B Baselines (Reused Stage 4 Results)

| Condition | Files | Selection |
|---|---|---|
| A: normal OpenFold | `A_normal_openfold/candidate_rankings.csv`, `selected_candidates.csv` | Highest original `rank_score` |
| B: normal + reranking | `B_normal_reranked/candidate_rankings.csv`, `selection_comparison.csv`, `comparison_summary.csv` | Highest `z(confidence) - 0.1 * z(accessibility MAE)` |

There are 85 proteins, 25 original candidates each. A's table includes all original confidence scores/ranks and winner flags. `is_rank_1` identifies the supplied rank-1 candidate; `is_A_winner` includes all candidates tied within the evaluation tolerance. B records all combined scores, ranks and winner flags. Both point to the SAME original CIFs under `A_normal_openfold/structures/<split>/<protein>/seed_*/` (local, git-ignored). No structures are regenerated or modified for B.

Selection tables list tied winner IDs; RMSD outcomes are their averages, not a new structure. RMSD is evaluation-only. `B_minus_A < 0` means reranking improves selection; oracle RMSD is the best of the 25. Tables were checked against the saved Stage 4 outcomes for all 85 proteins.

[Comparison figure](B_normal_reranked/plots/stage6_baseline.png): one dot per protein, black bar = median with bootstrap interval. Negative changes favour B; the vertical axis is symmetric-log. Test A/B results: 3 better, 35 unchanged (within 0.01 angstroms), 2 worse; median change 0. The mean is -0.164 angstroms with a 95% interval spanning zero, so improvement is not established for the typical protein or conclusively for the average.

Lambda was selected on validation only, not Test A/B; these are reused baseline results, not new guidance experiments. Reference accessibility is PDB-derived synthetic SASA. Test A/B were inspected in earlier stages. See the [frozen rule](../stage4/results/frozen_rule.json) and [Stage 4](../stage4/README.md) for the source protocol.

## Table conventions (all conditions)

Every condition's tables are built by `build_condition_tables.py`, so ranks, ties and averaged outcomes are computed identically across A-E and any difference between two conditions is a difference in the experiment, not in the tabulation. A condition is a candidate pool plus a selection rule: A and C use the confidence rule, B and D the combined rule on the same pool as A and C respectively.

Rank is a *competition rank*, `1 + (candidates scoring strictly higher)`, so tied scores share a rank. Winners are all candidates within `TIE = 1e-9` of the best score, and a protein's outcome is the mean RMSD over its tied winners, never a new structure. `|RMSD difference| <= 0.01 angstroms` counts as unchanged. Lambda and the scaling come from the [frozen rule](../stage4/results/frozen_rule.json); nothing is hardcoded.

Source columns, so no column has to be guessed back to its origin in `candidate_scores.csv`: `rank_score` is the OpenFold3 confidence; `accessibility_mae` is `ac_error`, **not** `ac_rel_mae_1.4`, which is a different quantity; `rmsd_ca` is evaluation only and never an input to any rule.

Stage 4's reranking `lambda = 0.1` is a weight in a *selection* score and applies to B and D. Stage 6's guidance `lambda(t)` is a *step size in angstroms* applied during generation and applies to C, D and E. They share a letter and nothing else; the frozen 0.1 must not be inherited as a guidance step. The measured gradient RMS is about `1.6e-4` per residue, so a bare multiplier of 0.1 would move atoms about `1.6e-5` angstroms per step, four orders of magnitude too small to have any effect.

`--verify <dir>` rebuilds the tables and compares them cell by cell against those already committed. A and B are the fixed point the shared code path has to reproduce before C-E are generated with it.

```bash
python stage6/scripts/build_condition_tables.py \
  --condition "A=stage3/scoring/results/development_validation/candidate_scores.csv+stage3/scoring/results/test/candidate_scores.csv,confidence,A_normal_openfold" \
  --condition "B=stage3/scoring/results/development_validation/candidate_scores.csv+stage3/scoring/results/test/candidate_scores.csv,combined,B_normal_reranked" \
  --compare B:A --structures-prefix A_normal_openfold/structures --verify stage6
```

## Remaining Conditions

Local `runs/` placeholders are labelled A-E: **C** generates guided candidates; **D** reranks those same C candidates; **E** generates samples with shuffled accessibility guidance. C-E have not been run. Dataset splits (`development`, `validation`, `test_a`, `test_b`) are separate from experimental condition letters.

The checks above found that reruns differ from the original Stage 3 candidates even with the same seed. These reused A/B results are therefore baseline reference evidence, not noise-paired controls for new guided runs. Generate matched unguided controls alongside guided runs for that comparison, matching code revision, checkpoint, inputs/features, templates, seeds, candidate counts and sampling settings. A/B share generation costs, but accessibility scoring adds overhead. Equal candidate counts alone do not establish equal runtime budgets.

## Replot

With the Stage 3 `accessfold` package, NumPy, SciPy and Matplotlib available, run from the repository root:

```bash
python stage6/scripts/plot_stage6_baseline.py \
  --results stage4/results/rerank_per_protein.csv \
  --expect-lambda 0.1 --out <local_plot_folder>
```

Keep CIFs, confidence JSONs, full run outputs and SVG duplicates locally; commit the compact ranking tables and PNG figure only.
