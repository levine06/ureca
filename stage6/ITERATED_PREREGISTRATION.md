# Pre-registration: iterated descent in the plan's formulation

**Written 2026-12-25, after a two-protein pilot and before the full array.** Section 9 declares exactly what
had been observed at the time of writing.

## 1. Why this experiment

Stage 6 ran two campaigns, both using a backbone φ/ψ torsion lever, and both null. §2.14 blamed delivery;
§2.15 closed delivery. §2.16 replaced the learned forward model with a perfect oracle and closed forward-model
quality: a noise-free experimentally-derived accessibility signal, at its best dose, on the proteins with the
most headroom, buys −0.0075 Å, or 0.47% of baseline error.

One thing has never been tested. The project plan specifies guidance as

    ΔX = ΔX_OpenFold3 − λ_t ∇_X L_access

a gradient with respect to **Cartesian atomic coordinates**. Both campaigns instead projected that gradient
onto ~460 backbone torsions, a restriction to a small subspace of a ~5000-dimensional one.
[DEVELOPMENT.md](DEVELOPMENT.md) records why — Cartesian guidance in pilots 1 and 4 strained bonds linearly in
step size (0.737 Å of bond-length change per 1 Å moved, against 0.812 ± 0.037 for random displacement),
concluding the damage was "a property of translating residues, not of the gradient direction."

Two things make that conclusion worth re-testing. It was measured on **per-residue translation**, not per-atom;
and it was measured on **single large steps**, not iterated small ones. The χ-lever episode is the standing
precedent that the parameterisation, not the signal, can be what fails.

## 2. What is already settled

- The forward model is not the bottleneck. §2.16 S4: cosine(V2, oracle) = +0.4865 [+0.4232, +0.5476], positive
  on 70/75. V2 is not the problem, so this experiment does not try to improve it.
- Real SASA is not differentiable, which is why the plan specifies a differentiable surrogate. V1 is the
  plan's neighbour-density model; V2 is its "small differentiable network" fallback. **V2 is the plan's
  forward model**, and ∇_X L_v2 is the plan's gradient, available by autograd in one backward pass.
- Headroom does not stratify the response (§2.16 S1), so the pLDDT split is retained for comparability with
  §2.16, not because it is expected to matter.

## 3. Question

Does iterated descent on ∇_X L_v2 — the plan's formulation, unrestricted in Cartesian space — move predicted
structures closer to the experimental ones, and does it beat the same objective projected onto φ/ψ?

## 4. Design

- **Proteins:** all 75 in [datasets/oracle_subgroups.csv](datasets/oracle_subgroups.csv), one per cluster, none
  in any Stage 1 split. Subgroups as frozen there (37 low pLDDT, 38 high).
- **Candidates:** the first 3 control structures per protein, as §2.16 used. 225 candidates.
- **Levers**, all at identical step size and iteration count:
  | lever | objective | parameterisation |
  |---|---|---|
  | `v2_atom` | L_v2 | free Cartesian, per atom — **the plan's formulation** |
  | `v2_torsion` | L_v2 | backbone φ/ψ — **what both campaigns used** |
  | `random` | none | random Cartesian direction, fresh each iteration |
- **Step:** 0.05 Å of Cα RMSD per iteration, bisected to hit that displacement exactly.
- **Iterations:** 25, so at most 1.25 Å of cumulative travel.
- **Both objectives recorded every iteration**: `loss` (real Shrake–Rupley SASA MSE) and `loss_v2`.
- Geometry (Cα–Cα, peptide C–N, clashes, radius of gyration) recorded every iteration. Nothing repairs it here.

`v2_atom` and `v2_torsion` differ **only** in parameterisation. Any gap between them is the lever.

## 5. Endpoints

All contrasts are paired within candidate and bootstrapped over proteins (percentile, 10,000 resamples,
`seed 0`), with the per-protein mean taken first so no protein contributes more than one unit. `Δrmsd` is Cα
RMSD at iteration 25 minus iteration 0; negative is better.

| | quantity | group | passes if |
|---|---|---|---|
| **P1** | Δrmsd(`v2_atom`) − Δrmsd(`random`) | low pLDDT | 95% CI entirely below 0 |
| **P2** | Δrmsd(`v2_atom`) | low pLDDT | 95% CI entirely below 0 |
| **P3** | Δrmsd(`v2_atom`) − Δrmsd(`v2_torsion`) | low pLDDT | 95% CI entirely below 0 |

P1 asks whether the direction carries information. P2 asks whether it converts to accuracy — the question
§2.16 answered no for a single oracle step. P3 is the lever test and the reason this experiment exists.

**Secondaries, fixed now:**

- **S1 — trajectory.** Mean Δrmsd at every iteration 1–25. Pre-specified readings: *compounds* (monotone
  decreasing to 25), *plateaus* (flat after some iteration), or *turns* (decreasing then increasing).
- **S2 — surrogate coupling.** Δ`loss` (real SASA) under `v2_atom`. If `loss_v2` falls while `loss` does not,
  the lever is optimising the surrogate rather than accessibility, and P1–P3 are uninterpretable as
  accessibility results regardless of their sign.
- **S3 — geometry.** `n_peptide_outliers` and `n_ca_bond_outliers` at iteration 25, `v2_atom` vs `random` at
  matched cumulative displacement. Tests DEVELOPMENT.md's claim that Cartesian damage is independent of
  direction.
- **S4 — high pLDDT.** P2 repeated on the 38 high-pLDDT proteins. §2.16 S2 predicts harm here (+0.0267 at
  0.50 Å). Predicted positive.
- **S5 — honest early stopping.** Per candidate, take the iteration minimising `loss_v2` (not RMSD — that
  quantity is unavailable in deployment) and report Δrmsd there. This is the only form of stopping that could
  be used on real data.

## 6. Decision rules

- **P3 passes and P2 passes** → the plan's formulation works and the lever was the binding constraint. The
  Stage 6 null is a lever artefact. Next step is a guided campaign using `--lever cartesian`.
- **P3 passes and P2 fails** → Cartesian beats torsion but neither reaches truth. The lever mattered and was
  not sufficient.
- **P1 passes, P3 fails** → same verdict as §2.16: information without conversion, and the parameterisation
  was not the problem.
- **P1 fails** → iteration does not rescue the approach. Together with §2.15 and §2.16 this closes the
  mechanism, and the honest conclusion is that accessibility-guided diffusion does not work in this design.
- **S2 fails in any branch** → report the whole experiment as a surrogate-optimisation result, not an
  accessibility result.

## 7. Power

From §2.16's 0.05 Å step on the low-pLDDT group, the per-protein standard deviation of the
`oracle − random` difference is ≈ 0.011 Å. At n = 37, 80% power and α = 0.05, the detectable effect is

    sqrt((1.96 + 0.84)^2 * 0.011^2 / 37)  ≈  0.005 Å

so this design can resolve effects of roughly 0.005 Å and larger. The 5-iteration pilot (Section 9) moved
0.0027 Å, which is **below** that threshold; if the true effect is of that size, this experiment is
underpowered and a null result on P2 will not distinguish "no effect" from "too small to see". This is stated
now so it cannot be claimed afterwards as a finding. Twenty-five iterations may compound the pilot's five-step
movement, but that is a hypothesis (S1), not an assumption.

## 8. Known limitations, fixed in advance

- These are **finished structures, not sampler trajectories**. Nothing competes with the step and nothing
  repairs geometry. A positive here does not establish that guidance works inside the sampler; it establishes
  that the formulation is worth testing there.
- `loss_v2` is V2's own objective, so `v2_atom` descends a quantity V2 defines. S2 is what keeps this honest.
- 25 iterations × 0.05 Å is one point in a two-dimensional (dose, count) space, chosen because 0.05–0.10 Å was
  the only regime where §2.16's oracle improved anything. No scan is registered; a scan would be a separate
  experiment.
- One seed per candidate.

## 9. What had been observed before this was written

Two pilot runs on **`4QY7_A`** (93 residues, in the 75), one candidate, before this document existed:

- PBS 4233170, 5 iterations, `v2_atom` and `random`. `v2_atom`: RMSD 1.7555 → 1.7528 (**−0.0027**), real SASA
  loss 4.518e-3 → 3.759e-3 (−17%), `loss_v2` 8.180e-3 → 4.969e-3 (−39%), cumulative displacement 0.247 Å,
  **0** peptide outliers. `random`: RMSD 1.7555 → 1.7661 (+0.0106), real loss +5%, 34 peptide outliers.
- PBS 4233172, 5 iterations, adding `v2_torsion`, on `4QY7_A` and `7QB8_A`. Submitted before this document was
  written; its results had **not** been seen at the time of writing.

So the direction of P1, P2 and S2 on one protein at one fifth of the registered iteration count was known in
advance, and this registration is to that extent not blind. Mitigations, fixed now: all results will be
reported **with and without `4QY7_A`**, and the primary endpoints are at iteration 25, which the pilot did not
reach. The pilot is reported in full above so a reader can judge the contamination rather than take my word
for it.

## 10. Deviations

**2026-12-25 — pilot 4233172 was read before the array was submitted.** Section 9 was written while that job
was still queued and recorded that its results had not been seen. They landed minutes later and were read
before the full array was submitted, so the declaration in Section 9 is now understated and is corrected here.
What was seen, 5 iterations, one candidate each:

| protein | lever | Δrmsd | Δ real SASA loss | Δ `loss_v2` | cum. disp | peptide outliers |
|---|---|---|---|---|---|---|
| 4QY7_A | `v2_atom` | −0.0027 | −17% | −39% | 0.247 | 0 |
| 4QY7_A | `v2_torsion` | +0.0940 | −6.0% | −7.7% | 0.243 | 0 |
| 4QY7_A | `random` | −0.0059 | −2.5% | −0.9% | 0.113 | 34 |
| 7QB8_A | `v2_atom` | −0.0048 | −20% | −42% | 0.249 | 0 |
| 7QB8_A | `v2_torsion` | +0.0554 | −2.6% | −5.4% | 0.248 | 0 |
| 7QB8_A | `random` | −0.0041 | −0.2% | +0.4% | 0.107 | 61 |

So the **direction of P3 is known in advance on two proteins**, not one, and it is large. No endpoint,
threshold or decision rule in Sections 5 and 6 was altered after seeing this; they are as written while only
4QY7_A's `v2_atom`/`random` pair was known. Both pilot proteins are in the 75, and the pre-specified
"with and without 4QY7_A" reporting is extended to exclude **7QB8_A** as well.

**2026-12-25 — P1's control is not displacement-matched, by construction.** The pilot shows `random`
accumulates ~0.11 Å over 5 iterations where the gradient levers accumulate ~0.25 Å, because a random walk
cancels (√5 × 0.05 = 0.112) while a coherent direction marches (5 × 0.05 = 0.250). The levers are matched on
**per-iteration step**, not cumulative travel. P1 therefore compares a longer coherent move against a shorter
incoherent one and cannot separate "right direction" from "more movement". This was not noticed when Section 5
was written. P1 is **kept as registered** rather than redefined after the fact; the clean lever contrast is P3,
where cumulative displacement matches to within 2% (0.247 vs 0.243; 0.249 vs 0.248), and S3's geometry
comparison is explicitly at matched cumulative displacement and so is unaffected.

**2026-12-26 — the `random` arm's seeding was not reproducible, and the committed results cannot be
regenerated.** `iterated_descent.py` seeded each rollout with `a.seed + abs(hash((entry, cif_c.name,
lever))) % 2**31`. Python salts `hash()` on `str` and `tuple` per process via `PYTHONHASHSEED`, so `--seed 0`
produced different draws on every invocation. This was raised in external review and confirmed by inspection,
after the array had run and the results were committed at `7b26f4e`.

Scope is narrow. The `rng` is consumed at exactly one place, `d = rng.normal(size=x.shape)`, inside the
`random` lever; `v2_atom` and `v2_torsion` take no random draws, so **both guided arms and every primary
endpoint are unaffected**. What is lost is the ability to regenerate the committed `random` column
bit-for-bit. The aggregate is nonetheless stable — it averages 75 proteins × 3 candidates, and the random
arm's role is as a null whose expectation, not whose realisation, carries the argument.

Fixed in place with `hashlib.blake2b`, which is deterministic across processes. Reruns from this point forward
will reproduce, but they will **not** match the committed random column, which was drawn under the salted
seed. The committed numbers are left as they are rather than regenerated, because re-running would silently
replace a published result with a different draw of the same null.
