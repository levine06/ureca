# Stage 6: accessibility-guided OpenFold3 diffusion

**Question.** Can residue-level solvent accessibility steer OpenFold3 towards more accurate structures
as it generates them, without retraining it? Stage 4 used accessibility to *choose* among finished
structures. Stage 6 changes how structures are generated, and asks whether that improves the structures
themselves.

**Answer so far: no — three times.** Accessibility agreement improves; structural accuracy does not.

## Key results

| experiment | outcome |
|---|---|
| Two validation campaigns, 15 proteins x 1,500 structures, torsion lever | **Null on structural accuracy.** V2 accessibility loss fell 10.7% (0.3% shuffled) — the signal is delivered; RMSD did not follow |
| Iterated descent | Attributed the null to the lever rather than the signal; motivated the Cartesian lever |
| Gradient-through-denoiser pilot | **Stopped.** Failed both conjuncts of its rule. **Geometry damage at every setting** — the per-residue `detached` arm stretched the mean peptide bond to 1.552 A with ~121 outliers per structure against an unguided baseline of 0.0 |
| Stage 5 V3 forward model | **Failed its C-B rotation gate.** Not rotation-equivariant even in exact arithmetic — fixed lab-frame probe directions, so quadrature error, not floating point. Used as a frozen provisional model, disclosed (D5) |

Evidence: [archive/INDEX.md](archive/INDEX.md). Numbers: `results/`.

## What is running now

A **bounded, gradient-sensitive** update: correction size scales with the gradient under a cap
(`c = 0.40 A`) instead of being forced to a prescribed distance. This responds to a measured Stage 5
dose-response in **accessibility agreement** — 12/12 structures improving at 0.15 A, 10/12 at 0.40 A,
6/12 at 0.75 A. That study has no RMSD column (D2): it motivates testing smaller corrections and does
**not** show that mandatory displacement caused the structural failures above.

Plan: [PROTOCOL.md](PROTOCOL.md). Log and deviation register: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

**Verified to date** — all implementation and execution:

- Technical checks C1-C6 pass; cross-residue gradient terms are large, so diagonal-only gradients are
  not a descent direction.
- Zero-guidance control passes: the hooked runner reproduces the original sampler exactly at written
  precision (0 of 2799 atoms differ), at mmCIF resolution, not bitwise.
- `g_ref = 0.026849667701825404` frozen on 7 development structures (3 of 10 declared lack MSAs, D3).
- End-to-end benchmark: 2 h 15 m and 18.01 core-hours for one guided rollout. Guidance costs **~22x**
  the rollout it guides. Full experiment: **453.4 core-hours**.
- `cpu/float32` **rejected** — the gradient fails on one of eight proteins, 151x over tolerance.

**Not verified:** that the rule produces acceptable structures. Nothing has been scored.

## The next decision

The geometry safeguard has **never been exercised**. Of 13 structures produced, 4 are unguided controls
and 8 are probe-only; exactly **one** has atoms moved by the bounded rule, and it is an evaluation-panel
protein. Given that the nearest predecessor of this movement space damaged covalent geometry at every
setting, that gap is the thing to close next.

**[PROTOCOL.md](PROTOCOL.md) Part B** declares a geometry pilot: 3 development proteins, matched
unguided controls, 3 fixed seeds, 13 gated metrics paired per protein, **25.9 core-hours estimated
against a hard 52 ceiling** — 5.7% of the full experiment. It can only stop escalation or decline to.

Awaiting approval to run. **Part A remains unapproved** and does not run until Part B passes.
