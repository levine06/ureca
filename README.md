# URECA — experiment-guided protein structure prediction

Can residue-level solvent accessibility make OpenFold3 predict better structures? The project works
through that question in stages: build a benchmark, measure whether accessibility carries structural
information, use it to *select* structures, then to *guide* generation.

**Where it stands.** Accessibility does carry usable information, and it does improve accessibility
agreement when used as a guidance signal. **It has not yet improved structural accuracy.** Current work
tests whether that is a property of the update rule rather than of the signal.

| stage | question | status |
|---|---|---|
| [1 · Benchmark dataset](stage1/README.md) | Which proteins, held out from OpenFold3's training cutoff? | Complete |
| [2 · Accessibility package](stage2/README.md) | `accessfold` — conventional SASA per residue, Shrake-Rupley with Bondi radii | Complete |
| [3 · Information content](stage3/README.md) | Do more accurate candidates agree better with true accessibility? | Complete. The relationship exists and depends on correct residue positions (shuffled controls) |
| [4 · Reranking](stage4/README.md) | Can accessibility *select* better predictions? | Complete. **Limited by the candidates available** — for 23/40 proteins, limited reranking opportunity coexists with an oracle RMSD >= 0.5 A |
| [5 · Differentiable forward model](stage5/README.md) | A soft, differentiable accessibility model to take gradients through | V3 at (w, K) = (0.10, 256) + affine **failed its C-B rotation gate**. Not rotation-equivariant even in exact arithmetic — fixed lab-frame probe directions, so quadrature error, not floating point. Used as a frozen provisional model, disclosed |
| [6 · Guided diffusion](stage6/README.md) | Can accessibility *change how structures are generated*? | **Null three times on structural accuracy**, while accessibility agreement improves. A bounded, gradient-sensitive update is declared and gated on a geometry pilot; neither has run |

## Working rules

1. **Never run a job on the login node.** Use a batch job (PBS Pro, `qsub`).
2. **Report numbers that were actually run.** If a step failed, say it failed and say why. Exit codes
   have lied in this project more than once — count output files and read the status field.
3. **Do not edit `stage4/rerank_candidates.py` or `stage3/truth_accessibility/src/accessfold/controls.py`.**
   `code_fingerprint()` hashes exactly those two; changing them makes recorded provenance incomparable.
4. **Never average RMSD across proteins.** Comparisons stay within a protein.
5. **Withdrawn claims are recorded, not deleted** — name the claim and the number that killed it.
6. A stage's `archive/` is evidence. Consult it to check a figure; do not plan from it and do not
   update it.

## Cluster facts

- PBS Pro (`qsub`), not Slurm. CPU project `as_sbs_richard.she`; GPU project `gs_ccds_taisp`
  (queue `gpu_a40`). The GPU project currently **rejects new jobs on its resource limit**.
- Python: `/home/mlee116/openfold-3/.pixi/envs/openfold3-base/bin/python`.
- Run outputs live outside the repo, under `/home/mlee116/stage6-runs/`.
- `stage5/results/*` is gitignored; specific files need `git add -f`. `stage6/results/*` is not.

## Measured costs — use these, do not re-estimate

From Stage 6 job 4260565 (8 CPU cores, 6F4C_A, 2799 atoms, 363 residues):

| | measured |
|---|---|
| guided rollout, 60 applications | 8105 s = 2 h 15 m, 18.01 core-hours, 66.0 GB peak RSS |
| unguided rollout, same protein | 370 s |
| **cost of guidance** | **~22x the rollout it guides** |
| forward model per guided step | 125.06 s (value-only diagnostic is 4.5% of it) |
| scaling | ~quadratic in atom count (x4.4 atoms -> x26.4 time) |

## Record keeping

Each stage keeps: a **README** (question, key results, conclusion, next decision), **one active
protocol** where an experiment is running, **one experiment log** of dated entries for small studies and
corrections, an **archive** with an index, and `results/` for machine-readable measurements.

Small studies, bug fixes and technical checks go in the experiment log, not in documents of their own.
