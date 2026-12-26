# Numerical robustness audit of the §2.16 torsion gradient

Written 2026-12-26, **before any sweep result was examined**. This is an audit of an existing committed
result, not a new independent confirmation of it. Nothing here can make §2.16 more true; it can only
establish whether the number survives its own numerical choices, or does not.

## 1. What is being audited

`gradient_probe.py`'s oracle arm takes `dL/dtheta` for every phi/psi by central differences at
`FD_DEG = 0.5`, against real Shrake-Rupley SASA at the default `n_points = 1000`. RESULTS.md §2.16's
headline, −0.0075 Å at 0.10 Å displacement, rests on that gradient. Neither constant was ever varied.

A separate Cartesian sweep (`stage6/results/fd_convergence/`, 4QY7_A) found direction agreement of 0.944
between the committed Cartesian setting and a finer one, and ~40% of Cartesian coordinates returning
exactly zero differences at every density tested. That sweep does **not** bear on §2.16, which is torsion
space. It is the reason this audit exists.

## 2. Frozen: panel

Eight proteins, chosen by a deterministic rule on **length within the frozen pLDDT subgroup** — a
pre-outcome covariate. No outcome, loss or gradient quantity entered the selection. Within each subgroup,
sorted by `(length, entry)`, taking positions at quantiles 0.10, 0.37, 0.63, 0.90:

| entry | subgroup | length | baseline Cα RMSD |
|---|---|---|---|
| 7WCI_A | high pLDDT | 133 | 0.421 |
| 7F1H_A | high pLDDT | 201 | 0.611 |
| 9VOQ_A | high pLDDT | 242 | 0.676 |
| 8QVO_A | high pLDDT | 323 | 0.416 |
| 7AD5_A | low pLDDT | 125 | 14.718 |
| 9DJ9_A | low pLDDT | 191 | 0.534 |
| 7ZEE_A | low pLDDT | 302 | 3.594 |
| 5CET_A | low pLDDT | 341 | 2.008 |

All eight are among the 75 already spent. They are development evidence, not fresh confirmation. Test A
and Test B are not touched. `7AD5_A` at 14.7 Å is a badly failed prediction and is **kept**: the rule
selected it on length alone, and dropping it after seeing that number would be the ad-hoc selection this
document exists to prevent. One candidate per protein, the first by sorted filename, as elsewhere.

## 3. Frozen: numerical settings

- `n_points`: **1000** (committed), **4000**, and **10000** as the reference, the last at `FD_DEG = 0.5` only.
- Angular half-offset `FD_DEG`: **0.25**, **0.5** (committed), **1.0** degrees.
- The full phi/psi vector, every torsion, no subsampling.
- Displacements for the downstream test: **0.05 Å** and **0.10 Å** of Cα RMSD, matched across settings by
  the existing `scale_to_displacement`.

## 4. Frozen: reference calculation

The target `a_ref` is **recomputed from the experimental structure at the same `n_points` as the candidate**,
for every setting. Holding it at 1000 while varying the candidate would confound a moved target with a
better-resolved gradient.

This is a clean single knob here: the Gly-X-Gly max-ASA denominator is a per-residue-type constant built at
`n_points = 10000` and does not move with this setting, so only the numerator varies. The existing
numerator-1000 / denominator-10000 mismatch is pre-existing, applies identically to `y` and `a_ref`, and is
out of scope.

## 5. Frozen: comparisons

Reported per setting, per protein:

1. Cosine of the torsion gradient against the `n_points = 10000, FD_DEG = 0.5` reference.
2. Relative norm against the same reference.
3. Rank stability of the **largest 10 torsion components** (Spearman, and overlap count).
4. **Δ accessibility loss and Δ Cα RMSD after one step at 0.05 Å and 0.10 Å matched displacement.**

(4) is the deciding quantity. (1)–(3) are diagnostics that explain (4) and nothing more. No cosine
threshold constitutes a pass or a fail.

Separately, to settle a claim made and not tested: each Cartesian coordinate's dead/alive status joined to
that atom's own per-atom SASA on the same structure, to establish whether dead coordinates are in fact
buried atoms. Reported as a contingency table; it decides a mechanism, not this audit.

## 6. Frozen: what triggers a rerun

**Retain §2.16 with a numerical-robustness note** if, across every setting in Section 3, the Δ Cα RMSD at
0.05 Å and 0.10 Å displacement keeps its sign on the same proteins and its panel median stays within
**±25%** of the value at the committed setting.

**Rerun the affected probe analysis and revise its interpretation** if the sign flips on a majority of the
panel at any setting, or the panel median moves by more than ±25%.

The ±25% band is set against an effect of −0.0075 Å that is 0.47% of a 1.604 Å baseline. A 25% move takes it
to roughly 0.35–0.59% of baseline, which changes no conclusion that has been drawn from it. A sign flip or a
larger move would.

## 7. Frozen: what happens if results are mixed

Mixed means the band is breached on some proteins or some settings but not a majority — including the
likely case that `7AD5_A` behaves unlike the rest. Then **expand the audit before rerunning anything**:
extend the panel along whichever covariate separates the breaching proteins, and re-apply Section 6 to the
larger panel. No rerun of the full probe analysis on a split result, and no post-hoc exclusion of a protein
from this panel.

## 8. Deviations

Logged here as they occur.
