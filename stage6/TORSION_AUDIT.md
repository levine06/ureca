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

**2026-12-27 — the rule fired for a rerun, and its median criterion was badly specified.**

Results, 8/8 panel complete, 7 settings each. Applying Section 6 literally:

- *Sign stability*: **passes cleanly.** Every protein keeps the sign of its Δ Cα RMSD at every one of the
  seven settings, at both displacements. Zero flips out of 112 protein-setting-displacement cells.
  Magnitudes are stable too (e.g. 7F1H_A spans −0.0179 to −0.0204 Å at 0.05 Å across all settings).
- *Panel median within ±25%*: **breached.** At 0.10 Å the median ratio against the committed setting runs
  0.47–0.81 across settings; at 0.05 Å it runs −0.69 to −0.02.

Section 6 therefore triggers "rerun the affected probe analysis and revise its interpretation". Section 7's
mixed-result path does not apply: the band is breached at most settings, not a minority.

The criterion was a poor choice, and the fault is in this document, not the data. The ±25% band was set
expecting a panel median near §2.16's −0.0075 Å. The realised panel splits **4 better / 4 worse**, so the
median at 0.05 Å is +0.000295 Å — a midpoint between two near-zero values, where a 0.0004 Å shift flips its
sign and any ratio against it is meaningless. A statistic that unstable cannot test anything. This was
foreseeable when the panel was frozen and was not foreseen.

Recorded here without acting on it. Whether to rerun as the frozen rule directs, or to re-specify the
criterion per-protein and expand the panel, is a deviation decision and is not taken unilaterally.

A separate observation, outside this audit's scope: the panel median Δ Cα RMSD at 0.10 Å is **+0.0035 Å**,
positive, where §2.16 reports −0.0075 Å over 75 proteins. That is a panel-versus-population difference, not
a numerical one, and it bears on §2.16 independently of anything tested here.

## 9. Revised numerical tolerance (POST-AUDIT, not pre-registered)

**This criterion was written on 2026-12-27, after the sweep results in Section 8 were seen.** It is a
post-audit criterion and carries none of the authority of Sections 2–7, which were frozen in advance. It
replaces the ±25% median rule only because that rule was shown to be degenerate, and it is recorded here so
the replacement is visible rather than silent. It is fixed before the influence analysis is run and does not
depend on anything that analysis shows.

Ratios are abandoned. Tolerances are absolute, in Ångström, and are stated separately for the two levels,
which need different bands:

**Per-protein.** A protein's Δ Cα RMSD must not change by more than **0.0075 Å** — one full effect size —
across the settings in Section 3. Rationale: a protein contributing to an estimate whose magnitude is
0.0075 Å cannot be allowed to wobble by more than that estimate under a choice of `n_points`, or its
contribution is numerically meaningless.

**Aggregate.** The low-pLDDT subgroup mean, which is §2.16's own statistic, must not shift by more than
**0.0023 Å**, a quarter of that estimate's CI width of 0.0093 Å ([−0.0122, −0.0029]). Rationale: a shift
below this leaves the interval's location materially unchanged; above it, the published digits are not
supported.

Both are conventions chosen for this quantity, not validated thresholds. They are stated so that the
judgement is explicit and checkable, not because a different band would be indefensible.

**Scope.** Applied to the eight-protein panel only. The aggregate band is evaluated on this panel's four
low-pLDDT proteins and **does not license extrapolating any shift to the 37**. A four-protein mean cannot
revise a 37-protein mean, and the −0.0115 Å figure floated in conversation on 2026-12-27 was an improper
extrapolation and is withdrawn.

**Also withdrawn.** The reading that small RMSD changes under differing gradient directions show direction
to be irrelevant, or show under-determination to be the cause. That observation is consistent with both and
establishes neither.
