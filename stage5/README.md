# Stage 5: Differentiable accessibility

A PyTorch estimate of per-residue relative accessibility from C-alpha coordinates, with gradients
with respect to those coordinates. It is the building block for Stage 6 (guided diffusion).
OpenFold3 is not modified.

## Model (`differentiable_accessibility.py`)

$$\rho_i = \sum_{j \ne i} \sigma\!\left(\frac{r_0 - d_{ij}}{\tau}\right) \qquad \text{neighbour density, } (N,3) \to (N,)$$

$$\hat a_i = \sigma\!\left(\frac{b - \rho_i}{s}\right) \qquad \text{accessibility in } (0,1)$$

$$L_{\text{accessibility}} = \frac{1}{N}\sum_{i=1}^{N}\left(\hat a_i - a_i^{\text{ref}}\right)^2$$

where $d_{ij}$ is the C-alpha distance between residues $i$ and $j$ and $\sigma$ is the sigmoid.

$\tau$ is fixed at 1 Å. $r_0$, $b$, $s$ were fitted (Adam on the MSE) on the 30 **development**
proteins only: $r_0 = 8.65$ Å, $b = 9.02$, $s = 3.38$ (`results/calibrated_params.json`).

## Validation (`validate_accessibility.py`)

Reference: Stage 3 relative SASA (probe 1.4 A, `stage3/truth_accessibility/results`), clipped to [0, 1],
on valid (unmasked) residues. All resolved C-alphas contribute neighbours. Buried = relative SASA < 0.2
(the Stage 3 convention). Per-protein metrics are in `results/validation_metrics.csv`; the table gives the
mean over proteins (+/- sd).

| Metric | Development (30) | Validation (15) |
| --- | --- | --- |
| Pearson | 0.838 +/- 0.026 | 0.837 +/- 0.025 |
| Spearman | 0.839 +/- 0.024 | 0.839 +/- 0.031 |
| MAE | 0.099 +/- 0.009 | 0.101 +/- 0.012 |
| Buried/exposed accuracy | 0.830 +/- 0.030 | 0.838 +/- 0.031 |
| Balanced accuracy | 0.822 +/- 0.030 | 0.833 +/- 0.035 |

Pooling all residues of a split into one vector (5879 development and 3103 validation residues, the
"across thousands of residues" evaluation) gives the same picture; validation: Pearson 0.839, Spearman 0.844,
MAE 0.097, accuracy 0.843, balanced accuracy 0.842 (`pooled` rows in `results/validation_metrics.csv`).

Development and validation agree, so the three fitted parameters are not overfit. The research plan sets
no thresholds; the working acceptance criterion is validation Pearson/Spearman > 0.8, MAE < 0.15 and
balanced accuracy > 0.8, all met. The Stage 3 test splits were not used.

Plots: `plots/accessibility_comparison.png`, `plots/buried_exposed_accuracy.png`. How to read each figure: [plots/README.md](plots/README.md).

## Gradient test (`test_gradients.py`)

Checks (asserted): output shape `(N,)`, `coords.grad` shape `(N, 3)` and finite, accessibility unchanged
under a random rotation plus translation (max difference ~3e-6).

Gradient descent (SGD, lr 5, 300 steps) on 1AYD chain A, residue 27 (the buried residue the model scores
lowest): target accessibility 0.65, estimated accessibility rises **0.032 -> 0.650**. The residue moves
~8 A, moving outward: its neighbours within $r_0$ drop from 16 to 5 and its distance from the chain centroid
grows from 6.1 to 12.5 A (the PCA arrow in the figure looks short because most of the move is out of that
2D plane). Neighbours shift by up to ~1.5 A (RMSD 0.95 A over the chain). The result is not meant to be a
realistic structure (no chain connectivity or clash terms), only a demonstration that the gradient works.
Outputs: `results/gradient_test.csv`, `plots/gradient_test.png` (see [plots/README.md](plots/README.md)).

## Candidate and noise tests (`test_candidates_noise.py`)

Question: is the estimate still useful on OpenFold candidates and on noisy coordinates, as in diffusion? Uses the
45 development and validation proteins (1,125 candidates from Stage 3); the held-out test splits are not read.
Outputs: `results/candidate_test.csv` (per protein), `results/noise_test.csv`, `plots/candidate_noise_test.png`.

**Candidate test.** For each protein, the Spearman rho between a candidate's accessibility error (MAE against the
reference relative SASA, probe 1.4 A) and its C-alpha RMSD over its 25 candidates; positive means lower accessibility
error goes with lower RMSD. Median over proteins, 95% bootstrap interval over proteins:

| Accessibility error | Median rho [95% CI] | Proteins with rho > 0 |
| --- | --- | --- |
| `accessfold` against reference (Stage 3 signal) | +0.28 [+0.15, +0.36] | 35/45 |
| Differentiable estimate against reference | +0.25 [+0.13, +0.33] | 34/45 |
| Differentiable estimate against its own native estimate | +0.43 [+0.29, +0.54] | 41/45 |
| Differentiable, shuffled reference (control) | +0.02 [-0.06, +0.08] | 26/45 |

On the same candidates, the estimate agrees with `accessfold` (mean Pearson 0.837, as on native structures).
Selecting the candidate with the lowest error gives a median structural rank percentile (0 = best, 0.5 = chance) of
0.54 for OpenFold's top-ranked candidate, 0.17 (mean 0.35) for `accessfold` and 0.42 (mean 0.43) for the differentiable
estimate. The differentiable selector's gain over OpenFold (mean -0.08, 95% CI [-0.21, +0.04]) is not statistically
clear, unlike `accessfold`'s (mean -0.16, [-0.28, -0.03]).

**Noise test.** Independent Gaussian noise is added to the native C-alphas (as in diffusion; 5 draws per protein).
Equivalent RMSD is sigma times sqrt(3). "Gradient cosine" is the cosine similarity between the loss gradient on the
noisy coordinates and on the clean ones (loss against the reference):

| Equivalent RMSD (A) | Pearson with reference | Pearson with clean estimate | Gradient cosine |
| --- | --- | --- | --- |
| 0 | 0.84 | 1.00 | 1.00 |
| 0.9 | 0.82 | 0.97 | 0.92 |
| 1.7 | 0.77 | 0.91 | 0.74 |
| 3.5 | 0.64 | 0.75 | 0.43 |
| 5.2 | 0.53 | 0.61 | 0.27 |
| 13.9 | 0.24 | 0.27 | 0.06 |

**Conclusion.** The Stage 3 accessibility-structure signal survives in the differentiable estimate, and the shuffled
control is at zero. It is a weaker selector than `accessfold`, though. The gradient direction is reliable within about
2 A of the native structure and mostly lost beyond 3-4 A, so Stage 6 guidance should act late in diffusion or on the
denoised structure estimate, not on highly noisy samples.

Caveats: candidates are close to the native structure (median RMSD range 0.67-1.00 A per protein), so the test says
little about badly wrong structures; there are only 25 candidates per protein; candidates contain every sequence
position, while the fit used resolved residues only.

## v2: side-chain aware (`accessibility_v2.py`, `fit_accessibility_v2.py`)

v1 validates well as an **estimator**. Stage 6 needs a different property: that *descending its gradient* improves the
structure. Two features of v1 rule that out. It cannot see residue identity, so a Gly and a Trp at the same C-alpha
coordination get the same prediction though their maximum SASA differs by ~150 A^2. And side-chain chi angles do not move
C-alpha, so they carry **exactly zero** gradient: the only lever v1 offers is moving backbone atoms relative to each
other, which is why Stage 6 guidance on v1 strains bonds.

v2 reads the side-chain centroid as well as C-alpha, and weights each neighbour by its residue type:

$$\rho_i = \sum_{j \ne i} w_{t(j)}\,\sigma\!\left(\frac{r_0 - d^{\text{SC}}_{ij}}{\tau}\right)
         + u \sum_{j \ne i} \sigma\!\left(\frac{r_1 - d^{\text{CA}}_{ij}}{\tau}\right)
\qquad \hat a_i = \sigma\!\left(\frac{b + \beta_{t(i)} - \rho_i}{s}\right)$$

45 parameters ($w$ and $\beta$ per residue type, plus $r_0, r_1, \tau, s, b, u$), fitted on the 30 **development**
proteins only, same protocol as v1; the Stage 3 test splits are not read. The parameterisation **nests v1** ($w = 0$,
$u = 1$, $r_1 = 8.65$) and is initialised there, verified on real data at `max|v2_init - v1| = 1.3e-3`, so v2 cannot
validate worse than v1 except through optimisation failure. The side-chain centroid is the mean of a residue's
side-chain heavy atoms, falling back to C-alpha for Gly and for residues whose side chain is absent.

| Metric | v1 development | v2 development | v1 validation | **v2 validation** |
| --- | --- | --- | --- | --- |
| Pearson | 0.838 +/- 0.025 | 0.961 +/- 0.008 | 0.837 +/- 0.024 | **0.964 +/- 0.007** |
| Spearman | 0.839 +/- 0.024 | 0.960 +/- 0.010 | 0.839 +/- 0.030 | **0.963 +/- 0.006** |
| MAE | 0.099 +/- 0.009 | 0.049 +/- 0.004 | 0.101 +/- 0.011 | **0.049 +/- 0.005** |
| Balanced accuracy | 0.822 +/- 0.029 | 0.931 +/- 0.025 | 0.833 +/- 0.034 | **0.927 +/- 0.030** |

Development and validation agree (0.961 vs 0.964), so the 45 parameters are not overfit.

**Chi sensitivity.** The gradient norms on a validation protein: v1 gives `|dL/d(side chain)| = 0.0` exactly, v2 gives
`6.28e-4` against `|dL/d(CA)| = 2.67e-4` -- side chains now carry 2.35x the backbone gradient. This is what makes a
side-chain lever possible at all in Stage 6.

**The differential diagnostic** (`candidate_diagnostic.csv`). Validation metrics measure accuracy *across residues of one
structure*; Stage 6 needs accuracy *between near-identical structures of one protein*. Those are different, and v1 was
never tested on the second. Per protein, the Spearman correlation between a model's estimate of each of the 25 Stage 3
candidates' accessibility error and the true error (`ac_rel_mae_1.4`):

| | median rho | mean | proteins with rho > 0 |
| --- | --- | --- | --- |
| v1 | +0.188 | +0.256 | 38/45 |
| **v2** | **+0.725** | +0.669 | **45/45** |

On the 15 **held-out** validation proteins alone the lift is +0.385 [95% CI +0.148, +0.528], against +0.365 on the
development proteins, so it is not an artifact of fitting. The mechanism is visible in the spread: the between-candidate
signal is `sd(true) = 0.00184`, v1's estimates spread only `0.00060` (compressing real differences threefold) and v2's
`0.00131`.

```bash
qsub stage5/submit_fit_v2.pbs       # or: python stage5/fit_accessibility_v2.py --out <dir>
```

Outputs to `<dir>`: `accessibility_v2.pt`, `calibrated_params_v2.json`, `validation_metrics_v2.json`,
`chi_sensitivity.json`, `candidate_diagnostic.csv`.

A copy of that fit is committed under [results/](results/) so the model can be loaded without re-running it or
reaching the run directory: `accessibility_v2.pt` is 3.6 kB (45 parameters plus `tau`). Stage 6 loads the run-
directory copy; the committed one is byte-identical and exists so the fit can be inspected, re-validated or used
elsewhere. If the model is ever refitted, both have to move together or Stage 6 will silently keep using the old one.

## Limitations

- C-alpha neighbour density ignores side-chain orientation, so it cannot reproduce exact SASA; it gives
  roughly 0.84 correlation and a mean absolute error of about 0.10 in relative SASA.
- It is calibrated for probe radius 1.4 A only, and for compact single chains: larger probes (the Stage 2
  sensitivity radii) would need a separate fit.
- Unresolved residues are absent from the coordinates and do not contribute neighbours.
- The estimate degrades with coordinate noise (see the noise test), so it needs low-noise or denoised coordinates.
- The optimiser moves atoms freely, so structures after descent are unphysical.
- v1's limitations above are the reason v2 exists; v2 halves the MAE and gives chi a gradient, but v2 remains a
  **radial neighbour-density approximation and does not explicitly represent directional surface occlusion**. Recent
  diagnostics found residual error and unwanted descent directions at experimental structures
  ([stage6/DENOISER_PILOT_RESULTS.md](../stage6/archive/DENOISER_PILOT_RESULTS.md) §12), motivating evaluation of the brief's
  optional richer differentiable forward model. A **proposed** model must improve held-out SASA prediction and local
  gradient behaviour relative to v2 before further guidance experiments; criteria are in
  [FORWARD_MODEL_PLAN.md](FORWARD_MODEL_PLAN.md). This does not establish that a better forward model will improve
  structural prediction, and the current Stage 6 stopping decision remains unchanged.

## Run

Needs torch, numpy, scipy, pandas, matplotlib, scikit-learn; run from this folder. `test_candidates_noise.py` also needs the Stage 3 candidates and scoring runs (`stage3/scoring/runs/dev_val`).

```bash
python validate_accessibility.py && python test_gradients.py && python test_candidates_noise.py
```
