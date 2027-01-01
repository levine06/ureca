# Stage 6 experiment log

Short dated entries for exploratory work, technical runs and corrections. **One line of what was done,
one of what came out.** Small studies belong here, not in a document of their own.

The active plan is [PROTOCOL.md](PROTOCOL.md). Completed and superseded records are in
[archive/INDEX.md](archive/INDEX.md). Machine-readable measurements are in `results/`.

**Withdrawn claims are recorded, not deleted** — each names the claim and the number that killed it.

---

### 2026-12-28 — gradient-through-denoiser pilot: STOPPED
Ran the frozen pilot. **Failed both conjuncts of its advancement rule; branch 4 fired.** Geometry damage
at every setting tested — `detached` at 0.05 A stretched the mean peptide bond to 1.552 A with ~121
outliers per structure against an unguided baseline of 0.0. Full numbers: `archive/DENOISER_PILOT_RESULTS.md`.

### 2026-12-29 — V3 forward model: FAILED its rotation gate (C-B)
The (w, K) = (0.10, 256) + affine candidate failed declared criterion C-B. **The model is not
rotation-equivariant even in exact arithmetic**: probe offsets are fixed lab-frame Fibonacci directions,
so this is quadrature error, not floating point. V3 remains provisional and every later result carries
that disclosure. `stage5/ROTATION_ROBUSTNESS_RESULTS.md`.

### 2026-12-30 — `torch.cdist` default path loses precision
The matmul path loses ~6.7e-7 under translation. All distance work now passes
`compute_mode="donot_use_mm_for_euclid_dist"`.

### 2026-12-30 — `forward_model_v3.radii()` was hardcoded to float64  (deviation D1)
`module.to(dtype=float32)` left radii double against single coordinates, so the precision gate could not
run. **The module had never been executed below float64** — the reduced-precision lever in the plan was
decorative. Fixed to follow `self.dr.dtype`. Float64 behaviour was preserved by construction and, since
2027-01-01, **verified bitwise** — see the D1 entry below.

### 2026-12-30 — CPU cost smoke test (job 4244744)
Panel forward-model cost is ~quadratic in atom count (x4.4 atoms -> x26.4 time); the two longest chains
are 69% of the total. Projected ~417 core-hours against an inherited 24-hour budget.

### 2026-12-30 — precision gate: `cpu/float32` REJECTED (job 4246450)
Values pass everywhere (worst 1.41e-05 vs 1e-4). **The gradient fails on exactly one of eight**: 7DU6_A
cosine 0.936240 against a 0.9999 tolerance, `||G||` relative error 0.151 — **151x** over. Reported
without assigning a mechanism; near-tie routing is a candidate the data cannot adjudicate. This rejects
**the tested CPU/float32 configuration**, not reduced precision generally.

### 2026-12-30 — inherited 24-hour budget superseded
Replaced with a measured plan: fixed proteins/seeds/arms, 8 concurrent jobs, 24 h per job, core-hour
accounting, a total ceiling and a 2027-01-31 deadline. Recorded before any structural outcome was read.

### 2026-12-30 — technical checks C1-C6: ALL PASS (job 4246757)
Zero strength is bitwise identical to unguided; cross-residue gradient terms are large (cosine against a
diagonal-only gradient spans 0.3014-0.9953, norm ratio to 60.0x, so **diagonal-only gradients are not a
descent direction**); cap excess 5.55e-17 against a 1e-9 guard; element inference agrees with the trusted
loader on 11,648 atoms, 38 names, 0 mismatches, **SE included**.

**Withdrawn:** "the selenomethionine path is not covered" — based on 1PTF_A alone; C6 covers SE across
the panel.

### 2026-12-31 — `g_ref` frozen (job 4246785)
**`g_ref = 0.026849667701825404`**, median of the p75 of `||G_i||` over **7** development structures.
Declared 10; three (1AYD_A, 3RNT_A, 2H36_A) have no cached MSA anywhere and are recorded as explicit
failures, not dropped. Every arm reads the full-precision value from `results/g_ref.json`.

**Withdrawn:** the 2.73x spread as "the measured version" of the size-independence caveat. It shows
nothing of the kind — Spearman rho = -0.180 (p = 0.70), Pearson r = +0.146 (p = 0.76), n = 7. It shows
variation in gradient scale, full stop.

### 2026-12-31 — zero-guidance control: PASSES (jobs 4260565, 4261075)
6F4C_A, 2799 atoms, atom correspondence confirmed. Hooked runner vs original sampler, runner
repeatability, and `--probe-gradient` side effects all give **max |delta| = 0.0, 0 atoms differing**.
Agreement is at **mmCIF resolution (1e-3 A), not bitwise**; only serialised output was compared.

*(The first attempt never ran the hook-vs-original comparison: `guide_diffusion.py` searches only the
Stage 3 MSA tree. Fixed by passing the cache path through its own `--msa-glob`, leaving that script
unedited.)*

### 2026-12-31 — end-to-end benchmark (job 4260565)
6F4C_A / `bounded` / 1 seed: **2 h 15 m, 18.01 core-hours, 66.0 GB peak RSS**, 60/60 guided applications,
cap excess 1.11e-16, 2.9% of residues at the cap, 0 failures. Full experiment projects to **453.4
core-hours**. Guidance costs **~22x** the rollout it guides (370 s unguided vs 8105 s guided).

**Withdrawn:** "a rollout exceeds 6/15 minutes" — those jobs were failing at the first hook call and the
time was repeated model loading. A real 1WHP_A rollout is 1 m 49 s.

**Withdrawn:** that the value-only diagnostic "halves" guidance cost. It removes one *backward* pass; the
forward remains, and it is **4.5%** of the measured per-step cost.

### 2027-01-01 — dose-response metric misstated  (deviation D2)
PROTOCOL §0 summarised the Stage 5 dose-response as the step having "improved 12/12 structures", which
reads as structural. `stage5/results/rotation_robustness.csv` has **no RMSD column**: the quantity is
`dmae_canonical`, change in forward-model accessibility MAE. Phrasing withdrawn and corrected. It
motivates *testing* smaller corrections and does **not** establish that mandatory displacement caused the
earlier structural failures.

### 2027-01-01 — geometry pilot drafted; scorer written and unit-tested
Gap identified: every check so far is implementation or execution. Of 13 structures produced, 4 are
unguided controls and 8 are probe-only; **exactly one** has atoms moved by the bounded rule, and it is a
panel protein. §7's geometry safeguard had **never been exercised**. `geometry_pilot.py` +
`geometry_pilot_tests.py`: **23/23 tests pass**, 1.6 s on a real structure. Not yet run on any pilot data.

**Withdrawn:** the pilot's first cost estimate of "about 7 core-hours" — **wrong by 3.7x**; it counted
forward-model time for one seed with no matched unguided runs. Corrected to 25.9, ceiling 52.

**Withdrawn:** a 1e-9 borderline tie-break. mmCIF carries 3 decimals, so it implied a precision the data
do not have. Replaced by a near-threshold band (2e-3 A / 0.1 deg) whose measured incidence is **1 case in
7 structures / 1366 residues**.

### 2027-01-01 — D1 CLOSED: `radii()` dtype change is bit-identical at float64
Ran the outstanding regression (`d1_float64_regression.py`, `results/d1_float64_regression.json`):
current `radii()` against the pre-fix hardcoded-float64 implementation, same inputs, three sizes
(40/96/150 residues). **Loss and gradient are bitwise identical in every case** (max |diff| = 0 on both),
and `radii()` still returns float64 at float64. The earlier "by construction, not verified" hedge is
**now discharged** — bit-identity is measured, not assumed.

### 2027-01-01 — geometry scorer: bond graph was circular  (deviation D8)
The first implementation derived covalent connectivity **from the distances of the structure being
scored**. That is circular: a severe clash is reclassified as a new bond and excluded from the screen,
and a stretched genuine bond drops out of bond-length assessment, so exclusions depend on the damage
being measured. **Withdrawn.** Replaced by fixed residue-template connectivity, with disulfides
identified once on the matched unguided reference and that pair set applied unchanged to guided
outputs. Regression tests added and passing: compressing a nonbonded pair to 2.00/1.40/1.20 A stays
flagged and is never reclassified as a bond; a peptide bond stretched to 2.50 A and a C-O stretched to
3.00 A remain under bond-length assessment. **31/31 tests pass.**


---

## Deviation register

Deviations that affect interpretation. Referenced by number from the protocol.

| | deviation | status |
|---|---|---|
| **D1** | `forward_model_v3.radii()` dtype fix | **closed 2027-01-01** — bitwise identical at float64, values and gradients, `results/d1_float64_regression.json` |
| **D2** | Dose-response described without its metric in an earlier draft; corrected | closed |
| **D3** | `g_ref` calibrated on 7 of 10 declared proteins; 3 lack MSAs. Recorded as `procedure_deviation` in `results/g_ref.json` | closed, disclosed |
| **D4** | `c = 0.40 A` was chosen on a study whose panel **overlaps the evaluation panel at 4 of 8**. Disclosed, not defended; any claim on this panel inherits it | **open, disclosed** |
| **D5** | V3 failed its C-B rotation gate and is used anyway, as a frozen provisional model. No Stage 6 outcome retrospectively passes it | **open, disclosed** |
| **D6** | SeMet-vs-Met: element *mapping* validated on 11,648 atoms; chemical *equivalence* between experimental SeMet and predicted Met is not established | **open** |
| **D8** | Geometry scorer first inferred connectivity from the scored coordinates (circular); replaced by fixed templates | closed |
| **D7** | GPU route blocked by the `gs_ccds_taisp` allocation (job 4244675 queued since 2026-12-26). A switch would also require the precision gate rerun on a GPU node | **open** |
