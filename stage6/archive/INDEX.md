# Archive — superseded and completed records

These documents are **evidence**. Consult them to check a figure; do not plan from them and do not
update them. Nothing here was removed because it was inconvenient: every negative result below is
preserved in full, and the live record links to it.

Each entry says what the document was for and **how it came out**.

| document | what it was | outcome |
|---|---|---|
| [RESULTS.md](RESULTS.md) | Full evidence record for the two validation campaigns, 15 proteins x 1,500 structures each | **Both campaigns null on structural accuracy.** Accessibility agreement improved (V2 loss -10.7%, 0.3% shuffled); RMSD did not. The numbers behind every claim in the stage README |
| [PREREGISTRATION.md](PREREGISTRATION.md) | Pre-registration of the A-E validation campaign | Ran as declared. **The pre-specified null branch fired**; fraction 1.0 carried forward unselected, not chosen |
| [METHOD.md](METHOD.md) | The guided sampler as built for those campaigns (torsion lever) | Superseded. The torsion/chi lever is not used by the current protocol, which moves per-residue rigid translations on the Cartesian lever |
| [DEVELOPMENT.md](DEVELOPMENT.md) | How that method was reached: hook checks, six pilots, strength selection | Superseded with METHOD.md. Records that the lever, schedule and window were chosen on proteins that later formed part of the validation set |
| [ORACLE_PREREGISTRATION.md](ORACLE_PREREGISTRATION.md) | Oracle-ceiling test: does the accessibility objective carry enough information to improve a structure at all? | Completed. Declared in advance how each outcome would read, including the branch where the information exists but the lever cannot exploit it |
| [ITERATED_PREREGISTRATION.md](ITERATED_PREREGISTRATION.md) | Iterated descent, testing whether the null was a lever artefact rather than a signal failure | Completed. Motivated the move to `--lever cartesian`; the two-protein observation it produced is explicitly **not** a ceiling and does not motivate the current protocol |
| [DENOISER_PILOT.md](DENOISER_PILOT.md) | Frozen specification of the gradient-through-denoiser pilot (+ `.sha256` files as frozen and as amended) | Ran as frozen |
| [DENOISER_PILOT_RESULTS.md](DENOISER_PILOT_RESULTS.md) | Its results | **FAILED on both conjuncts of its advancement rule.** Branch 4 ("null or geometry damage") fired and that formulation stopped. **Geometry damage at every setting tested** — see the note below |
| [DENOISER_GRADIENT.md](DENOISER_GRADIENT.md) | Phase 1 feasibility of differentiating through the denoiser | Passed — a statement about plumbing and cost, explicitly **not** about benefit |
| [TORSION_AUDIT.md](TORSION_AUDIT.md) | Numerical robustness audit of the torsion gradient behind an existing committed result | The number survived its own numerical choices; no conclusion changed |

## The result that matters most for current work

`DENOISER_PILOT_RESULTS.md` §5 measured geometry on 18 runs per setting and found **no geometrically
clean setting**. Against an unguided baseline of 0.7 Ca-bond outliers and **0.0** peptide outliers per
structure:

| arm | strength | Ca bond outliers | peptide C-N mean | peptide outliers |
|---|---|---|---|---|
| unguided | 0 | 0.7 | 1.331 | **0.0** |
| composed | 0.05 | 29.1 | 1.336 | 3.3 |
| composed | 0.20 | 103.9 | 1.372 | 38.2 |
| **detached** | **0.05** | 130.2 | **1.552** | **121.3** |
| detached | 0.20 | 129.4 | 1.550 | 116.7 |

The `detached` arm — a **per-residue** displacement on the clean-coordinate lever, the nearest predecessor
of the current protocol's movement space — stretched the mean peptide bond to **1.552 A, 0.22 A past
ideal**, with ~121 outliers per structure. That is covalent-geometry damage, not a conformational
difference.

**This is why the geometry pilot exists, and it is not a prediction of its result.** The two are not
numerically comparable: the pilot's `detached` arm divided by the sampler amplification so that the
*sample* moved the requested amount, which makes its clean-coordinate excursion *larger* than its
nominal label, while the current protocol caps the clean-coordinate displacement at `c = 0.40 A`
directly with no amplification compensation. The direction of the difference cannot be settled from
these tables. It can be settled by measurement, cheaply, which is the pilot's whole purpose.
