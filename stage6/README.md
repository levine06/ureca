# Stage 6: accessibility-guided OpenFold3 diffusion

**Question.** Can residue-level solvent accessibility steer OpenFold3 towards more accurate structures as it generates
them, without retraining it? Stage 4 used accessibility to *choose* among finished structures. Stage 6 uses it to
*change* how structures are generated, and asks whether that improves the structures themselves, not only which one is
selected.

**Method.** During steps 140–179 of OpenFold3's 200 denoising steps, a PyTorch hook intercepts the predicted clean
structure, estimates each residue's accessibility with the differentiable Stage 5 V2 model, and computes the squared
error against the reference profile. The gradient of that error is converted into side-chain torsion rotations, applied
by an amount proportional to OpenFold3's own movement at that step. OpenFold3 then continues from the adjusted
structure. Its weights and sampling loop are unchanged.

```mermaid
flowchart TD
    A[Noisy coordinates] --> B[OpenFold3 predicts a clean structure]
    B --> C{Step inside the guidance window?}
    C -->|Yes| D[Estimate accessibility with V2 and calculate the loss]
    D --> E[Gradient on atoms, then on side-chain torsions]
    E --> F[Rotate side chains by a calibrated amount]
    F --> G[OpenFold3 updates the sample]
    C -->|No| G
    G -->|Next step| B
    G -->|Finished| H[Final structure]
```

**Result.** Across 15 validation proteins and 1,500 generated structures, guided diffusion reduced the V2 accessibility
loss by 10.7%, against 0.3% under shuffled guidance, and accessibility error computed by conventional SASA fell 5–7%
in all 15 proteins. No peptide C–N outliers occurred, and other geometry measures were comparable to the unguided
control. No statistically significant improvement in Cα RMSD was observed in any comparison, and the best-of-25
comparison is also null. Measuring the applied correction showed why that first null was uninterpretable: it rotated
χ₁ by about 1° on average, reaching 0.3% of side chains, so the guided and shuffled arms both moved the backbone the
same negligible 0.056 Å. Where it did fire it moved side chains 27° closer to the experimental rotamer 69% of the
time against 49% for a shuffled reference — direction-capable, but dose-limited.

**A second campaign removed the dose limit and the answer did not change.** A φ/ψ lever, which swings whole
downstream chains rather than 1–8 side-chain atoms, was calibrated per protein to a measured 0.3 Å of net backbone
displacement — the budget a single-step gradient probe identified as V2's optimum. Another 1,500 structures over the
same 15 proteins. Best-of-25 came out +0.023 Å [−0.013, +0.057], worse on 10 of 15 proteins. The campaign also
explains the null: displacing the backbone by 0.3 Å costs ≈0.029 Å of accuracy whether V2 aims it or it is
scrambled (`shuffled − control` +0.0288 Å, interval excluding zero; `torsion − shuffled` +0.0004 Å), while the V2
objective itself did improve. The cost is the motion, not the direction. With the best available forward model, the
strongest available lever, a verified dose and no geometry confound, accessibility guidance does not improve the
structures generated.

Validation has now carried both campaigns and is spent. Test A and Test B have not been evaluated under Stage 6
guidance; they were used earlier for Stage 4 reranking.

The reference accessibility is synthetic: RSA computed from the experimental PDB structure, not labelling data.

## Documents

| Document | What it covers |
| --- | --- |
| [METHOD.md](METHOD.md) | The guided sampler step by step: hook, V2 model, loss, gradient, side-chain rotations, guidance strength, sampler compensation, window, pseudocode |
| [DEVELOPMENT.md](DEVELOPMENT.md) | How the method was reached: implementation checks, the six pilots, design decisions and strength selection |
| [PREREGISTRATION.md](PREREGISTRATION.md) | The validation campaign's design and decision rules, written before it ran |
| [RESULTS.md](RESULTS.md) | Experimental design, results, discussion, limitations and conclusion |

## Files

| Path | Contents |
| --- | --- |
| [scripts/guide_diffusion.py](scripts/guide_diffusion.py) | The guided sampler (hooks, loss, gradient, scaling) |
| [scripts/torsion_lever.py](scripts/torsion_lever.py) | Gradient-to-torsion conversion and rotations; tested by [test_torsion_lever.py](scripts/test_torsion_lever.py) |
| [scripts/select_fraction.py](scripts/select_fraction.py), [fraction_proteins.py](scripts/fraction_proteins.py) | Strength selection on development proteins |
| [scripts/score_pools.py](scripts/score_pools.py), [build_condition_tables.py](scripts/build_condition_tables.py) | Scoring the generated pools and building the A–E tables |
| [scripts/analyse_campaign.py](scripts/analyse_campaign.py), [compare_runs.py](scripts/compare_runs.py) | Paired per-structure analysis and run comparison |
| [scripts/followup_pools.py](scripts/followup_pools.py) | Best-of-25 and real-SASA accessibility comparison from the scored pools |
| [scripts/chi_displacement.py](scripts/chi_displacement.py) | How far the χ lever rotated side chains, and whether they moved towards the experimental rotamers |
| [scripts/log_access_loss.py](scripts/log_access_loss.py), [bench_lever.py](scripts/bench_lever.py) | Development diagnostics: loss and gradient checks, lever timing |
| [scripts/plot_stage6_baseline.py](scripts/plot_stage6_baseline.py) | Figure for the 85-protein A/B baseline |
| [jobs/](jobs/) | PBS scripts: campaign, selection, scoring, tables, MSA staging, and pilots 2–6 |
| [results/](results/) | A/B baseline tables and figure |

## Running it

The campaign, in order:

```bash
qsub stage6/jobs/submit_stage_dev_msas.pbs      # development MSAs
qsub stage6/jobs/submit_fraction_select.pbs     # strength selection runs
python stage6/scripts/select_fraction.py        # writes chosen_fraction.json
qsub stage6/jobs/submit_stage_msas.pbs          # validation MSAs
qsub stage6/jobs/submit_campaign.pbs            # 15 proteins x 5 seeds, four arms each
qsub stage6/jobs/submit_score_pools.pbs         # score each pool
qsub stage6/jobs/submit_condition_tables.pbs    # verify against A/B, then build A-E
python stage6/scripts/analyse_campaign.py --runs <campaign dir> --out <dir>   # paired contrasts
python stage6/scripts/followup_pools.py --pools <pools dir> --out <dir>       # best-of-25, real SASA
python stage6/scripts/chi_displacement.py --pools <pools dir> --out <dir>     # chi displacement and accuracy
```

A single guided run and its matched control are shown in [METHOD.md](METHOD.md#running-one-protein). The torsion tests
run on their own:

```bash
python stage6/scripts/test_torsion_lever.py
```
