# Stage 6: accessibility-guided OpenFold3 diffusion

**Question.** Can residue-level solvent accessibility steer OpenFold3 towards more accurate structures as it generates
them, without retraining it? Stage 4 used accessibility to *choose* among finished structures. Stage 6 uses it to
*change* how structures are generated, and asks whether that improves the structures themselves, not only which one is
picked.

**Method.** During the late steps of diffusion (140–179 of 200), a PyTorch hook intercepts OpenFold3's predicted clean
structure, estimates each residue's accessibility with the differentiable Stage 5 V2 model, and measures the squared
error against the reference profile. It differentiates that error, converts the gradient into side-chain torsion
rotations, and rotates side chains by an amount tied to how much OpenFold3 itself is still moving the structure. OpenFold3
then continues from the adjusted structure. Its weights and sampling loop are unchanged.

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

**Result.** On 15 validation proteins (1,500 structures), guidance lowered its accessibility loss by 10.7% (a shuffled
reference: 0.3%) with no geometric damage, but Cα RMSD did not improve, and no comparison between conditions has an
interval excluding zero. Guidance is falsified at this parameterisation. Test A and Test B are unspent.

The reference accessibility is synthetic: RSA computed from the experimental PDB structure. Real labelling data comes
later in the project.

## Read next

| Document | What it covers |
| --- | --- |
| [METHOD.md](METHOD.md) | How the guided sampler works, step by step: hook, V2 model, loss, gradient, side-chain rotations, guidance strength, sampler compensation, window, pseudocode |
| [DEVELOPMENT.md](DEVELOPMENT.md) | How the method was reached: correctness checks, the six pilots, and why each setting was chosen |
| [PREREGISTRATION.md](PREREGISTRATION.md) | The validation campaign's design and decision rules, written before it ran |
| [RESULTS.md](RESULTS.md) | What was compared (conditions A–E), what came out, and what it means |

## Files

| Path | Contents |
| --- | --- |
| [scripts/guide_diffusion.py](scripts/guide_diffusion.py) | The guided sampler (hooks, loss, gradient, scaling) |
| [scripts/torsion_lever.py](scripts/torsion_lever.py) | Gradient-to-torsion conversion and rotations; tested by [test_torsion_lever.py](scripts/test_torsion_lever.py) |
| [scripts/select_fraction.py](scripts/select_fraction.py), [fraction_proteins.py](scripts/fraction_proteins.py) | Choosing the guidance strength on development proteins |
| [scripts/score_pools.py](scripts/score_pools.py), [build_condition_tables.py](scripts/build_condition_tables.py) | Scoring the generated pools and building the A–E tables |
| [scripts/analyse_campaign.py](scripts/analyse_campaign.py), [compare_runs.py](scripts/compare_runs.py) | The paired mechanism analysis and run comparison |
| [scripts/log_access_loss.py](scripts/log_access_loss.py), [bench_lever.py](scripts/bench_lever.py) | Development diagnostics: loss and gradient checks, lever timing |
| [scripts/plot_stage6_baseline.py](scripts/plot_stage6_baseline.py) | Figure for the 85-protein A/B baseline |
| [jobs/](jobs/) | PBS scripts for the cluster: campaign, selection, scoring, tables, MSA staging, and pilots 2–6 |
| [results/](results/) | Committed A/B baseline tables and figure |

## Running it

From the repository root, in the `openfold3` environment. The campaign, in order:

```bash
qsub stage6/jobs/submit_stage_dev_msas.pbs      # development MSAs
qsub stage6/jobs/submit_fraction_select.pbs     # strength selection runs
python stage6/scripts/select_fraction.py        # writes chosen_fraction.json
qsub stage6/jobs/submit_stage_msas.pbs          # validation MSAs
qsub stage6/jobs/submit_campaign.pbs            # 15 proteins x 5 seeds, four arms each
qsub stage6/jobs/submit_score_pools.pbs         # score each pool
qsub stage6/jobs/submit_condition_tables.pbs    # verify against A/B, then build A-E
python stage6/scripts/analyse_campaign.py --runs <campaign dir> --out <dir>   # mechanism contrast
```

A single guided run and its matched control are shown in [METHOD.md](METHOD.md#running-one-protein). The torsion tests
need no cluster:

```bash
python stage6/scripts/test_torsion_lever.py
```

Commit compact tables and PNG figures only. CIFs, confidence JSONs and full run outputs stay local or on the cluster.
