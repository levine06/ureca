"""Declared full-pipeline cost benchmark. ONE configuration, end to end, scoring NOTHING.

Configuration fixed in `stage6/BOUNDED_UPDATE_PREREG.md` before any outcome was seen: **6F4C_A**
(largest and most memory-demanding panel member, 363 res / 2799 atoms), arm **`bounded`**, one seed.

Verified here:
  * the guidance window and the number of applications, expected vs actual
  * achieved clean-coordinate displacements and cap excess
  * finite outputs and an explicit completion status
  * end-to-end wall time, core-hours, GPU-hours and peak memory

No structural accuracy is computed. The resource projection it produces is built from the per-protein
forward-model timings already measured in `stage6/results/smoke_cost.json` PLUS the sampler overhead
measured here -- NOT from one run multiplied by the number of runs.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/mlee116/openfold-3/.pixi/envs/openfold3-base/bin/python"
ENTRY, ARM = "6F4C_A", "bounded"               # declared in advance; not chosen after any outcome
N_SEEDS, N_ARMS_GUIDED, N_ARMS_TOTAL = 3, 3, 4
SAFETY = 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--guide-fraction", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ncpus", type=int, default=8)
    ap.add_argument("--gpu", action="store_true", help="record this run as using one GPU")
    ap.add_argument("--work", default=str(ROOT / "stage6/results/benchmark_e2e"))
    a = ap.parse_args()

    gp = ROOT / "stage6/results/g_ref.json"
    if not gp.exists():
        sys.exit(f"the bounded arm needs the frozen g_ref at {gp}; run stage6/calibrate_g_ref.py first "
                 f"(status: missing_g_ref)")
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)

    cmd = [PY, str(ROOT / "stage6/bounded_update_run.py"), "--entry", ENTRY, "--arm", ARM,
           "--seeds", str(a.seed), "--num-diffusion-samples", "1",
           "--guide-fraction", str(a.guide_fraction), "--threads", str(a.threads), "--out", str(work)]
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    peak_kb = max(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, before)
    print((r.stdout or "")[-3000:])
    if r.returncode != 0:
        print((r.stderr or "")[-2000:])

    out = dict(entry=ENTRY, arm=ARM, seed=a.seed, returncode=r.returncode,
               completion_status="ok" if r.returncode == 0 else "runner_failed",
               wall_seconds=wall, ncpus=a.ncpus, core_hours=wall / 3600 * a.ncpus,
               gpu_hours=(wall / 3600) if a.gpu else 0.0, peak_rss_mb=peak_kb / 1024,
               g_ref=json.loads(gp.read_text())["g_ref"])

    steps = work / f"bounded_steps_{ENTRY}_{ARM}.csv"
    info_p = work / f"bounded_info_{ENTRY}_{ARM}.json"
    if steps.exists() and info_p.exists():
        df = pd.read_csv(steps)
        info = json.loads(info_p.read_text())
        app = df[df.get("applied") == True] if "applied" in df else df.iloc[:0]   # noqa: E712
        total, first = int(info["total_steps"]), int(info["first_guided_step"])
        expected = total - first
        finite = bool(np.isfinite(app[["dx_max", "loss_before", "loss_after"]].to_numpy()).all()) if len(app) else False
        out.update(
            window=dict(total_steps=total, first_guided_step=first,
                        expected_applications=expected, actual_applications=int(len(app)),
                        matches=bool(len(app) == expected),
                        statuses=df["status"].value_counts().to_dict() if "status" in df else {}),
            displacement=dict(
                dx_max=float(app.dx_max.max()) if len(app) else None,
                dx_mean_of_moved=float(app.dx_mean.mean()) if len(app) else None,
                dx_rms=float(app.dx_rms.mean()) if len(app) else None,
                max_cap_excess=float(app.cap_excess.max()) if len(app) else None,
                mean_residues_at_cap=float(app.n_at_cap.mean()) if len(app) else None,
                mean_residues_zero_grad=float(app.n_zero_grad.mean()) if len(app) else None),
            finite_outputs=finite,
            # The post-step diagnostic was changed from a full forward+backward to a forward-only pass.
            # That removes ONE BACKWARD per applied step; the forward evaluation REMAINS, so it is not a
            # halving. Both are timed here and the real saving is read off these numbers, never applied
            # to the projection as an assumed 2x correction.
            forward_model_timing=dict(
                sec_gradient_mean=float(app.sec_gradient.mean()) if "sec_gradient" in app else None,
                sec_diagnostic_mean=float(app.sec_diagnostic.mean()) if "sec_diagnostic" in app else None,
                sec_per_step_total=float((app.sec_gradient + app.sec_diagnostic).mean())
                if "sec_gradient" in app and "sec_diagnostic" in app else None,
                diagnostic_share=float(app.sec_diagnostic.sum()
                                       / (app.sec_gradient.sum() + app.sec_diagnostic.sum()))
                if "sec_gradient" in app and "sec_diagnostic" in app else None,
                note="measured; the diagnostic forward pass is included in the projection below"),
            loss=dict(first=float(app.loss_before.iloc[0]) if len(app) else None,
                      last=float(app.loss_after.iloc[-1]) if len(app) else None),
            n_failures=int(info.get("n_failures", 0)))
        # ---- projection: per-protein forward-model time + measured sampler overhead ----------------
        sm = json.loads((ROOT / "stage6/results/smoke_cost.json").read_text())
        per_eval = {r_["entry"]: r_["sec"] for r_ in sm["rows"]}
        n_app = max(int(len(app)), 1)
        # Prefer the MEASURED per-step cost (gradient + diagnostic) over the smoke test's
        # gradient-only figure: the smoke test timed one forward+backward, while a real guided step
        # also pays the diagnostic forward pass.
        if "sec_gradient" in app and "sec_diagnostic" in app and len(app):
            measured_per_step = float((app.sec_gradient + app.sec_diagnostic).mean())
            fwd_here = measured_per_step * n_app
            scale = measured_per_step / per_eval[ENTRY]      # measured / smoke-test, same protein
        else:
            measured_per_step, scale = None, 1.0
            fwd_here = per_eval[ENTRY] * n_app
        overhead = wall - fwd_here                       # sampler + I/O, measured on this protein
        atoms = {r_["entry"]: r_["n_atoms"] for r_ in sm["rows"]}
        # overhead is assumed to scale with atom count; if the benchmark later shows it does not, the
        # estimate is REBUILT rather than patched (SS amendment).
        per_atom_overhead = overhead / atoms[ENTRY]
        proj = {}
        for e, sec in per_eval.items():
            # `scale` carries the measured per-step cost (gradient + diagnostic) across the panel,
            # applied to each protein's own smoke-test timing rather than to one global number.
            proj[e] = sec * scale * n_app + per_atom_overhead * atoms[e]
        guided_total = sum(proj.values()) * N_SEEDS * N_ARMS_GUIDED
        unguided_total = sum(per_atom_overhead * atoms[e] for e in per_eval) * N_SEEDS
        total_s = guided_total + unguided_total
        out["projection"] = dict(
            method="per-protein forward-model time (smoke_cost.json) + sampler overhead measured here; "
                   "NOT one run multiplied by the number of runs",
            applications_per_run=n_app,
            measured_sec_per_guided_step=measured_per_step,
            smoke_test_sec_one_fwd_bwd=per_eval[ENTRY],
            measured_over_smoke_ratio=scale,
            forward_model_seconds_here=fwd_here, sampler_overhead_seconds_here=overhead,
            overhead_per_atom_seconds=per_atom_overhead,
            per_protein_seconds=proj,
            guided_wall_hours=guided_total / 3600, unguided_wall_hours=unguided_total / 3600,
            total_wall_hours=total_s / 3600,
            total_core_hours=total_s / 3600 * a.ncpus,
            proposed_ceiling_core_hours=total_s / 3600 * a.ncpus * SAFETY,
            safety_factor=SAFETY,
            safety_factor_note="an allocation convention, NOT evidence the estimate is conservative; "
                               "nothing measured bounds the error of extrapolating overhead across the "
                               "26x cost range of this panel",
            arms=N_ARMS_TOTAL, seeds=N_SEEDS, proteins=len(per_eval))
    else:
        out.update(completion_status="no_step_log", window=None, displacement=None)

    (ROOT / "stage6/results").mkdir(parents=True, exist_ok=True)
    dst = ROOT / "stage6/results/benchmark_e2e.json"
    dst.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "projection"}, indent=2)[:2500])
    if "projection" in out:
        p = out["projection"]
        print(f"\nPROJECTION  {p['proteins']} proteins x {p['seeds']} seeds x {p['arms']} arms")
        print(f"  forward model here {p['forward_model_seconds_here']:.0f} s; "
              f"sampler overhead here {p['sampler_overhead_seconds_here']:.0f} s "
              f"({p['overhead_per_atom_seconds']:.4f} s/atom)")
        print(f"  TOTAL {p['total_wall_hours']:.1f} wall-h = {p['total_core_hours']:.0f} core-h")
        print(f"  proposed ceiling {p['proposed_ceiling_core_hours']:.0f} core-h "
              f"(x{p['safety_factor']}, an allocation convention)")
    print("\nNo structural accuracy was computed. Technical feasibility only.")
    return 0 if out["completion_status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
