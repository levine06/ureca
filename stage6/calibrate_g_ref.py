"""SS4 calibration of `g_ref`, frozen to `stage6/results/g_ref.json`.

    g_ref = median over DEVELOPMENT structures of the 75th percentile of ||G_i||
            at the FIRST GUIDED STEP

No structural outcome enters this. Each development protein is sampled with the **unguided** arm and
`--probe-gradient`, which measures gradient magnitudes and displaces nothing, so the rollouts are
bitwise unguided. No evaluation-panel protein is used and no RMSD is computed anywhere.

The artifact records the selected proteins, their full per-residue ||G_i|| distributions, the exact
formula, the model/configuration hashes and the resulting value, and is written ONCE. Re-running after
the benchmark has begun would defeat the point of freezing it, so an existing file is never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage6"))
from bounded_update import A_AFF, B_AFF, CAP_C, K, W                        # noqa: E402

# Development proteins: the forward-model train and checkpoint sets of the Stage 5 fit
# (stage5/results/fit_comparison_manifest.json). Cluster-disjoint from the evaluation panel of SS5.
DEV = ["1WHP_A", "1AYD_A", "3RNT_A", "2YWZ_A", "2H36_A",      # train
       "1JN3_A", "2A4V_A", "2NVH_A", "3DLT_A", "3T6P_A"]      # checkpoint selection
# Verified cluster-disjoint from the SS5 evaluation panel (no shared seq30 cluster).
# 1AYD_A, 3RNT_A and 2H36_A have no cached MSA in either location and are expected to fail; they are
# recorded with an explicit status rather than dropped, so the denominator stays visible.
OUT = ROOT / "stage6/results/g_ref.json"
PY = "/home/mlee116/openfold-3/.pixi/envs/openfold3-base/bin/python"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=str(ROOT / "stage6/results/g_ref_runs"))
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--guide-fraction", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    if OUT.exists():
        sys.exit(f"{OUT} already exists. g_ref is frozen once and never recomputed (SS4); "
                 f"delete it deliberately if this is a genuine re-calibration (status: already_frozen)")

    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    per, failed = [], []
    for entry in DEV:
        d = work / entry
        cmd = [PY, str(ROOT / "stage6/bounded_update_run.py"), "--entry", entry, "--arm", "unguided",
               "--probe-gradient", "--seeds", str(a.seed), "--num-diffusion-samples", "1",
               "--guide-fraction", str(a.guide_fraction), "--threads", str(a.threads), "--out", str(d)]
        print(f"\n=== {entry} ===", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = (r.stdout or "")[-800:] + (r.stderr or "")[-800:]
        npy = d / f"gref_norms_{entry}.npy"
        if r.returncode != 0 or not npy.exists():
            failed.append(dict(entry=entry, returncode=r.returncode,
                               status="no_probe_written" if r.returncode == 0 else "runner_failed",
                               tail=tail[-400:]))
            print(f"  FAILED rc={r.returncode}; {tail[-300:]}", flush=True)
            continue
        n = np.load(npy)
        nz = n[n > 0]
        per.append(dict(entry=entry, n_res=int(n.size), n_nonzero=int(nz.size),
                        p25=float(np.quantile(nz, 0.25)), p50=float(np.median(nz)),
                        p75=float(np.quantile(nz, 0.75)), p90=float(np.quantile(nz, 0.90)),
                        gmin=float(nz.min()), gmax=float(n.max()),
                        norms=[float(v) for v in n]))
        print(f"  p75 = {per[-1]['p75']:.6e}  (n_res {n.size}, nonzero {nz.size})", flush=True)
        # Written after EVERY protein: a walltime kill must not discard the rollouts that finished.
        # This partial file is progress, never the frozen artifact -- only the final write produces that.
        (work / "_partial_progress.json").write_text(json.dumps(
            dict(done=[d["entry"] for d in per], failed=[f["entry"] for f in failed],
                 p75_so_far={d["entry"]: d["p75"] for d in per},
                 note="PARTIAL progress, not the frozen g_ref artifact"), indent=2))

    if not per:
        sys.exit("no development protein produced a gradient probe (status: calibration_empty)")

    # ---- completeness and provenance, checked BEFORE anything is frozen --------------------------
    # Partial progress above makes a timeout recoverable; this makes recovery insufficient on its own.
    # Every declared protein must be accounted for as either a success or an explicitly recorded
    # failure, or nothing is written.
    accounted = {d["entry"] for d in per} | {f["entry"] for f in failed}
    unaccounted = [e for e in DEV if e not in accounted]
    if unaccounted:
        sys.exit(f"{len(unaccounted)} declared development protein(s) are neither a success nor a "
                 f"recorded failure: {unaccounted}. Refusing to freeze a g_ref whose denominator is "
                 f"incomplete (status: calibration_incomplete)")
    for d in per:
        if not (d["p75"] > 0 and np.isfinite(d["p75"])):
            sys.exit(f"{d['entry']}: non-positive or non-finite p75 ({d['p75']}) "
                     f"(status: calibration_invalid)")

    p75s = [d["p75"] for d in per]
    g_ref = float(np.median(p75s))
    art = dict(
        g_ref=g_ref,
        formula="median over development structures of the 75th percentile of ||G_i|| "
                "(nonzero only) at the first guided step",
        rationale="about a quarter of residues sit at the cap at the start of the window and the rest "
                  "move proportionally less, so the bounded rule is exercised rather than saturated (SS4)",
        selection="forward-model train + checkpoint sets of stage5/results/fit_comparison_manifest.json; "
                  "cluster-disjoint from the SS5 evaluation panel",
        development_proteins_declared=DEV,
        n_declared=len(DEV), n_used=len(per), n_failed=len(failed), failures=failed,
        development_proteins_used=[d["entry"] for d in per],
        procedure_deviation=(
            None if len(per) == len(DEV) else
            f"SS4 specifies calibration on the development set; {len(DEV)} proteins were declared and "
            f"{len(per)} contributed. The {len(failed)} excluded are listed under `failures` with an "
            f"explicit status. This artifact is a {len(per)}-protein calibration and MUST NOT be "
            f"described as the {len(DEV)}-protein calibration originally specified. The median is over "
            f"{len(per)} values, so it is less stable than intended and the omissions are not random "
            f"with respect to size or composition -- they are whichever proteins lack a cached MSA."),
        p75_per_structure={d["entry"]: d["p75"] for d in per},
        spread=dict(min=float(min(p75s)), max=float(max(p75s)),
                    ratio_max_over_min=float(max(p75s) / min(p75s))),
        per_structure=per,
        config=dict(W=W, K=K, a_affine=A_AFF, b_affine=B_AFF, cap_c=CAP_C, seed=a.seed,
                    guide_fraction=a.guide_fraction, arm="unguided", probe_gradient=True,
                    loss="summed over scored residues", gradient="sum of atom gradients"),
        code_sha256_16=dict(
            bounded_update=sha(ROOT / "stage6/bounded_update.py"),
            bounded_update_run=sha(ROOT / "stage6/bounded_update_run.py"),
            forward_model_v3=sha(ROOT / "stage5/forward_model_v3.py")),
        note="no structural outcome entered this calibration; no evaluation-panel protein was used",
    )
    OUT.write_text(json.dumps(art, indent=2))
    print(f"\ng_ref = {g_ref:.6e}  (median of {len(per)} per-structure p75 values, "
          f"range {min(p75s):.3e}-{max(p75s):.3e}, ratio {max(p75s)/min(p75s):.2f}x)")
    if failed:
        print(f"{len(failed)} development protein(s) failed and are recorded with explicit status: "
              f"{[f['entry'] for f in failed]}")
    if len(per) != len(DEV):
        print(f"\nNOTE: {len(per)} of {len(DEV)} declared development proteins contributed. This is a "
              f"{len(per)}-protein calibration and is recorded as such; it is NOT the {len(DEV)}-protein "
              f"calibration SS4 specified.")
    print(f"FROZEN -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
