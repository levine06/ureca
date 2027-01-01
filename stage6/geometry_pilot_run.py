"""Run the development geometry pilot declared in PROTOCOL.md Part B.

3 development proteins x 3 fixed seeds x {unguided, bounded}. Scores geometry, applies the paired
rule, writes results/geometry_pilot.json. NO native RMSD, NO structural scoring, NO tuning.
"""
import sys, json, subprocess, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry_pilot as G

HERE = Path(__file__).resolve().parent
PY = "/home/mlee116/openfold-3/.pixi/envs/openfold3-base/bin/python"
PROTEINS = ["1WHP_A", "2YWZ_A", "2NVH_A"]          # development set, declared in advance
SEEDS = [20261229, 20261230, 20261231]             # fixed in advance
ARMS = {"unguided": "unguided", "bounded": "bounded"}
CEILING_CORE_HOURS = 52.0
NCPUS = 8

OUT = HERE / "results" / "geometry_pilot"


def rollout(entry, arm, seed, threads):
    d = OUT / f"{entry}_{arm}_{seed}"
    cif = next(iter(sorted(d.glob("structures/**/*.cif"))), None)
    if cif is not None:
        return cif, 0.0, "reused"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([PY, str(HERE / "bounded_update_run.py"), "--entry", entry, "--arm", arm,
                        "--seeds", str(seed), "--out", str(d), "--threads", str(threads)],
                       capture_output=True, text=True)
    dt = time.time() - t0
    cif = next(iter(sorted(d.glob("structures/**/*.cif"))), None)
    if r.returncode != 0 or cif is None:
        return None, dt, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else "no_structure"
    return cif, dt, "ok"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=NCPUS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    spent, failures, per_protein = 0.0, [], {}
    for entry in PROTEINS:
        meas = {"unguided": [], "bounded": []}
        ss_pairs, ref_note = (), "no reference yet"
        for arm in ("unguided", "bounded"):          # unguided FIRST: it fixes the disulfide set
            for seed in SEEDS:
                cif, dt, status = rollout(entry, arm, seed, a.threads)
                spent += dt * a.threads / 3600.0
                if spent > CEILING_CORE_HOURS:
                    failures.append(dict(entry=entry, arm=arm, seed=seed, status="ceiling_exceeded"))
                    print(f"CEILING {CEILING_CORE_HOURS} core-h exceeded at {spent:.1f}; stopping")
                    return finish(per_protein, failures, spent, stopped=True)
                if cif is None:
                    failures.append(dict(entry=entry, arm=arm, seed=seed, status=status))
                    print(f"  FAIL {entry} {arm} {seed}: {status}")
                    continue
                st = G.load_cif(cif)
                if arm == "unguided" and not ss_pairs:
                    ss_pairs = G.disulfides(st)      # identified ONCE, on the reference
                    ref_note = f"from unguided seed {seed}: {ss_pairs}"
                m = G.measure(st, ss_pairs)
                m["seed"] = seed
                meas[arm].append(m)
                print(f"  {entry} {arm} {seed}: {status} {dt/60:.1f} min  "
                      f"prox={m['counts']['n_heavy_proximity']} pep={m['counts']['n_peptide_outliers']}")
        try:
            v = G.verdict(meas["bounded"], meas["unguided"], entry)
        except G.GeometryFailure as e:
            v = dict(protein=entry, status=e.status, passed=False)
        v["disulfide_set"] = ref_note
        per_protein[entry] = v
        print(f"  -> {entry}: {'PASS' if v.get('passed') else 'FAIL'} {v.get('failed_metrics', v['status'])}")
    return finish(per_protein, failures, spent, stopped=False)


def finish(per_protein, failures, spent, stopped):
    incomplete = [p for p in PROTEINS if p not in per_protein]
    passed = (not failures and not incomplete and not stopped
              and all(v.get("passed") for v in per_protein.values()))
    out = dict(protocol="PROTOCOL.md Part B", proteins=PROTEINS, seeds=SEEDS,
               gated_metrics=list(G.GATED), per_protein=per_protein, failures=failures,
               proteins_without_verdict=incomplete, core_hours_spent=spent,
               ceiling_core_hours=CEILING_CORE_HOURS, stopped_on_ceiling=stopped,
               passed=passed,
               note="geometry only; no native RMSD, no structural scoring, no tuning under any outcome")
    (HERE / "results" / "geometry_pilot.json").write_text(json.dumps(out, indent=1))
    print(f"\ncore-hours {spent:.2f} / {CEILING_CORE_HOURS}")
    print("PILOT:", "PASS" if passed else "FAIL / incomplete")
    print("A pass permits the next decision. It does NOT authorise the eight-protein experiment.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
