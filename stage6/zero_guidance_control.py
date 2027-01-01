"""Technical integration check: does the new runner's `unguided` arm reproduce the ORIGINAL sampler?

A bounded-arm benchmark on its own cannot establish this. The new runner attaches a forward hook for
every arm, `unguided` included, so that the code path is identical across arms -- but that means the
unguided arm is NOT the untouched sampler, it is the sampler with a hook that returns `None`. Whether
those two coincide is an assumption until measured.

So two rollouts are run under matching inputs and randomness:

    A   stage6/bounded_update_run.py  --arm unguided     (hook attached, no displacement)
    B   stage6/scripts/guide_diffusion.py --no-hook      (the original sampler, no hook at all)

and their output COORDINATES are compared atom by atom. No RMSD against the experimental structure is
computed: this is a technical check on sampler integration, not an evaluation of structural accuracy.

**What this comparison can and cannot establish.** Coordinates are read back from written mmCIF, which
stores three decimals. So agreement here is agreement **at serialisation resolution (1e-3 A)** and CANNOT
establish bitwise identity, however small the measured difference. The result is labelled accordingly
throughout and never described as bitwise.

To give that number a scale, two further rollouts are run:

    C   a REPEAT of A, same seed                        -> the sampler's own reproducibility floor
    D   --arm unguided --probe-gradient                 -> does the SS4 calibration probe perturb sampling?

A-vs-B is only informative relative to A-vs-C. If identical inputs do not reproduce identical output,
no hook comparison can resolve below that floor. D matters because returning no correction is necessary
but not sufficient: RNG consumption or other hook side effects would show up here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/mlee116/openfold-3/.pixi/envs/openfold3-base/bin/python"


def load_coords(cif):
    import gemmi
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    rows = []
    for model in st:
        for chain in model:
            for res in chain:
                for at in res:
                    rows.append(((chain.name, res.seqid.num, res.name, at.name),
                                 (at.pos.x, at.pos.y, at.pos.z)))
        break                                    # first model only
    keys = [r[0] for r in rows]
    return keys, np.array([r[1] for r in rows], dtype=float)


def msa_glob_for(entry):
    """Exact cached-MSA path for this entry's sequence, for handing to the reference sampler."""
    import csv, hashlib
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)
    sha = hashlib.sha256(meta[entry]["sequence"].encode()).hexdigest()
    return f"/home/mlee116/stage6-runs/msa_cache/{sha}.npz"


def newest_cif(d):
    c = sorted(Path(d).rglob("*_model.cif")) or sorted(Path(d).rglob("*.cif"))
    return c[0] if c else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entry", default="6F4C_A")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--guide-fraction", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--work", default=str(ROOT / "stage6/results/zero_guidance"))
    ap.add_argument("--force", action="store_true", help="re-run rollouts even if a structure exists")
    a = ap.parse_args()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)

    def runner(tag, extra=()):
        return [PY, str(ROOT / "stage6/bounded_update_run.py"), "--entry", a.entry, "--arm", "unguided",
                "--seeds", str(a.seed), "--num-diffusion-samples", "1",
                "--guide-fraction", str(a.guide_fraction), "--threads", str(a.threads),
                *extra, "--out", str(work / tag)]

    runs = {
        "A_runner_unguided": runner("A_runner_unguided"),
        # guide_diffusion.py searches only the Stage 3 candidate tree for a cached MSA, so the Stage 6
        # cache has to be handed to it through its own --msa-glob option. The reference sampler is NOT
        # edited for this comparison: changing it would stop it being the thing we are comparing against.
        "B_original_nohook": [PY, str(ROOT / "stage6/scripts/guide_diffusion.py"), "--entry", a.entry,
                              "--seeds", str(a.seed), "--num-diffusion-samples", "1", "--no-hook",
                              "--threads", str(a.threads), "--msa-glob", msa_glob_for(a.entry),
                              "--out", str(work / "B_original_nohook")],
        "C_runner_unguided_repeat": runner("C_runner_unguided_repeat"),
        "D_runner_unguided_probe": runner("D_runner_unguided_probe", ("--probe-gradient",)),
    }
    status = {}
    for name, cmd in runs.items():
        print(f"\n=== {name} ===", flush=True)
        if not a.force and newest_cif(work / name / "structures") is not None:
            print("  already present; reusing (these rollouts are deterministic)", flush=True)
            status[name] = dict(returncode=0, tail="reused existing structure")
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        status[name] = dict(returncode=r.returncode,
                            tail=((r.stdout or "")[-400:] + (r.stderr or "")[-600:]))
        print(f"  rc={r.returncode}", flush=True)
        if r.returncode != 0:
            print(status[name]["tail"][-600:], flush=True)

    cifs = {k: newest_cif(work / k / "structures") for k in runs}
    res = dict(entry=a.entry, seed=a.seed, runs=status,
               cifs={k: (str(v) if v else None) for k, v in cifs.items()},
               comparison_basis="mmCIF coordinates, written to 3 decimals",
               serialisation_resolution_A=1e-3,
               claim_scope="agreement at serialisation resolution; NOT bitwise identity")

    def compare(k1, k2):
        f1, f2 = cifs.get(k1), cifs.get(k2)
        if f1 is None or f2 is None:
            return dict(status="missing_structure", f1=str(f1), f2=str(f2))
        ka, xa = load_coords(f1)
        kb, xb = load_coords(f2)
        if ka != kb:
            return dict(status="atom_set_mismatch", n1=len(ka), n2=len(kb))
        d = np.linalg.norm(xa - xb, axis=1)
        return dict(status="ok", n_atoms=len(ka), max_abs_delta=float(d.max()),
                    rms_delta=float(np.sqrt((d ** 2).mean())), n_atoms_differing=int((d > 0).sum()),
                    equal_at_written_precision=bool(d.max() == 0.0))

    pairs = {"A_vs_C_reproducibility_floor": ("A_runner_unguided", "C_runner_unguided_repeat"),
             "A_vs_B_hook_vs_original": ("A_runner_unguided", "B_original_nohook"),
             "A_vs_D_probe_side_effects": ("A_runner_unguided", "D_runner_unguided_probe")}
    res["comparisons"] = {name: compare(*p) for name, p in pairs.items()}

    floor = res["comparisons"]["A_vs_C_reproducibility_floor"]
    print("\n--- coordinate comparisons (mmCIF, 3 decimals) ---")
    for name, c in res["comparisons"].items():
        if c["status"] != "ok":
            print(f"  {name}: {c['status']}")
            continue
        print(f"  {name}: max |delta| = {c['max_abs_delta']:.6f} A, RMS {c['rms_delta']:.6f} A, "
              f"{c['n_atoms_differing']}/{c['n_atoms']} atoms differ")

    if floor["status"] == "ok":
        fl = floor["max_abs_delta"]
        verdicts = {}
        for name in ("A_vs_B_hook_vs_original", "A_vs_D_probe_side_effects"):
            c = res["comparisons"][name]
            if c["status"] != "ok":
                verdicts[name] = "not_evaluated"
            elif fl == 0.0:
                verdicts[name] = ("agrees_at_written_precision" if c["max_abs_delta"] == 0.0
                                  else "differs_above_reproducibility_floor")
            else:
                verdicts[name] = ("within_reproducibility_floor" if c["max_abs_delta"] <= fl
                                  else "differs_above_reproducibility_floor")
        res["verdicts"] = verdicts
        res["reproducibility_floor_A"] = fl
        print(f"\n  reproducibility floor (A vs C): {fl:.6f} A")
        for k, v in verdicts.items():
            print(f"  {k}: {v}")
        res["passed"] = all(v in ("agrees_at_written_precision", "within_reproducibility_floor")
                            for v in verdicts.values())
    else:
        res["passed"] = False
        res["verdicts"] = {"status": "no_reproducibility_floor"}
        print("\n  FAILED: the repeat run gave no comparable structure, so no floor exists and "
              "no hook comparison can be interpreted")

    (ROOT / "stage6/results").mkdir(parents=True, exist_ok=True)
    out = ROOT / "stage6/results/zero_guidance_control.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\n-> {out}")
    print("\nAgreement is at mmCIF serialisation resolution (1e-3 A), NOT bitwise identity.")
    print("No RMSD against the experimental structure was computed. Technical check only.")
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
