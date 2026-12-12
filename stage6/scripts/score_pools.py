#!/usr/bin/env python
"""Score the campaign's three candidate pools with Stage 3's scorer, so the A-E tables can be built from them.

`build_condition_tables.py` reads a `candidate_scores.csv` with `rank_score` (OpenFold3 confidence), `ac_error`
(accessibility error, the reranking input) and `rmsd_ca` (evaluation only). None of those come out of the generation
run, and they must not be recomputed here with new code: the committed A/B tables were produced by
`stage3/scoring/score_candidates.py`, so every Stage 6 pool goes through that same scorer, unmodified. Otherwise a
difference between conditions could be a difference in how they were scored.

The one thing standing in the way is layout. The campaign shards by (protein, seed, arm) and writes

    <runs>/<entry>/seed_<s>/<arm>/structures/<entry>/seed_<s>/<entry>_seed_<s>_sample_<i>_model.cif

while the scorer expects one OpenFold3 output tree per pool,

    <pool>/<entry>/seed_<s>/<entry>_seed_<s>_sample_<i>_model.cif

so this script collates each arm into that shape with symlinks -- no copying, no rewriting, the scorer reads the exact
bytes the campaign produced -- and then runs `prepare_openfold3_outputs.py` and `score_candidates.py` over it.

    python stage6/scripts/score_pools.py --runs /home/mlee116/stage6-runs/campaign --out /home/mlee116/stage6-runs/pools
    python stage6/scripts/score_pools.py --arms chi --collate-only        # just build the tree, to inspect it
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TRUTH_DIR = ROOT / "stage3" / "truth_accessibility" / "results"
CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")
ARMS = ("control", "chi", "shuffled")
CONDITIONS = {"control": "A and B", "chi": "C and D", "shuffled": "E"}
POOL = 25               # candidates per pool per protein in the campaign: 5 seeds x 5 samples

# Everything the scorer needs for one candidate: the model and the confidence file prepare_openfold3_outputs.py reads.
WANTED = ("_model.cif", "_confidences_aggregated.json", "_confidences.json")


def split_csv(split):
    return ROOT / "stage1" / "datasets" / f"{split}.csv"


def entries(split, only=None):
    with open(split_csv(split)) as fh:
        found = [f"{r['pdb_id']}_{r['label_chain_id']}" for r in csv.DictReader(fh)]
    if not only:
        return found
    missing = [e for e in only if e not in found]
    if missing:
        sys.exit(f"--only names entries that are not in the {split} split: {', '.join(missing)}")
    return [e for e in found if e in set(only)]


def collate(runs, pool, arm, split, only=None):
    """Symlink every structure of `arm` into one OpenFold3-shaped tree. Returns (n_entries, n_candidates)."""
    n_e = n_c = 0
    for entry in entries(split, only):
        found = sorted((Path(runs) / entry).rglob(f"{arm}/**/*_model.cif"))
        if not found:
            print(f"  {entry:10s} NO STRUCTURES for arm {arm}")
            continue
        n_e += 1
        for cif in found:
            seed_dir = cif.parent.name                      # seed_<s>, as OpenFold3 wrote it
            dst = pool / entry / seed_dir
            dst.mkdir(parents=True, exist_ok=True)
            for suffix in WANTED:
                src = cif.parent / cif.name.replace("_model.cif", suffix)
                if not src.exists():
                    continue
                link = dst / src.name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(src.resolve())
            n_c += 1
    return n_e, n_c


def run(cmd, log):
    """Run a Stage 3 scoring script. `accessfold` is not installed in this environment and the scripts do not add its
    source to sys.path themselves, so PYTHONPATH supplies it -- from the committed source in this repository, not
    from any of the loose copies under $HOME, so the scorer is the one under version control."""
    env = dict(os.environ)
    src = str(ROOT / "stage3" / "truth_accessibility" / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log, "w") as fh:
        rc = subprocess.call([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    print(f"  rc={rc}  (log: {log})", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="/home/mlee116/stage6-runs/campaign")
    ap.add_argument("--out", default="/home/mlee116/stage6-runs/pools")
    ap.add_argument("--split", default="validation",
                    help="Stage 1 split whose proteins to collate. The campaign is `validation`; `development` is "
                         "what the fraction-selection run uses, which is the cheap way to exercise this whole path "
                         "before committing 75 campaign elements to a layout bug")
    ap.add_argument("--arms", nargs="+", default=list(ARMS),
                    help="subdirectory names of the pools to score. Free-form rather than a fixed choice, so the "
                         "fraction-selection run's arms (control, chi0.5, ...) can be scored by the same code")
    ap.add_argument("--only", nargs="+",
                    help="restrict to these entries of the split. The campaign uses the whole split; this is for "
                         "exercising the path on a subset, where the rest of the split genuinely has no structures")
    ap.add_argument("--expect", type=int, default=POOL,
                    help="candidates expected per protein; only used to flag a short pool, never to drop one")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--collate-only", action="store_true", help="build the symlink trees and stop")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    expected = len(entries(a.split, a.only)) * a.expect

    failed, short = [], []
    for arm in a.arms:
        pool = out / arm
        label = CONDITIONS.get(arm, "(not a campaign pool)")
        print(f"\n=== {arm}  ->  conditions {label} ===", flush=True)
        n_e, n_c = collate(a.runs, pool / "predictions", arm, a.split, a.only)
        print(f"  collated {n_c} candidates over {n_e} entries"
              f"{'' if n_c == expected else f'   <-- expected {expected}'}", flush=True)
        if n_c != expected:
            short.append(f"{arm}: {n_c}/{expected}")
        if a.collate_only or n_c == 0:
            continue

        # --allow-missing: prepare_openfold3_outputs.py exits 1 if ANY entry of the split has no predictions, which
        # would mean one failed campaign element leaves the whole pool unscored and the run wasted. The shortfall is
        # not ignored -- it is counted above and reported below, and a short pool makes this script exit non-zero --
        # but it is caught here rather than thrown away, so what did generate can still be looked at.
        rc = run([a.python, "stage3/scoring/prepare_openfold3_outputs.py",
                  "--csv", split_csv(a.split), "--predictions", pool / "predictions",
                  "--out", pool / "ranking.csv", "--allow-missing"], out / "logs" / f"{arm}_prepare.log")
        if rc:
            # Still fatal for this pool: ranking.csv carries the confidence that IS condition A's selection rule, so
            # without it no condition table can be built at all.
            print(f"  prepare FAILED for {arm}; skipping scoring", flush=True)
            failed.append(arm)
            continue

        # score_candidates.py iterates every entry in --csv, so without passing --only through it would try to score
        # the entries this run deliberately left out and fail on each of them. The campaign scores the whole split and
        # does not set --only at all.
        cmd = [a.python, "stage3/scoring/score_candidates.py",
               "--csv", split_csv(a.split), "--truth-dir", TRUTH_DIR, "--cache-dir", CIF_CACHE,
               "--candidates", f"{pool / 'predictions'}/{{entry}}/seed_*/*_model.cif*",
               "--candidate-chain", "A", "--ranking-csv", pool / "ranking.csv",
               "--out", pool / "scores", "--workers", a.workers]
        if a.only:
            cmd += ["--only"] + list(a.only)
        rc = run(cmd, out / "logs" / f"{arm}_score.log")
        if rc:
            failed.append(arm)
            continue

        scores = pool / "scores" / "candidate_scores.csv"
        n = sum(1 for _ in open(scores)) - 1 if scores.exists() else 0
        print(f"  {scores}: {n} rows" + ("" if n == expected else f"   <-- expected {expected}"), flush=True)

    print("\n=== pools ===")
    for arm in a.arms:
        f = out / arm / "scores" / "candidate_scores.csv"
        print(f"  {arm:9s} {CONDITIONS.get(arm, ''):9s} {f if f.exists() else 'NOT SCORED'}")
    if short:
        # Unequal pools would make a difference between conditions partly a difference in how many candidates each
        # rule had to choose from, so this is reported as a failure even when every pool scored without error.
        print(f"\nSHORT POOLS: {', '.join(short)} -- conditions built from these are not comparable on equal terms")
    if failed:
        print(f"FAILED: {', '.join(failed)} -- see {out}/logs/")
    return 1 if (failed or short) else 0


if __name__ == "__main__":
    sys.exit(main())
