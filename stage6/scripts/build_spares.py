#!/usr/bin/env python
"""Build the oracle experiment's protein set: the Stage 1 candidates no split has ever touched, one per sequence cluster.

Selection uses no outcome information of any kind -- no RMSD, no pLDDT, no accessibility. Every criterion is a
property of the PDB entry itself, known before any structure is predicted. Run this once; the CSV it writes is
committed alongside the pre-registration and is not regenerated.

Why one per cluster. Stage 1 clustered the candidate pool by sequence identity. Two proteins in the same cluster are
near-duplicates, so counting both would inflate n without adding independent evidence, and a cluster that any split
touches is not clean for a confirmation set even if this particular member was never used.

Preference order within a cluster, applied in this order:
  1. memorisation resistance -- `no_similar_hit` (post-cutoff, no near-identical pre-cutoff homolog, like Test B),
     then `not_applicable_pre_cutoff` (pre-cutoff, like validation), then `similar_hit` (like Test A);
  2. best crystallographic resolution, since the truth accessibility is computed from these coordinates;
  3. shortest, because probe cost scales with the number of torsions.

    python stage6/scripts/build_spares.py --out stage6/datasets/spares.csv
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("development", "validation", "test_a", "test_b")
# Lower is preferred. Any status not listed sorts last.
MEMORISATION_RANK = {"no_similar_hit": 0, "not_applicable_pre_cutoff": 1, "similar_hit": 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, default=ROOT / "stage1" / "datasets" / "filtered_candidates.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "stage6" / "datasets" / "spares.csv")
    a = ap.parse_args()

    f = pd.read_csv(a.candidates)
    f["entry"] = f.pdb_id + "_" + f.label_chain_id

    used = set()
    for s in SPLITS:
        d = pd.read_csv(ROOT / "stage1" / "datasets" / f"{s}.csv")
        used |= set(d.pdb_id + "_" + d.label_chain_id)

    spare = f[~f.entry.isin(used)]
    used_clusters = set(f[f.entry.isin(used)].sequence_cluster)
    clean = spare[~spare.sequence_cluster.isin(used_clusters)].copy()

    clean["rank"] = clean.precutoff_search_status.map(MEMORISATION_RANK).fillna(len(MEMORISATION_RANK)).astype(int)
    pick = (clean.sort_values(["rank", "resolution", "length", "entry"])
                 .groupby("sequence_cluster", as_index=False).first()
                 .sort_values(["length", "entry"]).reset_index(drop=True))

    # Match validation.csv's columns exactly, so every downstream script that takes --csv works unchanged.
    cols = list(pd.read_csv(ROOT / "stage1" / "datasets" / "validation.csv", nrows=0).columns)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pick[cols].to_csv(a.out, index=False)

    print(f"filtered candidates            {len(f)}")
    print(f"  in a split                   {f.entry.isin(used).sum()}")
    print(f"  spare                        {len(spare)}")
    print(f"  spare and cluster-clean      {len(clean)} in {clean.sequence_cluster.nunique()} clusters")
    print(f"  one per cluster              {len(pick)}")
    print(f"\n{pick.precutoff_search_status.value_counts().to_string()}")
    print(f"\nlength {pick.length.min()}-{pick.length.max()} (median {pick.length.median():.0f}); "
          f"resolution median {pick.resolution.median():.2f} A; "
          f"post-cutoff {(pick.release_date > '2021-09-30').sum()}/{len(pick)}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
