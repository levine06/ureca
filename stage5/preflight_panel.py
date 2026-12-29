"""Preflight: load, map, chemistry and finite-value checks on EVERY panel structure, before any grid runs.

Infrastructure debugging and model selection were getting mixed together: three separate loader defects
each surfaced only after a full grid resubmission. This script front-loads every data-handling check so the
grid is entered once, with a frozen configuration, or not at all.

It asserts nothing about the model's quality. It only establishes that what the grid would consume is what
we think it is.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import (load_experimental, load_model, align, LoaderError,       # noqa: E402
                      THREE, CIF_CACHE)
from forward_model_v3 import SoftShrakeRupley, ELEMENTS, AA                    # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
SEED = "seed_123"
N_PROTEINS = 4

FAIL = []


def check(name, ok, detail=""):
    print(f"   {'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)
    return ok


def panel_entries():
    splits = {r["entry"]: r for r in csv.DictReader(open(ROOT / "stage5/datasets/forward_model_splits.csv"))}
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)
    avail = []
    for e, r in splits.items():
        if r["role"] != "model_selection" or e not in meta:
            continue
        pc = sorted((POOLS / e / SEED).glob("*_sample_1_model.cif")) if (POOLS / e / SEED).is_dir() else []
        pt = sorted((POOLS_T / e / SEED).glob("*_sample_1_model.cif")) if (POOLS_T / e / SEED).is_dir() else []
        if pc and pt:
            avail.append((int(r["length"]), e, pc[0], pt[0]))
    avail.sort()
    if not avail:
        raise LoaderError("panel is empty")
    return avail[:N_PROTEINS], splits, meta


def main():
    panel, splits, meta = panel_entries()
    print(f"panel ({len(panel)} proteins, model_selection role):")
    for L, e, _, _ in panel:
        print(f"   {e}  {L} residues  cluster {splits[e]['sequence_cluster']}  role {splits[e]['role']}")

    print("\n[A] split discipline")
    check("every panel protein is model_selection",
          all(splits[e]["role"] == "model_selection" for _, e, _, _ in panel))
    check("no panel protein is internal_eval or excluded_test",
          not any(splits[e]["role"] in ("internal_eval", "excluded_test") for _, e, _, _ in panel))

    recs = {}
    for L, e, cif_pred, cif_pert in panel:
        print(f"\n[B] {e}")
        row = meta[e]
        try:
            ex = load_experimental(e, row)
            pr = load_model(e, "predicted", cif_pred, row["sequence"])
            pe = load_model(e, "perturbed", cif_pert, row["sequence"])
        except LoaderError as err:
            check(f"{e} loads", False, str(err))
            continue
        recs[e] = (ex, pr, pe)
        check(f"{e} all three structures load", True)

        # sequence correspondence against the manifest, by residue identity
        seq = row["sequence"]
        got = "".join(THREE[str(nm)] for nm in np.asarray(ex.st.residue_names))
        check(f"{e} residue names reproduce the manifest sequence", got == seq,
              f"n_res {ex.n_res} vs sequence {len(seq)}" + ("" if got == seq else "  MISMATCH"))

        for r in (ex, pr, pe):
            nat = int(r.coords.shape[0])
            fin = bool(torch.isfinite(r.coords).all())
            check(f"{e}/{r.kind} coordinates finite", fin, f"{nat} atoms")
            check(f"{e}/{r.kind} residue_index within n_res",
                  int(r.res.max()) < r.n_res and int(r.res.min()) >= 0,
                  f"[{int(r.res.min())}, {int(r.res.max())}] of {r.n_res}")
            check(f"{e}/{r.kind} reference finite exactly where the residue has atoms",
                  np.array_equal(np.isfinite(r.own), r.has_atoms),
                  f"has_atoms {int(r.has_atoms.sum())}/{r.n_res}, complete {int(r.complete.sum())}")
            check(f"{e}/{r.kind} complete is a subset of has_atoms",
                  bool(np.all(r.complete <= r.has_atoms)))
            if r.incomplete_residues:
                print(f"      {r.kind}: {len(r.incomplete_residues)} PARTIALLY resolved residue(s) at "
                      f"{r.incomplete_residues[:5]} -- excluded from scoring (finite but corrupted target)")
            check(f"{e}/{r.kind} reference within [0, ~1.5]",
                  bool(np.all((r.own[r.has_atoms] >= -1e-9) & (r.own[r.has_atoms] < 1.6))),
                  f"range [{r.own[r.has_atoms].min():.3f}, {r.own[r.has_atoms].max():.3f}]")
            check(f"{e}/{r.kind} no unsupported element dropped",
                  int(r.diagnostics.get("n_atoms_unsupported_element_dropped", 0) or 0) == 0)

        try:
            m_pr = align(ex, pr)
            m_pe = align(ex, pe)
            check(f"{e} experimental/predicted align by residue identity", True,
                  f"{int(m_pr.sum())} shared residues")
            check(f"{e} experimental/perturbed align by residue identity", True,
                  f"{int(m_pe.sum())} shared residues")
            check(f"{e} shared mask is non-empty", m_pr.sum() > 10 and m_pe.sum() > 10)
        except LoaderError as err:
            check(f"{e} alignment", False, str(err))

        # unresolved residues: where, and at which end
        for r in (ex, pr, pe):
            miss = np.where(~r.has_atoms)[0]
            if len(miss):
                # INTERIOR means resolved residues on BOTH sides. An earlier version tested "either side",
                # which labels the last residue of a terminal run as interior -- it is not.
                res_set = set(np.where(r.has_atoms)[0].tolist())
                interior = [int(i) for i in miss
                            if any(j in res_set for j in range(i)) and any(j in res_set for j in range(i + 1, r.n_res))]
                print(f"      {r.kind}: {len(miss)} unresolved at {miss.tolist()[:8]}"
                      f"{' ...' if len(miss) > 8 else ''}"
                      f"{'  (INCLUDES INTERIOR: ' + str(interior[:5]) + ')' if interior else '  (termini only)'}")

        # chemistry mismatch between the deposited chain and its prediction
        if ex.semet_residues or pr.semet_residues or pe.semet_residues:
            print(f"      SeMet LABELLED (not relabelled, not masked): experimental SE at residues "
                  f"{ex.semet_residues}; predicted SE at {pr.semet_residues}; perturbed SE at "
                  f"{pe.semet_residues}")
            check(f"{e} SeMet mismatch is recorded, not silently resolved", True,
                  "deposited SE vs predicted S at the same positions; neighbours' exposure is affected too")

    print("\n[C] forward model runs on every structure, finite values and gradients")
    m = SoftShrakeRupley(n_points=64)
    for e, (ex, pr, pe) in recs.items():
        for r in (ex, pr, pe):
            x = r.coords.clone().requires_grad_(True)
            est = m.soft_sr(x, r.elem, r.res, r.n_res)
            g = torch.autograd.grad(est.sum(), x)[0]
            okv = bool(torch.isfinite(est).all())
            okg = bool(torch.isfinite(g).all())
            zero_unres = bool((est[~torch.tensor(r.has_atoms)].abs() < 1e-12).all()) \
                if (~r.has_atoms).any() else True
            check(f"{e}/{r.kind} model values and gradients finite", okv and okg)
            check(f"{e}/{r.kind} unresolved residues get exactly zero area", zero_unres,
                  "they must be excluded by mask, never scored")

    print("\n" + ("PREFLIGHT PASSED" if not FAIL else f"PREFLIGHT FAILED: {len(FAIL)} check(s)"))
    for f in FAIL:
        print(f"   - {f}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
