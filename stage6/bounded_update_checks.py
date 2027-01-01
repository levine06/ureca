"""Technical checks on the bounded-update implementation. NO structural outcome is computed or scored.

These run before the expensive full-pipeline benchmark, on a cached structure and without OpenFold, so a
defect in the update rule is found for seconds of CPU rather than after a sampler campaign.

They exercise `stage6/bounded_update.py` -- the same module the runner imports. A check against a
re-implementation would prove nothing about the run.

  C1  a zero-strength guided arm reproduces the unguided path EXACTLY (bitwise)
  C2  the residue gradient retains cross-residue terms (the diagonal-only version is a different vector)
  C3  both guided rules share one clean-coordinate convention and one amplification convention (none)
  C4  the cap is respected, zero gradient gives exactly zero movement, achieved movements are logged
  C5  failed updates and missing structures raise explicit statuses, never a silent no-op
  C6  the runner's element inference reproduces the trusted loader's elements exactly
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))   # accessfold
sys.path.insert(0, str(ROOT / "stage5"))
sys.path.insert(0, str(ROOT / "stage6"))

from panel_io import load_experimental                                      # noqa: E402
from forward_model_v3 import AA, ELEMENTS                                   # noqa: E402
from accessfold.accessibility.reference import get_reference                # noqa: E402
from bounded_update import (ARMS, CAP_C, CAP_TOL, UpdateFailure, build_model,  # noqa: E402
                            residue_gradient, summed_loss, update_displacement)
from bounded_update_run import element_of                                   # noqa: E402

ENTRY = "1PTF_A"          # smallest panel member; these checks are about code, not about this protein
ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}
results = []


def record(name, passed, detail):
    results.append(dict(check=name, passed=bool(passed), detail=detail))
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    return passed


def main():
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    t = get_reference(1.4)
    masa = torch.tensor(np.asarray(t.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))
    model = build_model(masa)

    p = load_experimental(ENTRY, meta[ENTRY])
    x = p.coords.to(torch.float64)
    target = torch.tensor(np.nan_to_num(p.own), dtype=torch.float64)
    scored = torch.tensor(p.complete & np.isfinite(p.own))
    print(f"{ENTRY}: {p.n_res} residues, {len(x)} atoms, {int(scored.sum())} scored\n")

    loss0, G = residue_gradient(model, x, p.elem, p.res, p.aa, p.n_res, target, scored)
    norms = G.norm(dim=1)
    g_ref = float(norms[norms > 0].quantile(0.75))     # a stand-in ONLY for these checks; the real one is SS4-frozen
    print(f"L_sum = {loss0:.6f}; ||G_i|| median {float(norms[norms>0].median()):.3e}, "
          f"p75 {g_ref:.3e}, max {float(norms.max()):.3e}\n")

    ok = True

    # ---- C1 ---------------------------------------------------------------------------------------
    print("C1  zero strength reproduces the unguided path")
    dx_un, _ = update_displacement(G, "unguided")
    hits = []
    for arm in ("mandatory", "bounded", "shuffled"):
        dx0, _ = update_displacement(G, arm, c=0.0, g_ref=g_ref)
        same = bool(torch.equal(dx0, dx_un)) and bool((dx0 == 0).all())
        moved = bool(torch.equal(x, x + dx0[p.res]))
        hits.append(same and moved)
    ok &= record("C1_zero_strength_is_unguided", all(hits),
                 f"c=0 gives bitwise-zero displacement for all 3 guided arms, and x + dx == x exactly")

    # ---- C2 ---------------------------------------------------------------------------------------
    print("\nC2  residue gradients retain cross-residue terms")
    probe = [int(i) for i in torch.nonzero(scored).flatten()[:: max(1, int(scored.sum()) // 5)][:5]]
    cos, ratio = [], []
    for i in probe:
        only_i = torch.zeros_like(scored); only_i[i] = True
        with torch.inference_mode(False), torch.enable_grad():
            z = x.detach().clone().requires_grad_(True)
            li = summed_loss(model, z, p.elem, p.res, p.aa, p.n_res, target, only_i)
            (gi,) = torch.autograd.grad(li, z)        # d(own residual of i) / dx, over ALL atoms
        local = gi[p.res == i].sum(0)                 # the diagonal-only version of G_i
        full = G[i]
        if float(full.norm()) > 0 and float(local.norm()) > 0:
            cos.append(float(torch.nn.functional.cosine_similarity(full[None], local[None])[0]))
            ratio.append(float(full.norm() / local.norm()))
        # the off-diagonal block itself: d(residual of i) / d(atoms of OTHER residues)
        off = gi[p.res != i].abs().max()
    worst_cos = max(cos) if cos else 1.0
    ok &= record("C2_cross_residue_terms_present", worst_cos < 0.9999,
                 f"over {len(cos)} probe residues, cosine(full G_i, diagonal-only G_i) ranges "
                 f"{min(cos):.4f}-{worst_cos:.4f}, norm ratio {min(ratio):.3f}-{max(ratio):.3f}; "
                 f"max |d(residual_i)/d(other residues' atoms)| = {float(off):.3e} (nonzero => cross terms exist)")

    # ---- C3 ---------------------------------------------------------------------------------------
    print("\nC3  both guided rules share one clean-coordinate and amplification convention")
    tiny = float(norms[norms > 0].min()) / 10.0
    dx_m, _ = update_displacement(G, "mandatory", g_ref=g_ref)
    dx_b_sat, _ = update_displacement(G, "bounded", g_ref=tiny)        # every nonzero gradient saturates
    exact = bool(torch.equal(dx_m, dx_b_sat))
    huge = float(norms.max()) * 1e6
    dx_b_small, _ = update_displacement(G, "bounded", g_ref=huge)
    shrinks = float(dx_b_small.norm(dim=1).max()) < 1e-5
    # direction is identical in both rules; only magnitude differs
    nz = norms > 0
    cs = torch.nn.functional.cosine_similarity(dx_m[nz], update_displacement(G, "bounded", g_ref=g_ref)[0][nz], dim=1)
    ok &= record("C3_identical_conventions", exact and shrinks and float(cs.min()) > 1 - 1e-12,
                 f"g_ref->0 makes bounded BITWISE equal to mandatory ({exact}); g_ref->inf drives bounded "
                 f"to max |dx| = {float(dx_b_small.norm(dim=1).max()):.2e} A; at the real g_ref the two arms' "
                 f"directions agree to cosine {float(cs.min()):.12f} -- only magnitude differs")

    # ---- C4 ---------------------------------------------------------------------------------------
    print("\nC4  cap respected, zero gradient gives zero movement, movements logged")
    dx_b, st_b = update_displacement(G, "bounded", g_ref=g_ref)
    _, st_m = update_displacement(G, "mandatory", g_ref=g_ref)
    G_zeroed = G.clone(); G_zeroed[probe[0]] = 0.0
    dx_z, st_z = update_displacement(G_zeroed, "bounded", g_ref=g_ref)
    zero_exact = bool((dx_z[probe[0]] == 0).all())
    # ONE tolerance, imported from the rule itself, rather than a second tighter one invented here:
    # the earlier version of this check used 1e-12 while the rule used 1e-9, so it failed on float64
    # normalisation rounding and not on any cap violation.
    capped = st_b["cap_excess"] <= CAP_TOL and st_m["cap_excess"] <= CAP_TOL
    logged = all(k in st_b for k in ("dx_max", "dx_mean", "dx_rms", "n_at_cap", "n_zero_grad", "n_moved"))
    below_cap = int((dx_b.norm(dim=1) < CAP_C - 1e-9).sum())
    ok &= record("C4_cap_and_zero_and_logging", capped and zero_exact and logged,
                 f"bounded max |dx| = {st_b['dx_max']:.17g} A, excess over c = {st_b['cap_excess']:.3g} "
                 f"(tol {CAP_TOL:g}); {st_b['n_at_cap']} at cap, "
                 f"{below_cap} strictly below -- a bound, not a target); mandatory max |dx| = {st_m['dx_max']:.4f} A; "
                 f"a zeroed G_i gives exactly zero displacement ({zero_exact}); movement stats logged ({logged})")

    # ---- C5 ---------------------------------------------------------------------------------------
    print("\nC5  explicit failure statuses")
    got = {}
    for label, fn in (
        ("unknown_arm", lambda: update_displacement(G, "typo", g_ref=g_ref)),
        ("missing_g_ref", lambda: update_displacement(G, "bounded", g_ref=None)),
        ("missing_g_ref_zero", lambda: update_displacement(G, "shuffled", g_ref=0.0)),
        ("nonfinite_gradient", lambda: update_displacement(torch.full_like(G, float("nan")), "bounded", g_ref=g_ref)),
        ("zero_gradient", lambda: update_displacement(torch.zeros_like(G), "bounded", g_ref=g_ref)),
    ):
        try:
            fn()
            got[label] = "NO EXCEPTION"
        except UpdateFailure as e:
            got[label] = e.status
        except Exception as e:                       # anything else is a silent-failure risk
            got[label] = f"WRONG TYPE: {type(e).__name__}"
    try:
        load_experimental("ZZZZ_A", {"pdb_id": "ZZZZ", "label_chain_id": "A"})
        got["missing_structure"] = "NO EXCEPTION"
    except Exception as e:
        got["missing_structure"] = type(e).__name__
    want = {"unknown_arm": "unknown_arm", "missing_g_ref": "missing_g_ref", "missing_g_ref_zero": "missing_g_ref",
            "nonfinite_gradient": "nonfinite_gradient", "zero_gradient": "zero_gradient"}
    stat_ok = all(got[k] == v for k, v in want.items()) and got["missing_structure"] not in ("NO EXCEPTION",)
    ok &= record("C5_explicit_failure_statuses", stat_ok, json.dumps(got))

    # ---- C6 ---------------------------------------------------------------------------------------
    print("\nC6  the runner's element inference matches the trusted loader")
    # The runner reads atom NAMES out of an OpenFold batch and must infer the element itself; the loader
    # gets elements from the structure file. A silent mismatch would assign a wrong van der Waals radius
    # and corrupt every accessibility that atom touches, with no error anywhere. Checked against the
    # loader's own elements on a real structure, atom by atom.
    # Agreement on ONE structure validates that case, not every possible input, so this runs over the
    # whole declared panel. It still does not make the inference general: its scope is standard protein
    # heavy atoms plus SE, it is the runner's CROSS-CHECK rather than its element source (the batch's
    # own `ref_element` atomic numbers are), and names outside that scope are rejected, not guessed.
    panel = [d["entry"] for d in json.load(open(ROOT / "stage6/results/smoke_cost.json"))["panel"]]
    tot_atoms, tot_names, mism, unmapped, seen_elem, per = 0, set(), [], [], set(), []
    for e in panel:
        try:
            q_ = load_experimental(e, meta[e])
        except Exception as err:
            unmapped.append((e, f"load failed: {type(err).__name__}")); continue
        nms = [str(n).strip() for n in np.asarray(q_.st.atom_names)]
        bad = 0
        for j, nm in enumerate(nms):
            try:
                got = ELEMENTS.index(element_of(nm))
            except UpdateFailure:
                unmapped.append((e, nm)); bad += 1; continue
            if got != int(q_.elem[j]):
                mism.append((e, nm, ELEMENTS[got], ELEMENTS[int(q_.elem[j])])); bad += 1
        seen_elem |= {ELEMENTS[int(v)] for v in q_.elem}
        tot_atoms += len(nms); tot_names |= set(nms); per.append(f"{e}:{len(nms)}({bad})")
    has_se = "SE" in seen_elem
    ok &= record("C6_element_inference_matches_loader", not mism and not unmapped,
                 f"{len(panel)} panel proteins, {tot_atoms} atoms, {len(tot_names)} distinct names: "
                 f"{len(mism)} mismatches, {len(unmapped)} unmapped; elements seen {sorted(seen_elem)}"
                 + ("" if has_se else " -- NOTE: no SE in this panel, so the selenomethionine path is "
                                      "NOT covered by this check")
                 + (f"; first mismatches {mism[:5]}" if mism else "")
                 + (f"; unmapped {unmapped[:5]}" if unmapped else ""))

    print(f"\n{'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'}")
    print("No structural outcome was computed, written or examined.")
    (ROOT / "stage6/results").mkdir(parents=True, exist_ok=True)
    json.dump(dict(entry=ENTRY, n_res=int(p.n_res), n_atoms=int(len(x)), n_scored=int(scored.sum()),
                   cap_c=CAP_C, g_ref_for_checks_only=g_ref, L_sum=loss0, arms=list(ARMS),
                   checks=results, all_passed=bool(ok),
                   note="technical checks only; no structural outcome computed"),
              open(ROOT / "stage6/results/bounded_update_checks.json", "w"), indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
