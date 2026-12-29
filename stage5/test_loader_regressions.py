"""Permanent regression cases for the shared loader. Each encodes a defect that reached results.

These are synthetic structures, so they run in seconds and do not depend on any particular PDB entry
staying in the cache. Every case asserts that the loader FAILS EXPLICITLY or handles the case correctly --
never that it silently drops, defaults or truncates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import _build, LoaderError                                        # noqa: E402
from forward_model_v3 import SoftShrakeRupley, ELEMENTS                         # noqa: E402
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
from accessfold.structures.atomic import AtomicStructure                        # noqa: E402

F = []


def check(name, ok, detail=""):
    print(f"{name:<62}{'PASS' if ok else 'FAIL'}" + (f"  {detail}" if detail else ""))
    if not ok:
        F.append(name)


def FakeStructure(residue_names, residue_index, elements, atom_names, coords):
    """A REAL AtomicStructure built from synthetic arrays.

    An earlier version was a hand-rolled stand-in and failed on `n_residues`, a property of the real class.
    A regression suite that tests a different object from the one in use is not testing the loader.
    """
    # dtype "<U4", NOT the default. numpy infers a FIXED width from the initial contents: a list of
    # one-character elements gives "<U1", and a later `elements[i] = "SE"` then silently truncates to "S".
    # That turned the selenium case into a sulfur case and made it test nothing.
    return AtomicStructure(coords=np.array(coords, dtype=float),
                           elements=np.array(elements, dtype="<U4"),
                           atom_names=np.array(atom_names, dtype="<U4"),
                           residue_index=np.array(residue_index, dtype=int),
                           residue_names=np.array(residue_names, dtype="<U4"), chain_id="A")


def chain(n_res, skip=(), element_override=None, name_override=None):
    """A straight chain of n_res residues, 4 backbone atoms each, residues in `skip` unresolved."""
    names, idx, elems, anames, xyz = [], [], [], [], []
    for r in range(n_res):
        names.append("ALA")
        if r in skip:
            continue
        for a, (nm, el) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
            idx.append(r); anames.append(nm); elems.append(el)
            xyz.append([3.8 * r + 0.4 * a, 0.0, 0.0])
    if name_override:
        for r, v in name_override.items():
            names[r] = v
    if element_override:
        for i, v in element_override.items():
            elems[i] = v
    return FakeStructure(names, idx, elems, anames, xyz)


def build(st, mask=None, diag=None):
    if mask is None:
        n = len(st.residue_names)
        has = np.zeros(n, dtype=bool)
        idx = np.asarray(st.residue_index)
        has[idx[(idx >= 0) & (idx < n)]] = True     # guarded: an out-of-range index is the loader's error
        mask = has                                   # to report, not this helper's to crash on
    return _build("TEST", "synthetic", st, mask, diag or {})


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
        return None
    except LoaderError as e:
        return str(e)


def main():
    print("Loader regression cases (each encodes a defect that reached results)\n")

    # R1 unresolved TERMINAL residue -- n_res must come from residue_names, not max(residue_index)+1
    st = chain(10, skip={9})
    err = raises(build, st)
    if err:
        check("R1 unresolved C-terminal residue loads", False, err)
    else:
        p = build(st)
        check("R1 unresolved C-terminal residue: n_res from residue_names", p.n_res == 10,
              f"n_res {p.n_res}, max(residue_index) {int(p.res.max())}")
        check("R1 terminal residue marked unresolved", not p.has_atoms[9] and p.has_atoms[:9].all())
    st = chain(10, skip={0, 1})
    p = build(st)
    check("R1b unresolved N-terminal residues", p.n_res == 10 and not p.has_atoms[:2].any(),
          f"residue_index starts at {int(p.res.min())}, not 0")

    # R2 INTERNAL unresolved residue -- preserves length, so a length check cannot see it
    st = chain(10, skip={4})
    p = build(st)
    check("R2 internal unresolved residue: length preserved", p.n_res == 10)
    check("R2 internal unresolved residue: mask identifies it",
          not p.has_atoms[4] and p.has_atoms[[3, 5]].all(),
          "a length check alone would pass here; only the mask catches it")
    est = SoftShrakeRupley(n_points=32).soft_sr(p.coords, p.elem, p.res, p.n_res)
    check("R2 unresolved residue scores exactly zero area", float(est[4].abs()) < 1e-12,
          "must be excluded by mask, never treated as fully buried")

    # R3 MODIFIED residue -- must fail explicitly, not map to a default
    st = chain(10, name_override={3: "MSE"})
    err = raises(build, st)
    check("R3 modified residue (MSE) fails explicitly", err is not None and "MSE" in err,
          (err or "")[:88])
    st = chain(10, name_override={3: "UNK"})
    err = raises(build, st)
    check("R3b unknown residue (UNK) fails explicitly", err is not None and "UNK" in err)

    # R4 UNSUPPORTED element -- must fail, never disappear
    st = chain(10)
    st.elements[5] = "FE"
    err = raises(build, st)
    check("R4 unsupported element fails explicitly", err is not None and "FE" in err, (err or "")[:88])
    err = raises(build, chain(10), None, {"n_atoms_unsupported_element_dropped": 3})
    check("R4b reader's silent drop is surfaced as an error",
          err is not None and "DROPPED" in err, (err or "")[:88])

    # R5 SELENIUM is supported and labelled, not relabelled
    st = chain(10)
    st.elements[6] = "SE"
    err = raises(build, st)
    if err:
        check("R5 selenium loads", False, err)
    else:
        p = build(st)
        check("R5 selenium is supported", "SE" in ELEMENTS)
        check("R5 selenium residues are labelled", p.semet_residues == [1],
              f"semet_residues {p.semet_residues} -- labelled, not masked and not relabelled as S")
        base = SoftShrakeRupley(n_points=32)
        r_se = float(base.radii(p.elem)[6])
        check("R5 selenium carries its own radius", abs(r_se - 1.90) < 1e-9, f"{r_se:.2f} A (Bondi SE)")

    # R6 residue_index escaping n_res
    st = chain(10)
    st.residue_index[0] = 99
    err = raises(build, st)
    check("R6 residue_index outside n_res fails explicitly", err is not None and "escapes" in err)

    # R7 reader mask disagreeing with which residues carry atoms
    st = chain(10, skip={7})
    bad = np.ones(10, dtype=bool)
    err = raises(build, st, bad)
    check("R7 residue marked complete with no atoms fails explicitly",
          err is not None and "carry no atoms" in err, (err or "")[:88])

    # R8 PARTIALLY resolved residue -- finite reference, corrupted value; must be excluded from scoring
    st = chain(10)
    partial = np.ones(10, dtype=bool); partial[6] = False      # reader: residue 6 is incomplete
    p = build(st, partial)
    check("R8 partially resolved residue kept in has_atoms", bool(p.has_atoms[6]))
    check("R8 partially resolved residue excluded from complete", not bool(p.complete[6]))
    check("R8 partially resolved residue is recorded", p.incomplete_residues == [6],
          "finite reference value, truncated side chain: scored on `complete`, not `has_atoms`")

    print("\n" + ("ALL LOADER REGRESSIONS PASS" if not F else f"FAILED: {', '.join(F)}"))
    return 1 if F else 0


if __name__ == "__main__":
    sys.exit(main())
