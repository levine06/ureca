"""One shared loader for every Stage 5 forward-model script. Fails explicitly; never drops silently.

Why this exists. Three separate data-handling defects reached results before being caught, all of the same
family -- per-atom and per-residue arrays conflated, or atoms quietly disappearing:

  * `zip(residue_index, residue_names)` truncated to the shorter array, defaulting 87 of 101 residues to
    ALA and inflating every relative value by ~1.4x;
  * `n_res` taken as `max(residue_index) + 1`, which undercounts whenever a TERMINAL residue is unresolved;
  * `ELEMENTS.index(e)` raising on selenomethionine, whose tempting "fix" is a filter that removes a real
    occluder and overestimates exposure.

ARRAY CONTRACT, stated once and asserted on every load:
  per ATOM     coords (n_atom, 3), elements, atom_names, residue_index   -- residue_index is a 0-based
               index INTO the per-residue arrays, and need not start at 0 or reach n_res - 1
  per RESIDUE  residue_names (n_res,), has_atoms (n_res,), complete (n_res,), target (n_res,)
  n_res        == len(residue_names). NOT max(residue_index) + 1.

Correspondence is checked by RESIDUE ID, not by array position or length alone: a length check cannot see
an off-by-one that happens to preserve length, and an internal unresolved residue preserves length while
shifting nothing. TWO MASKS, deliberately kept apart, because conflating them hid a real problem:
  has_atoms  the residue carries >= 1 atom. The model produces a value here and the reference scorer
             returns a finite one.
  complete   the mmCIF reader's own mask: EVERY expected atom of the residue is present.
`complete` is a strict subset of `has_atoms`. A residue in the difference is PARTIALLY resolved -- 1PTF_A
residue 82 and 8PAZ_A residue 45 are both LYS with N, CA, C, O, CB present and CG/CD/CE/NZ missing. The
reference scorer still returns a finite number for such a residue, but that number describes a truncated
side chain: it overstates the exposure of the stub and understates the occlusion the absent atoms would
have given its NEIGHBOURS. Scoring is therefore done on `complete`, while `has_atoms` records what the
model could see. An earlier version asserted the two masks were equal and failed on exactly these cases.

CHEMISTRY. accessfold's reader silently drops atoms of unsupported elements and reports the count in its
diagnostics. That counter is checked here and any nonzero value is an error, not a warning. The radii table
mirrors `accessfold.accessibility.radii.RADII_TABLES["bondi"]`, so the forward model and the reference
scorer agree on chemistry by construction rather than by coincidence.

SELENOMETHIONINE is NOT relabelled. A deposited SeMet chain carries SE (Bondi 1.90); its OpenFold3
prediction carries S (1.80) at the same position. Both are scored with the reference scorer's own
chemistry, and the mismatch is LABELLED on the record (`semet_residues`) rather than removed. Masking the
modified residue's own target would not remove selenium's effect on its NEIGHBOURS' exposure, so masking is
not a fix. The policy for final evaluation -- chemically matched references, exclusion, or separate
reporting -- is a decision for the evaluation, not for a loader.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))

from accessfold import compute_accessibility                                   # noqa: E402
from accessfold.structures.mmcif import load_chain_from_mmcif                  # noqa: E402
from accessfold.structures.predicted import load_predicted_chain               # noqa: E402
from accessfold.accessibility.radii import RADII_TABLES                        # noqa: E402

sys.path.insert(0, str(ROOT / "stage5"))
from forward_model_v3 import ELEMENTS, VDW, AA                                 # noqa: E402

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLU": "E", "GLN": "Q", "GLY": "G",
         "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
         "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
CIF_CACHE = Path("/home/mlee116/accessibility-run/accessfold/cif_cache")


class LoaderError(ValueError):
    """Raised instead of dropping data. Every failure here is explicit and names the structure."""


@dataclass
class Panel:
    entry: str
    kind: str                      # experimental | predicted | perturbed
    st: object
    coords: torch.Tensor           # (n_atom, 3) float64
    elem: torch.Tensor             # (n_atom,) long, index into ELEMENTS
    res: torch.Tensor              # (n_atom,) long, index into the per-residue arrays
    aa: torch.Tensor               # (n_res,) long, index into AA
    n_res: int
    has_atoms: np.ndarray          # (n_res,) bool -- residue carries >= 1 atom
    complete: np.ndarray           # (n_res,) bool -- every expected atom present; subset of has_atoms
    own: np.ndarray                # (n_res,) reference relative SASA of THIS structure
    semet_residues: list = field(default_factory=list)
    incomplete_residues: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def ca_rows(self):
        """Index of each residue's CA atom in the flat atom array; -1 where the residue has none."""
        idx = np.full(self.n_res, -1, dtype=int)
        for i, (nm, r) in enumerate(zip(np.asarray(self.st.atom_names), np.asarray(self.st.residue_index))):
            if str(nm).strip() == "CA":
                idx[int(r)] = i
        return idx


def _check_radii_table():
    b = RADII_TABLES["bondi"]
    bad = [e for e in ELEMENTS if e not in b or abs(VDW[e] - b[e]) > 1e-12]
    if bad:
        raise LoaderError(f"radii disagree with accessfold's bondi table for {bad}; the forward model and "
                          f"the reference scorer must share chemistry")


def _build(entry, kind, st, mask, diag):
    names = np.asarray(st.residue_names)
    n_res = len(names)
    res_np = np.asarray(st.residue_index)
    elems = [str(e) for e in np.asarray(st.elements)]

    dropped = int(diag.get("n_atoms_unsupported_element_dropped", 0) or 0)
    if dropped:
        raise LoaderError(f"{entry}/{kind}: the mmCIF reader DROPPED {dropped} atom(s) of unsupported "
                          f"element. Those atoms still occlude; losing them overestimates exposure.")

    unknown = sorted({e for e in elems if e not in ELEMENTS})
    if unknown:
        raise LoaderError(f"{entry}/{kind}: element(s) {unknown} are not in the model's table. Add a radius "
                          f"matching accessfold's bondi table -- do NOT filter them out, and do NOT relabel "
                          f"them as a neighbouring element.")

    if res_np.size == 0:
        raise LoaderError(f"{entry}/{kind}: no atoms")
    if int(res_np.max()) >= n_res or int(res_np.min()) < 0:
        raise LoaderError(f"{entry}/{kind}: residue_index range [{res_np.min()}, {res_np.max()}] escapes "
                          f"n_res {n_res}")

    bad_names = sorted({str(nm) for nm in names if str(nm) not in THREE})
    if bad_names:
        raise LoaderError(f"{entry}/{kind}: residue name(s) {bad_names} are not standard. A modified "
                          f"residue must be given an explicit policy, not mapped to a default.")

    has_atoms = np.zeros(n_res, dtype=bool)
    has_atoms[np.unique(res_np)] = True
    complete = has_atoms.copy() if mask is None else np.asarray(mask, dtype=bool).copy()
    # `complete` must be a SUBSET of `has_atoms`: a residue cannot be fully resolved with no atoms.
    if np.any(complete & ~has_atoms):
        off = np.where(complete & ~has_atoms)[0]
        raise LoaderError(f"{entry}/{kind}: residue(s) {off.tolist()[:5]} marked complete by the reader but "
                          f"carry no atoms")
    incomplete = np.where(has_atoms & ~complete)[0].tolist()

    own = np.asarray(compute_accessibility(st, method="relative_sasa",
                                           probe_radius=1.4).values("relative"), dtype=float)
    if len(own) != n_res:
        raise LoaderError(f"{entry}/{kind}: reference scorer returned {len(own)} residues, expected {n_res}")
    # Correspondence, not just shape: the scorer must be finite exactly where a residue has atoms.
    finite = np.isfinite(own)
    if not np.array_equal(finite, has_atoms):
        off = np.where(finite != has_atoms)[0]
        raise LoaderError(f"{entry}/{kind}: reference values finite at {int(finite.sum())} residues but "
                          f"{int(has_atoms.sum())} carry atoms; first disagreement at residue {off[0]}")

    semet = sorted({int(r) for r, e in zip(res_np, elems) if e == "SE"})
    return Panel(entry=entry, kind=kind, st=st, incomplete_residues=incomplete,
                 coords=torch.tensor(np.asarray(st.coords), dtype=torch.float64),
                 elem=torch.tensor([ELEMENTS.index(e) for e in elems], dtype=torch.long),
                 res=torch.tensor(res_np, dtype=torch.long),
                 aa=torch.tensor([AA.index(THREE[str(nm)]) for nm in names], dtype=torch.long),
                 n_res=n_res, has_atoms=has_atoms, complete=complete, own=own, semet_residues=semet,
                 diagnostics=dict(diag))


def load_experimental(entry, row):
    _check_radii_table()
    src = next((p for p in (CIF_CACHE / f"{row['pdb_id']}.cif.gz", CIF_CACHE / f"{row['pdb_id']}.cif")
                if p.exists()), None)
    if src is None:
        raise LoaderError(f"{entry}: no cached mmCIF")
    st, mask, diag = load_chain_from_mmcif(str(src), row["label_chain_id"], row["sequence"])
    return _build(entry, "experimental", st, mask, diag)


def load_model(entry, kind, cif, sequence):
    _check_radii_table()
    out = load_predicted_chain(cif, "A", sequence)
    st, mask, diag = (out + (None, None))[:3] if not isinstance(out, tuple) or len(out) < 3 else out
    return _build(entry, kind, st, mask, diag if isinstance(diag, dict) else {})


def align(a: Panel, b: Panel):
    """Residue-ID correspondence between two Panels of the same entry. Returns the shared resolved mask.

    Checked by residue NAME at each index, not by length: two structures of the same chain can agree in
    length and still be shifted, and an internal unresolved residue preserves length while changing which
    positions carry atoms.
    """
    if a.n_res != b.n_res:
        raise LoaderError(f"{a.entry}: {a.kind} has {a.n_res} residues, {b.kind} has {b.n_res}")
    na = np.asarray(a.st.residue_names).astype(str)
    nb = np.asarray(b.st.residue_names).astype(str)
    if not np.array_equal(na, nb):
        off = np.where(na != nb)[0]
        raise LoaderError(f"{a.entry}: residue names differ between {a.kind} and {b.kind} at "
                          f"{len(off)} position(s), first at {off[0]} ({na[off[0]]} vs {nb[off[0]]})")
    # Scored on `complete`: a partially resolved residue has a finite but corrupted reference value.
    return a.complete & b.complete & np.isfinite(a.own) & np.isfinite(b.own)
