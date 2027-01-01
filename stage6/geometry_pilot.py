"""Geometry scorer for the development geometry pilot (GEOMETRY_PILOT_PREREG.md).

Measures backbone geometry and a RESTRICTED HEAVY-ATOM PROXIMITY SCREEN on one structure, and
compares a guided structure against its matched unguided controls under the declared rule.

This is NOT clash validation. No MolProbity/Phenix/reduce is available in this environment, there are
no hydrogens and no monomer library. See SS2 of the pre-registration.
"""
from __future__ import annotations
import sys, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

# Engh & Huber backbone references: (mean, sigma). Outlier at 4 sigma.
BOND_REF = {"N_CA": (1.459, 0.020), "CA_C": (1.525, 0.021), "C_O": (1.231, 0.020), "C_N": (1.329, 0.014)}
ANGLE_REF = {"N_CA_C": (111.0, 2.7), "CA_C_N": (117.2, 2.2), "C_N_CA": (121.7, 2.5), "CA_C_O": (120.8, 1.7)}
NSIGMA = 4.0

CA_BOND, CA_BOND_TOL = 3.80, 0.10          # chain continuity, its own convention
CHAIN_BREAK = 4.50                          # its own convention
CLASH_CA, CLASH_CA_SEP = 4.00, 3            # historical convention, guide_diffusion.py:109
PEPTIDE_CN, PEPTIDE_TOL = 1.329, 0.10       # SS7 safeguard, guide_diffusion.py:115

VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "P": 1.80}
VDW_DEFAULT = 1.70
OVERLAP_TOL = 0.40                          # flagged when d < r_i + r_j - OVERLAP_TOL
BOND_CUT, BOND_CUT_SS = 1.90, 2.30          # distance-derived covalent bond graph
BOND_EXCLUDE_DEPTH = 3                      # pairs within this many bonds are geometrically constrained

NEAR_DIST, NEAR_ANG = 2e-3, 0.1             # near-threshold band when reading rounded mmCIF

GATED = ("n_peptide_outliers", "n_bond_N_CA", "n_bond_CA_C", "n_bond_C_O", "n_bond_C_N",
         "n_angle_N_CA_C", "n_angle_CA_C_N", "n_angle_C_N_CA", "n_angle_CA_C_O",
         "n_ca_bond_outliers", "n_chain_breaks", "n_ca_clashes", "n_heavy_proximity")


class GeometryFailure(RuntimeError):
    def __init__(self, status, msg):
        super().__init__(f"{msg} (status: {status})")
        self.status = status


@dataclass
class Structure:
    seq_id: np.ndarray      # (n_atom,) label_seq_id
    name: np.ndarray        # (n_atom,) atom name
    elem: np.ndarray        # (n_atom,) element symbol, upper case
    xyz: np.ndarray         # (n_atom, 3) float64
    resname: np.ndarray = None   # (n_atom,) residue name, for TEMPLATE connectivity
    source: str = "mmcif"   # "npy" when read at full precision

    @property
    def exact(self):
        return self.source == "npy"


def load_cif(path):
    import gemmi
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    seq, nm, el, xyz, rn = [], [], [], [], []
    for model in st:
        for chain in model:
            for res in chain:
                sid = res.label_seq if res.label_seq is not None else res.seqid.num
                for at in res:
                    seq.append(int(sid)); nm.append(at.name.strip().upper())
                    el.append(at.element.name.strip().upper())
                    rn.append(res.name.strip().upper())
                    xyz.append([at.pos.x, at.pos.y, at.pos.z])
        break
    if not seq:
        raise GeometryFailure("empty_structure", f"no atoms in {path}")
    return Structure(np.array(seq), np.array(nm), np.array(el), np.array(xyz, dtype=np.float64),
                     resname=np.array(rn))


def load_exact(npy_path, cif_path):
    """Full-precision coordinates where the runner wrote them; mmCIF otherwise."""
    st = load_cif(cif_path)
    p = Path(npy_path)
    if not p.exists():
        return st
    xyz = np.load(p).astype(np.float64)
    if xyz.shape != st.xyz.shape:
        raise GeometryFailure("exact_shape_mismatch",
                              f"{p} has {xyz.shape}, mmCIF has {st.xyz.shape}")
    return Structure(st.seq_id, st.name, st.elem, xyz, source="npy", resname=st.resname)


# ---------------------------------------------------------------- backbone

def backbone(st):
    """seq_id -> {atom name: row index}, backbone atoms only."""
    out = {}
    for i, (s, n) in enumerate(zip(st.seq_id, st.name)):
        if n in ("N", "CA", "C", "O"):
            out.setdefault(int(s), {})[str(n)] = i
    return out


def adjacent_pairs(bb):
    """Sequence-adjacent pairs by label_seq_id, NEVER by array position.

    Two residues are adjacent only when both are present and their seq ids differ by exactly 1.
    Nothing is computed across an unresolved gap.
    """
    ids = sorted(bb)
    return [(a, b) for a, b in zip(ids, ids[1:]) if b - a == 1]


def _dist(x, i, j):
    return float(np.linalg.norm(x[i] - x[j]))


def _angle(x, i, j, k):
    u, v = x[i] - x[j], x[k] - x[j]
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))


# ------------------------------------------------- FIXED covalent connectivity

# Heavy-atom intra-residue bonds, by residue template. Connectivity must NOT be inferred from the
# coordinates under test: a severe clash would be reclassified as a new bond and excluded from the
# screen, and a stretched genuine bond would drop out of bond-length assessment -- making the
# exclusions depend on the very damage the pilot exists to detect.
BACKBONE_BONDS = (("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "OXT"))
SIDECHAIN_BONDS = {
    "ALA": (("CA", "CB"),),
    "ARG": (("CA","CB"),("CB","CG"),("CG","CD"),("CD","NE"),("NE","CZ"),("CZ","NH1"),("CZ","NH2")),
    "ASN": (("CA","CB"),("CB","CG"),("CG","OD1"),("CG","ND2")),
    "ASP": (("CA","CB"),("CB","CG"),("CG","OD1"),("CG","OD2")),
    "CYS": (("CA","CB"),("CB","SG")),
    "GLN": (("CA","CB"),("CB","CG"),("CG","CD"),("CD","OE1"),("CD","NE2")),
    "GLU": (("CA","CB"),("CB","CG"),("CG","CD"),("CD","OE1"),("CD","OE2")),
    "GLY": (),
    "HIS": (("CA","CB"),("CB","CG"),("CG","ND1"),("ND1","CE1"),("CE1","NE2"),("NE2","CD2"),("CD2","CG")),
    "ILE": (("CA","CB"),("CB","CG1"),("CB","CG2"),("CG1","CD1")),
    "LEU": (("CA","CB"),("CB","CG"),("CG","CD1"),("CG","CD2")),
    "LYS": (("CA","CB"),("CB","CG"),("CG","CD"),("CD","CE"),("CE","NZ")),
    "MET": (("CA","CB"),("CB","CG"),("CG","SD"),("SD","CE")),
    "MSE": (("CA","CB"),("CB","CG"),("CG","SE"),("SE","CE")),
    "PHE": (("CA","CB"),("CB","CG"),("CG","CD1"),("CD1","CE1"),("CE1","CZ"),("CZ","CE2"),
            ("CE2","CD2"),("CD2","CG")),
    "PRO": (("CA","CB"),("CB","CG"),("CG","CD"),("CD","N")),
    "SER": (("CA","CB"),("CB","OG")),
    "THR": (("CA","CB"),("CB","OG1"),("CB","CG2")),
    "TRP": (("CA","CB"),("CB","CG"),("CG","CD1"),("CD1","NE1"),("NE1","CE2"),("CE2","CD2"),
            ("CD2","CG"),("CE2","CZ2"),("CZ2","CH2"),("CH2","CZ3"),("CZ3","CE3"),("CE3","CD2")),
    "TYR": (("CA","CB"),("CB","CG"),("CG","CD1"),("CD1","CE1"),("CE1","CZ"),("CZ","CE2"),
            ("CE2","CD2"),("CD2","CG"),("CZ","OH")),
    "VAL": (("CA","CB"),("CB","CG1"),("CB","CG2")),
}
SS_MAX = 2.50   # disulfide identification distance, applied ONCE to the reference structure only


def disulfides(st):
    """Identify CYS SG-SG pairs ONCE, on the REFERENCE (unguided) structure.

    Documented policy: the resulting pair set is passed unchanged to every matched guided structure,
    so the exclusion never moves with the guided coordinates. mmCIF written here carries no
    `struct_conn` records (checked), so geometry on the reference is the available source; where
    explicit connectivity exists it should be preferred.
    """
    idx = [i for i in range(len(st.name))
           if st.name[i] == "SG" and str(st.resname[i]) in ("CYS", "CYX")]
    out = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if int(st.seq_id[i]) != int(st.seq_id[j]) and _dist(st.xyz, i, j) < SS_MAX:
                out.append(tuple(sorted((int(st.seq_id[i]), int(st.seq_id[j])))))
    return sorted(set(out))


def template_bonds(st, ss_pairs=()):
    """Covalent connectivity from residue templates, the peptide bond, and a FIXED disulfide set.

    Never reads an interatomic distance of the structure being scored.
    """
    n = len(st.name)
    by_res = {}
    for i in range(n):
        by_res.setdefault(int(st.seq_id[i]), {})[str(st.name[i])] = i
    names = {int(st.seq_id[i]): str(st.resname[i]) for i in range(n)} if st.resname is not None else {}

    unknown = sorted({v for v in names.values() if v not in SIDECHAIN_BONDS})
    if unknown:
        raise GeometryFailure("unknown_residue",
                              f"no bond template for {unknown}; connectivity cannot be fixed")

    adj = np.zeros((n, n), dtype=bool)
    def link(i, j):
        adj[i, j] = adj[j, i] = True

    for sid, atoms in by_res.items():
        for p, q in BACKBONE_BONDS + SIDECHAIN_BONDS.get(names.get(sid, ""), ()):
            if p in atoms and q in atoms:
                link(atoms[p], atoms[q])

    ids = sorted(by_res)
    for a, b in zip(ids, ids[1:]):                      # peptide bond, sequence-adjacent only
        if b - a == 1 and "C" in by_res[a] and "N" in by_res[b]:
            link(by_res[a]["C"], by_res[b]["N"])

    for a, b in ss_pairs:                                # fixed disulfide set
        if a in by_res and b in by_res and "SG" in by_res[a] and "SG" in by_res[b]:
            link(by_res[a]["SG"], by_res[b]["SG"])
    return adj


def within_n_bonds(adj, n):
    """Boolean matrix: pairs connected by a path of at most n covalent bonds."""
    reach = adj.copy()
    frontier = adj.copy()
    for _ in range(n - 1):
        frontier = (frontier @ adj) > 0
        reach |= frontier
    np.fill_diagonal(reach, True)
    return reach


# ------------------------------------------------------------------ metrics

def measure(st, ss_pairs=()):
    """All declared quantities for one structure. Counts are integers; locations are recorded."""
    x, bb = st.xyz, backbone(st)
    res = {k: 0 for k in GATED}
    loc = {k: [] for k in GATED}
    cont, near = {}, []

    def flag(key, val, ref, tol, where, angular=False):
        dev = abs(val - ref)
        band = NEAR_ANG if angular else NEAR_DIST
        if not st.exact and abs(dev - tol) <= band:
            near.append(dict(metric=key, where=where, value=val, deviation=dev,
                             threshold=tol, side="outlier" if dev > tol else "inside"))
        if dev > tol:
            res[key] += 1
            loc[key].append(dict(where=where, value=val, deviation=dev))
        return dev

    # intra-residue bonds and angles
    devs = {k: [] for k in ("N_CA", "CA_C", "C_O", "C_N")}
    adevs = {k: [] for k in ANGLE_REF}
    for sid, a in bb.items():
        for key, (p, q) in (("N_CA", ("N", "CA")), ("CA_C", ("CA", "C")), ("C_O", ("C", "O"))):
            if p in a and q in a:
                m, s = BOND_REF[key]
                devs[key].append(flag(f"n_bond_{key}", _dist(x, a[p], a[q]), m, NSIGMA * s, f"{sid}:{p}-{q}"))
        if all(k in a for k in ("N", "CA", "C")):
            m, s = ANGLE_REF["N_CA_C"]
            adevs["N_CA_C"].append(flag("n_angle_N_CA_C", _angle(x, a["N"], a["CA"], a["C"]), m,
                                        NSIGMA * s, f"{sid}:N-CA-C", angular=True))
        if all(k in a for k in ("CA", "C", "O")):
            m, s = ANGLE_REF["CA_C_O"]
            adevs["CA_C_O"].append(flag("n_angle_CA_C_O", _angle(x, a["CA"], a["C"], a["O"]), m,
                                        NSIGMA * s, f"{sid}:CA-C-O", angular=True))

    # inter-residue: peptide bond, inter-residue angles, CA continuity
    ca_adj, n_gap = [], 0
    ids = sorted(bb)
    n_gap = sum(1 for a, b in zip(ids, ids[1:]) if b - a != 1)
    for a_id, b_id in adjacent_pairs(bb):
        A, B = bb[a_id], bb[b_id]
        if "C" in A and "N" in B:
            d = _dist(x, A["C"], B["N"])
            m, s = BOND_REF["C_N"]
            devs["C_N"].append(flag("n_bond_C_N", d, m, NSIGMA * s, f"{a_id}-{b_id}:C-N"))
            flag("n_peptide_outliers", d, PEPTIDE_CN, PEPTIDE_TOL, f"{a_id}-{b_id}:C-N")   # SS7, verbatim
        if "CA" in A and "C" in A and "N" in B:
            m, s = ANGLE_REF["CA_C_N"]
            adevs["CA_C_N"].append(flag("n_angle_CA_C_N", _angle(x, A["CA"], A["C"], B["N"]), m,
                                        NSIGMA * s, f"{a_id}-{b_id}:CA-C-N", angular=True))
        if "C" in A and "N" in B and "CA" in B:
            m, s = ANGLE_REF["C_N_CA"]
            adevs["C_N_CA"].append(flag("n_angle_C_N_CA", _angle(x, A["C"], B["N"], B["CA"]), m,
                                        NSIGMA * s, f"{a_id}-{b_id}:C-N-CA", angular=True))
        if "CA" in A and "CA" in B:
            d = _dist(x, A["CA"], B["CA"])
            ca_adj.append(d)
            flag("n_ca_bond_outliers", d, CA_BOND, CA_BOND_TOL, f"{a_id}-{b_id}:CA-CA")
            if d > CHAIN_BREAK:
                res["n_chain_breaks"] += 1
                loc["n_chain_breaks"].append(dict(where=f"{a_id}-{b_id}", value=d))

    # CA clashes, historical convention
    ca_idx = np.array([bb[s]["CA"] for s in ids if "CA" in bb[s]])
    ca_sid = np.array([s for s in ids if "CA" in bb[s]])
    if ca_idx.size:
        d = np.linalg.norm(x[ca_idx][:, None] - x[ca_idx][None, :], axis=-1)
        sep = np.abs(ca_sid[:, None] - ca_sid[None, :])
        hit = np.triu((d < CLASH_CA) & (sep >= CLASH_CA_SEP), 1)
        res["n_ca_clashes"] = int(hit.sum())
        for i, j in zip(*np.where(hit)):
            loc["n_ca_clashes"].append(dict(where=f"{ca_sid[i]}/{ca_sid[j]}", value=float(d[i, j])))

    # restricted heavy-atom proximity screen
    full_adj = template_bonds(st, ss_pairs)                  # fixed, never from these coordinates
    heavy = st.elem != "H"
    hx, hel, hsid, hnm = x[heavy], st.elem[heavy], st.seq_id[heavy], st.name[heavy]
    r = np.array([VDW.get(e, VDW_DEFAULT) for e in hel])
    d = np.linalg.norm(hx[:, None] - hx[None, :], axis=-1)
    bonded = within_n_bonds(full_adj[np.ix_(heavy, heavy)], BOND_EXCLUDE_DEPTH)
    overlap = (r[:, None] + r[None, :] - OVERLAP_TOL) - d
    hit = np.triu((overlap > 0) & ~bonded, 1)
    res["n_heavy_proximity"] = int(hit.sum())
    for i, j in zip(*np.where(hit)):
        loc["n_heavy_proximity"].append(dict(where=f"{hsid[i]}:{hnm[i]}/{hsid[j]}:{hnm[j]}",
                                             value=float(d[i, j]), overlap=float(overlap[i, j])))

    for k, v in devs.items():
        if v: cont[f"bond_{k}_mean_dev"], cont[f"bond_{k}_max_dev"] = float(np.mean(v)), float(np.max(v))
    for k, v in adevs.items():
        if v: cont[f"angle_{k}_mean_dev"], cont[f"angle_{k}_max_dev"] = float(np.mean(v)), float(np.max(v))
    if ca_adj:
        cont["ca_adjacent_mean"] = float(np.mean(ca_adj))
        cont["ca_adjacent_max_dev"] = float(np.max(np.abs(np.array(ca_adj) - CA_BOND)))

    return dict(counts=res, locations=loc, continuous=cont, near_threshold=near,
                n_residues=len(bb), n_sequence_gaps=n_gap, exact_coordinates=st.exact,
                disulfides_applied=[list(p) for p in ss_pairs],
                atoms_missing={k: int(v) for k, v in _missing(bb).items()})


def _missing(bb):
    out = {}
    for n in ("N", "CA", "C", "O"):
        out[n] = sum(1 for a in bb.values() if n not in a)
    return out


# ------------------------------------------------------------- the decision

def verdict(guided, unguided, protein):
    """Paired rule: guided must not exceed the MAXIMUM over unguided seeds, per metric.

    `guided` is a list of per-seed measurements; `unguided` likewise. Never averaged across proteins.
    """
    if not guided or not unguided:
        raise GeometryFailure("missing_arm", f"{protein}: guided={len(guided)} unguided={len(unguided)}")

    gm = {g["seed"]: g["atoms_missing"] for g in guided}
    um = {u["seed"]: u["atoms_missing"] for u in unguided}
    for s in sorted(set(gm) & set(um)):
        if gm[s] != um[s]:
            return dict(protein=protein, status="unresolved_atom_mismatch", passed=False,
                        detail=f"seed {s}: guided {gm[s]} vs unguided {um[s]}")

    fails, table = [], {}
    for m in GATED:
        u_max = max(u["counts"][m] for u in unguided)
        g_vals = {g["seed"]: g["counts"][m] for g in guided}
        worst = max(g_vals.values())
        row = dict(unguided_max=u_max, guided_by_seed=g_vals, guided_max=worst, delta=worst - u_max)
        if worst > u_max:
            offenders = [g for g in guided if g["counts"][m] > u_max]
            sites = [l for g in offenders for l in g["locations"][m]]
            row["failed"] = True
            row["n_sites"] = len(sites)
            row["single_residue"] = len({s["where"] for s in sites}) == 1
            row["sites"] = sites
            fails.append(m)
        table[m] = row

    cont = {}
    for k in sorted({k for g in guided for k in g["continuous"]}):
        gv = [g["continuous"][k] for g in guided if k in g["continuous"]]
        uv = [u["continuous"][k] for u in unguided if k in u["continuous"]]
        if gv and uv:
            cont[k] = dict(guided_mean=float(np.mean(gv)), unguided_mean=float(np.mean(uv)),
                           delta=float(np.mean(gv) - np.mean(uv)))

    near = [n for g in guided for n in g["near_threshold"]]
    return dict(protein=protein, status="ok", passed=not fails, failed_metrics=fails,
                per_metric=table, continuous_change=cont, near_threshold=near,
                exact_coordinates=all(g["exact_coordinates"] for g in guided + unguided))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif", required=True)
    ap.add_argument("--npy", default="")
    a = ap.parse_args()
    st = load_exact(a.npy, a.cif) if a.npy else load_cif(a.cif)
    m = measure(st)
    print(json.dumps(dict(counts=m["counts"], continuous=m["continuous"],
                          n_residues=m["n_residues"], n_sequence_gaps=m["n_sequence_gaps"],
                          exact=m["exact_coordinates"]), indent=2))
