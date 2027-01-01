"""Unit tests for geometry_pilot.py. Synthetic structures with known answers."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry_pilot as G

FAILS = []
def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond: FAILS.append(name)

def chain(n, seq_ids=None, ca_step=3.80):
    """Ideal-ish extended backbone: N, CA, C, O per residue, CA spaced along x."""
    seq_ids = seq_ids if seq_ids is not None else list(range(1, n + 1))
    sid, nm, el, xyz = [], [], [], []
    for k, s in enumerate(seq_ids):
        o = k * ca_step
        for name, e, p in (("N", "N", [o - 1.458, 0.0, 0.0]), ("CA", "C", [o, 0.0, 0.0]),
                           ("C", "C", [o + 1.525, 0.0, 0.0]), ("O", "O", [o + 1.525, 1.231, 0.0])):
            sid.append(s); nm.append(name); el.append(e); xyz.append(p)
    return G.Structure(np.array(sid), np.array(nm), np.array(el), np.array(xyz, float),
                       source="npy", resname=np.array(["GLY"] * len(sid)))

# ---- sequence adjacency
bb = G.backbone(chain(4))
check("adjacency: 4 consecutive residues give 3 pairs", G.adjacent_pairs(bb) == [(1,2),(2,3),(3,4)])
bb_gap = G.backbone(chain(4, seq_ids=[1, 2, 7, 8]))
check("adjacency: an unresolved gap is NOT bridged",
      G.adjacent_pairs(bb_gap) == [(1,2),(7,8)], str(G.adjacent_pairs(bb_gap)))
m = G.measure(chain(4, seq_ids=[1, 2, 7, 8]))
check("adjacency: gap counted, not measured across", m["n_sequence_gaps"] == 1)
check("adjacency: peptide bonds only within the two runs",
      len(G.adjacent_pairs(bb_gap)) == 2)

# ---- bond-length thresholds at exactly 4 sigma
ref, sig = G.BOND_REF["N_CA"]
for mult, want in ((3.9, 0), (4.1, 1)):
    st = chain(1)
    i = {n: k for k, n in enumerate(st.name)}
    st.xyz[i["N"]] = st.xyz[i["CA"]] - np.array([ref + mult * sig, 0, 0])
    got = G.measure(st)["counts"]["n_bond_N_CA"]
    check(f"N-CA at {mult} sigma -> {want} outlier", got == want, f"got {got}")

# ---- peptide bond: SS7 (0.10) and 4 sigma (0.056) fire independently
st = chain(2)
idx = [{n: k for k, n in enumerate(st.name) if st.seq_id[k] == s} for s in (1, 2)]
st.xyz[idx[1]["N"]] = st.xyz[idx[0]["C"]] + np.array([G.PEPTIDE_CN + 0.08, 0, 0])
c = G.measure(st)["counts"]
check("peptide 0.08 dev: 4 sigma fires, SS7 (0.10) does not",
      c["n_bond_C_N"] == 1 and c["n_peptide_outliers"] == 0, json.dumps(c))
st.xyz[idx[1]["N"]] = st.xyz[idx[0]["C"]] + np.array([G.PEPTIDE_CN + 0.12, 0, 0])
c = G.measure(st)["counts"]
check("peptide 0.12 dev: both fire", c["n_bond_C_N"] == 1 and c["n_peptide_outliers"] == 1, json.dumps(c))

# ---- chain break and CA continuity
st = chain(2, ca_step=5.0)
c = G.measure(st)["counts"]
check("CA 5.0 A apart: chain break + continuity outlier",
      c["n_chain_breaks"] == 1 and c["n_ca_bond_outliers"] == 1, json.dumps(c))
c = G.measure(chain(3))["counts"]
check("ideal chain: no breaks, no continuity outliers",
      c["n_chain_breaks"] == 0 and c["n_ca_bond_outliers"] == 0, json.dumps(c))

# ---- proximity screen: covalent neighbours excluded, real contacts kept
c = G.measure(chain(3))["counts"]
check("ideal chain: bonded backbone is not flagged as proximity",
      c["n_heavy_proximity"] == 0, json.dumps(c))

st = chain(6)
i0 = [k for k in range(len(st.name)) if st.seq_id[k] == 1 and st.name[k] == "O"][0]
i1 = [k for k in range(len(st.name)) if st.seq_id[k] == 6 and st.name[k] == "O"][0]
st.xyz[i1] = st.xyz[i0] + np.array([0.0, 0.0, 2.00])     # O...O, vdW sum 3.04, overlap 1.04
c = G.measure(st)["counts"]
check("distant O...O at 2.00 A IS flagged (non-bonded, 6 residues apart)",
      c["n_heavy_proximity"] >= 1, json.dumps(c))

# intra-residue non-bonded contact must NOT be blanket-excluded
st = chain(2)
iN = [k for k in range(len(st.name)) if st.seq_id[k] == 1 and st.name[k] == "N"][0]
iO = [k for k in range(len(st.name)) if st.seq_id[k] == 1 and st.name[k] == "O"][0]
st.xyz[iO] = st.xyz[iN] + np.array([0.0, 0.0, 1.95])     # 4 bonds apart in-residue: N-CA-C-O is 3
base = G.measure(chain(2))["counts"]["n_heavy_proximity"]
check("intra-residue pairs are screened, not blanket-excluded (N/O within one residue)",
      G.measure(st)["counts"]["n_heavy_proximity"] >= base, "")

# disulfide excluded only because the bond graph identifies it
def cys_pair(d):
    return G.Structure(np.array([1, 9]), np.array(["SG", "SG"]), np.array(["S", "S"]),
                       np.array([[0, 0, 0], [0, 0, d]], float), source="npy",
                       resname=np.array(["CYS", "CYS"]))

ref = cys_pair(2.03)
ss_set = G.disulfides(ref)
check("disulfide identified once on the reference", ss_set == [(1, 9)], str(ss_set))
check("disulfide at 2.03 A is excluded as covalent",
      G.measure(ref, ss_set)["counts"]["n_heavy_proximity"] == 0)
check("non-disulfide S...S at 2.60 A IS flagged (no disulfide in the fixed set)",
      G.measure(cys_pair(2.60), G.disulfides(cys_pair(2.60)))["counts"]["n_heavy_proximity"] == 1)
check("a guided structure COMPRESSED to 2.03 A does not gain an exclusion the reference lacked",
      G.measure(cys_pair(2.03), G.disulfides(cys_pair(2.60)))["counts"]["n_heavy_proximity"] == 1,
      "fixed set from the reference must travel unchanged to the guided structure")

# ---- near-threshold reporting only when coordinates are rounded
st = chain(1); i = {n: k for k, n in enumerate(st.name)}
ref, sig = G.BOND_REF["N_CA"]
st.xyz[i["N"]] = st.xyz[i["CA"]] - np.array([ref + 4.0 * sig + 1e-4, 0, 0])
check("exact coordinates: no near-threshold band applied", G.measure(st)["near_threshold"] == [])
st_r = G.Structure(st.seq_id, st.name, st.elem, st.xyz, source="mmcif")
check("rounded coordinates: near-threshold case IS reported",
      len(G.measure(st_r)["near_threshold"]) == 1, json.dumps(G.measure(st_r)["near_threshold"]))

# ---- the decision rule
def fake(seed, **counts):
    c = {k: 0 for k in G.GATED}; c.update(counts)
    return dict(seed=seed, counts=c, locations={k: [] for k in G.GATED}, continuous={},
                near_threshold=[], atoms_missing={"N": 0, "CA": 0, "C": 0, "O": 0},
                exact_coordinates=True, n_residues=10, n_sequence_gaps=0)

u = [fake(1, n_ca_clashes=2), fake(2, n_ca_clashes=1), fake(3, n_ca_clashes=0)]
check("rule: guided at the unguided MAX passes",
      G.verdict([fake(1, n_ca_clashes=2)], u, "X")["passed"])
v = G.verdict([fake(1, n_ca_clashes=3)], u, "X")
check("rule: one above the unguided max fails", not v["passed"] and v["failed_metrics"] == ["n_ca_clashes"])
check("rule: failure records the delta", v["per_metric"]["n_ca_clashes"]["delta"] == 1)
check("rule: any one metric fails the pilot",
      not G.verdict([fake(1, n_chain_breaks=1)], [fake(1), fake(2), fake(3)], "X")["passed"])
check("rule: continuous change is reported alongside the verdict",
      "continuous_change" in v)

g = [fake(1)]; g[0]["atoms_missing"] = {"N": 1, "CA": 0, "C": 0, "O": 0}
v2 = G.verdict(g, [fake(1), fake(2), fake(3)], "X")
check("missing atoms: mismatched sets are unresolved and DO NOT pass",
      v2["status"] == "unresolved_atom_mismatch" and not v2["passed"])

# ---- connectivity is FIXED, not inferred from the structure under test
st = chain(6)
i0 = [k for k in range(len(st.name)) if st.seq_id[k] == 1 and st.name[k] == "O"][0]
i1 = [k for k in range(len(st.name)) if st.seq_id[k] == 6 and st.name[k] == "O"][0]
base = G.measure(chain(6))["counts"]["n_heavy_proximity"]
for d, label in ((2.00, "clash"), (1.40, "severe clash"), (1.20, "bond-length overlap")):
    stc = chain(6)
    stc.xyz[i1] = stc.xyz[i0] + np.array([0.0, 0.0, d])
    got = G.measure(stc)["counts"]["n_heavy_proximity"]
    check(f"REGRESSION: compressing a nonbonded pair to {d} A ({label}) stays flagged, "
          f"never reclassified as a bond", got > base, f"got {got} vs base {base}")

stretched = chain(2)
idx2 = [{n: k for k, n in enumerate(stretched.name) if stretched.seq_id[k] == s} for s in (1, 2)]
stretched.xyz[idx2[1]["N"]] = stretched.xyz[idx2[0]["C"]] + np.array([2.50, 0, 0])
m_str = G.measure(stretched)
check("REGRESSION: a grossly stretched peptide bond is STILL assessed as a bond (4 sigma)",
      m_str["counts"]["n_bond_C_N"] == 1, json.dumps(m_str["counts"]))
check("REGRESSION: the same stretched bond also fires the SS7 criterion",
      m_str["counts"]["n_peptide_outliers"] == 1)
check("REGRESSION: stretching a bond does not make it a proximity flag",
      not any("1:C/2:N" in l["where"] or "2:N/1:C" in l["where"]
              for l in m_str["locations"]["n_heavy_proximity"]))

stn = chain(1)
i = {n: k for k, n in enumerate(stn.name)}
stn.xyz[i["O"]] = stn.xyz[i["C"]] + np.array([0.0, 3.00, 0.0])   # C-O stretched to 3.0 A
check("REGRESSION: a stretched intra-residue bond stays in bond-length assessment",
      G.measure(stn)["counts"]["n_bond_C_O"] == 1, json.dumps(G.measure(stn)["counts"]))

try:
    bad = G.Structure(np.array([1]), np.array(["CA"]), np.array(["C"]),
                      np.zeros((1, 3)), source="npy", resname=np.array(["XYZ"]))
    G.measure(bad); ok = False
except G.GeometryFailure as e:
    ok = e.status == "unknown_residue"
check("untemplated residue halts loudly rather than guessing connectivity", ok)

print()
print(f"{len(FAILS)} failed" if FAILS else "all tests passed")
sys.exit(1 if FAILS else 0)
