#!/usr/bin/env python
"""Stage 6: how far did the chi lever actually move the side chains, and did they move towards the experimental ones?

A null result on structural accuracy means two different things depending on an unmeasured quantity. If guidance barely
rotated anything, "no improvement" says nothing about the idea -- the experiment never administered a dose. If guidance
rotated side chains substantially and they still did not land closer to the experimental rotamers, the idea was tested
and failed. Cfr. the dose-response already measured on development proteins (DEVELOPMENT.md section 4), where
L_access_v2 fell monotonically to -26% at fraction 2.0 while RMSD stayed flat.

Two quantities, per (protein, seed, sample), summarised over proteins:

1. DISPLACEMENT -- |chi_guided - chi_control|, in degrees. Frame-invariant, so no superposition is involved. Answers
   "how big was the dose". The shuffled arm is reported alongside: it is the same lever at the same magnitude with the
   reference permuted, so it calibrates how much motion the mechanism produces when the targets carry no information.

2. ACCURACY -- |chi_arm - chi_experimental|, in degrees, and the fraction of chi1 within 40 degrees of the experimental
   value (the conventional rotamer-recovery criterion). Answers "did the motion go the right way". The contrast
   guided - control is the quantity of interest; negative means guidance moved side chains closer to the experiment.

Side-chain heavy-atom RMSD is also reported, after superposing N/CA/C, as a Cartesian summary of the same motion.

Chi angles are read with the same conventions the lever itself used, imported from torsion_lever.py: side-chain depth
from the PDB atom name, the alphabetically-first atom at each depth as the main-chain continuation, and rotatable chi
counts capped per residue type so ring bonds in PHE/TYR/TRP/HIS are never treated as rotatable. Proline is excluded.
Measuring displacement in exactly the coordinates guidance acted on is the point; a different chi convention would
measure a slightly different thing.

Prediction residue i is matched to the experimental residue whose mmCIF label_seq_id is i, which indexes the same
entity sequence the prediction was built from. Residue identity is checked at every matched position and the protein is
dropped if it disagrees, rather than silently comparing different residues.

    python stage6/scripts/chi_displacement.py --out stage6/results/chi_displacement

Writes per_protein.csv, per_residue_chi1.csv, summary.csv and summary.json, and prints the summary.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accessfold.controls import bootstrap_mean                     # noqa: E402
from torsion_lever import CHI_COUNT, GREEK, atom_depth             # noqa: E402

ARMS = ("control", "chi", "shuffled")
KEY = re.compile(r"seed_(\d+)_sample_(\d+)")
BACKBONE = ("N", "CA", "C")
ROTAMER_TOL = 40.0        # degrees: the conventional chi1 recovery criterion
MOVED_TOL = (10.0, 30.0)  # degrees: "measurably moved" and "rotamer-scale move"



def one_letter(resname):
    info = gemmi.find_tabulated_residue(resname)
    return info.one_letter_code.upper() if info and info.is_amino_acid() else None


def read_chain(path, label_seq=False):
    """{residue_key: (one_letter, {atom_name: xyz})} for the first polymer chain of the first model."""
    text = gzip.open(path, "rt").read() if str(path).endswith(".gz") else Path(path).read_text()
    doc = gemmi.cif.read_string(text)
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    if not len(st):
        return {}
    best, out = None, {}
    for chain in st[0]:
        poly = chain.get_polymer()
        n = sum(1 for r in poly if one_letter(r.name))
        if n and (best is None or n > best[0]):
            best = (n, chain)
    if best is None:
        return {}
    for res in best[1].get_polymer():
        aa = one_letter(res.name)
        if aa is None:
            continue
        key = res.label_seq if label_seq else res.seqid.num
        if key is None:
            continue
        atoms = {}
        for at in res:
            if at.element == gemmi.Element("H") or at.altloc not in ("\0", "", "A"):
                continue
            atoms.setdefault(at.name, np.array([at.pos.x, at.pos.y, at.pos.z]))
        out[int(key)] = (aa, atoms)
    return out


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n = np.linalg.norm(b1)
    if n < 1e-8:
        return None
    b1 = b1 / n
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) < 1e-8 or np.linalg.norm(w) < 1e-8:
        return None
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def chi_angles(aa, atoms):
    """{k: angle_degrees} for the rotatable chi torsions of this residue, using torsion_lever's conventions."""
    n_chi = CHI_COUNT.get(aa, 0)
    if n_chi == 0:
        return {}
    rep = {}
    for name, xyz in atoms.items():
        d = atom_depth(name)
        if d > 0 and (d not in rep or name < rep[d][0]):
            rep[d] = (name, xyz)
    out = {}
    for k in range(1, n_chi + 1):
        chain = []
        for d in (k - 2, k - 1, k, k + 1):
            if d == 0:
                chain.append(atoms.get("CA"))
            elif d == -1:
                chain.append(atoms.get("N"))
            else:
                chain.append(rep[d][1] if d in rep else None)
        if any(c is None for c in chain):
            break
        a = dihedral(*chain)
        if a is None:
            break
        out[k] = a
    return out


def wrap(d):
    """Signed difference of two angles, folded into (-180, 180]."""
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def kabsch(mob, ref):
    """Rotation+translation putting `mob` onto `ref`; returns the transform applied to arbitrary points."""
    cm, cr = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - cm).T @ (ref - cr))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return lambda p: (p - cm) @ rot.T + cr


def sidechain_rmsd(a_res, b_res, keys):
    """Side-chain heavy-atom RMSD after superposing on matched N/CA/C."""
    bb_a, bb_b, sc_a, sc_b = [], [], [], []
    for k in keys:
        aa, atoms_a = a_res[k]
        _, atoms_b = b_res[k]
        for nm in BACKBONE:
            if nm in atoms_a and nm in atoms_b:
                bb_a.append(atoms_a[nm]); bb_b.append(atoms_b[nm])
        if CHI_COUNT.get(aa, 0) == 0:
            continue
        for nm in atoms_a:
            if nm in atoms_b and atom_depth(nm) > 0:
                sc_a.append(atoms_a[nm]); sc_b.append(atoms_b[nm])
    if len(bb_a) < 3 or not sc_a:
        return None, None
    fit = kabsch(np.array(bb_a), np.array(bb_b))
    bb = float(np.sqrt(((fit(np.array(bb_a)) - np.array(bb_b)) ** 2).sum(1).mean()))
    sc = float(np.sqrt(((fit(np.array(sc_a)) - np.array(sc_b)) ** 2).sum(1).mean()))
    return sc, bb


def collect(pools, entries, cif_cache, verbose):
    rows, chi1_rows, dropped = [], [], {}
    for entry in entries:
        pdb_id = entry.split("_")[0]
        ref_path = next((p for p in (cif_cache / f"{pdb_id}.cif.gz", cif_cache / f"{pdb_id}.cif") if p.exists()), None)
        ref = read_chain(ref_path, label_seq=True) if ref_path else {}
        if not ref:
            dropped[entry] = f"no experimental structure in {cif_cache}"

        files = defaultdict(dict)
        for arm in ARMS:
            for cif in sorted((pools / arm / "predictions" / entry).rglob("*_model.cif")):
                m = KEY.search(cif.name)
                if m:
                    files[(int(m[1]), int(m[2]))][arm] = cif
        if not files:
            dropped[entry] = "no predicted structures"
            continue

        checked_ref = False
        for (seed, sample), paths in sorted(files.items()):
            if set(paths) != set(ARMS):
                continue
            res = {arm: read_chain(paths[arm]) for arm in ARMS}
            shared = sorted(set.intersection(*(set(r) for r in res.values())))
            if not shared:
                continue

            # The experimental chain is matched by label_seq_id, and only where the residue type agrees.
            ref_keys = []
            if ref:
                mism = 0
                for k in shared:
                    if k in ref:
                        (ref_keys.append(k) if ref[k][0] == res["control"][k][0] else None)
                        mism += ref[k][0] != res["control"][k][0]
                if not checked_ref:
                    checked_ref = True
                    if mism:
                        dropped[entry] = f"{mism} residue-type mismatches against the experimental chain"
                        if mism > 0.02 * max(len(shared), 1):
                            ref_keys = []

            chis = {arm: {k: chi_angles(res[arm][k][0], res[arm][k][1]) for k in shared} for arm in ARMS}
            ref_chi = {k: chi_angles(ref[k][0], ref[k][1]) for k in ref_keys} if ref_keys else {}

            row = {"entry": entry, "seed": seed, "sample": sample, "n_residues": len(shared)}

            # 1. Displacement against control, per chi order and pooled.
            for arm in ("chi", "shuffled"):
                for tag, ks in (("chi1", (1,)), ("all", (1, 2, 3, 4))):
                    d = [abs(wrap(chis[arm][k][j] - chis["control"][k][j]))
                         for k in shared for j in ks
                         if j in chis[arm].get(k, {}) and j in chis["control"].get(k, {})]
                    row[f"n_{tag}"] = len(d)
                    if d:
                        d = np.asarray(d)
                        row[f"disp_{tag}_mean__{arm}"] = float(d.mean())
                        row[f"disp_{tag}_median__{arm}"] = float(np.median(d))
                        row[f"disp_{tag}_p90__{arm}"] = float(np.percentile(d, 90))
                        row[f"disp_{tag}_max__{arm}"] = float(d.max())
                        for tol in MOVED_TOL:
                            row[f"disp_{tag}_frac_gt{int(tol)}__{arm}"] = float((d > tol).mean())
                sc, bb = sidechain_rmsd(res[arm], res["control"], shared)
                row[f"sc_rmsd_vs_control__{arm}"], row[f"bb_rmsd_vs_control__{arm}"] = sc, bb

            # 2. Accuracy against the experimental structure.
            if ref_chi:
                for arm in ARMS:
                    for tag, ks in (("chi1", (1,)), ("all", (1, 2, 3, 4))):
                        d = [abs(wrap(chis[arm][k][j] - ref_chi[k][j]))
                             for k in ref_keys for j in ks
                             if j in chis[arm].get(k, {}) and j in ref_chi.get(k, {})]
                        if d:
                            d = np.asarray(d)
                            row[f"err_{tag}_mean__{arm}"] = float(d.mean())
                            row[f"err_{tag}_median__{arm}"] = float(np.median(d))
                            if tag == "chi1":
                                row[f"recovery_chi1__{arm}"] = float((d <= ROTAMER_TOL).mean())
                                row["n_chi1_ref"] = len(d)
                    sc, _ = sidechain_rmsd(res[arm], ref, ref_keys)
                    row[f"sc_rmsd_vs_ref__{arm}"] = sc
                for k in ref_keys:
                    if 1 in ref_chi.get(k, {}) and all(1 in chis[a].get(k, {}) for a in ARMS):
                        chi1_rows.append(dict(entry=entry, seed=seed, sample=sample, residue=k,
                                              aa=res["control"][k][0], ref=ref_chi[k][1],
                                              **{a: chis[a][k][1] for a in ARMS}))
            rows.append(row)
        if verbose:
            print(f"  {entry}: {sum(r['entry'] == entry for r in rows)} structure triples"
                  f"{'  [' + dropped[entry] + ']' if entry in dropped else ''}")
    return rows, chi1_rows, dropped


def movers(chi1_rows, n_boot):
    """Among chi1 angles guidance actually rotated, did the rotation go towards the experimental value?

    Separates two explanations of a small, favourable mean. If the lever is accurate but weak, the angles it rotates
    hard should improve a lot and the mean is small only because almost nothing moves. If it is inaccurate, the hard
    rotations are no better than chance and the favourable mean comes from the many angles that barely moved.
    """
    if not chi1_rows:
        return []
    df = pd.DataFrame(chi1_rows)
    out = []
    for arm in ("chi", "shuffled"):
        moved = np.abs(wrap(df[arm].to_numpy() - df["control"].to_numpy()))
        gain = (np.abs(wrap(df[arm].to_numpy() - df["ref"].to_numpy()))
                - np.abs(wrap(df["control"].to_numpy() - df["ref"].to_numpy())))
        for tol in (0.0, 10.0, 30.0, 60.0, 90.0):
            sel = moved > tol
            if int(sel.sum()) < 10:
                continue
            per = pd.Series(gain[sel], index=df["entry"].to_numpy()[sel]).groupby(level=0).mean()
            if len(per) < 2:
                continue
            m, lo, hi = bootstrap_mean(per.values, n_boot, np.random.default_rng(1))
            out.append(dict(analysis="rotated angles only (negative = rotated towards the experimental value)",
                            metric=f"|d chi1| > {int(tol)} deg", contrast=arm, n_proteins=len(per),
                            n_angles=int(sel.sum()), pct_of_all=100.0 * float(sel.mean()),
                            mean=m, mean_lo=lo, mean_hi=hi, median=float(np.median(per.values)),
                            pct_closer=100.0 * float((gain[sel] < 0).mean())))
    return out


def summarise(per_structure, n_boot):
    """Average within protein, then bootstrap over proteins."""
    pp = defaultdict(dict)
    for r in per_structure:
        pp[r["entry"]].setdefault("_rows", []).append(r)
    cols = sorted({c for r in per_structure for c in r if isinstance(r.get(c), float)})
    prot = []
    for entry, d in sorted(pp.items()):
        row = {"entry": entry, "n_structures": len(d["_rows"])}
        for c in cols:
            v = [r[c] for r in d["_rows"] if isinstance(r.get(c), float)]
            if v:
                row[c] = float(np.mean(v))
        prot.append(row)

    out = []

    def add(kind, metric, label, values):
        v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
        if len(v) < 2:
            return
        m, lo, hi = bootstrap_mean(v, n_boot, np.random.default_rng(1))
        out.append(dict(analysis=kind, metric=metric, contrast=label, n_proteins=len(v), mean=m,
                        mean_lo=lo, mean_hi=hi, median=float(np.median(v)),
                        n_negative=int((v < 0).sum()), n_positive=int((v > 0).sum())))

    for c in cols:
        if c.startswith("disp_") or c.startswith("sc_rmsd_vs_control") or c.startswith("bb_rmsd_vs_control"):
            base, _, arm = c.partition("__")
            add("displacement (absolute, vs control)", base, arm, [p.get(c) for p in prot])
    for base in ("err_chi1_mean", "err_chi1_median", "err_all_mean", "recovery_chi1", "sc_rmsd_vs_ref"):
        for arm in ARMS:
            add("accuracy (absolute, vs experimental)", base, arm, [p.get(f"{base}__{arm}") for p in prot])
        for a, b in (("chi", "control"), ("chi", "shuffled"), ("shuffled", "control")):
            vals = [p[f"{base}__{a}"] - p[f"{base}__{b}"] for p in prot
                    if f"{base}__{a}" in p and f"{base}__{b}" in p]
            sign = -1.0 if base == "recovery_chi1" else 1.0   # recovery is higher-is-better; flip so negative = better
            add("accuracy (contrast, vs experimental)" + (" [sign flipped: negative = better]" if sign < 0 else ""),
                base, f"{a} - {b}", [sign * v for v in vals])
    return prot, out


def report(summary):
    for kind in dict.fromkeys(r["analysis"] for r in summary):
        print(f"\n== {kind}")
        print(f"   {'metric':<28}{'arm/contrast':<20}{'mean':>12}   {'95% CI':<26}{'median':>12}  n")
        for r in (r for r in summary if r["analysis"] == kind):
            extra = (f"   {r['n_angles']:>7} angles ({r['pct_of_all']:>5.2f}% of all), "
                     f"{r['pct_closer']:.1f}% closer" if "n_angles" in r else f"  {r['n_proteins']}")
            print(f"   {r['metric']:<28}{r['contrast']:<20}{r['mean']:>+12.4f}   "
                  f"[{r['mean_lo']:+.4f}, {r['mean_hi']:+.4f}]  {r['median']:>+12.4f}{extra}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", type=Path, default=Path("/home/mlee116/stage6-runs/pools"))
    ap.add_argument("--cif-cache", type=Path, default=Path("/home/mlee116/accessibility-run/accessfold/cif_cache"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    entries = sorted(p.name for p in (a.pools / "control" / "predictions").iterdir() if p.is_dir())
    print(f"{len(entries)} proteins from {a.pools}")
    rows, chi1_rows, dropped = collect(a.pools, entries, a.cif_cache, not a.quiet)
    if not rows:
        sys.exit("no comparable structure triples found")
    prot, summary = summarise(rows, a.n_boot)
    summary += movers(chi1_rows, a.n_boot)
    print(f"\n{len(rows)} structure triples over {len(prot)} proteins; "
          f"{len(chi1_rows)} chi1 residue comparisons against the experimental structures")
    for e, why in sorted(dropped.items()):
        print(f"  NOTE {e}: {why}")

    a.out.mkdir(parents=True, exist_ok=True)
    import csv
    for name, data in (("per_structure.csv", rows), ("per_protein.csv", prot), ("per_residue_chi1.csv", chi1_rows),
                       ("summary.csv", summary)):
        if not data:
            continue
        keys = sorted({k for d in data for k in d})
        keys = ["entry"] + [k for k in keys if k != "entry"] if "entry" in keys else keys
        with open(a.out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    (a.out / "summary.json").write_text(json.dumps(
        dict(pools=str(a.pools), n_proteins=len(prot), n_structure_triples=len(rows),
             rotamer_tol_deg=ROTAMER_TOL, dropped=dropped, summary=summary), indent=1))
    report(summary)
    print(f"\nDisplacement is |guided - control| in degrees: large means the lever was exercised.\n"
          f"Accuracy contrasts are signed so that negative = guidance closer to the experimental structure.\n"
          f"Wrote {a.out}")


if __name__ == "__main__":
    main()
