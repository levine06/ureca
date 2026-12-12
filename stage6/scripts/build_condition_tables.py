#!/usr/bin/env python
"""Stage 6: build the per-condition ranking and selection tables, and the comparison between two conditions.

One code path for every condition in the Stage 6 comparison, so that A-E differ only in their candidate pool and their selection
rule -- never in how a rank, a tie or an averaged outcome is computed. Any difference between two conditions is then a difference
in the experiment, not in the tabulation.

    A  normal OpenFold3                        pool = unguided candidates,  rule = confidence
    B  normal + accessibility reranking        pool = unguided candidates,  rule = combined (lambda > 0)
    C  accessibility-guided OpenFold3          pool = guided candidates,    rule = confidence
    D  guided + reranking                      pool = guided candidates,    rule = combined (lambda > 0)
    E  guided by shuffled accessibility        pool = shuffled-guided,      rule = confidence (or combined)

Every rule is taken from `stage4/rerank_candidates.py` and the frozen rule, not reimplemented:

  * within-protein scaling   `z`: (v - mean) / sd, zero if sd < 1e-12;  `rank`: (rankdata - 1) / (K - 1)
  * combined score           `S = scale(confidence) - lambda * scale(accessibility_error)`, higher = better
  * winners                  `score >= max(score) - TIE`, TIE = 1e-9; at lambda = 0 the tie test is on the RAW confidence,
                             because scaling would amplify a raw difference below the tolerance
  * rank                     competition rank, `1 + (number of candidates scoring strictly higher)`, so ties share a rank
                             (this is Stage 3's own convention in `score_candidates.py`)
  * outcome                  mean RMSD over the tied winners; a tie is reported as an average, never as a new structure
  * unchanged                |RMSD difference| <= TOL, TOL = 0.01 A

Column provenance, so no column has to be guessed back to its source (`candidate_scores.csv` from Stage 3 scoring):

    rank_score        <- rank_score      (OpenFold3 confidence; `rank_column` in the frozen rule)
    accessibility_mae <- ac_error        (the headline accessibility error, NOT ac_rel_mae_1.4, which differs)
    rmsd_ca           <- rmsd_ca         (evaluation only; never an input to any rule)
    openfold_rank     <- rank            (recomputed identically for pools that have no stored rank)

    python stage6/scripts/build_condition_tables.py \
        --condition A=stage3/scoring/results/development_validation/candidate_scores.csv,confidence \
        --condition B=stage3/scoring/results/development_validation/candidate_scores.csv,combined \
        --compare B:A --lambda 0.1 --structures-prefix A_normal_openfold/structures --out <dir>

`--verify <dir>` compares what was built against already-committed tables and reports any differing cell, which is how the A/B
tables are used: as a fixed point that the shared code path has to reproduce before C-E are generated with it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage3/truth_accessibility/src"))
from accessfold.controls import bootstrap_mean, bootstrap_median  # noqa: E402  (same estimator as Stage 4)

TIE = 1e-9    # tie tolerance on the score (stage4/rerank_candidates.py)
TOL = 0.01    # Angstrom; |change| <= TOL counts as "unchanged"

CONFIDENCE_COL = "rank_score"
ACCESS_COL = "ac_error"
RMSD_COL = "rmsd_ca"
SPLITS = ("development", "validation", "test_a", "test_b")


# ---------------------------------------------------------------------------------------------- core rules (from Stage 4)
def scale(v, how="z"):
    """Within-protein scaling over the K candidates. No fitted parameters."""
    v = np.asarray(v, float)
    if how == "rank":
        r = rankdata(v)
        return (r - 1.0) / (len(v) - 1.0) if len(v) > 1 else np.zeros(len(v))
    sd = v.std()
    return np.zeros(len(v)) if not np.isfinite(sd) or sd < 1e-12 else (v - v.mean()) / sd


def best_mask(score):
    return np.asarray(score, float) >= np.nanmax(score) - TIE


def combined_score(C, E, lam, how="z"):
    """S = scaled confidence - lam * scaled accessibility error (higher = better)."""
    return scale(C, how) - lam * scale(E, how)


def winners_of(C, E, lam, how="z"):
    """Winner mask for a rule. lambda = 0 is the confidence baseline and uses the RAW confidence tie test."""
    return best_mask(C) if lam == 0 else best_mask(combined_score(C, E, lam, how))


def competition_rank(v):
    """1 + number of candidates scoring strictly higher; tied scores share a rank (Stage 3's convention)."""
    v = np.asarray(v, float)
    return np.array([1 + int((v > x).sum()) for x in v])


ASSUME_SPLIT = ""   # set by --assume-split; used only where the candidate path does not name a split


def split_of(cid):
    """The split a candidate belongs to, read off its path.

    Stage 3's prediction tree embeds the split (`validation/<entry>/...`), so this needs no side table there. A Stage 6
    pool is collated per arm and its paths start at the seed (`seed_42/<entry>_..._model.cif`), so there is nothing in
    the path to read; `--assume-split` supplies it for pools that were generated from a single known split. Without it
    every row would carry an empty split, match no group, and the comparison summaries would silently come out empty --
    which is exactly what happened before this was added.
    """
    for part in str(cid).replace("\\", "/").split("/"):
        if part in SPLITS:
            return part
    return ASSUME_SPLIT


# ---------------------------------------------------------------------------------------------- inputs
def load_pool(path):
    """Read a Stage 3 candidate-score table into {entry: {...arrays over its candidates}}."""
    rows = list(csv.DictReader(open(path)))
    need = {"entry", "candidate", CONFIDENCE_COL, ACCESS_COL, RMSD_COL}
    missing = need - set(rows[0] if rows else [])
    if missing:
        sys.exit(f"{path} lacks the columns {sorted(missing)}")
    pool = {}
    for r in rows:
        p = pool.setdefault(r["entry"], {"entry": r["entry"], "candidate": [], "C": [], "E": [], "R": [], "stored_rank": []})
        p["candidate"].append(r["candidate"])
        p["C"].append(float(r[CONFIDENCE_COL]))
        p["E"].append(float(r[ACCESS_COL]))
        p["R"].append(float(r[RMSD_COL]))
        p["stored_rank"].append(r.get("rank", ""))
    for p in pool.values():
        for k in ("C", "E", "R"):
            p[k] = np.asarray(p[k], float)
        p["split"] = split_of(p["candidate"][0])
    return pool


# ---------------------------------------------------------------------------------------------- one condition
class Condition:
    """A candidate pool plus a selection rule. `rule` is 'confidence' (lambda = 0) or 'combined' (lambda > 0)."""

    def __init__(self, name, pool_path, rule, lam, scaling, prefix):
        self.name, self.rule, self.scaling, self.prefix = name, rule, scaling, prefix
        self.lam = 0.0 if rule == "confidence" else lam
        self.pool = load_pool(pool_path)
        self.pool_path = pool_path

    def rankings(self):
        """One row per candidate: the score it was ranked on, its rank and whether it won."""
        out = []
        for entry, p in self.pool.items():
            win = winners_of(p["C"], p["E"], self.lam, self.scaling)
            if self.rule == "confidence":
                rank = competition_rank(p["C"])
            else:
                S = combined_score(p["C"], p["E"], self.lam, self.scaling)
                rank = competition_rank(S)
            for i, cid in enumerate(p["candidate"]):
                row = {"entry": entry, "split": p["split"], "candidate": cid,
                       "structure_path": f"{self.prefix}/{cid}" if self.prefix else cid,
                       CONFIDENCE_COL: p["C"][i]}
                if self.rule == "confidence":
                    row.update(openfold_rank=int(rank[i]), is_rank_1=int(rank[i] == 1),
                               **{f"is_{self.name}_winner": int(win[i])})
                else:
                    row.update(accessibility_mae=p["E"][i], lambda_weight=self.lam, scaling=self.scaling,
                               combined_score=float(S[i]), reranked_rank=int(rank[i]),
                               **{f"is_{self.name}_winner": int(win[i])})
                row[RMSD_COL] = p["R"][i]
                out.append(row)
        return out

    def selection(self):
        """One row per protein: the tied winners and their averaged RMSD outcome."""
        out = {}
        for entry, p in self.pool.items():
            win = winners_of(p["C"], p["E"], self.lam, self.scaling)
            ids = [c for c, w in zip(p["candidate"], win) if w]
            out[entry] = {"entry": entry, "split": p["split"], "selected": ids, "n": len(ids),
                          "rmsd": float(p["R"][win].mean()), "oracle": float(p["R"].min())}
        return out


# ---------------------------------------------------------------------------------------------- comparison
def compare(x, y):
    """y versus x, per protein. `y_minus_x < 0` means y selects a better structure."""
    sx, sy = x.selection(), y.selection()
    rows = []
    for entry in sorted(set(sx) & set(sy)):
        a, b = sx[entry], sy[entry]
        rows.append({"entry": entry, "split": a["split"],
                     f"{x.name}_selected_candidates": json.dumps(a["selected"]),
                     f"{y.name}_selected_candidates": json.dumps(b["selected"]),
                     f"n_{x.name}_winners": a["n"], f"n_{y.name}_winners": b["n"],
                     "lambda_weight": y.lam if y.lam else x.lam,
                     f"rmsd_{x.name}": a["rmsd"], f"rmsd_{y.name}": b["rmsd"],
                     f"{y.name}_minus_{x.name}": b["rmsd"] - a["rmsd"], "rmsd_oracle": a["oracle"]})
    return rows


def summarise(rows, x, y, groups, n_boot=10000):
    key = f"{y.name}_minus_{x.name}"
    out = []
    for label, splits in groups:
        rs = [r for r in rows if r["split"] in splits]
        if not rs:
            continue
        d = np.array([r[key] for r in rs])
        m, mlo, mhi = bootstrap_mean(d, n_boot, np.random.default_rng(1))
        md, dlo, dhi = bootstrap_median(d, n_boot, np.random.default_rng(2))
        out.append({"group": label, "n_proteins": len(d),
                    f"median_{key}": md, "median_lo": dlo, "median_hi": dhi,
                    f"mean_{key}": m, "mean_lo": mlo, "mean_hi": mhi,
                    f"n_{y.name}_better": int((d < -TOL).sum()), "n_unchanged": int((np.abs(d) <= TOL).sum()),
                    f"n_{y.name}_worse": int((d > TOL).sum()),
                    "n_choice_changed": int(sum(r[f"{x.name}_selected_candidates"] != r[f"{y.name}_selected_candidates"] for r in rs)),
                    f"mean_{x.name}_rmsd": float(np.mean([r[f"rmsd_{x.name}"] for r in rs])),
                    f"mean_{y.name}_rmsd": float(np.mean([r[f"rmsd_{y.name}"] for r in rs])),
                    "mean_oracle_rmsd": float(np.mean([r["rmsd_oracle"] for r in rs])),
                    f"mean_oracle_minus_{x.name}": float(np.mean([r["rmsd_oracle"] - r[f"rmsd_{x.name}"] for r in rs]))})
    return out


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        w = csv.DictWriter(fh, list({k: None for r in rows for k in r}), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------------------------- verification
def verify(built, committed, key_cols, atol=1e-9):
    """Compare built rows against a committed table cell by cell.

    Returns (status, differences). `absent` means there is no committed file to compare against, which is not the same finding
    as `differs` and is not an error: not every condition has every table committed (B has no `selected_candidates.csv`, for
    instance, because `selection_comparison.csv` already carries its winners)."""
    if not Path(committed).exists():
        return "absent", []
    have = list(csv.DictReader(open(committed)))
    diffs = []
    if len(have) != len(built):
        diffs.append(f"row count {len(built)} built vs {len(have)} committed")
    index = {tuple(r[k] for k in key_cols): r for r in have}
    shared = set(built[0]) & set(have[0]) if built and have else set()
    for k in sorted(set(built[0]) - shared) if built else []:
        diffs.append(f"column only in built: {k}")
    for k in sorted(set(have[0]) - shared) if have else []:
        diffs.append(f"column only in committed: {k}")
    for b in built:
        k = tuple(str(b[c]) for c in key_cols)
        h = index.get(k)
        if h is None:
            diffs.append(f"missing in committed: {k}")
            continue
        for col in sorted(shared):
            bv, hv = b[col], h[col]
            try:
                if abs(float(bv) - float(hv)) <= atol:
                    continue
                diffs.append(f"{k} {col}: built {bv} vs committed {hv}")
            except (TypeError, ValueError):
                if str(bv) != str(hv):
                    diffs.append(f"{k} {col}: built {bv!r} vs committed {hv!r}")
    seen = {tuple(str(b[c]) for c in key_cols) for b in built}
    for k in sorted(set(index) - seen):          # committed rows the build did not produce
        diffs.append(f"missing in built: {k}")
    return ("differs" if diffs else "ok"), diffs


def report_verify(built, committed, key_cols, atol=1e-9):
    """Run one verification and print its outcome. Returns True unless the tables genuinely disagree."""
    status, diffs = verify(built, committed, key_cols, atol)
    name = f"{Path(committed).parent.name}/{Path(committed).name}"
    if status == "ok":
        print(f"  verify {name}: OK ({len(built)} rows identical)")
    elif status == "absent":
        print(f"  verify {name}: not committed, nothing to compare ({len(built)} rows built)")
    else:
        print(f"  verify {name}: {len(diffs)} DIFFERENCE(S)")
        for line in diffs[:10]:
            print(f"      {line}")
    return status != "differs"


# ---------------------------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", action="append", required=True, metavar="NAME=POOL_CSV[,RULE]",
                   help="a condition: NAME=path/to/candidate_scores.csv,confidence|combined[,DIR] (repeatable). "
                        "DIR is the folder its tables are written to / verified against, default NAME. "
                        "Several pool CSVs may be joined with '+'.")
    p.add_argument("--compare", action="append", default=[], metavar="Y:X[=FOLDER]",
                   help="write the comparison of Y against X (repeatable). FOLDER defaults to Y's own folder, which "
                        "collides when one condition is the Y of two comparisons -- name it explicitly in that case")
    p.add_argument("--lambda", dest="lam", type=float, help="lambda for `combined` conditions; defaults to the frozen rule")
    p.add_argument("--scaling", help="within-protein scaling; defaults to the frozen rule")
    p.add_argument("--frozen-rule", default=str(ROOT / "stage4/results/frozen_rule.json"))
    p.add_argument("--structures-prefix", default="", help="prefix prepended to each candidate to form `structure_path`")
    p.add_argument("--group", action="append", default=[], metavar="LABEL=SPLIT[+SPLIT]",
                   help="a summary group (repeatable); defaults to the two groups the committed tables use")
    p.add_argument("--assume-split", default="", choices=["", *sorted(SPLITS)],
                   help="the split to assign to candidates whose path does not name one (Stage 6 pools)")
    p.add_argument("--verify", metavar="DIR", help="compare the built tables against the ones already committed under DIR")
    p.add_argument("--out", help="write the tables here (omit to only build and verify)")
    a = p.parse_args()

    # Before any pool is read: load_pool() stamps each candidate's split at load time, so setting this later would
    # leave every row with an empty split and no group would match.
    global ASSUME_SPLIT
    ASSUME_SPLIT = a.assume_split

    fz = json.load(open(a.frozen_rule))
    frozen_lam, frozen_scaling = float(fz["lambda"]), fz["scaling"]
    lam = a.lam if a.lam is not None else frozen_lam
    scaling = a.scaling or frozen_scaling
    source = "frozen rule" if a.lam is None else "COMMAND LINE OVERRIDE"
    print(f"lambda = {lam:g} ({source}), scaling = {scaling}, TIE = {TIE:g}, TOL = {TOL:g} A")
    print(f"  frozen rule {Path(a.frozen_rule).name}: lambda {frozen_lam:g}, scaling {frozen_scaling}, "
          f"frozen_hash {fz.get('frozen_hash', '?')[:12]}, selected on {fz.get('select_splits')}")
    if a.lam is not None and abs(lam - frozen_lam) > 1e-12:
        print(f"  WARNING: lambda {lam:g} is NOT the frozen {frozen_lam:g}; this is a new, undisclosed rule")
    # The frozen rule was selected on the Stage 4 candidate pool. Applying it to a DIFFERENT pool is deliberate and is the
    # out-of-sample use of a pre-registered value; `rerank_candidates.py evaluate` refuses that case by design, so the pool
    # each table was built from is fingerprinted here instead of silently assumed to match.
    prov = {"built_utc": datetime.now(timezone.utc).isoformat(), "lambda": lam, "lambda_source": source,
            "scaling": scaling, "tie_tolerance": TIE, "unchanged_tolerance_A": TOL,
            "frozen_rule": {"path": str(a.frozen_rule), "sha256": file_sha256(a.frozen_rule),
                            "frozen_hash": fz.get("frozen_hash"), "lambda": frozen_lam,
                            "selected_on": fz.get("select_splits"),
                            "note": "lambda is applied to the pools below WITHOUT refitting; if a pool differs from the "
                                    "Stage 4 one, that is out-of-sample use of a pre-registered value, not a new selection"},
            "columns": {"confidence": CONFIDENCE_COL, "accessibility_error": ACCESS_COL, "rmsd": RMSD_COL},
            "conditions": {}}

    conds = {}
    for spec in a.condition:
        name, _, rest = spec.partition("=")
        parts = rest.split(",")
        pool = parts[0]
        rule = parts[1] if len(parts) > 1 and parts[1] else "confidence"
        folder = parts[2] if len(parts) > 2 and parts[2] else name
        if rule not in ("confidence", "combined"):
            sys.exit(f"condition {name}: rule must be `confidence` or `combined`, not {rule!r}")
        pools = pool.split("+")
        merged = {}
        for q in pools:
            merged.update(load_pool(q))
        c = Condition.__new__(Condition)
        c.name, c.rule, c.scaling, c.prefix = name, rule, scaling, a.structures_prefix
        c.lam, c.pool, c.pool_path, c.folder = (0.0 if rule == "confidence" else lam), merged, pool, folder
        conds[name] = c
        pool_files = [{"path": q, "sha256": file_sha256(q)} for q in pools]
        prov["conditions"][name] = {"folder": folder, "rule": rule, "lambda": c.lam, "n_proteins": len(merged),
                                    "n_candidates": sum(len(p["candidate"]) for p in merged.values()),
                                    "pool_files": pool_files}
        print(f"  condition {name} -> {folder}/: {len(merged)} proteins, "
              f"{sum(len(p['candidate']) for p in merged.values())} candidates, rule {rule}, lambda {c.lam:g}")
        for pf in pool_files:
            print(f"      pool {pf['sha256'][:12]}  {pf['path']}")

    out = Path(a.out) if a.out else None
    ok = True
    # Default groups reproduce the committed A/B summaries exactly; --group replaces them for a run over one split,
    # where "Development + validation" would be a misleading label for a validation-only set.
    groups = [(lab, tuple(sp.split("+"))) for lab, _, sp in (g.partition("=") for g in a.group)] or [
        ("Development + validation", ("development", "validation")), ("Test A + Test B", ("test_a", "test_b"))]

    for name, c in conds.items():
        rank_rows = c.rankings()
        sel = c.selection()
        sel_rows = [{"entry": e, "split": s["split"], "selected_candidates": json.dumps(s["selected"]),
                     "n_tied_winners": s["n"], f"rmsd_{name}": s["rmsd"]} for e, s in sorted(sel.items())]
        if out:
            write_csv(out / c.folder / "candidate_rankings.csv", rank_rows)
            write_csv(out / c.folder / "selected_candidates.csv", sel_rows)
        if a.verify:
            ok &= report_verify(rank_rows, Path(a.verify) / c.folder / "candidate_rankings.csv", ("entry", "candidate"))
            ok &= report_verify(sel_rows, Path(a.verify) / c.folder / "selected_candidates.csv", ("entry",))

    if out:
        prov["comparisons"] = a.compare
        out.mkdir(parents=True, exist_ok=True)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1))
        print(f"  provenance -> {out / 'provenance.json'}")

    for spec in a.compare:
        spec, _, folder = spec.partition("=")
        yname, _, xname = spec.partition(":")
        x, y = conds[xname], conds[yname]
        folder = folder or y.folder
        rows = compare(x, y)
        summary = summarise(rows, x, y, groups)
        if not summary:
            # Every row fell outside every group -- almost always an unset --assume-split, which used to produce an
            # empty comparison_summary.csv and no printed line at all. Silence there reads like "no difference".
            print(f"  FATAL: comparison {spec} matched no group; splits present: "
                  f"{sorted({r['split'] for r in rows})}, groups: {[g[0] for g in groups]}")
            return 1
        if out:
            write_csv(out / folder / "selection_comparison.csv", rows)
            write_csv(out / folder / "comparison_summary.csv", summary)
        for s in summary:
            k = f"{yname}_minus_{xname}"
            print(f"  {s['group']:<26} n={s['n_proteins']:>3}  median {s['median_' + k]:+.3f}  mean {s['mean_' + k]:+.3f} A  "
                  f"{yname} better/unchanged/worse "
                  f"{s['n_' + yname + '_better']}/{s['n_unchanged']}/{s['n_' + yname + '_worse']}  "
                  f"choice changed {s['n_choice_changed']}")
        if a.verify:
            ok &= report_verify(rows, Path(a.verify) / folder / "selection_comparison.csv", ("entry",))
            ok &= report_verify(summary, Path(a.verify) / folder / "comparison_summary.csv", ("group",), atol=1e-5)

    if a.verify:
        print("verification: all built tables match the committed ones" if ok
              else "verification: FAILED, a built table disagrees with the committed one")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
