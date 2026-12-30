"""COST-ONLY smoke test for the bounded-update experiment (stage6/BOUNDED_UPDATE_PREREG.md SS9).

Measures runtime and memory ONLY. No structural outcome is computed, and nothing here may change any
arm, cap, g_ref, panel or criterion -- the pre-registration forbids it. Its single output is a cost
model used to size the panel and seed count inside the frozen budget.

Also resolves the panel under the frozen, outcome-independent selection rule and prints it, so the
panel is fixed before any guided run.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5"))

from panel_io import load_experimental                                   # noqa: E402
from forward_model_v3 import SoftShrakeRupley, AA                        # noqa: E402
from accessfold.accessibility.reference import get_reference             # noqa: E402

POOLS = Path("/home/mlee116/stage6-runs/pools/control/predictions")
POOLS_T = Path("/home/mlee116/stage6-runs/pools_torsion/torsion/predictions")
MSA = Path("/home/mlee116/stage6-runs/msa_cache")
K, W = 256, 0.10
A_AFF, B_AFF = 0.98688, -0.00677
GUIDED_STEPS = 60                      # 0.3 of 200, the composed pilot's window
EXCLUDE = {"4QY7_A", "7QB8_A"}         # inspected on guided structural outcome
ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def main():
    splits = {r["entry"]: r for r in csv.DictReader(open(ROOT / "stage5/datasets/forward_model_splits.csv"))}
    meta = {}
    for fn in ("development.csv", "validation.csv", "filtered_candidates.csv"):
        fp = ROOT / "stage1/datasets" / fn
        if fp.exists():
            for r in csv.DictReader(open(fp)):
                meta.setdefault(r["pdb_id"] + "_" + r["label_chain_id"], r)

    used = {"1WHP_A", "1AYD_A", "3RNT_A", "2YWZ_A", "2H36_A",                      # forward-model train
            "1JN3_A", "2A4V_A", "2NVH_A", "3DLT_A", "3T6P_A"}                      # checkpoint set
    used_clusters = {splits[e]["sequence_cluster"] for e in used if e in splits}

    cand = []
    for e, r in splits.items():
        if r["role"] != "model_selection" or e not in meta or e in EXCLUDE:
            continue
        if r["sequence_cluster"] in used_clusters:
            continue
        if not ((POOLS / e / "seed_123").is_dir() and (POOLS_T / e / "seed_123").is_dir()):
            continue
        cand.append((r["sequence_cluster"], e, int(r["length"])))
    cand.sort()                                   # by cluster id ascending -- deterministic, outcome-free
    seen, panel = set(), []
    for c, e, L in cand:
        if c not in seen:
            panel.append((e, L, c)); seen.add(c)
        if len(panel) >= 8:
            break

    print("PANEL under the frozen selection rule (outcome-independent):")
    for e, L, c in panel:
        print(f"   {e:<9} {L:>5} res   {c}")
    print(f"   {len(panel)} proteins, {len(panel)} clusters, lengths "
          f"{min(L for _, L, _ in panel)}-{max(L for _, L, _ in panel)}\n")
    if len(panel) < 8:
        print(f"   NOTE: rule yields only {len(panel)} proteins, not 8. Reported, not worked around.\n")

    t = get_reference(1.4)
    masa = torch.tensor(np.asarray(t.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))

    print(f"{'device':<8}{'dtype':<10}{'entry':<9}{'res':>6}{'atoms':>7}{'fwd+bwd s':>12}{'peak MB':>10}")
    print("-" * 62)
    rows = []
    for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        for dt in ([torch.float64, torch.float32] if dev == "cuda" else [torch.float64]):
            m = SoftShrakeRupley(n_points=K, max_asa=masa)
            with torch.no_grad():
                m.log_w.copy_(torch.tensor(float(np.log(W)), dtype=torch.float64))
            m = m.to(device=dev, dtype=dt)
            for e, L, _ in panel:
                try:
                    p = load_experimental(e, meta[e])
                except Exception as err:
                    print(f"   {e}: skipped ({err})"); continue
                co = p.coords.to(device=dev, dtype=dt)
                ei, ri, ai = p.elem.to(dev), p.res.to(dev), p.aa.to(dev)
                tgt = torch.tensor(np.nan_to_num(p.own), device=dev, dtype=dt)
                msk = torch.tensor(p.complete & np.isfinite(p.own), device=dev)
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                ts = []
                for it in range(3):
                    t0 = time.perf_counter()
                    x = co.clone().requires_grad_(True)
                    est = m.soft_sr(x, ei, ri, p.n_res) / m.max_asa[ai]
                    y = A_AFF * est + B_AFF
                    loss = ((y[msk] - tgt[msk]) ** 2).sum()      # SUM, as pre-registered
                    g = torch.autograd.grad(loss, x)[0]
                    gr = torch.zeros(p.n_res, 3, device=dev, dtype=dt)
                    gr.index_add_(0, ri, g)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    if it:
                        ts.append(time.perf_counter() - t0)
                pk = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else float("nan")
                sec = float(np.mean(ts))
                rows.append(dict(device=dev, dtype=str(dt).split(".")[-1], entry=e, n_res=p.n_res,
                                 n_atoms=int(co.shape[0]), sec=sec, peak_mb=pk))
                print(f"{dev:<8}{str(dt).split('.')[-1]:<10}{e:<9}{p.n_res:>6}{co.shape[0]:>7}"
                      f"{sec:>12.4f}{pk:>10.1f}")
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()

    print("\n" + "=" * 62)
    print(f"COST MODEL ({GUIDED_STEPS} guided evaluations per run; 3 guided arms "
          f"[mandatory, bounded, shuffled]; unguided costs no forward-model time)")
    for dev in sorted({r["device"] for r in rows}):
        for dt in sorted({r["dtype"] for r in rows if r["device"] == dev}):
            sub = [r for r in rows if r["device"] == dev and r["dtype"] == dt]
            if not sub:
                continue
            per_run = float(np.mean([r["sec"] for r in sub])) * GUIDED_STEPS
            for seeds in (3, 5):
                tot = per_run * len(sub) * 3 * seeds / 3600.0
                print(f"   {dev}/{dt:<8} {seeds} seeds: {per_run:6.1f} s/guided-run, "
                      f"{tot:6.2f} forward-model wall-h over {len(sub)} proteins x 3 arms")
    print("\nThis is FORWARD-MODEL time only. Sampler time is additional and is not measured here.")
    print("No structural outcome was computed. Nothing in the pre-registration may change on this basis.")
    out = ROOT / "stage6" / "results"
    out.mkdir(exist_ok=True)
    json.dump({"panel": [{"entry": e, "length": L, "cluster": c} for e, L, c in panel],
               "rows": rows, "guided_steps": GUIDED_STEPS, "K": K, "w": W,
               "note": "cost-only; no structural outcome; selection rule outcome-independent"},
              open(out / "smoke_cost.json", "w"), indent=2)
    print(f"written: {out / 'smoke_cost.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
