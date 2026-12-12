#!/usr/bin/env python
"""Time the guidance lever across protein sizes, without OpenFold3 or a checkpoint.

Every offline check of the chi lever so far ran on 1PTF_A (88 residues, 150 chi torsions). The validation split is much
larger -- median 217 residues, up to 363 -- and `apply_general` rotates sequentially, once per torsion, inside a scaling
loop that runs up to three times per guided step. So the lever's own cost could scale badly even though its mathematics
does not care about size. That is worth knowing before scheduling a multi-hour campaign, and it is measurable here from
Stage 3 candidate structures alone: no MSA, no model weights beyond the fitted v2, no queue.

What this does NOT measure is OpenFold3's own rollout cost, which dominates and scales with N^2 or worse. This isolates
the part of the per-step cost that Stage 6 added.

    python stage6/scripts/bench_lever.py                      # 1PTF_A, 7EHF_A, 6F4C_A
    python stage6/scripts/bench_lever.py --entries 6F4C_A
"""
from __future__ import annotations

import argparse
import csv

import pathlib
import sys
import tempfile
import time

import gemmi
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "stage5"))

from accessibility_v2 import AccessibilityV2, residue_types   # noqa: E402
from guide_diffusion import AccessGuidance                     # noqa: E402
from torsion_lever import (atom_depth, backbone_torsions,      # noqa: E402
                           chi_torsions, downstream_masks)

CAND_ROOT = pathlib.Path("/home/mlee116/stage3-predictions/stage3/candidate_generation/candidates")
SCORES = pathlib.Path("/home/mlee116/stage3-runs/accessibility_all_sets/candidate_scores.csv")
TRUTH = ROOT / "stage3" / "truth_accessibility" / "results"


def candidate_path(entry):
    """One Stage 3 candidate for `entry`, resolved through candidate_scores.csv rather than by globbing on the entry id.

    Those are not the same thing. Entry ids use the LABEL chain, while the Stage 3 candidate directories were named with
    the AUTH chain, and for 6F4C they differ: entry 6F4C_A lives under `validation/6F4C_B/`. Globbing on the entry id
    silently skips exactly the largest validation protein, which is the one this benchmark most needs.
    """
    with open(SCORES) as fh:
        for r in csv.DictReader(fh):
            if r["entry"] == entry:
                f = CAND_ROOT / r["candidate"]
                if f.exists():
                    return f
    raise SystemExit(f"no Stage 3 candidate found for {entry}")


def sequences():
    out = {}
    for split in ("development", "validation"):
        with open(ROOT / "stage1" / "datasets" / f"{split}.csv") as fh:
            for r in csv.DictReader(fh):
                out[f"{r['pdb_id']}_{r['label_chain_id']}"] = r["sequence"]
    return out


def setup(entry, seq, v2, lever):
    """An AccessGuidance wired up by hand from a Stage 3 candidate, bypassing the OpenFold3 batch."""
    d = np.load(TRUTH / f"{entry}.npz", allow_pickle=True)
    rel = d["rel_1.4"].astype(float)
    n_tok = len(rel)
    st = gemmi.read_structure(str(candidate_path(entry)))
    st.setup_entities()
    xs, names, tk = [], [], []
    for res in st[0][0]:
        for at in res:
            if at.element.name != "H":
                xs.append([at.pos.x, at.pos.y, at.pos.z])
                names.append(at.name)
                tk.append(res.seqid.num - 1)
    x = torch.tensor(xs, dtype=torch.float64)
    tok = torch.tensor(tk)
    n_atom = len(names)
    present = torch.ones(n_atom, dtype=torch.bool)
    cmask = torch.tensor(d["resolved"].astype(bool))
    lmask = torch.tensor(d["mask"].astype(bool) & ~np.isnan(rel))
    ref = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float64)

    g = AccessGuidance(ref, lmask, cmask, pathlib.Path(tempfile.mkdtemp()), entry, 0.1, "const", 0.3, seq)
    g.lever, g.model, g.v2, g.aa = lever, "v2", v2, residue_types(seq)

    def pick(w):
        return torch.tensor([next((j for j in (tok == i).nonzero().flatten().tolist() if names[j] == w), 0)
                             for i in range(n_tok)])

    g.ca_idx, g.n_idx, g.c_idx, g.tok_all = pick("CA"), pick("N"), pick("C"), tok
    g.phi_mask, g.psi_mask = downstream_masks(tok, names, n_tok, present)
    chi = chi_torsions(tok, names, n_tok, present, seq)
    g.torsions = chi if lever == "chi" else backbone_torsions(g.ca_idx, g.n_idx, g.c_idx, g.phi_mask, g.psi_mask) + chi

    w = torch.zeros(n_tok, n_atom)
    for j, nm in enumerate(names):
        if atom_depth(nm) > 0:
            w[int(tok[j]), j] = 1.0
    miss = (w.sum(-1) == 0).nonzero().flatten()
    if len(miss):
        w[miss] = 0.0
        w[miss, g.ca_idx[miss]] = 1.0
    g.sc_w = w / w.sum(-1, keepdim=True).clamp_min(1.0)
    g.atom_cmask = torch.zeros(n_atom, dtype=torch.bool)
    g.atom_cmask[g.ca_idx[cmask]] = True
    g.atom_scmask = torch.tensor([atom_depth(nm) > 0 and bool(cmask[int(tok[j])]) for j, nm in enumerate(names)])
    return g, x, n_tok, n_atom


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entries", nargs="+", default=["1PTF_A", "7EHF_A", "6F4C_A"])
    ap.add_argument("--lever", default="chi", choices=("chi", "torsion-all"))
    ap.add_argument("--params", default="/home/mlee116/stage5-runs/v2/accessibility_v2.pt")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3,
                    help="untimed calls first. Thread-pool spin-up, BLAS init and first-touch allocation all land on "
                         "whichever entry runs first; the earlier version of this benchmark charged them to 1PTF_A and "
                         "reported the 217-residue protein as 8x FASTER than the 88-residue one.")
    ap.add_argument("--guided-steps", type=int, default=40, help="200 steps x 0.3 window - 20 repair")
    ap.add_argument("--samples", type=int, default=2)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    v2 = AccessibilityV2().double()
    v2.load_state_dict({k: v.double() for k, v in torch.load(a.params).items()})
    v2.eval()
    for q in v2.parameters():
        q.requires_grad_(False)

    seqs = sequences()
    print(f"lever={a.lever}  threads={a.threads}  budget={a.guided_steps} guided steps x {a.samples} samples\n")
    print(f"{'entry':10s} {'res':>4s} {'atoms':>6s} {'torsions':>8s} {'grad ms':>8s} {'step ms':>8s} "
          f"{'per run':>9s} {'lever MB':>9s}")
    base = None
    for e in a.entries:
        g, x, n_tok, n_atom = setup(e, seqs[e], v2, a.lever)
        for _ in range(a.warmup):
            _, ga = g.gradient_atoms(x)
            g.torsion_step_general(x, ga, 0.10)
        # min over repeats, not mean: timing noise is one-sided, so the minimum is the robust estimate of true cost.
        gs, ss = [], []
        for _ in range(a.repeats):
            t = time.perf_counter()
            loss, ga = g.gradient_atoms(x)
            gs.append(time.perf_counter() - t)
            t = time.perf_counter()
            g.torsion_step_general(x, ga, 0.10)
            ss.append(time.perf_counter() - t)
        tg, ts = min(gs) * 1000, min(ss) * 1000
        per_run = (tg + ts) * a.guided_steps * a.samples / 1000
        mb = len(g.torsions) * n_atom * 3 * 8 / 1e6                     # the (K, n_atom, 3) lever tensor
        print(f"{e:10s} {n_tok:4d} {n_atom:6d} {len(g.torsions):8d} {tg:8.1f} {ts:8.1f} {per_run:8.1f}s {mb:9.1f}")
        if base is None:
            base = (n_tok, tg + ts)
        else:
            r_n, r_t = n_tok / base[0], (tg + ts) / base[1]
            print(f"{'':10s} vs {a.entries[0]}: size {r_n:.2f}x -> cost {r_t:.2f}x  (exponent {np.log(r_t) / np.log(r_n):.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
