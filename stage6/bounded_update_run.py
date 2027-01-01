"""Four-arm bounded-update runner. Specification: `stage6/BOUNDED_UPDATE_PREREG.md`.

Attaches a forward hook to OpenFold3's DiffusionModule and applies, to the CLEAN-COORDINATE estimate x0,
a per-residue rigid translation under one of the four declared arms:

    unguided   no displacement at all
    mandatory  -c * G_i/||G_i||                               every nonzero gradient to the same magnitude
    bounded    -c * min(||G_i||/g_ref, 1) * G_i/||G_i||       magnitude proportional, capped
    shuffled   the bounded rule against a residue-shuffled target, SAME frozen g_ref

Amplification handling is IDENTICAL in every arm: NONE. `c` is the x0 cap directly, and no `1/amp`
compensation is applied anywhere, so the only difference between the two guided rules is the magnitude
rule (SS2-SS3).

This script does NOT score structural accuracy. It writes structures and a per-step movement log.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage3" / "truth_accessibility" / "src"))   # accessfold
sys.path.insert(0, str(ROOT / "stage5"))
sys.path.insert(0, str(ROOT / "stage6"))
sys.path.insert(0, str(ROOT / "stage6/scripts"))

from forward_model_v3 import AA, ELEMENTS                                   # noqa: E402
from accessfold.accessibility.reference import get_reference                # noqa: E402
from bounded_update import (ARMS, CAP_C, UpdateFailure, build_model,        # noqa: E402
                            residue_gradient, summed_loss, update_displacement)
from guide_diffusion import find_entry, MSA_GLOB, normal_tensor             # noqa: E402

MSA_CACHE = Path("/home/mlee116/stage6-runs/msa_cache")

ONE_TO_THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
                "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
                "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


# Atomic number -> the model's element table. The batch carries `ref_element` as a one-hot over atomic
# number ([*, N_atom, 128]), which is authoritative metadata rather than an inference, so it is the
# primary source here.
Z_TO_ELEMENT = {6: "C", 7: "N", 8: "O", 16: "S", 34: "SE", 15: "P", 1: "H"}


def element_from_z(z: int) -> str:
    """Element from the batch's own atomic number. Rejects anything outside the model's radius table
    rather than substituting a neighbour: a silently mis-assigned radius changes every accessibility
    that atom touches and raises no error anywhere."""
    if int(z) not in Z_TO_ELEMENT:
        raise UpdateFailure("unmapped_element", f"atomic number {int(z)} is not in the model's radius "
                                                f"table {ELEMENTS}")
    return Z_TO_ELEMENT[int(z)]


def element_of(name: str) -> str:
    """Element inferred from a PDB atom name. **Scope: standard protein heavy atoms, plus SE of
    selenomethionine.** Inference from names is only safe inside that restricted context -- it is NOT a
    general-purpose element parser, and it is not the runner's primary source (see `element_from_z`).

    It is retained for two uses: a runtime cross-check against the batch's `ref_element`, and offline
    validation against the structure loader, which is the only element source the forward-model results
    were produced with. Unsupported names are REJECTED, never guessed.
    """
    nm = name.strip().upper()
    if nm == "SE":
        return "SE"
    head = nm.lstrip("0123456789")
    if head[:1] in ("C", "N", "O", "S", "P", "H"):
        return head[0]
    raise UpdateFailure("unmapped_element", f"atom name {name!r} is outside the standard-protein scope "
                                            f"of this inference; no element assigned")


class BoundedGuidance:
    """Forward hook on DiffusionModule. Applies SS2's update to the denoised estimate; nothing else."""

    def __init__(self, arm, target, scored_res, out, entry, sequence, g_ref, c, fraction,
                 probe_gradient=False):
        self.arm, self.target, self.scored = arm, target, scored_res
        self.out, self.entry, self.sequence = out, entry, sequence
        self.g_ref, self.c, self.fraction = g_ref, c, fraction
        self.rows, self.info, self.failures = [], {}, []
        self.probe_gradient = probe_gradient     # SS4 calibration: measure ||G_i||, move nothing
        self.probe_rows, self.probe_norms = [], None
        self.model = None
        self.elem = self.res = self.aa = self.tok_all = None
        self.sched = self.step_scale = self.gamma_0 = self.gamma_min = None
        self.first_step = None
        self.last_t, self.step = None, 0

    # ---- indices ---------------------------------------------------------------------------------
    def build_indices(self, batch):
        n_atom = batch["atom_mask"].shape[-1]
        chars = batch["ref_atom_name_chars"].reshape(-1, n_atom, 4, 64)[0].argmax(-1) + 32
        names = ["".join(chr(int(c)) for c in row).strip() for row in chars]
        present = batch["atom_mask"].reshape(-1, n_atom)[0].bool().cpu()
        tok_all = batch["atom_to_token_index"].reshape(-1, n_atom)[0].cpu()
        n_tok = int(batch["token_mask"].reshape(-1, batch["token_mask"].shape[-1])[0].sum())
        assert n_tok == len(self.target), f"token/reference mismatch: {n_tok} vs {len(self.target)}"
        # Primary source: the batch's own `ref_element` (one-hot over atomic number). The name-based
        # inference is run alongside it purely as a cross-check, so a disagreement stops the run here
        # rather than silently altering a radius for every step of every sample.
        # `ref_element` is a one-hot whose INDEX is (atomic number - 1), not the atomic number:
        # openfold3/core/data/pipelines/featurization/conformer.py:121 stores
        # `GetAtomicNumber(symbol) - 1`, and reserves index 118 as the unknown-element sentinel.
        # Reading the index as Z directly put carbon at 5 and was caught by element_from_z rejecting it.
        oh = batch["ref_element"].reshape(-1, n_atom, batch["ref_element"].shape[-1])[0]
        idx = oh.argmax(-1).cpu()
        z = idx + 1
        unknown = (idx == 118)
        elem = torch.zeros(n_atom, dtype=torch.long)
        disagree = []
        for j, nm in enumerate(names):
            if not bool(present[j]):
                elem[j] = ELEMENTS.index("C")                # padded; zeroed by atom_mask downstream
                continue
            if bool(unknown[j]):
                raise UpdateFailure("unknown_element_sentinel",
                                    f"atom {names[j]!r} carries the unknown-element sentinel in "
                                    f"ref_element; no radius can be assigned")
            e_batch = element_from_z(int(z[j]))
            elem[j] = ELEMENTS.index(e_batch)
            try:
                e_name = element_of(nm)
            except UpdateFailure:
                e_name = None
            if e_name is not None and e_name != e_batch:
                disagree.append((nm, int(z[j]), e_batch, e_name))
        if disagree:
            raise UpdateFailure("element_source_disagreement",
                                f"{len(disagree)} atoms where ref_element and the atom-name inference "
                                f"differ, first: {disagree[:5]}")
        self.elem = normal_tensor(elem)
        self.element_check = dict(n_atoms=int(present.sum()), n_disagreements=0,
                                  distinct_elements=sorted({ELEMENTS[int(elem[j])]
                                                            for j in range(n_atom) if bool(present[j])}))
        self.res = normal_tensor(tok_all.clamp(min=0, max=n_tok - 1))
        self.aa = normal_tensor(torch.tensor([AA.index(ch) for ch in self.sequence], dtype=torch.long))
        self.present = normal_tensor(present)
        self.n_res = n_tok

    def capture_sampler(self, module, args, kwargs):
        self.sched = kwargs["noise_schedule"].detach().cpu().double()
        self.step_scale, self.gamma_0, self.gamma_min = module.step_scale, module.gamma_0, module.gamma_min
        total = len(self.sched) - 1
        self.first_step = int(round((1 - self.fraction) * total))
        return None

    def in_window(self, tau, total):
        return tau >= self.first_step

    # ---- the hook --------------------------------------------------------------------------------
    def __call__(self, module, args, kwargs, output):
        batch, t = kwargs["batch"], float(kwargs["t"])
        if self.last_t is None or t > self.last_t:        # sigma rises => a new rollout (new seed)
            self.step = 0
            self.build_indices(batch)
        self.last_t = t
        tau, total = self.step, len(self.sched) - 1
        seed = batch["seed"][0] if isinstance(batch.get("seed"), list) else -1
        atom_mask = batch["atom_mask"].reshape(-1, batch["atom_mask"].shape[-1])[0].bool()
        if not self.info:
            # `amplification` is RECORDED for the log and deliberately NOT applied: c is the x0 cap
            # directly, identically in every arm (SS2).
            self.info = dict(arm=self.arm, cap_c=self.c, g_ref=self.g_ref, total_steps=total,
                             first_guided_step=self.first_step, guide_fraction=self.fraction,
                             n_residues=int(self.n_res), n_scored=int(self.scored.sum()),
                             step_scale=self.step_scale, amplification_applied=False,
                             movement_space="per_residue_rigid_translation",
                             gradient="sum_of_atom_gradients_of_summed_loss",
                             element_source="batch ref_element (atomic number), cross-checked "
                                            "against atom-name inference",
                             **{"element_check": self.element_check})

        if self.arm == "unguided" or not self.in_window(tau, total):
            # SS4 calibration probe: at the FIRST guided step only, measure the gradient magnitudes the
            # bounded rule would see. Nothing is displaced and `None` is returned, which is INTENDED to
            # leave sampling unchanged -- not established. Returning no correction is necessary but not
            # sufficient: RNG consumption or other hook side effects could still matter. The
            # zero-guidance control (stage6/zero_guidance_control.py) is what tests this.
            if (self.probe_gradient and self.arm == "unguided" and self.in_window(tau, total)
                    and tau == self.first_step):
                for s_i in range(output.shape[1]):
                    try:
                        _, G = residue_gradient(self.model, output[0, s_i].double(), self.elem, self.res,
                                                self.aa, self.n_res, self.target, self.scored)
                    except UpdateFailure as e:
                        self.probe_rows.append(dict(seed=seed, sample=s_i, status=e.status))
                        continue
                    n = G.norm(dim=1)
                    nz = n[n > 0]
                    if self.probe_norms is None:
                        self.probe_norms = n.clone()
                    self.probe_rows.append(dict(
                        seed=seed, sample=s_i, step=tau, status="ok", n_res=int(self.n_res),
                        n_nonzero=int((n > 0).sum()),
                        p50=float(nz.median()), p75=float(nz.quantile(0.75)),
                        p90=float(nz.quantile(0.90)), gmax=float(n.max()), gmin=float(nz.min())))
            for s_i in range(output.shape[1]):
                self.rows.append(dict(seed=seed, step=tau, sigma=t, sample=s_i, arm=self.arm,
                                      applied=False, status="outside_window" if self.arm != "unguided" else "unguided"))
            self.step += 1
            return None

        c_tau = float(self.sched[tau + 1])
        amp = self.step_scale * abs(c_tau - t) / t          # logged only; never divided into the step
        disp = torch.zeros_like(output)
        for s in range(output.shape[1]):
            x = output[0, s].double()
            row = dict(seed=seed, step=tau, sigma=t, sample=s, arm=self.arm, amplification=amp,
                       cap_c=self.c, g_ref=self.g_ref)
            try:
                t_g0 = time.perf_counter()
                loss0, G = residue_gradient(self.model, x, self.elem, self.res, self.aa,
                                            self.n_res, self.target, self.scored)
                t_grad = time.perf_counter() - t_g0
                dx, stats = update_displacement(G, self.arm, c=self.c, g_ref=self.g_ref)
            except UpdateFailure as e:
                row.update(applied=False, status=e.status, detail=e.detail)
                self.failures.append(row)
                self.rows.append(row)
                continue
            d_atom = (dx[self.res] * atom_mask[:, None]).to(output.dtype)
            disp[0, s] = d_atom
            # Value only, no backward. This removes ONE BACKWARD PASS per applied step; the post-step
            # FORWARD evaluation remains, so it is not a halving of guidance cost. Both components are
            # timed below and reported, so the real saving is measured rather than assumed.
            t_d0 = time.perf_counter()
            with torch.inference_mode(False), torch.no_grad():
                loss1 = float(summed_loss(self.model, (x + d_atom.double()).detach(), self.elem,
                                          self.res, self.aa, self.n_res, self.target, self.scored))
            t_diag = time.perf_counter() - t_d0
            row.update(applied=True, status="ok", loss_before=loss0, loss_after=loss1,
                       sec_gradient=t_grad, sec_diagnostic=t_diag, **stats)
            self.rows.append(row)
        self.step += 1
        return output + disp

    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        if self.rows:
            keys = list({k: None for r in self.rows for k in r})
            with open(self.out / f"bounded_steps_{self.entry}_{self.arm}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, keys)
                w.writeheader()
                w.writerows(self.rows)
        if self.failures:
            keys = list({k: None for r in self.failures for k in r})
            with open(self.out / f"bounded_failures_{self.entry}_{self.arm}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, keys)
                w.writeheader()
                w.writerows(self.failures)
        if self.probe_rows:
            keys = list({k: None for r in self.probe_rows for k in r})
            with open(self.out / f"gref_probe_{self.entry}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, keys)
                w.writeheader()
                w.writerows(self.probe_rows)
        if self.probe_norms is not None:
            np.save(self.out / f"gref_norms_{self.entry}.npy", self.probe_norms.numpy())
        self.info["n_failures"] = len(self.failures)
        (self.out / f"bounded_info_{self.entry}_{self.arm}.json").write_text(json.dumps(self.info, indent=1, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--num-diffusion-samples", type=int, default=1)
    p.add_argument("--cap", type=float, default=CAP_C, help="frozen at 0.40 A; overridable only for technical checks")
    p.add_argument("--g-ref-json", default=str(ROOT / "stage6/results/g_ref.json"))
    p.add_argument("--guide-fraction", type=float, default=0.3)
    p.add_argument("--shuffle-seed", type=int, default=20261229)
    p.add_argument("--runner-yaml", default=str(ROOT / "cpu_inference.yml"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--msa-glob")
    p.add_argument("--probe-gradient", action="store_true",
                   help="SS4 calibration: with --arm unguided, record ||G_i|| at the first guided "
                        "step and displace nothing. INTENDED to leave sampling unchanged; verified "
                        "only by stage6/zero_guidance_control.py")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    row, truth = find_entry(a.entry, None, None)
    d = np.load(truth, allow_pickle=True)
    rel = d["rel_1.4"].astype(float)
    target = torch.tensor(np.clip(np.nan_to_num(rel), 0, 1), dtype=torch.float64)
    scored = torch.tensor(d["mask"].astype(bool) & d["resolved"].astype(bool) & ~np.isnan(rel))

    g_ref = None
    if a.arm in ("bounded", "shuffled"):
        gp = Path(a.g_ref_json)
        if not gp.exists():
            sys.exit(f"arm {a.arm} needs the frozen g_ref at {gp}; run the SS4 calibration first "
                     f"(status: missing_g_ref)")
        g_ref = float(json.loads(gp.read_text())["g_ref"])

    shuffle_note = None
    if a.arm == "shuffled":
        # Same permutation semantics as accessfold.controls.shuffled: values permuted AMONG scored
        # residues only, so the profile keeps its distribution and only its assignment is destroyed.
        idx = np.flatnonzero(scored.numpy())
        seed = int(hashlib.sha256(f"{a.entry}:{a.shuffle_seed}".encode()).hexdigest()[:8], 16)
        perm = np.random.default_rng(seed).permutation(idx.size)
        vals = target.numpy().copy()
        vals[idx] = vals[idx[perm]]
        target = torch.tensor(vals, dtype=torch.float64)
        shuffle_note = dict(shuffle_seed=a.shuffle_seed, derived_seed=seed, n_scored=int(idx.size),
                            n_moved=int((idx[perm] != idx).sum()))
        print(f"shuffled arm: targets permuted among {idx.size} scored residues "
              f"({shuffle_note['n_moved']} moved, derived seed {seed})")

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chain = {"molecule_type": "protein", "chain_ids": ["A"], "sequence": row.sequence}
    # Both cached locations are searched, as stage6/smoke_cost.py does: the Stage 3 candidate tree and
    # the Stage 6 MSA cache. Looking in only the first made 5 development proteins appear MSA-less when
    # their MSAs were simply in the other directory.
    sha_seq = hashlib.sha256(row.sequence.encode()).hexdigest()
    msa = (glob.glob(MSA_GLOB.format(sha=sha_seq))
           + glob.glob(str(MSA_CACHE / f"{sha_seq}.npz"))
           + glob.glob(a.msa_glob or ""))
    if not msa:
        sys.exit("no cached Stage 3 MSA for this sequence (status: missing_msa); pass --msa-glob")
    chain["main_msa_file_paths"] = [msa[0]]
    query = out / f"query_{a.entry}.json"
    query.write_text(json.dumps({"queries": {a.entry: {"chains": [chain]}}}))
    runner = yaml.safe_load(Path(a.runner_yaml).read_text())
    runner.setdefault("experiment_settings", {}).update(seeds=a.seeds, skip_existing=False,
                                                        use_msa_server=False, use_templates=False)
    runner_path = out / "runner.yml"
    runner_path.write_text(yaml.safe_dump(runner, sort_keys=False))

    torch.set_num_threads(a.threads)
    t = get_reference(1.4)
    masa = torch.tensor(np.asarray(t.lookup(np.array([ONE_TO_THREE[c] for c in AA])), dtype=float))

    guide = BoundedGuidance(a.arm, target, scored, out, a.entry, row.sequence, g_ref, a.cap,
                            a.guide_fraction, probe_gradient=a.probe_gradient)
    guide.model = build_model(masa)
    guide.shuffle_note = shuffle_note

    from openfold3.core.model.structure.diffusion_module import DiffusionModule, SampleDiffusion
    dm_init, sd_init = DiffusionModule.__init__, SampleDiffusion.__init__

    def dm_with_hook(self, *args, **kwargs):
        dm_init(self, *args, **kwargs)
        self.register_forward_hook(guide, with_kwargs=True)

    def sd_with_hook(self, *args, **kwargs):
        sd_init(self, *args, **kwargs)
        self.register_forward_pre_hook(guide.capture_sampler, with_kwargs=True)

    DiffusionModule.__init__ = dm_with_hook          # attached for EVERY arm, unguided included, so the
    SampleDiffusion.__init__ = sd_with_hook          # code path is identical and only the update differs

    from openfold3.run_openfold import cli
    cli.main(args=["predict", "--query-json", str(query), "--output-dir", str(out / "structures"),
                   "--runner-yaml", str(runner_path), "--use-msa-server", "False",
                   "--use-templates", "False",
                   "--num-diffusion-samples", str(a.num_diffusion_samples)], standalone_mode=False)
    guide.save()
    applied = [r for r in guide.rows if r.get("applied")]
    print(f"\narm {a.arm}: {len(guide.rows)} step records, {len(applied)} applied, "
          f"{len(guide.failures)} failures")
    if applied:
        mx = max(r["dx_max"] for r in applied)
        print(f"  achieved per-residue displacement: max {mx:.4f} A (cap {a.cap} A), "
              f"mean-of-moved {np.mean([r['dx_mean'] for r in applied]):.4f} A, "
              f"at cap {np.mean([r['n_at_cap'] for r in applied]):.1f} residues/step, "
              f"zero-gradient {np.mean([r['n_zero_grad'] for r in applied]):.1f} residues/step")
        print(f"  L_sum over the guided window: {applied[0]['loss_before']:.5f} -> {applied[-1]['loss_after']:.5f}")
    print("NO structural outcome was computed or scored by this script.")


if __name__ == "__main__":
    main()
