"""Integration check for gradient-through-denoiser guidance: apply the correction to the NOISY INPUT.

Where the correction belongs
----------------------------
The implemented guidance edits the denoiser's OUTPUT: the forward hook returns `output + disp`, so the
clean estimate x0 is moved and the sampler's own update carries that move forward (METHOD.md section 6).

This method is different and the correction belongs on the INPUT. We compute

    g_t = grad_{x_t} L_access( D_theta(x_t, t, cond) )          # through the accessibility model AND the denoiser
    x_t' = x_t - lambda * ghat                                   # ghat = g_t normalised to a declared per-atom RMS

and then let the sampler run its ordinary forward on x_t'. The denoiser's response to the corrected input
IS the correction; nothing is added to the output afterwards.

DOUBLE APPLICATION IS THE FAILURE MODE and is prevented by construction: this script runs the parent hook
with --step-rms 0, so the output path contributes an exactly-zero displacement, and that is asserted at
every guided step rather than assumed. Applying both the input correction and the output correction would
count the same gradient twice.

This is NOT a posterior score: no Sigma_t scaling and no likelihood term. It is the exact derivative of the
implemented V2-composed denoiser, used as a descent direction on the noisy state.

Strength
--------
--input-rms is a DECLARED target per-atom RMS displacement of x_t, with --cap-mult limiting any single
atom to cap_mult times that RMS. The norm ratio measured at one state does not determine the right strength
across sampling, so strength is swept over a small declared grid and never inferred from a single ratio.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide_diffusion as gd  # noqa: E402

FIRST_GUIDED_STEP = 140
SAMPLE = 0


def _plain(v):
    return gd.normal_tensor(v).detach() if torch.is_tensor(v) else v


class DenoiserInputGuidance(gd.AccessGuidance):
    """Parent hook (recording only, step_rms must be 0) plus an INPUT correction in a forward pre-hook."""

    input_rms = 0.0
    cap_mult = 3.0
    first_guided_step = FIRST_GUIDED_STEP
    in_grad = False

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.input_rows = []

    # ---- output path: must contribute nothing -------------------------------------------------------
    def __call__(self, module, args, kwargs, output):
        if self.in_grad:
            return None                       # our own forward inside the gradient computation
        before = output.detach().clone()
        out = super().__call__(module, args, kwargs, output)
        if out is not None:
            delta = float((out - before).abs().max())
            assert delta == 0.0, (
                f"output path applied a displacement of {delta:g} A at step {self.step - 1}; with --step-rms 0 "
                f"it must contribute exactly zero or the gradient is counted twice")
        return out

    # ---- input path: the correction -----------------------------------------------------------------
    def pre_hook(self, module, args, kwargs):
        # RE-ENTRY GUARD. This hook calls module(...) itself to get the gradient, which fires this same
        # pre-hook again -> unbounded recursion. The first version guarded only the forward hook and died
        # with "maximum recursion depth exceeded" at the first guided step.
        if self.in_grad:
            return None
        tau = self.step
        if self.ca_idx is None or tau < self.first_guided_step or not (self.input_rms > 0):
            return None                        # indices are built by the first forward hook; guide late only
        self.in_grad = True
        try:
            with torch.inference_mode(False), torch.enable_grad():
                kw = {k: _plain(v) for k, v in kwargs.items()}
                kw["batch"] = {k: _plain(v) for k, v in kwargs["batch"].items()}
                amask = _plain(kwargs["atom_mask"]).reshape(-1, kwargs["atom_mask"].shape[-1])[0].bool()
                x = _plain(kwargs["xl_noisy"]).clone().requires_grad_(True)
                kw["xl_noisy"] = x
                x0_before = module(**kw)
                loss_before = self.loss_atoms(x0_before[0, SAMPLE].double())
                (g,) = torch.autograd.grad(loss_before, x)
                g = (g[0, SAMPLE] if g.dim() == 4 else g).clone()
                g[~amask] = 0.0

                # declared strength: scale -g to the target per-atom RMS, then cap any single atom
                gn = g.pow(2).sum(-1).sqrt()
                rms = float(gn[amask].pow(2).mean().sqrt())
                if not (rms > 0):
                    return None
                d = -g * (self.input_rms / rms)
                dn = d.pow(2).sum(-1).sqrt()
                cap = self.cap_mult * self.input_rms
                over = dn > cap
                if bool(over.any()):
                    d[over] = d[over] * (cap / dn[over]).unsqueeze(-1)
                d[~amask] = 0.0

                requested = self.input_rms
                actual = float(d[amask].pow(2).sum(-1).mean().sqrt())
                x_new = _plain(kwargs["xl_noisy"]).clone()
                x_new[0, SAMPLE] = x_new[0, SAMPLE] + d
                x0_after = module(**{**kw, "xl_noisy": x_new})
                loss_after = self.loss_atoms(x0_after[0, SAMPLE].double())
                x0_shift = float((x0_after[0, SAMPLE] - x0_before[0, SAMPLE]).pow(2).sum(-1).mean().sqrt())
                geo = self.geometry(x0_after[0, SAMPLE].double()) if hasattr(self, "geometry") else {}

                self.input_rows.append(dict(
                    step=tau, sigma=float(kwargs["t"]), requested_input_rms=requested,
                    actual_input_rms=actual, n_atoms_capped=int(over.sum()),
                    x0_shift_rms=x0_shift, loss_before=float(loss_before), loss_after=float(loss_after),
                    dloss=float(loss_after) - float(loss_before),
                    **{k: v for k, v in (geo or {}).items() if isinstance(v, (int, float))}))

                kwargs = dict(kwargs)
                kwargs["xl_noisy"] = gd.normal_tensor(x_new)
                return (args, kwargs)
        finally:
            self.in_grad = False

    def save_input_log(self):
        out = ROOT / "stage6" / "results" / "denoiser_gradient"
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"integration_{self.entry}_rms{self.input_rms:g}.json"
        p.write_text(json.dumps(dict(entry=self.entry, input_rms=self.input_rms, cap_mult=self.cap_mult,
                                     first_guided_step=self.first_guided_step, rows=self.input_rows), indent=2))
        return p


def main():
    if "--test-failure-checks" in sys.argv:
        sys.exit(0 if test_failure_checks() else 1)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--input-rms", type=float, default=0.0,
                    help="declared target per-atom RMS displacement of the NOISY INPUT x_t, in Angstrom")
    ap.add_argument("--cap-mult", type=float, default=3.0)
    ap.add_argument("--first-guided-step", type=int, default=FIRST_GUIDED_STEP)
    known, rest = ap.parse_known_args()
    DenoiserInputGuidance.input_rms = known.input_rms
    DenoiserInputGuidance.cap_mult = known.cap_mult
    DenoiserInputGuidance.first_guided_step = known.first_guided_step

    built = {}
    orig = gd.AccessGuidance

    class Hooked(DenoiserInputGuidance):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            built["g"] = self

    gd.AccessGuidance = Hooked

    from openfold3.core.model.structure.diffusion_module import DiffusionModule
    dm_init = DiffusionModule.__init__

    def dm_with_pre(self, *a, **k):
        dm_init(self, *a, **k)
        g = built.get("g")
        if g is not None:
            self.register_forward_pre_hook(g.pre_hook, with_kwargs=True)

    DiffusionModule.__init__ = dm_with_pre
    sys.argv = [sys.argv[0]] + rest
    try:
        gd.main()
    finally:
        gd.AccessGuidance = orig
    report_run(built.get("g"))


def report_run(g):
    """Report the input-correction log, or an EXPLICIT failure. Separated from main() so the failure paths
    can be exercised by test_failure_checks() without running a prediction."""
    if g is None:
        print("\nINPUT-CORRECTION LOG  *** NO GUIDANCE OBJECT WAS BUILT *** this is a FAILURE.")
        return "no_object"
    if g.input_rows:
        import pandas as pd
        df = pd.DataFrame(g.input_rows)
        p = g.save_input_log()
        print(f"\nINPUT-CORRECTION LOG  {len(df)} guided steps {int(df.step.min())}-{int(df.step.max())}  -> {p}")
        print(f"  requested input RMS {g.input_rms:g} A   actual {df.actual_input_rms.mean():.4f} A "
              f"(atoms capped: {int(df.n_atoms_capped.sum())} total)")
        print(f"  clean-prediction shift from the input correction: {df.x0_shift_rms.mean():.4f} A per step")
        print(f"  L_access {df.loss_before.iloc[0]:.6f} -> {df.loss_before.iloc[-1]:.6f};  "
              f"mean per-step dloss from the correction {df.dloss.mean():+.3e}")
        return "ok"
    # Report the ACTUAL strength. An earlier version hardcoded "input_rms = 0" here, which reported a
    # silent failure at nonzero strength as a successful zero-strength control.
    if g.input_rms > 0:
        print(f"\nINPUT-CORRECTION LOG  *** NO GUIDED STEPS AT input_rms = {g.input_rms:g} ***  "
              f"expected steps >= {g.first_guided_step}; the pre-hook never ran or never appended. "
              f"This is a FAILURE, not a control.")
        return "suppressed_correction"
    print("\nINPUT-CORRECTION LOG  no guided steps; input_rms = 0, the zero-strength control.")
    return "zero_control"


def check_structure(path):
    """Gate for comparisons: a missing or empty output is a FAILURE, never a 'difference'. The first version
    compared hashes with a 'MISSING' sentinel, so three crashed runs were reported as differing from the
    baseline."""
    import os
    if path is None or not os.path.exists(path):
        return False, "*** NO STRUCTURE WRITTEN -- run failed, not a difference ***"
    if os.path.getsize(path) == 0:
        return False, "*** STRUCTURE FILE IS EMPTY -- run failed, not a difference ***"
    return True, "structure written"


def test_failure_checks():
    """Deliberately exercise every failure path. Each MUST report failure, not success."""
    import tempfile, os
    class Fake:
        def __init__(self, rms, rows): self.input_rms, self.input_rows, self.first_guided_step = rms, rows, 140
    results = []
    results.append(("suppressed nonzero correction", report_run(Fake(0.05, [])), "suppressed_correction"))
    results.append(("genuine zero-strength control", report_run(Fake(0.0, [])), "zero_control"))
    results.append(("no guidance object built", report_run(None), "no_object"))
    ok, msg = check_structure("/nonexistent/path/model.cif")
    print(f"\n  missing output      -> ok={ok}  {msg}")
    results.append(("missing output", f"ok={ok}", "ok=False"))
    with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as fh:
        empty = fh.name
    ok2, msg2 = check_structure(empty)
    print(f"  failed run (empty)  -> ok={ok2}  {msg2}")
    results.append(("failed run / empty output", f"ok={ok2}", "ok=False"))
    os.unlink(empty)
    print("\n  " + "-" * 70)
    allok = True
    for name, got, want in results:
        good = got == want
        allok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name:<32} -> {got}")
    print(f"  {'-'*70}\n  ALL FAILURE CHECKS BEHAVE AS FAILURES: {allok}")
    return allok


if __name__ == "__main__":
    main()
