"""Phase 1 feasibility: does the gradient of L_access flow back THROUGH the denoiser to its noisy input?

The implemented guidance (METHOD.md section 6) differentiates L_access with respect to the DETACHED clean
estimate x0: `grad_x0 L(x0)`. This probe computes a different object,

    g_t = d/d(x_t) of L_access( D_theta(x_t, t, conditioning) )

so the gradient passes through the accessibility model AND the denoiser. Weights are frozen throughout; this
is inference-time conditioning, not training, and nothing is updated.

What this measures and what it does NOT:
  * It is the exact derivative of the IMPLEMENTED V2-composed denoiser. It is not a true-SASA gradient (V2 is
    a learned surrogate, Stage 5) and it is not an exact posterior score (no Sigma_t scaling, no likelihood
    term -- see Phase 1 deliverable, sampler integration is deliberately NOT attempted here).
  * Phase 1 answers "are the gradients finite, nonzero, correct and affordable". A pass is a statement about
    plumbing, NOT evidence that guidance helps. Section 2.16's oracle ceiling (-0.0075 A under PERFECT
    information) bounds what better optimisation of this signal can buy.

Run with --step-rms 0 so the parent hook records but applies nothing: the trajectory stays unguided and the
probe reads a clean, reproducible state. The probe fires once, at --probe-step.

Augmentation: centre_random_augmentation runs in the sampler loop BEFORE the denoiser call, so by the time
this hook fires x_noisy is already augmented. Every finite difference perturbs that same x_noisy, so the
augmentation is held fixed by construction and never varies between the paired evaluations.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide_diffusion as gd  # noqa: E402

PROBE_STEP = 160          # late but nonfinal: sigma ~ 1.02, 40 steps remain, and gamma == 0 there so the
                          # sampler injects no noise -- the finite differences are exactly reproducible.
SAMPLE = 0
FD_EPS = (1e-3, 1e-2, 5e-2, 1e-1, 5e-1)
SEED = 0


def _nonreference(v):
    """A non-inference, detached copy of a tensor; anything else passes through."""
    if torch.is_tensor(v):
        return gd.normal_tensor(v).detach()
    return v


class DenoiserGradientProbe(gd.AccessGuidance):
    """Parent hook, plus a one-shot gradient-through-denoiser probe at a chosen step."""

    probe_step = PROBE_STEP
    probe_done = False
    in_probe = False
    report = None

    def __call__(self, module, args, kwargs, output):
        if self.in_probe:                       # re-entering our own forward: do not recurse, do not log
            return None
        out = super().__call__(module, args, kwargs, output)
        if (not self.probe_done) and self.step - 1 == self.probe_step:
            self.in_probe = True
            try:
                self.run_probe(module, kwargs, output)
            finally:
                self.in_probe = False
                self.probe_done = True
        return out

    # ------------------------------------------------------------------------------------------------
    def run_probe(self, module, kwargs, output):
        t_sigma = float(kwargs["t"])
        rep = dict(probe_step=self.probe_step, sigma=t_sigma, sample=SAMPLE)
        torch.manual_seed(SEED)

        with torch.inference_mode(False), torch.enable_grad():
            kw = {k: _nonreference(v) for k, v in kwargs.items()}
            kw["batch"] = {k: _nonreference(v) for k, v in kwargs["batch"].items()}
            # Frozen conditioning stays detached, as the brief allows; only x_t carries grad.
            x = _nonreference(kwargs["xl_noisy"]).clone().requires_grad_(True)
            kw["xl_noisy"] = x
            amask = _nonreference(kwargs["atom_mask"]).reshape(-1, kwargs["atom_mask"].shape[-1])[0].bool()

            # ---- 1. detached baseline: grad of L wrt the clean estimate, what the project already does ----
            x0_detached = _nonreference(output)[0, SAMPLE].double()
            l_detached, g_detached = self.gradient_atoms(x0_detached)
            rep["loss_detached_x0"] = l_detached
            rep["g_detached_rms"] = float(g_detached[amask].pow(2).sum(-1).mean().sqrt())

            # ---- 2. composed: forward through the denoiser with grad, then one backward ----
            t0, m0 = time.time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            x0 = module(**kw)
            fwd_s = time.time() - t0
            loss = self.loss_atoms(x0[0, SAMPLE].double())
            t1 = time.time()
            (g,) = torch.autograd.grad(loss, x)      # vector-Jacobian product; no full Jacobian is formed
            bwd_s = time.time() - t1
            peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

            g = g[0, SAMPLE] if g.dim() == 4 else g
            g = g.clone()
            g[~amask] = 0.0                           # padded atoms excluded from every statistic below

            rep["loss_composed"] = float(loss)
            rep["loss_matches_detached"] = abs(float(loss) - l_detached) < 1e-6
            rep["grad_finite"] = bool(torch.isfinite(g).all())
            rep["grad_nonzero_atoms"] = int((g.abs().sum(-1) > 0).sum())
            rep["n_real_atoms"] = int(amask.sum())
            rep["g_composed_rms"] = float(g[amask].pow(2).sum(-1).mean().sqrt())
            rep["g_composed_max"] = float(g[amask].abs().max())
            rep["forward_s"], rep["backward_s"] = fwd_s, bwd_s
            rep["peak_rss_mb"] = peak_mb
            rep["rss_growth_mb"] = (peak_mb - m0 / 1024.0)

            # how different is the composed direction from the detached one?
            a, b = g[amask].flatten().double(), g_detached[amask].flatten().double()
            rep["cos_composed_vs_detached"] = float(
                torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))
            rep["norm_ratio_composed_over_detached"] = float(a.norm() / (b.norm() + 1e-30))

            # ---- 3. directional finite-difference check, identical conditioning and augmentation ----
            d = -g / (g.norm() + 1e-30)               # descent direction
            gdotd = float((g[amask] * d[amask]).sum())
            rep["directional_derivative_analytic"] = gdotd
            fd = []
            for eps in FD_EPS:
                lp = float(self.loss_atoms(module(**{**kw, "xl_noisy": x.detach() + eps * d})[0, SAMPLE].double()))
                lm = float(self.loss_atoms(module(**{**kw, "xl_noisy": x.detach() - eps * d})[0, SAMPLE].double()))
                central = (lp - lm) / (2 * eps)
                fd.append(dict(eps=eps, loss_plus=lp, loss_minus=lm,
                               fd_directional=central,
                               rel_err=abs(central - gdotd) / (abs(gdotd) + 1e-30),
                               descent_lowers_loss=lp < rep["loss_composed"]))
            rep["fd"] = fd
            best = min(fd, key=lambda r: r["rel_err"])
            rep["fd_best_rel_err"] = best["rel_err"]
            rep["fd_best_eps"] = best["eps"]
            rep["descent_lowers_loss_any"] = any(r["descent_lowers_loss"] for r in fd)

        self.report = rep
        out_dir = ROOT / "stage6" / "results" / "denoiser_gradient"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{getattr(self, 'entry', 'unknown')}_step{self.probe_step}"
        (out_dir / f"probe_{tag}.json").write_text(json.dumps(rep, indent=2))
        print("\n" + "=" * 92, flush=True)
        print(f"GRADIENT-THROUGH-DENOISER PROBE  step {self.probe_step}  sigma {t_sigma:.4f}  sample {SAMPLE}")
        print("=" * 92)
        print(f"  loss (composed)            {rep['loss_composed']:.8f}   "
              f"matches detached-x0 loss: {rep['loss_matches_detached']}")
        print(f"  gradients finite           {rep['grad_finite']}")
        print(f"  atoms with nonzero grad    {rep['grad_nonzero_atoms']} / {rep['n_real_atoms']} real atoms")
        print(f"  |g| composed  (RMS, max)   {rep['g_composed_rms']:.3e}  {rep['g_composed_max']:.3e}")
        print(f"  |g| detached  (RMS)        {rep['g_detached_rms']:.3e}")
        print(f"  cos(composed, detached)    {rep['cos_composed_vs_detached']:+.4f}")
        print(f"  |composed| / |detached|    {rep['norm_ratio_composed_over_detached']:.4f}")
        print(f"  forward {rep['forward_s']:.2f} s   backward {rep['backward_s']:.2f} s   "
              f"peak RSS {rep['peak_rss_mb']:.0f} MB")
        print(f"\n  directional derivative, analytic: {gdotd:+.6e}")
        for r in fd:
            print(f"    eps {r['eps']:<6g} central FD {r['fd_directional']:+.6e}  "
                  f"rel err {r['rel_err']:.3e}   -grad lowers loss: {r['descent_lowers_loss']}")
        print(f"\n  best rel err {rep['fd_best_rel_err']:.3e} at eps {rep['fd_best_eps']:g};  "
              f"descent lowers loss at some eps: {rep['descent_lowers_loss_any']}")
        print("=" * 92 + "\n", flush=True)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--probe-step", type=int, default=PROBE_STEP)
    known, rest = ap.parse_known_args()
    DenoiserGradientProbe.probe_step = known.probe_step
    gd.AccessGuidance = DenoiserGradientProbe          # guide_diffusion builds the hook from this name
    sys.argv = [sys.argv[0]] + rest
    gd.main()


if __name__ == "__main__":
    main()
