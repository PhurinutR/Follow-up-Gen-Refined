"""Shared sampling for Follow-up-Gen: denoise only the target frame T.

Flow-matching Euler sampler (velocity parametrization, t: 1 -> 0), matching the
training convention x_t = (1-t)*x1 + t*noise, ut = noise - x1. History frames
stay clean and are re-concatenated every step (token-replace conditioning).

A stochastic variant (noise injection + Gaussian log-prob tracking) is used by
GRPO post-training (DDPO/Flow-GRPO style).
"""
import numpy as np
import torch
from PIL import Image

from .rope import build_rope_freqs

ROPE_DIM_LIST = [16, 56, 56]
GRID = 15  # 240 / 8 (VAE) / 2 (patchify)


def shifted_sigmas(n_steps: int, shift: float):
    s = torch.linspace(1, 0, n_steps + 1)
    s = shift * s / (1 + (shift - 1) * s)  # SD3 time shift
    return s


@torch.no_grad()
def build_conditioning(conditioner, prompt: str, mllm_img_np: np.ndarray, cfg: dict):
    """mllm_img_np: [3,240,240] uint8 RGB of the most recent history slice."""
    pil = [Image.fromarray(np.ascontiguousarray(mllm_img_np.transpose(1, 2, 0)))]
    return conditioner.encode([prompt], pil_images=pil)


def dit_forward(model, xt, t_val, cond, freqs_cos, freqs_sin, cfg, n_hist, dtype):
    guidance = torch.tensor([cfg["dit"]["embedded_cfg_scale"] * 1000.0], device=xt.device)
    with torch.autocast("cuda", dtype=dtype, enabled=(cfg["dit"]["precision"] != "fp32")):
        out = model(
            xt.to(dtype), torch.tensor([t_val * 1000.0], device=xt.device),
            text_states=cond["text_states"].to(dtype),
            text_mask=cond["text_mask"],
            text_states_2=cond["text_states_2"].to(dtype),
            freqs_cos=freqs_cos, freqs_sin=freqs_sin,
            guidance=guidance, n_history_frames=n_hist,
        )["x"]
    return out[:, :, -1].float()  # velocity of the target frame [B,16,30,30]


@torch.no_grad()
def sample_target(model, cond, hist, days, cfg, seed=0, n_steps=50, shift=7.0):
    """Deterministic Euler sampling of the target frame.

    hist: [1,16,T,30,30] scaled clean history latents. Returns x0 [1,16,30,30].
    """
    device = hist.device
    dtype = torch.bfloat16 if cfg["dit"]["precision"] == "bf16" else torch.float16
    n_hist = hist.shape[2]
    freqs_cos, freqs_sin = build_rope_freqs(
        ROPE_DIM_LIST, n_hist + 1, GRID, GRID, days=days,
        mode=cfg["dit"]["rope_time_mode"], day_scale=cfg["dit"]["day_scale"], device=device)
    g = torch.Generator(device).manual_seed(seed)
    x = torch.randn(1, 16, 2 * GRID, 2 * GRID, device=device, generator=g)

    sigmas = shifted_sigmas(n_steps, shift)
    for i in range(n_steps):
        xt = torch.cat([hist, x.unsqueeze(2)], dim=2)
        v = dit_forward(model, xt, sigmas[i].item(), cond, freqs_cos, freqs_sin, cfg, n_hist, dtype)
        x = x + (sigmas[i + 1] - sigmas[i]).item() * v
    return x


def sample_target_stochastic(model, cond, hist, days, cfg, seed=0, n_steps=20, shift=7.0,
                             noise_level=0.3, noises=None, grad=False, ref_model=None):
    """SDE sampler with per-step Gaussian log-probs (for GRPO).

    If `noises` (list of tensors, len n_steps) is given, those noises are reused
    (log-prob recomputation pass). If `ref_model` is given, its log-probs are
    also returned (frozen reference policy for the KL term).
    Returns (x0, logprobs[list], noises[list], ref_logprobs[list or None]).
    """
    device = hist.device
    dtype = torch.bfloat16 if cfg["dit"]["precision"] == "bf16" else torch.float16
    n_hist = hist.shape[2]
    freqs_cos, freqs_sin = build_rope_freqs(
        ROPE_DIM_LIST, n_hist + 1, GRID, GRID, days=days,
        mode=cfg["dit"]["rope_time_mode"], day_scale=cfg["dit"]["day_scale"], device=device)
    g = torch.Generator(device).manual_seed(seed)
    x = torch.randn(1, 16, 2 * GRID, 2 * GRID, device=device, generator=g)

    sigmas = shifted_sigmas(n_steps, shift)
    logprobs, ref_logprobs, used_noises = [], [] if ref_model is None else [], []
    kl_analytic = [] if ref_model is not None else None
    for i in range(n_steps):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            xt = torch.cat([hist, x.unsqueeze(2)], dim=2)
            v = dit_forward(model, xt, sigmas[i].item(), cond, freqs_cos, freqs_sin, cfg, n_hist, dtype)
            dt = (sigmas[i + 1] - sigmas[i]).item()
            mean = x + dt * v
            std = noise_level * (abs(dt) ** 0.5) + 1e-8
            if noises is not None:
                eps = noises[i]
            else:
                eps = torch.randn(x.shape, device=device, generator=g)
            used_noises.append(eps.detach())
            x_next = mean + std * eps
            lp = torch.distributions.Normal(mean, std).log_prob(x_next).sum(dim=(-3, -2, -1)).mean()
            logprobs.append(lp if grad else lp.detach())
            if ref_model is not None:
                with torch.no_grad():
                    v_ref = dit_forward(ref_model, xt.detach(), sigmas[i].item(), cond,
                                        freqs_cos, freqs_sin, cfg, n_hist, dtype)
                    mean_ref = x.detach() + dt * v_ref
                    lp_ref = torch.distributions.Normal(mean_ref, std).log_prob(
                        x_next.detach()).sum(dim=(-3, -2, -1)).mean()
                    # Analytic KL(policy||ref) for two Gaussians with equal sigma:
                    # 0.5 * ||mean - mean_ref||^2 / std^2 — honest display value.
                    kl_step = 0.5 * (((mean.detach() - mean_ref) / std) ** 2).sum(dim=(-3, -2, -1)).mean()
                ref_logprobs.append(lp_ref.detach())
                kl_analytic.append(kl_step.detach() if not grad else kl_step)
            # DDPO convention: each step is an independent policy step; the state
            # is detached so per-step graphs are independent (per-step backward works).
            x = x_next.detach()
    return x, logprobs, used_noises, ref_logprobs, kl_analytic
