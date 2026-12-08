"""Day-offset RoPE for Follow-up-Gen.

The original pipeline builds the temporal RoPE axis from integer frame indices
(meshgrid). Here the temporal axis instead uses the *rebased follow-up days*
(real-valued, e.g. [0, 56, 128]) scaled by `day_scale`, so the attention can
see the true elapsed time between scans. Spatial axes stay integer meshgrids.

`dit.rope_time_mode: frame_index` restores the original behavior (ablation).
"""
import torch

from hyvideo.modules.posemb_layers import get_1d_rotary_pos_embed


def _riflex_freqs(dim: int, pos: torch.Tensor, theta: float):
    """RIFLEx frequency adjustment (temporal axis): components whose rotation
    over the position range exceeds 0.9 of a full period are capped so they
    never complete a period — preventing RoPE periodic repetition at large
    day offsets. Same principle as the original pipeline's >192-frame fix."""
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)
    )
    L = float(pos.max() - pos.min()) if pos.numel() > 0 else 1.0
    L = max(L, 1e-6)
    cap = 0.9 * 2 * torch.pi / L
    for j in range(freqs.numel()):
        if freqs[j] * L > 0.9 * 2 * torch.pi:
            freqs[j] = cap
    return freqs


def build_rope_freqs(
    rope_dim_list,
    n_frames: int,
    h: int,
    w: int,
    days=None,
    mode: str = "day_offset",
    day_scale: float = 0.05,
    theta: float = 256.0,
    device=None,
):
    """Build (freqs_cos, freqs_sin) of shape [n_frames*h*w, head_dim].

    mode:
      'day_offset'        - temporal positions = days * day_scale (plain RoPE)
      'day_offset_riflex' - same positions, but frequency components that would
                          repeat over the position range are capped below one
                          period (RIFLEx fix for large day offsets)
      'frame_index'       - integer positions 0..n_frames-1 (ablation)
    """
    if mode in ("day_offset", "day_offset_riflex"):
        assert days is not None, "day_offset mode requires rebased days"
        t_pos = torch.tensor(days, dtype=torch.float32) * day_scale
    else:
        t_pos = torch.arange(n_frames, dtype=torch.float32)
    h_pos = torch.arange(h, dtype=torch.float32)
    w_pos = torch.arange(w, dtype=torch.float32)

    grid = torch.meshgrid(t_pos, h_pos, w_pos, indexing="ij")
    cos_parts, sin_parts = [], []
    for i, dim in enumerate(rope_dim_list):
        if mode == "day_offset_riflex" and i == 0:
            freqs_j = _riflex_freqs(dim, t_pos, theta)
            angles = torch.outer(grid[i].reshape(-1), freqs_j)
            cos_i = angles.cos().repeat_interleave(2, dim=1)
            sin_i = angles.sin().repeat_interleave(2, dim=1)
        else:
            cos_i, sin_i = get_1d_rotary_pos_embed(
                dim, grid[i].reshape(-1), theta=theta, use_real=True,
            )
        cos_parts.append(cos_i)
        sin_parts.append(sin_i)
    freqs_cos = torch.cat(cos_parts, dim=1)
    freqs_sin = torch.cat(sin_parts, dim=1)
    if device is not None:
        freqs_cos, freqs_sin = freqs_cos.to(device), freqs_sin.to(device)
    return freqs_cos, freqs_sin
