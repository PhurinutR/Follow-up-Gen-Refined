"""Day-offset RoPE for Follow-up-Gen.

The original pipeline builds the temporal RoPE axis from integer frame indices
(meshgrid). Here the temporal axis instead uses the *rebased follow-up days*
(real-valued, e.g. [0, 56, 128]) scaled by `day_scale`, so the attention can
see the true elapsed time between scans. Spatial axes stay integer meshgrids.

`dit.rope_time_mode: frame_index` restores the original behavior (ablation).
"""
import torch

from hyvideo.modules.posemb_layers import get_1d_rotary_pos_embed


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

    Args:
        rope_dim_list: e.g. [16, 56, 56] (temporal, h, w dims; sum = head_dim).
        n_frames: number of latent frames (history + target).
        h, w: latent patch grid (15, 15 for 240px slices with 8x VAE + patch 2).
        days: list of rebased day offsets (len n_frames) or None.
        mode: 'day_offset' uses days * day_scale; 'frame_index' uses 0..n_frames-1.
    """
    if mode == "day_offset":
        assert days is not None, "day_offset mode requires rebased days"
        t_pos = torch.tensor(days, dtype=torch.float32) * day_scale
    else:
        t_pos = torch.arange(n_frames, dtype=torch.float32)
    h_pos = torch.arange(h, dtype=torch.float32)
    w_pos = torch.arange(w, dtype=torch.float32)

    grid = torch.meshgrid(t_pos, h_pos, w_pos, indexing="ij")
    cos_parts, sin_parts = [], []
    for i, dim in enumerate(rope_dim_list):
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
