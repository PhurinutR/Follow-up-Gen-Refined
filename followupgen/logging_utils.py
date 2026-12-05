"""TensorBoard image helpers."""
import torch
from torchvision.utils import make_grid


def to_img3(t: torch.Tensor) -> torch.Tensor:
    """[H,W] or [C,H,W] tensor (any range) -> [3,H,W] float in [0,1] for display."""
    t = t.detach().float().cpu()
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    lo, hi = t.min(), t.max()
    if hi - lo > 1e-6:
        t = (t - lo) / (hi - lo)
    return t.clamp(0, 1)


def slice_panel(t_2d: torch.Tensor) -> torch.Tensor:
    """A single-channel [-1,1] slice -> [3,H,W] in [0,1] (fixed range, not min-max)."""
    return to_img3(((t_2d + 1) / 2).clamp(0, 1))


def vae_panel(x_4ch: torch.Tensor) -> torch.Tensor:
    """[4,H,W] VAE-space slice -> [3,H,W] row: t1c | t1n | t2f | mask."""
    panels = [slice_panel(x_4ch[i]) for i in range(x_4ch.shape[0])]
    return make_grid(panels, nrow=len(panels), padding=2, pad_value=0.5)


def rollout_panel(vols: list) -> torch.Tensor:
    """List of [4,H,W] prediction volumes -> grid with one row per rollout."""
    rows = [vae_panel(v) for v in vols]
    return make_grid(rows, nrow=1, padding=4, pad_value=1.0)
