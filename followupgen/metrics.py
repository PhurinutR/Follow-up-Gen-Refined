"""Evaluation metrics matching TaDiff-Net's protocol.

TaDiff-Net (src/evaluation/metrics.py) uses: SSIM (win 11, sigma 1.5,
data_range 255, 3 channels), MAE on [-1,1]-clamped images, PSNR (255 range),
Dice at thresholds 0.25/0.5/0.75, RAVD (relative absolute volume difference),
on the top-3 tumor slices per case. We add copy-gap and volume-delta error.
"""
import numpy as np
import torch
from torchmetrics import MeanAbsoluteError, PeakSignalNoiseRatio

from .ssim import SSIM


def dice_at(pred: torch.Tensor, gt: torch.Tensor, threshold: float = 0.5) -> float:
    """Binary Dice with threshold binarization (TaDiff-Net's Dice(threshold=t) semantics)."""
    p = (pred >= threshold).bool()
    g = (gt >= threshold).bool()
    inter = (p & g).sum().float()
    denom = p.sum() + g.sum()
    return float((2 * inter + 1e-8) / (denom + 1e-8))


def ravd(pred: torch.Tensor, truth: torch.Tensor, threshold: float = 0.5):
    """Relative absolute volume difference (TaDiff-Net definition)."""
    pred_b = (pred.cpu().numpy() >= threshold).astype(bool)
    truth_b = (truth.cpu().numpy() >= threshold).astype(bool)
    v1 = np.count_nonzero(pred_b) + 1
    v2 = np.count_nonzero(truth_b) + 1
    return (v1 - v2) / float(v2), v1 - 1


class MetricsCalculator:
    """Drop-in equivalent of TaDiff-Net's MetricsCalculator."""

    def __init__(self, device: str = "cuda", dice_thresholds=(0.25, 0.5, 0.75)):
        self.device = device
        self.dice_thresholds = dice_thresholds
        self.mae = MeanAbsoluteError().to(device)
        self.psnr = PeakSignalNoiseRatio().to(device)
        self.ssim = SSIM(win_size=11, win_sigma=1.5, data_range=255,
                         size_average=True, channel=3).to(device)

    @staticmethod
    def _clamp_255(x):
        return ((x.clamp(-1, 1) + 1) * 127.5).type(torch.uint8)

    def calculate_metrics(self, pred_img, gt_img, pred_mask, gt_mask):
        """pred/gt_img: [3,H,W] in [-1,1]; pred_mask: [H,W] probs in [0,1]; gt_mask: [H,W] binary."""
        metrics = {}
        metrics["ssim"] = float(self.ssim(
            self._clamp_255(pred_img).unsqueeze(0), self._clamp_255(gt_img).unsqueeze(0)))
        metrics["mae"] = float(self.mae(pred_img.clamp(-1, 1), gt_img.clamp(-1, 1)))
        metrics["psnr"] = float(self.psnr(
            self._clamp_255(pred_img).unsqueeze(0), self._clamp_255(gt_img).unsqueeze(0)))
        for t in self.dice_thresholds:
            key = f"dice_{int(t * 100)}"
            metrics[key] = dice_at(pred_mask, gt_mask, threshold=t)
            metrics[f"ravd_{int(t * 100)}"], _ = ravd(pred_mask, gt_mask, threshold=t)
        return metrics


def top_k_tumor_slices(masks: np.ndarray, k: int = 3):
    """masks: [n_slices,H,W] labels. Returns indices of top-k slices by tumor volume."""
    vols = (masks > 0).sum(axis=(1, 2))
    order = np.argsort(vols)[::-1]
    return order[:k].tolist()


def copy_gap(pred_img, last_hist_img, gt_img):
    """MAE(pred, last) - MAE(gt, last); near 0 = copying as much as GT does,
    positive = model changes MORE than GT, negative = model copies MORE than GT."""
    d_pred = (pred_img - last_hist_img).abs().mean()
    d_gt = (gt_img - last_hist_img).abs().mean()
    return float(d_pred - d_gt)
