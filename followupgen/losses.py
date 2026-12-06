"""Anti-copy loss bundle for Follow-up-Gen DiT training.

Terms (each weight in cfg['losses']; weight 0 disables -> ablation 4):
  flow      - flow-matching velocity MSE on the target frame (always on)
  copy      - copy-hinge: penalize the prediction being closer to the last
              history frame than the ground truth is (anti copy-paste)
  grad      - latent gradient-difference (spatial finite differences) vs GT
              (anti-blur)
  traj_dice - decode the predicted x0 latent with the frozen VAE, soft-Dice on
              the mask channel vs GT tumor mask (differentiable, pixel space)
  traj_vol  - tumor volume-delta consistency: |(V_pred - V_hist) - (V_gt - V_hist)|
"""
import torch
import torch.nn.functional as F


def soft_dice_from_mask01(pred01: torch.Tensor, gt01: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    inter = (pred01 * gt01).sum(dim=(-2, -1))
    return (1.0 - (2.0 * inter + eps) / (pred01.sum(dim=(-2, -1)) + gt01.sum(dim=(-2, -1)) + eps)).mean()


class LossBundle:
    def __init__(self, cfg: dict, vae=None, mask_head=None, scaling_factor: float = 0.476986,
                 device: str = "cuda"):
        self.w = cfg["losses"]
        self._base_w = dict(self.w)     # pristine weights for curriculum scaling
        self.vae = vae                      # frozen image VAE (for image panels only)
        self.mask_head = mask_head          # latent -> mask decoder (for trajectory terms)
        self.scaling_factor = scaling_factor
        self.device = device
        self.decode_every = int(self.w.get("traj_decode_every", 1))
        for m in (self.vae, self.mask_head):
            if m is not None:
                m.requires_grad_(False)
                m.eval()

    def set_curriculum_scale(self, s: float):
        """Scale the anti-copy / trajectory terms by s in [0,1] (curriculum ramp-in).
        Flow and grad terms are always fully on."""
        for k in ("w_copy", "w_traj_dice", "w_traj_vol"):
            self.w[k] = self._base_w.get(k, 0.0) * s

    def decode_mask01(self, latent_scaled: torch.Tensor) -> torch.Tensor:
        """Latent (scaled) [B,16,30,30] -> predicted tumor prob [B,240,240].

        Gradient flows to the latent; mask head weights stay frozen.
        """
        z = (latent_scaled / self.scaling_factor).unsqueeze(2)
        return self.mask_head.tumor_prob(z).squeeze(2).float()

    def __call__(self, pred_v, target_v, pred_x0, gt_x0, last_hist_x0,
                 gt_mask, last_hist_mask, step: int = 0):
        """All latents are scaled (DiT space). pred_x0 = xt - t*pred_v (t=1: noise).

        gt_mask / last_hist_mask: uint8 label slices [B,240,240].
        """
        terms = {}
        loss = 0.0

        l_flow = F.mse_loss(pred_v.float(), target_v.float())
        terms["flow"] = l_flow.item()
        loss = loss + self.w["w_flow"] * l_flow

        if self.w.get("w_copy", 0) > 0:
            d_pred = (pred_x0.float() - last_hist_x0.float()).flatten(1).norm(dim=1)
            d_gt = (gt_x0.float() - last_hist_x0.float()).flatten(1).norm(dim=1)
            l_copy = F.relu(d_gt - d_pred).mean()
            terms["copy"] = l_copy.item()
            loss = loss + self.w["w_copy"] * l_copy

        if self.w.get("w_grad", 0) > 0:
            dx_p = pred_x0[..., 1:] - pred_x0[..., :-1]
            dx_g = gt_x0[..., 1:] - gt_x0[..., :-1]
            dy_p = pred_x0[..., 1:, :] - pred_x0[..., :-1, :]
            dy_g = gt_x0[..., 1:, :] - gt_x0[..., :-1, :]
            l_grad = F.l1_loss(dx_p.float(), dx_g.float()) + F.l1_loss(dy_p.float(), dy_g.float())
            terms["grad"] = l_grad.item()
            loss = loss + self.w["w_grad"] * l_grad

        do_traj = (self.w.get("w_traj_dice", 0) > 0 or self.w.get("w_traj_vol", 0) > 0) \
            and self.mask_head is not None and (step % self.decode_every == 0)
        if do_traj:
            pred_mask01 = self.decode_mask01(pred_x0)
            gt01 = (gt_mask > 0).float().to(pred_mask01.device)
            if self.w.get("w_traj_dice", 0) > 0:
                l_dice = soft_dice_from_mask01(pred_mask01, gt01)
                terms["traj_dice"] = l_dice.item()
                loss = loss + self.w["w_traj_dice"] * l_dice
            if self.w.get("w_traj_vol", 0) > 0:
                # Volumes as fractions of slice area (scale-robust).
                v_pred = pred_mask01.mean(dim=(-2, -1))
                v_gt = gt01.mean(dim=(-2, -1)).float()
                v_hist = (last_hist_mask > 0).float().to(pred_mask01.device).mean(dim=(-2, -1))
                l_vol = (((v_pred - v_hist) - (v_gt - v_hist)).abs()
                         / (v_gt + v_hist + 1e-2)).mean()
                terms["traj_vol"] = l_vol.item()
                loss = loss + self.w["w_traj_vol"] * l_vol

        terms["total"] = loss.item()
        return loss, terms
