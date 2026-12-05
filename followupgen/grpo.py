"""GRPO rewards for Follow-up-Gen rollouts.

Reward = weighted sum of:
  mae       - negative MAE of predicted image channels vs GT (normalized space)
  dice      - soft Dice of the predicted mask channel vs GT tumor mask
  anticopy  - negative copy-hinge: penalizes predictions closer to the last
              history frame than the GT is (decoded pixel space)
  traj      - negative tumor volume-delta error vs the historical trajectory
"""
import torch


def rollout_rewards(pred_vol, gt_img_norm, gt_mask, last_hist_img_norm, last_hist_mask, weights):
    """All inputs numpy-free torch tensors on GPU.

    pred_vol: [4,240,240] normalized prediction (3 image channels in [-1,1], mask in [-1,1]).
    gt_img_norm: [3,240,240] normalized GT image channels.
    gt_mask / last_hist_mask: [240,240] float {0..3} labels.
    last_hist_img_norm: [3,240,240].
    """
    r = {}
    pred_img = pred_vol[:3]
    r["mae"] = -(pred_img - gt_img_norm).abs().mean()

    pred_mask01 = ((pred_vol[3] + 1) / 2).clamp(0, 1)
    gt01 = (gt_mask > 0).float()
    inter = (pred_mask01 * gt01).sum()
    r["dice"] = (2 * inter + 1.0) / (pred_mask01.sum() + gt01.sum() + 1.0)

    d_pred = (pred_img - last_hist_img_norm).abs().mean()
    d_gt = (gt_img_norm - last_hist_img_norm).abs().mean()
    r["anticopy"] = -torch.relu(d_gt - d_pred)

    v_pred = pred_mask01.mean()
    v_gt = gt01.mean()
    v_hist = (last_hist_mask > 0).float().mean()
    r["traj"] = -(((v_pred - v_hist) - (v_gt - v_hist)).abs() / (v_gt + v_hist + 1e-2))

    total = (weights["w_mae"] * r["mae"] + weights["w_dice"] * r["dice"]
             + weights["w_anticopy"] * r["anticopy"] + weights["w_traj"] * r["traj"])
    return total, {k: float(v) for k, v in r.items()}
