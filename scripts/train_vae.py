#!/usr/bin/env python3
"""Fine-tune the image VAE + train the latent mask head.

Design (v2): the VAE handles only the 3 image modalities (3ch -> 16ch latent
-> 3ch). The tumor mask is predicted from the latent by a separate MaskHead
(conv net on the 30x30 latent grid). The mask loss is detached from the VAE
encoder by default (vae.train.mask_encoder_grad=false), so the image latent
quality can never be corrupted by the mask objective.

Losses: L1 + LPIPS + KL (image), weighted L1 + soft-Dice (mask).
Saves a combined {'vae','mask_head'} checkpoint.
"""
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import VAESliceDataset, read_jsonl
from followupgen.logging_utils import slice_panel, vae_panel
from followupgen.model import build_4ch_vae, build_mask_head
from torchvision.utils import make_grid


def soft_dice(pred01: torch.Tensor, gt01: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    inter = (pred01 * gt01).sum()
    return 1.0 - (2.0 * inter + eps) / (pred01.sum() + gt01.sum() + eps)


def main():
    args = config_argparser("Fine-tune image VAE + train mask head").parse_args()
    cfg = load_config(args.config, args.override)
    vc, tc = cfg["vae"], cfg["vae"]["train"]
    device = "cuda"

    torch.manual_seed(cfg["dit"]["train"]["seed"])

    manifest = read_jsonl(os.path.join(cfg["data"]["processed_dir"], "manifest_train.jsonl"))
    dataset = VAESliceDataset(manifest, cfg["data"]["data_root"],
                              n_slices=cfg["data"]["n_slices"],
                              tumor_slice_weight=tc.get("tumor_slice_weight", 0.0),
                              stats_cache=os.path.join(cfg["data"]["processed_dir"],
                                                       "tumor_slice_stats.json"))
    if dataset.sample_weights is not None:
        sampler = torch.utils.data.WeightedRandomSampler(
            dataset.sample_weights, num_samples=len(dataset), replacement=True)
        loader = DataLoader(dataset, batch_size=tc["batch_size"], sampler=sampler,
                            num_workers=2, drop_last=True)
    else:
        loader = DataLoader(dataset, batch_size=tc["batch_size"], shuffle=False,
                            num_workers=2, drop_last=True)

    vae, s_ratio, t_ratio = build_4ch_vae(cfg, device=device, trainable=True)
    head = build_mask_head(cfg, device=device, trainable=True)
    n_vae = sum(p.numel() for p in vae.parameters())
    n_head = sum(p.numel() for p in head.parameters())
    print(f"VAE: spatial_compression={s_ratio}, params={n_vae/1e6:.1f}M | "
          f"MaskHead params={n_head/1e6:.2f}M")

    lpips_fn = None
    if tc["lpips_weight"] > 0:
        import lpips
        lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": list(vae.parameters()), "lr": tc["lr"]},
            {"params": list(head.parameters()), "lr": tc.get("mask_lr", 1e-4)},
        ], lr=tc["lr"], weight_decay=0.0)
    class_w = torch.tensor(tc.get("class_weights", [1.0, 30.0, 30.0, 30.0, 30.0]),
                           device=device)

    out_dir = os.path.join(cfg["paths"]["output_dir"], "vae")
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(out_dir, "tb"))
    log_img_every = tc.get("log_images_every", 200)

    # Fixed reference slice for comparable monitoring: the tumor-richest slice
    # of the first scan that contains tumor.
    fixed_item = None
    for i in range(len(dataset)):
        item = dataset[i]
        if (item["mask"] > -1).sum() > 50:
            fixed_item = item
            break
    if fixed_item is None:
        fixed_item = dataset[0]
    print(f"Fixed reference: {fixed_item['patient_id']}/{fixed_item['timepoint']}"
          f"/slice {fixed_item['slice_idx']}")

    step = 0
    t0 = time.time()
    done = False
    while not done:
        for batch in loader:
            x = batch["image"].to(device).unsqueeze(2)       # [B,3,1,240,240]
            # GT labels {0..4} recovered from the normalized mask.
            labels = ((batch["mask"].to(device) + 1) / 2 * 4).round().long()  # [B,240,240]

            posterior = vae.encode(x).latent_dist
            z = posterior.sample()
            r_img = vae.decode(z).sample                     # [B,3,1,240,240]

            z_head = z if tc.get("mask_encoder_grad", False) else z.detach()
            logits = head(z_head).squeeze(2)                 # [B,4,240,240]
            probs = torch.softmax(logits.float(), dim=1)

            l_l1 = F.l1_loss(r_img, x)
            l_kl = posterior.kl().mean()
            l_ce = F.cross_entropy(logits, labels, weight=class_w)
            gt01 = (labels > 0).float()
            tumor_prob = probs[:, 1:].sum(dim=1)             # [B,240,240]
            l_dice = soft_dice(tumor_prob, gt01)

            loss_img = l_l1 + tc["kl_weight"] * l_kl
            l_lpips = None
            if lpips_fn is not None:
                l_lpips = lpips_fn(r_img.squeeze(2), x.squeeze(2)).mean()
                loss_img = loss_img + tc["lpips_weight"] * l_lpips
            loss_mask = tc["mask_ce_weight"] * l_ce + tc["mask_dice_weight"] * l_dice
            loss = loss_img + loss_mask

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

            writer.add_scalar("loss/total", loss.item(), step)
            writer.add_scalar("loss/l1_img", l_l1.item(), step)
            writer.add_scalar("loss/kl", l_kl.item(), step)
            writer.add_scalar("loss/ce_mask", l_ce.item(), step)
            writer.add_scalar("loss/dice_mask", l_dice.item(), step)
            if l_lpips is not None:
                writer.add_scalar("loss/lpips", l_lpips.item(), step)
            writer.add_scalar("lr", opt.param_groups[0]["lr"], step)
            # Dice on tumor-bearing slices only (the scalar that actually matters).
            tum = gt01.view(gt01.shape[0], -1).sum(1) > 50
            if tum.any():
                inter = (tumor_prob[tum] * gt01[tum]).sum()
                writer.add_scalar("loss/dice_tumor", float(
                    1.0 - (2 * inter + 1.0) / (tumor_prob[tum].sum() + gt01[tum].sum() + 1.0)), step)

            if step % log_img_every == 0:
                with torch.no_grad():
                    fx = fixed_item["image"].to(device).unsqueeze(0).unsqueeze(2)
                    fm = fixed_item["mask"].to(device).unsqueeze(0)
                    zf = vae.encode(fx).latent_dist.mode()
                    rf_img = vae.decode(zf).sample
                    rf_lbl = head.labels(zf)                    # [1,1,240,240] argmax
                top = make_grid([slice_panel(fx[0, i, 0]) for i in range(3)]
                                + [slice_panel(fm[0])], nrow=4, padding=2, pad_value=0.5)
                bot = make_grid([slice_panel(rf_img[0, i, 0]) for i in range(3)]
                                + [slice_panel(rf_lbl[0, 0].float() / 4.0 * 2 - 1)],
                                nrow=4, padding=2, pad_value=0.5)
                writer.add_image("recon/input_vs_recon_fixed",
                                 make_grid([top, bot], nrow=1, padding=4, pad_value=1.0), step)

            if step % tc["log_every"] == 0:
                print(f"step {step:6d} | loss {loss.item():.4f} | img {l_l1.item():.4f} "
                      f"| ce {l_ce.item():.4f} | dice {l_dice.item():.4f} "
                      f"| kl {l_kl.item():.2f} | {time.time()-t0:.0f}s")
            if step % tc["save_every"] == 0 or step >= tc["max_steps"]:
                torch.save({"vae": vae.state_dict(), "mask_head": head.state_dict()},
                           os.path.join(out_dir, f"vae_mask_step{step}.pt"))
            if step >= tc["max_steps"]:
                done = True
                break

    writer.close()
    print(f"Done. Final checkpoint: {out_dir}/vae_mask_step{step}.pt | TensorBoard: {out_dir}/tb")


if __name__ == "__main__":
    main()
