#!/usr/bin/env python3
"""Fine-tune the causal 3D VAE for MRI: 3-channel input, 4-channel output.

Image mode only: input is [B, 3, 1, 240, 240] (t1c/t1n/t2f, T=1, no temporal
compression); reconstruction target is 4 channels — the 3 modalities plus the
tumor mask. Losses: L1 + LPIPS on image channels, weighted L1 + soft-Dice on
the mask channel, small KL.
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
from followupgen.model import build_4ch_vae
from torchvision.utils import make_grid


def soft_dice(pred01: torch.Tensor, gt01: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    inter = (pred01 * gt01).sum()
    return 1.0 - (2.0 * inter + eps) / (pred01.sum() + gt01.sum() + eps)


def main():
    args = config_argparser("Fine-tune 4-channel VAE").parse_args()
    cfg = load_config(args.config, args.override)
    vc, tc = cfg["vae"], cfg["vae"]["train"]
    device = "cuda"

    torch.manual_seed(cfg["dit"]["train"]["seed"])

    manifest = read_jsonl(os.path.join(cfg["data"]["processed_dir"], "manifest_train.jsonl"))
    dataset = VAESliceDataset(manifest, cfg["data"]["data_root"], n_slices=cfg["data"]["n_slices"])
    # Sequential sampler keeps slices of the same scan together (volume cache friendly);
    # use a small shuffle of scan order by randomizing batch composition instead.
    loader = DataLoader(dataset, batch_size=tc["batch_size"], shuffle=False,
                        num_workers=2, drop_last=True)

    vae, s_ratio, t_ratio = build_4ch_vae(cfg, device=device, trainable=True)
    print(f"VAE: spatial_compression={s_ratio}, time_compression={t_ratio}, "
          f"params={sum(p.numel() for p in vae.parameters())/1e6:.1f}M")

    lpips_fn = None
    if tc["lpips_weight"] > 0:
        import lpips
        lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(vae.parameters(), lr=tc["lr"], weight_decay=0.0)

    out_dir = os.path.join(cfg["paths"]["output_dir"], "vae")
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(out_dir, "tb"))
    log_img_every = tc.get("log_images_every", 200)

    step = 0
    t0 = time.time()
    done = False
    while not done:
        for batch in loader:
            x = batch["image"].to(device).unsqueeze(2)       # [B,3,1,240,240] input
            x_mask = batch["mask"].to(device).unsqueeze(1).unsqueeze(2)  # [B,1,1,240,240] target
            x_img = x

            posterior = vae.encode(x).latent_dist
            z = posterior.sample()
            recon = vae.decode(z).sample                     # [B,4,1,240,240]
            r_img, r_mask = recon[:, :3], recon[:, 3:4]

            l_l1 = F.l1_loss(r_img, x_img)
            l_mask = F.l1_loss(r_mask, x_mask, reduction="none")
            # Emphasize tumor voxels (mask > background, i.e. normalized > -1).
            w = torch.where(x_mask > -1.0, 10.0, 1.0)
            l_mask = (l_mask * w).mean()
            gt01 = (x_mask > -1.0).float()
            pr01 = ((r_mask + 1.0) / 2.0).clamp(0, 1)
            l_dice = soft_dice(pr01, gt01)
            l_kl = posterior.kl().mean()

            loss = (l_l1 + tc["mask_l1_weight"] * l_mask + tc["mask_dice_weight"] * l_dice
                    + tc["kl_weight"] * l_kl)
            l_lpips = None
            if lpips_fn is not None:
                l_lpips = lpips_fn(r_img.squeeze(2), x_img.squeeze(2)).mean()
                loss = loss + tc["lpips_weight"] * l_lpips

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

            writer.add_scalar("loss/total", loss.item(), step)
            writer.add_scalar("loss/l1_img", l_l1.item(), step)
            writer.add_scalar("loss/l1_mask", l_mask.item(), step)
            writer.add_scalar("loss/dice_mask", l_dice.item(), step)
            writer.add_scalar("loss/kl", l_kl.item(), step)
            if l_lpips is not None:
                writer.add_scalar("loss/lpips", l_lpips.item(), step)
            writer.add_scalar("lr", opt.param_groups[0]["lr"], step)

            if step % log_img_every == 0:
                # Top row: input (t1c|t1n|t2f) + GT mask. Bottom: recon (3ch + mask).
                top = make_grid([slice_panel(x[0, i, 0]) for i in range(3)]
                                + [slice_panel(x_mask[0, 0, 0])], nrow=4, padding=2, pad_value=0.5)
                bot = vae_panel(recon[0, :, 0])
                writer.add_image("recon/input_vs_recon", make_grid([top, bot], nrow=1,
                                 padding=4, pad_value=1.0), step)

            if step % tc["log_every"] == 0:
                print(f"step {step:6d} | loss {loss.item():.4f} | l1 {l_l1.item():.4f} "
                      f"| mask {l_mask.item():.4f} | dice {l_dice.item():.4f} "
                      f"| kl {l_kl.item():.2f} | {time.time()-t0:.0f}s")
            if step % tc["save_every"] == 0 or step >= tc["max_steps"]:
                torch.save(vae.state_dict(), os.path.join(out_dir, f"vae_4ch_step{step}.pt"))
            if step >= tc["max_steps"]:
                done = True
                break

    writer.close()
    print(f"Done. Final checkpoint: {out_dir}/vae_4ch_step{step}.pt | TensorBoard: {out_dir}/tb")


if __name__ == "__main__":
    main()
