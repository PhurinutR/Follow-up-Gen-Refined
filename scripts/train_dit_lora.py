#!/usr/bin/env python3
"""Supervised LoRA fine-tuning of the DiT for Follow-up-Gen.

Sequence: clean history latents (frames 0..T-1) + noisy target latent (frame T).
Token-replace applies to ALL history frames (the DiT forward gets
n_history_frames=T). Flow-matching velocity loss on the target frame only,
plus the anti-copy loss bundle (weights in cfg['losses']).

Single-GPU plain PyTorch loop (LoRA on a frozen bf16 base fits in 80GB;
ZeRO sharding is a no-op on one device). Run:
  python scripts/train_dit_lora.py --config configs/base.yaml
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import LatentSequenceDataset
from followupgen.logging_utils import slice_panel, vae_panel
from followupgen.losses import LossBundle
from followupgen.model import (build_4ch_vae, build_dit, build_mask_head, decode_4ch,
                               inject_lora, save_lora_kohya)
from followupgen.rope import build_rope_freqs
from followupgen.textenc import TextConditioner

VAE_SCALING = 0.476986
ROPE_DIM_LIST = [16, 56, 56]  # HYVideo-T/2: head_dim 128 split over (t, h, w)
PATCH = 2
LAT_H = LAT_W = 30            # 240 / 8 (VAE)


def sample_t(bs: int, shift: float, device):
    """Logit-normal timestep sampling with SD3-style shift (matches the original)."""
    t = torch.sigmoid(torch.randn(bs, device=device))
    t = shift * t / (1 + (shift - 1) * t)
    return t.clamp(1e-3, 1 - 1e-3)


def lr_at(step, base_lr, warmup, max_steps):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    p = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * p))


def main():
    args = config_argparser("Follow-up-Gen DiT LoRA training").parse_args()
    cfg = load_config(args.config, args.override)
    dc, tc = cfg["dit"], cfg["dit"]["train"]
    device = "cuda"
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])

    out_dir = os.path.join(cfg["paths"]["output_dir"], "dit_lora")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    dataset = LatentSequenceDataset(
        cfg["data"]["manifest_train"],
        cfg["data"]["latent_root"], n_slices=cfg["data"]["n_slices"], seed=tc["seed"],
        slice_stride=cfg["data"].get("slice_stride", 1))
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=4, drop_last=True)

    model = build_dit(cfg, device=device)
    dit_weight = os.path.join(cfg["paths"]["model_base"],
                              "hunyuan-video-i2v-720p/transformers/mp_rank_00_model_states.pt")
    state = torch.load(dit_weight, map_location="cpu")
    model.load_state_dict(state.get("module", state), strict=True)
    del state
    model = inject_lora(model, rank=dc["lora_rank"])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"DiT loaded. Trainable (LoRA) params: {n_train/1e6:.1f}M")
    if tc.get("gradient_checkpoint", True):
        model.base_model.model.gradient_checkpoint = True

    conditioner = TextConditioner(cfg, device=device)

    vae = None
    head = None
    need_vae = (cfg["losses"].get("w_traj_dice", 0) > 0 or cfg["losses"].get("w_traj_vol", 0) > 0
                or tc.get("log_images_every", 0) > 0)
    if need_vae:
        vae, _, _ = build_4ch_vae(cfg, device=device, trainable=False)
        vae = vae.to(torch.float16)
        head = build_mask_head(cfg, device=device, trainable=False)
    loss_fn = LossBundle(cfg, vae=vae, mask_head=head, scaling_factor=VAE_SCALING, device=device)

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=tc["lr"], weight_decay=0.0)

    writer = SummaryWriter(os.path.join(out_dir, "tb"))
    log_img_every = tc.get("log_images_every", 100)

    grid = LAT_H // PATCH  # 15
    step = 0
    resume_from = tc.get("resume_from")
    if resume_from:
        from followupgen.model import load_lora_kohya
        import re
        m = re.search(r"global_step(\d+)", resume_from)
        assert m, f"resume_from must point to a global_step<N> dir: {resume_from}"
        model = load_lora_kohya(model, os.path.join(resume_from, "pytorch_lora_kohaya_weights.safetensors"), device=device)
        opt_state = torch.load(os.path.join(resume_from, "optimizer.pt"), map_location=device)
        opt.load_state_dict(opt_state)
        step = int(m.group(1))
        print(f"Resumed from {resume_from} at step {step}")
    t0 = time.time()
    done = False
    while not done:
        for batch in loader:
            lr = lr_at(step, tc["lr"], tc["warmup_steps"], tc["max_steps"])
            for g in opt.param_groups:
                g["lr"] = lr

            hist = batch["history_latents"].to(device).float() * VAE_SCALING   # [1,T,16,30,30]
            x1 = batch["target_latent"].to(device).float() * VAE_SCALING       # [1,16,30,30]

            # Curriculum: image losses (flow, grad) from step 0; copy/trajectory
            # terms ramp in from aux_start_step over ramp_steps.
            cur = cfg["losses"].get("curriculum", {})
            cur_start, cur_ramp = cur.get("aux_start_step", 0), cur.get("ramp_steps", 500)
            if cur_start > 0:
                aux_scale = float(np.clip((step - cur_start) / max(1, cur_ramp), 0.0, 1.0))
                loss_fn.set_curriculum_scale(aux_scale)
            else:
                aux_scale = 1.0
            n_hist = hist.shape[1]
            hist = hist.permute(0, 2, 1, 3, 4)                                 # [1,16,T,30,30]

            t = sample_t(1, dc["flow_shift"], device)
            noise = torch.randn_like(x1)
            xt_target = (1 - t.view(-1, 1, 1, 1)) * x1 + t.view(-1, 1, 1, 1) * noise
            ut = noise - x1
            xt = torch.cat([hist, xt_target.unsqueeze(2)], dim=2)              # [1,16,T+1,30,30]

            days = batch["days"][0].tolist()
            freqs_cos, freqs_sin = build_rope_freqs(
                ROPE_DIM_LIST, n_hist + 1, grid, grid, days=days,
                mode=dc["rope_time_mode"], day_scale=dc["day_scale"], device=device)

            pil = [Image.fromarray(
                (batch["mllm_image"][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8))]
            cond = conditioner.encode([batch["prompt"][0]], pil_images=pil)

            guidance = torch.tensor([dc["embedded_cfg_scale"] * 1000.0], device=device)
            dtype = torch.bfloat16 if dc["precision"] == "bf16" else torch.float16

            with torch.autocast("cuda", dtype=dtype, enabled=(dc["precision"] != "fp32")):
                out = model(
                    xt.to(dtype), t * 1000.0,
                    text_states=cond["text_states"].to(dtype),
                    text_mask=cond["text_mask"],
                    text_states_2=cond["text_states_2"].to(dtype),
                    freqs_cos=freqs_cos, freqs_sin=freqs_sin,
                    guidance=guidance, n_history_frames=n_hist,
                )["x"]
            pred_v = out[:, :, -1].float()                                     # [1,16,30,30]
            pred_x0 = xt_target - t.view(-1, 1, 1, 1) * pred_v

            loss, terms = loss_fn(
                pred_v, ut, pred_x0, x1,
                hist[:, :, -1], batch["gt_mask"].to(device),
                batch["last_hist_mask"].to(device), step=step)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            step += 1

            writer.add_scalar("lr", lr, step)
            writer.add_scalar("loss/aux_scale", aux_scale, step)
            for k, v in terms.items():
                writer.add_scalar(f"loss/{k}", v, step)

            if log_img_every and step % log_img_every == 0 and vae is not None:
                with torch.no_grad():
                    r_pred = decode_4ch(vae, head, pred_x0, VAE_SCALING)[0]    # [4,240,240]
                    r_gt = decode_4ch(vae, head, x1, VAE_SCALING)[0]
                    hist_img = torch.from_numpy(
                        batch["last_hist_img"][0].numpy()).to(device)          # [3,240,240]
                    top = make_grid([slice_panel(hist_img[i]) for i in range(3)],
                                    nrow=4, padding=2, pad_value=0.5)
                    writer.add_image("sample/last_history", top, step)
                    writer.add_image("sample/pred_vs_gt", make_grid(
                        [vae_panel(r_pred), vae_panel(r_gt)], nrow=1, padding=4, pad_value=1.0), step)

            if step % tc["log_every"] == 0:
                print(f"step {step:6d} | lr {lr:.2e} | " +
                      " ".join(f"{k} {v:.4f}" for k, v in terms.items()) +
                      f" | {time.time()-t0:.0f}s")
            if step % tc["ckpt_every"] == 0 or step >= tc["max_steps"]:
                ckpt_dir = os.path.join(out_dir, f"checkpoints/global_step{step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                save_lora_kohya(model, os.path.join(ckpt_dir, "pytorch_lora_kohaya_weights.safetensors"))
                torch.save(opt.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
                print(f"saved {ckpt_dir}")
            if step >= tc["max_steps"]:
                done = True
                break

    writer.close()
    print(f"Training finished. TensorBoard: {out_dir}/tb")


if __name__ == "__main__":
    main()
