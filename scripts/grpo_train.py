#!/usr/bin/env python3
"""GRPO post-training of the DiT LoRA policy (Flow-GRPO / DDPO style).

Per training case: K stochastic rollouts of the sampling chain (noise injection
+ per-step Gaussian log-probs), rewards from decoded predictions vs GT,
group-relative advantages, then a PPO-clip update on the LoRA parameters with
log-probs recomputed under grad using the stored rollout noises.

Start from the supervised LoRA checkpoint: --override dit.lora_ckpt=<path>.
Skip this stage entirely for the no-GRPO ablation.
"""
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predict import load_dit_with_lora  # scripts/ is on sys.path
from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import LatentSequenceDataset
from followupgen.grpo import rollout_rewards
from followupgen.logging_utils import rollout_panel, vae_panel
from followupgen.model import build_4ch_vae, build_mask_head, decode_4ch, save_lora_kohya
from followupgen.sampling import build_conditioning, sample_target_stochastic
from followupgen.textenc import TextConditioner

VAE_SCALING = 0.476986


@torch.no_grad()
def decode_vol(vae, head, x0):
    return decode_4ch(vae, head, x0, VAE_SCALING)[0].float()  # [4,240,240]


def main():
    args = config_argparser("Follow-up-Gen GRPO post-training").parse_args()
    cfg = load_config(args.config, args.override)
    gc = cfg["grpo"]
    assert gc.get("enabled", True), "grpo.enabled=false — nothing to do (no-GRPO ablation)."
    device = "cuda"
    torch.manual_seed(cfg["dit"]["train"]["seed"])

    out_dir = os.path.join(cfg["paths"]["output_dir"], "grpo")
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(out_dir, "tb"))
    log_img_every = gc.get("log_images_every", 10)

    dataset = LatentSequenceDataset(
        cfg["data"]["manifest_train"], cfg["data"]["latent_root"],
        n_slices=cfg["data"]["n_slices"], seed=cfg["dit"]["train"]["seed"])
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)

    model = load_dit_with_lora(cfg, device)
    model.base_model.model.gradient_checkpoint = True
    model.train()
    # Frozen reference policy (same supervised LoRA) for the KL term — keeps the
    # policy from drifting off what supervised training learned.
    ref_model = None
    if gc.get("kl_beta", 0.0) > 0:
        ref_model = load_dit_with_lora(cfg, device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.to("cpu")   # stays on CPU except during the rollout phase
        print(f"Reference policy loaded for KL penalty (kl_beta={gc['kl_beta']})")
    conditioner = TextConditioner(cfg, device=device)
    vae, _, _ = build_4ch_vae(cfg, device=device, trainable=False)
    vae = vae.to(torch.float16)
    head = build_mask_head(cfg, device=device, trainable=False)

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=gc["lr"])
    lora_params = [p for p in model.parameters() if p.requires_grad]

    K, S = gc["rollouts"], gc["infer_steps"]
    shift = cfg["inference"]["flow_shift"]
    max_iter = gc.get("max_iter", 100)
    save_every = gc.get("save_every", 20)

    step = 0
    t0 = time.time()
    done = False
    while not done:
        for batch in loader:
            hist = batch["history_latents"].to(device).float() * VAE_SCALING
            hist = hist.permute(0, 2, 1, 3, 4)                       # [1,16,T,30,30]
            days = batch["days"][0].tolist()
            cond = build_conditioning(
                conditioner, batch["prompt"][0],
                (batch["mllm_image"][0].numpy() * 255).astype(np.uint8), cfg)

            gt_img = batch["gt_img"][0].to(device)                   # [3,240,240] in [-1,1]
            gt_mask = batch["gt_mask"][0].float().to(device)
            last_img = batch["last_hist_img"][0].to(device)
            last_mask = batch["last_hist_mask"][0].float().to(device)

            # ---- Rollouts (no grad) ----
            # Reference policy is only needed here; keep it on CPU during the
            # grad-heavy update phase to stay within VRAM.
            if ref_model is not None:
                ref_model.to(device)
            rollouts = []
            for k in range(K):
                x0, lps, noises, ref_lps, kl_ana = sample_target_stochastic(
                    model, cond, hist.to(torch.bfloat16), days, cfg,
                    seed=1000 * step + k, n_steps=S, shift=shift,
                    noise_level=gc["noise_level"], grad=False, ref_model=ref_model)
                pred_vol = decode_vol(vae, head, x0)
                r, parts = rollout_rewards(pred_vol, gt_img, gt_mask, last_img, last_mask,
                                           gc["reward"])
                rollouts.append({"noises": noises, "old_lps": lps, "ref_lps": ref_lps,
                                 "kl_ana": kl_ana, "reward": r, "parts": parts,
                                 "pred_vol": pred_vol})
            if ref_model is not None:
                ref_model.to("cpu")
                torch.cuda.empty_cache()

            rewards = torch.tensor([r_["reward"] for r_ in rollouts], device=device)
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

            # ---- PPO update (recompute log-probs with grad) ----
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            kl_acc = 0.0
            for k, ro in enumerate(rollouts):
                _, new_lps, _, _, _ = sample_target_stochastic(
                    model, cond, hist.to(torch.bfloat16), days, cfg,
                    seed=1000 * step + k, n_steps=S, shift=shift,
                    noise_level=gc["noise_level"], noises=ro["noises"], grad=True)
                for i, lp_new in enumerate(new_lps):
                    lp_old = ro["old_lps"][i]
                    ratio = torch.exp(lp_new - lp_old)
                    a = adv[k]
                    surr = torch.min(ratio * a, ratio.clamp(1 - gc["clip_eps"], 1 + gc["clip_eps"]) * a)
                    step_loss = -(surr) / (K * S)
                    # KL(policy || ref) penalty, k1 estimator: mean(logπθ - logπref)
                    if ref_model is not None:
                        kl = gc["kl_beta"] * (lp_new - ro["ref_lps"][i]) / (K * S)
                        step_loss = step_loss + kl
                        kl_acc += float(kl)
                    step_loss.backward()
                    loss_acc += float(step_loss)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            step += 1

            r_mean = rewards.mean().item()
            writer.add_scalar("reward/mean", r_mean, step)
            writer.add_scalar("reward/std", rewards.std().item(), step)
            writer.add_scalar("loss", loss_acc, step)
            if ref_model is not None:
                kl_ana_mean = float(torch.stack(
                    [ro["kl_ana"][i] for ro in rollouts for i in range(S)]).mean())
            else:
                kl_ana_mean = 0.0
            writer.add_scalar("kl_analytic", kl_ana_mean, step)
            writer.add_scalar("kl", kl_acc, step)
            for name in rollouts[0]["parts"]:
                writer.add_scalar(f"reward_parts/{name}",
                                  np.mean([ro["parts"][name] for ro in rollouts]), step)
            if step % log_img_every == 0:
                # One row per rollout (t1c|t1n|t2f|mask), last row = GT.
                gt_vol4 = torch.cat([gt_img, (gt_mask / 4.0 * 2 - 1).unsqueeze(0)], 0)
                writer.add_image("rollouts/pred_rows_gt_last",
                                 rollout_panel([ro["pred_vol"] for ro in rollouts] + [gt_vol4]), step)
            if step % 1 == 0:
                print(f"iter {step:4d} | reward {r_mean:.4f} | adv_std {adv.std().item():.3f} "
                      f"| loss {loss_acc:.4f} | kl {kl_acc:.4f} | kl_ana {kl_ana_mean:.6f} "
                      f"| parts {rollouts[0]['parts']} | {time.time()-t0:.0f}s")
            if step % save_every == 0 or step >= max_iter:
                ckpt_dir = os.path.join(out_dir, f"checkpoints/grpo_step{step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                save_lora_kohya(model, os.path.join(ckpt_dir, "pytorch_lora_kohaya_weights.safetensors"))
                print(f"saved {ckpt_dir}")
            if step >= max_iter:
                done = True
                break

    writer.close()
    print(f"GRPO finished. TensorBoard: {out_dir}/tb")


if __name__ == "__main__":
    main()
