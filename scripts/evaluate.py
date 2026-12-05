#!/usr/bin/env python3
"""Evaluate on the test split with TaDiff-Net-parity metrics.

For each test sequence: predict the target frame, then compute metrics on the
top-3 tumor slices (TaDiff-Net protocol): SSIM, MAE, PSNR, Dice@0.25/0.5/0.75,
RAVD, plus copy-gap and volume-delta error. Writes per-case rows and an
aggregate summary to CSV.

Ablation runs: point --config at configs/ablations/<name>.yaml (and set
dit.lora_ckpt to the checkpoint trained with the same config).
"""
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predict import load_dit_with_lora, load_sequence_inputs
from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import read_jsonl
from followupgen.metrics import MetricsCalculator, top_k_tumor_slices, copy_gap
from followupgen.model import build_4ch_vae, build_mask_head, decode_4ch
from followupgen.sampling import build_conditioning, sample_target
from followupgen.textenc import TextConditioner

VAE_SCALING = 0.476986


@torch.no_grad()
def main():
    args = config_argparser("Follow-up-Gen evaluation").parse_args()
    cfg = load_config(args.config, args.override)
    device = "cuda"
    ic = cfg["inference"]

    entries = read_jsonl(cfg["data"]["manifest_test"])
    if ic.get("max_sequences"):
        entries = entries[:ic["max_sequences"]]

    model = load_dit_with_lora(cfg, device)
    conditioner = TextConditioner(cfg, device=device)
    vae, _, _ = build_4ch_vae(cfg, device=device, trainable=False)
    vae = vae.to(torch.float16)
    head = build_mask_head(cfg, device=device, trainable=False)
    calc = MetricsCalculator(device=device)

    out_dir = cfg["paths"]["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    tag = cfg.get("eval_tag") or os.path.splitext(os.path.basename(args.config))[0]
    csv_path = os.path.join(out_dir, f"eval_{tag}.csv")

    rows = []
    for entry in entries:
        pid, tgt_tp = entry["patient_id"], entry["timepoints"][entry["target_idx"]]
        hist, imgs, days, prompt, scales = load_sequence_inputs(cfg, entry)
        tgt_masks = np.load(os.path.join(cfg["data"]["latent_root"], pid, tgt_tp, "masks.npy"),
                            mmap_mode="r")
        top_slices = top_k_tumor_slices(np.asarray(tgt_masks), k=3)
        hist_t = torch.from_numpy(hist.transpose(1, 2, 0, 3, 4)).to(device) * VAE_SCALING
        dtype = torch.bfloat16 if cfg["dit"]["precision"] == "bf16" else torch.float16

        cond = None
        for s in top_slices:
            cond = build_conditioning(conditioner, prompt, np.asarray(imgs[s]), cfg)
            x0 = sample_target(model, cond, hist_t[s:s + 1].to(dtype), days, cfg,
                               seed=ic["seed"], n_steps=ic["infer_steps"], shift=ic["flow_shift"])
            pred = decode_4ch(vae, head, x0, VAE_SCALING)[0].float()  # [4,240,240]

            gt_img = torch.from_numpy(np.asarray(imgs[s]).astype(np.float32) / 127.5 - 1.0).to(device)
            last_imgs = np.load(os.path.join(cfg["data"]["latent_root"], pid,
                                             entry["timepoints"][entry["target_idx"] - 1],
                                             "imgs.npy"), mmap_mode="r")
            last_img = torch.from_numpy(np.asarray(last_imgs[s]).astype(np.float32) / 127.5 - 1.0).to(device)
            pred_mask01 = ((pred[3] + 1) / 2).clamp(0, 1)
            gt_mask = torch.from_numpy((np.asarray(tgt_masks[s]) > 0).astype(np.int64)).to(device)

            m = calc.calculate_metrics(pred[:3], gt_img, pred_mask01, gt_mask)
            m["copy_gap"] = copy_gap(pred[:3], last_img, gt_img)
            m["patient_id"] = pid
            m["target"] = tgt_tp
            m["slice"] = int(s)
            m["day_offset"] = days[-1]
            rows.append(m)
            print(f"{pid}/{tgt_tp}/s{s}: ssim {m['ssim']:.3f} mae {m['mae']:.4f} "
                  f"dice50 {m['dice_50']:.3f} copy_gap {m['copy_gap']:.4f}")

    keys = [k for k in rows[0] if k not in ("patient_id", "target")]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["patient_id", "target"] + keys)
        w.writeheader()
        w.writerows(rows)
        agg = {k: f"{np.mean([r[k] for r in rows]):.4f}±{np.std([r[k] for r in rows]):.4f}"
               for k in keys if k != "slice"}
        w.writerow({"patient_id": "MEAN±STD", "target": "", **agg})
    print(f"\nAggregate: {agg}\nWrote {csv_path}")


if __name__ == "__main__":
    main()
