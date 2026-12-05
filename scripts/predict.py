#!/usr/bin/env python3
"""Inference: predict the future follow-up MRI (t1c, t1n, t2f + tumor mask).

For each sequence in the (test) manifest, denoises frame T for every slice
(or every `slice_stride`-th slice), decodes with the 4-ch VAE, inverse
normalizes, and saves 4 NIfTI volumes assembled over slices.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import read_jsonl
from followupgen.data.mri_io import (MODALITIES, denormalize_image, denormalize_mask,
                                     MASK_MAX_LABEL)
from followupgen.model import (build_4ch_vae, build_dit, build_mask_head, decode_4ch,
                               inject_lora, load_lora_kohya)
from followupgen.sampling import build_conditioning, sample_target
from followupgen.textenc import TextConditioner

VAE_SCALING = 0.476986


def load_dit_with_lora(cfg, device="cuda"):
    model = build_dit(cfg, device=device)
    dit_weight = os.path.join(cfg["paths"]["model_base"],
                              "hunyuan-video-i2v-720p/transformers/mp_rank_00_model_states.pt")
    state = torch.load(dit_weight, map_location="cpu")
    model.load_state_dict(state.get("module", state), strict=True)
    del state
    model = inject_lora(model, rank=cfg["dit"]["lora_rank"])
    lora_ckpt = cfg["dit"].get("lora_ckpt")
    if lora_ckpt:
        model = load_lora_kohya(model, lora_ckpt, device=device)
        print(f"Loaded LoRA: {lora_ckpt}")
    model.eval()
    return model


def load_sequence_inputs(cfg, entry):
    """History latents (scaled), days, prompt, MLLM image per slice, and metadata."""
    pid, tps, days = entry["patient_id"], entry["timepoints"], entry["days"]
    tgt_i = entry["target_idx"]
    root = cfg["data"]["latent_root"]
    hist = np.stack([
        np.load(os.path.join(root, pid, tp, "latents.npy"), mmap_mode="r") for tp in tps[:tgt_i]
    ], 0).astype(np.float32)  # [T, n_slices, 16, 30, 30]
    imgs = np.load(os.path.join(root, pid, tps[tgt_i - 1], "imgs.npy"), mmap_mode="r")
    with open(os.path.join(root, pid, tps[tgt_i], "scales.json")) as f:
        scales = json.load(f)
    prompt = entry["prompt_variants"][0]
    return hist, imgs, days, prompt, scales


@torch.no_grad()
def predict_sequence(cfg, model, conditioner, vae, head, entry, slice_indices=None, seed=0,
                     n_steps=None, device="cuda"):
    """Predict all requested slices of the target frame. Returns [4,240,240,155] volume
    with NaN for unpredicted slices."""
    n_steps = n_steps or cfg["inference"]["infer_steps"]
    shift = cfg["inference"]["flow_shift"]
    hist, imgs, days, prompt, scales = load_sequence_inputs(cfg, entry)
    n_slices = hist.shape[1]
    slice_indices = slice_indices if slice_indices is not None else range(n_slices)

    hist_t = torch.from_numpy(
        hist.transpose(1, 2, 0, 3, 4)).to(device) * VAE_SCALING  # [S,16,T,30,30]

    pred_vol = np.full((4, 240, 240, n_slices), np.nan, dtype=np.float32)
    for s in slice_indices:
        cond = build_conditioning(conditioner, prompt, np.asarray(imgs[s]), cfg)
        h = hist_t[s:s + 1].to(torch.bfloat16 if cfg["dit"]["precision"] == "bf16" else torch.float16)
        x0 = sample_target(model, cond, h, days, cfg, seed=seed, n_steps=n_steps, shift=shift)
        recon = decode_4ch(vae, head, x0, VAE_SCALING)[0].float().cpu().numpy()  # [4,240,240]
        pred_vol[:, :, :, s] = recon
    return pred_vol, scales


def save_prediction(cfg, entry, pred_vol, scales, out_dir):
    import nibabel as nib
    pid, tgt_tp = entry["patient_id"], entry["timepoints"][entry["target_idx"]]
    ref = nib.load(os.path.join(cfg["data"]["data_root"], pid, tgt_tp,
                                f"{pid}_{tgt_tp}_brain_t1c.nii.gz"))
    for i, name in enumerate(MODALITIES + ["mask"]):
        vol = np.full((240, 240, pred_vol.shape[-1]), 0.0, dtype=np.float32)
        pred = pred_vol[i]
        if name == "mask":
            vol = denormalize_mask(np.nan_to_num(pred, nan=-1.0))
        else:
            valid = ~np.isnan(pred)
            vol[valid] = denormalize_image(pred, scales[name])[valid]
        suffix = "_tumorMask" if name == "mask" else f"_brain_{name}"
        nib.save(nib.Nifti1Image(vol, ref.affine, ref.header),
                 os.path.join(out_dir, f"{pid}_{tgt_tp}_pred{suffix}.nii.gz"))


def main():
    args = config_argparser("Follow-up-Gen prediction").parse_args()
    cfg = load_config(args.config, args.override)
    device = "cuda"

    entries = read_jsonl(cfg["data"]["manifest_test"])
    max_seq = cfg["inference"].get("max_sequences")
    if max_seq:
        entries = entries[:max_seq]
    stride = cfg["inference"].get("slice_stride", 1)

    model = load_dit_with_lora(cfg, device)
    conditioner = TextConditioner(cfg, device=device)
    vae, _, _ = build_4ch_vae(cfg, device=device, trainable=False)
    vae = vae.to(torch.float16)
    head = build_mask_head(cfg, device=device, trainable=False)

    for entry in entries:
        pid, tgt_tp = entry["patient_id"], entry["timepoints"][entry["target_idx"]]
        out_dir = os.path.join(cfg["paths"]["results_dir"], f"{pid}_{tgt_tp}")
        os.makedirs(out_dir, exist_ok=True)
        idx = range(0, cfg["data"]["n_slices"], stride)
        pred_vol, scales = predict_sequence(cfg, model, conditioner, vae, head, entry,
                                            slice_indices=idx,
                                            seed=cfg["inference"]["seed"],
                                            device=device)
        save_prediction(cfg, entry, pred_vol, scales, out_dir)
        print(f"saved prediction: {out_dir}")


if __name__ == "__main__":
    main()
