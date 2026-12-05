#!/usr/bin/env python3
"""Extract VAE latents for every (patient, timepoint, slice) — analog of hyvae_extract.

For each complete timepoint in the train+test manifests, writes to
<latent_root>/<pid>/<tp>/:
  latents.npy  [n_slices, 16, 30, 30] float16   (VAE latent, T=1 squeezed)
  masks.npy    [n_slices, 240, 240]  uint8      (raw tumor mask labels 0-3)
  imgs.npy     [n_slices, 3, 240, 240] uint8    (RGB: t1c/t1n/t2f -> R/G/B, for the MLLM)
  scales.json  {"t1c": s, "t1n": s, "t2f": s}   (inverse-normalization stats)

Use --override data.patients_subset=PatientID_0003,... for a partial run.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import read_jsonl, scan_paths
from followupgen.data.mri_io import MODALITIES, load_nifti, normalize_image, MASK_MAX_LABEL
from followupgen.model import build_4ch_vae


@torch.no_grad()
def extract_timepoint(vae, pid, tp, data_root, out_dir, batch_size=32, device="cuda"):
    paths = scan_paths(os.path.join(data_root, pid), tp, pid)
    chans, scales = [], {}
    for m in MODALITIES:
        vol = load_nifti(paths[m])
        vol_n, s = normalize_image(vol)
        chans.append(vol_n)
        scales[m] = s
    mask = load_nifti(paths["mask"]).astype(np.uint8)          # raw labels for loss/eval
    img_rgb = np.stack([
        ((chans[0] + 1) / 2 * 255).clip(0, 255).astype(np.uint8),
        ((chans[1] + 1) / 2 * 255).clip(0, 255).astype(np.uint8),
        ((chans[2] + 1) / 2 * 255).clip(0, 255).astype(np.uint8),
    ], 0)                                                       # [3, 240, 240, 155]
    mask_n = mask.astype(np.float32) / MASK_MAX_LABEL * 2 - 1
    x = np.stack(chans[:3], 0)                                # [3, 240, 240, 155] encode input
    n_slices = x.shape[-1]

    latents = np.zeros((n_slices, 16, 30, 30), dtype=np.float16)
    for s0 in range(0, n_slices, batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(np.transpose(x[:, :, :, s0:s0 + batch_size], (3, 0, 1, 2))[:, :, None])
        ).to(device=device, dtype=next(vae.parameters()).dtype)  # [b, 3, 1, 240, 240]
        z = vae.encode(xb).latent_dist.mode()                   # deterministic extraction
        latents[s0:s0 + xb.shape[0]] = z.squeeze(2).cpu().numpy().astype(np.float16)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "latents.npy"), latents)
    np.save(os.path.join(out_dir, "masks.npy"), np.transpose(mask, (2, 0, 1)))
    np.save(os.path.join(out_dir, "imgs.npy"), np.transpose(img_rgb, (3, 0, 1, 2)))
    with open(os.path.join(out_dir, "scales.json"), "w") as f:
        json.dump(scales, f)


def main():
    args = config_argparser("Extract VAE latents").parse_args()
    cfg = load_config(args.config, args.override)
    dc = cfg["data"]

    entries = read_jsonl(os.path.join(dc["processed_dir"], "manifest_train.jsonl")) \
        + read_jsonl(os.path.join(dc["processed_dir"], "manifest_test.jsonl"))
    scans = sorted({(e["patient_id"], tp) for e in entries for tp in e["timepoints"]})

    subset = dc.get("patients_subset")
    if subset:
        keep = set(subset.split(",") if isinstance(subset, str) else subset)
        scans = [s for s in scans if s[0] in keep]

    vae, s_ratio, _ = build_4ch_vae(cfg, device="cuda", trainable=False)
    vae = vae.to(torch.float16)   # extraction in fp16 like the original pipeline
    print(f"Extracting {len(scans)} timepoints -> {dc['latent_root']} (spatial ratio {s_ratio})")

    for i, (pid, tp) in enumerate(scans):
        out_dir = os.path.join(dc["latent_root"], pid, tp)
        if os.path.exists(os.path.join(out_dir, "latents.npy")):
            continue
        extract_timepoint(vae, pid, tp, dc["data_root"], out_dir)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{len(scans)}] {pid}/{tp} done")

    print("Extraction finished.")


if __name__ == "__main__":
    main()
