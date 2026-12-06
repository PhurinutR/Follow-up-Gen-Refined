"""Datasets for Follow-up-Gen.

- VAESliceDataset: (patient, timepoint, slice) 4-channel normalized slices for
  VAE fine-tuning. Uses a 1-entry volume LRU cache; iterate slices of the same
  scan consecutively (the default sampler groups by scan).
- LatentSequenceDataset: latent-space sequences for DiT training:
  history latents (frames 0..T-1) + target latent (frame T) + prompt variants
  + MLLM image (most recent history slice) + rebased day offsets + GT mask.
"""
import json
import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .mri_io import load_nifti, normalize_image, normalize_mask, MODALITIES


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def scan_paths(patient_dir: str, timepoint: str, pid: str) -> dict:
    """File paths of the 3 modalities + mask for one timepoint."""
    tp_dir = os.path.join(patient_dir, timepoint)
    out = {}
    for m in MODALITIES + ["mask"]:
        suffix = "tumorMask" if m == "mask" else f"brain_{m}"
        out[m] = os.path.join(tp_dir, f"{pid}_{timepoint}_{suffix}.nii.gz")
    return out


class _VolumeCache:
    def __init__(self, capacity=1):
        self.capacity = capacity
        self._cache = OrderedDict()

    def get(self, key, loader):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        v = loader()
        self._cache[key] = v
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return v


class VAESliceDataset(Dataset):
    """All slices (including empty/black) of every timepoint in the manifest.

    tumor_slice_weight > 0 enables imbalance-aware sampling: per-slice tumor
    voxel counts are computed once (cached to stats_cache), and sample_weights
    gives tumor-bearing slices that much weight for a WeightedRandomSampler
    (tumor voxels are ~1% of all voxels).
    """

    def __init__(self, manifest: list, data_root: str, n_slices: int = 155,
                 tumor_slice_weight: float = 0.0, stats_cache: str = None):
        self.data_root = data_root
        self.n_slices = n_slices
        # (pid, timepoint) pairs, manifest is sequence-level: flatten all tps.
        scans = []
        seen = set()
        for entry in manifest:
            pid = entry["patient_id"]
            for tp in entry["timepoints"]:
                if (pid, tp) not in seen:
                    seen.add((pid, tp))
                    scans.append((pid, tp))
        self.scans = scans
        self._cache = _VolumeCache(capacity=1)
        self.sample_weights = None
        if tumor_slice_weight > 0:
            stats = self._tumor_stats(stats_cache)
            w = np.ones(len(self), dtype=np.float64)
            for si, (pid, tp) in enumerate(self.scans):
                vox = stats[f"{pid}|{tp}"]
                for s in range(self.n_slices):
                    if vox[s] > 0:
                        w[si * self.n_slices + s] = tumor_slice_weight
            self.sample_weights = torch.from_numpy(w)

    def _tumor_stats(self, stats_cache):
        if stats_cache and os.path.exists(stats_cache):
            with open(stats_cache) as f:
                return json.load(f)
        stats = {}
        for pid, tp in self.scans:
            mask = load_nifti(scan_paths(os.path.join(self.data_root, pid), tp, pid)["mask"])
            stats[f"{pid}|{tp}"] = (mask > 0).sum(axis=(0, 1)).tolist()
        if stats_cache:
            os.makedirs(os.path.dirname(stats_cache), exist_ok=True)
            with open(stats_cache, "w") as f:
                json.dump(stats, f)
        return stats

    def __len__(self):
        return len(self.scans) * self.n_slices

    def _load_scan(self, pid, tp):
        def loader():
            paths = scan_paths(os.path.join(self.data_root, pid), tp, pid)
            imgs = []
            for m in MODALITIES:
                v, _ = normalize_image(load_nifti(paths[m]))
                imgs.append(v)
            mask = normalize_mask(load_nifti(paths["mask"]))
            return np.stack(imgs, 0), mask  # [3,240,240,155], [240,240,155]
        return self._cache.get((pid, tp), loader)

    def __getitem__(self, idx):
        scan_i, slice_i = idx // self.n_slices, idx % self.n_slices
        pid, tp = self.scans[scan_i]
        imgs, mask = self._load_scan(pid, tp)
        return {
            "image": torch.from_numpy(imgs[:, :, :, slice_i].copy()),   # [3,240,240]
            "mask": torch.from_numpy(mask[:, :, slice_i].copy()),       # [240,240]
            "patient_id": pid,
            "timepoint": tp,
            "slice_idx": slice_i,
        }


class LatentSequenceDataset(Dataset):
    """Latent sequences for DiT training. One item = (sequence, slice).

    Manifest entry (sequence level):
      patient_id, timepoints (sorted, complete), days (rebased), target_idx
      (index of frame T in timepoints), prompt_variants (list of str).
    Extraction dir layout (written by scripts/extract_latents.py):
      <latent_root>/<pid>/<tp>/latents.npy  [n_slices, 16, 30, 30] fp16
      <latent_root>/<pid>/<tp>/masks.npy    [n_slices, 240, 240] uint8
      <latent_root>/<pid>/<tp>/imgs.npy     [n_slices, 3, 240, 240] uint8 (RGB for MLLM)
    """

    def __init__(self, manifest_path: str, latent_root: str, n_slices: int = 155,
                 prompt_variant: str = "random", seed: int = 0, slice_stride: int = 1):
        self.entries = read_jsonl(manifest_path)
        self.latent_root = latent_root
        self.n_slices = n_slices
        self.slice_stride = max(1, int(slice_stride))
        self.slice_indices = list(range(0, n_slices, self.slice_stride))
        self.prompt_variant = prompt_variant
        self._rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.entries) * len(self.slice_indices)

    def __getitem__(self, idx):
        n_sl = len(self.slice_indices)
        e_i, s_i = idx // n_sl, idx % n_sl
        slice_i = self.slice_indices[s_i]
        e = self.entries[e_i]
        pid = e["patient_id"]
        tps = e["timepoints"]
        tgt_i = e["target_idx"]
        hist_tps, tgt_tp = tps[:tgt_i], tps[tgt_i]

        hist = [self._load_latent(pid, tp)[slice_i] for tp in hist_tps]
        hist_latents = torch.from_numpy(np.stack(hist, 0).astype(np.float32))  # [T,16,30,30]
        target_latent = torch.from_numpy(self._load_latent(pid, tgt_tp)[slice_i].astype(np.float32))
        gt_mask = torch.from_numpy(self._load_mask(pid, tgt_tp)[slice_i].astype(np.int64))  # [240,240]
        last_hist_mask = torch.from_numpy(
            self._load_mask(pid, hist_tps[-1])[slice_i].astype(np.int64))  # [240,240]
        mllm_img = torch.from_numpy(
            self._load_img(pid, hist_tps[-1])[slice_i].astype(np.float32) / 255.0
        )  # [3,240,240], most recent history frame, same slice
        gt_img = torch.from_numpy(
            self._load_img(pid, tgt_tp)[slice_i].astype(np.float32) / 127.5 - 1.0
        )  # [3,240,240] normalized target image channels
        last_hist_img = torch.from_numpy(
            self._load_img(pid, hist_tps[-1])[slice_i].astype(np.float32) / 127.5 - 1.0
        )

        variants = e.get("prompt_variants") or [e.get("prompt", "")]
        if self.prompt_variant == "random":
            prompt = variants[self._rng.randint(len(variants))]
        else:
            prompt = variants[0]

        return {
            "history_latents": hist_latents,
            "target_latent": target_latent,
            "gt_mask": gt_mask,
            "last_hist_mask": last_hist_mask,
            "gt_img": gt_img,
            "last_hist_img": last_hist_img,
            "mllm_image": mllm_img,
            "days": torch.tensor(e["days"], dtype=torch.float32),  # [T+1] rebased
            "prompt": prompt,
            "patient_id": pid,
            "target_timepoint": tgt_tp,
            "slice_idx": slice_i,
        }

    def _load_latent(self, pid, tp):
        return np.load(os.path.join(self.latent_root, pid, tp, "latents.npy"), mmap_mode="r")

    def _load_mask(self, pid, tp):
        return np.load(os.path.join(self.latent_root, pid, tp, "masks.npy"), mmap_mode="r")

    def _load_img(self, pid, tp):
        return np.load(os.path.join(self.latent_root, pid, tp, "imgs.npy"), mmap_mode="r")
