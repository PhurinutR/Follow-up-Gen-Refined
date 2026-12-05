"""NIfTI IO and MRI preprocessing.

Scans are (240, 240, 155) float32, 1mm isotropic. Axial slice dim = 155.
Normalization is per-scan per-modality: brain mask (nonzero voxels),
clip to [0, p99.5] of brain voxels, scale to [-1, 1]. Scale stats are stored
per scan so predictions can be mapped back to raw intensity units.
Tumor mask labels {0,1,2,3} are scaled to [-1,1] via label/3.
"""
import numpy as np
import nibabel as nib

MODALITIES = ["t1c", "t1n", "t2f"]  # image channels (order fixed)
CHANNELS = MODALITIES + ["mask"]    # 4th channel = tumor mask
MASK_MAX_LABEL = 4                  # dataset labels are {0,1,2,3,4} (verified)


def load_nifti(path: str) -> np.ndarray:
    return nib.load(path).get_fdata().astype(np.float32)


def brain_mask(vol: np.ndarray) -> np.ndarray:
    return vol != 0


def normalize_image(vol: np.ndarray, clip_pct: float = 99.5):
    """Brain-masked percentile normalization to [-1, 1]. Returns (vol_norm, scale)."""
    m = brain_mask(vol)
    if m.sum() == 0:
        return np.zeros_like(vol, dtype=np.float32), 1.0
    hi = float(np.percentile(vol[m], clip_pct))
    if hi <= 0:
        hi = 1.0
    out = np.clip(vol, 0, hi) / hi * 2.0 - 1.0
    return out.astype(np.float32), hi


def denormalize_image(vol_norm: np.ndarray, scale: float) -> np.ndarray:
    return ((vol_norm + 1.0) / 2.0 * float(scale)).astype(np.float32)


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.float32) / MASK_MAX_LABEL * 2.0 - 1.0).astype(np.float32)


def denormalize_mask(mask_norm: np.ndarray, threshold_label: float = 0.5) -> np.ndarray:
    """Map back to {0,1,2,3} by nearest label."""
    x = (mask_norm + 1.0) / 2.0 * MASK_MAX_LABEL
    return np.clip(np.rint(x), 0, MASK_MAX_LABEL).astype(np.uint8)


def stack_slice(scan_paths: dict, slice_idx: int):
    """Load one axial slice: 3 modalities as VAE/DiT input + mask as target.

    Args:
        scan_paths: dict with keys 't1c','t1n','t2f','mask' -> nifti paths.
    Returns:
        img [3, 240, 240] float32 normalized, mask [240, 240] normalized [-1,1],
        scales dict {modality: scale}.
    """
    chans, scales = [], {}
    for mod in MODALITIES:
        vol = load_nifti(scan_paths[mod])
        vol_n, s = normalize_image(vol)
        chans.append(vol_n[:, :, slice_idx])
        scales[mod] = s
    mask = load_nifti(scan_paths["mask"])
    return np.stack(chans, 0), normalize_mask(mask)[:, :, slice_idx], scales


def save_4ch_nifti(arr_4ch: np.ndarray, scales: dict, ref_nifti: str, out_prefix: str):
    """Save prediction (4 channels, denormalized) as separate NIfTI files.

    Args:
        arr_4ch: [4, H, W] or [4, H, W, D] normalized array.
        scales: normalization scale per modality (from prepare/extraction manifest).
        ref_nifti: path to a reference scan for affine/header.
        out_prefix: output path prefix; files get _t1c/_t1n/_t2f/_tumorMask suffixes.
    """
    ref = nib.load(ref_nifti)
    for i, name in enumerate(CHANNELS):
        ch = arr_4ch[i]
        if name == "mask":
            vol = denormalize_mask(ch)
        else:
            vol = denormalize_image(ch, scales[name])
        suffix = "_tumorMask" if name == "mask" else f"_brain_{name}"
        nib.save(nib.Nifti1Image(vol.astype(np.float32), ref.affine, ref.header),
                 f"{out_prefix}{suffix}.nii.gz")
