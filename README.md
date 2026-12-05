# Follow-up-Gen

**Longitudinal brain-MRI follow-up scan generation**: predict a patient's *next*
follow-up brain MRI (t1c, t1n, t2f + tumor segmentation mask) from their historical
scans, clinical record (demographics / treatment / genomics), and the real calendar
spacing of the follow-ups.

Built by adapting the HunyuanVideo-I2V latent diffusion pipeline. The original repo
(`../HunyuanVideo-I2V`) is untouched; a forked copy lives in `hyvideo/` and all new
domain code lives in `followupgen/` + `scripts/` + `configs/`.

---

## 1. Task formulation

For a patient with scans at follow-ups `t = 0, …, T` (rebased so follow-up 0 = day 0):

- **Input**
  - History frames 0..T-1: one axial slice per timepoint, 3 modalities
    (t1c, t1n, t2f) → `[T, 3, 240, 240]`
  - Clinical prompt: text built from the Excel record (demographics, diagnosis,
    genomics, treatments with day offsets)
  - Rebased follow-up days: `[d_0, …, d_T]`, `d_0 = 0`, `d_t = days_t − days_0`
    (from the Excel `Number of Days from Diagnosis to Nth MRI` columns)
- **Output** — frame T: `[4, 240, 240]` = t1c, t1n, t2f **+ tumor mask** (labels {0,1,2,3})

Scans are `(240, 240, 155)` NIfTI, 1 mm isotropic → 155 axial slices per scan,
processed **one slice at a time** (2.5D approach; the same slice index is used across
all timepoints of a sequence).

---

## 2. Architecture overview

```
history slices [T,3,240,240]          prompt text          most-recent slice (RGB)
        │                                  │                      │
        ▼                                  │                      ▼
  VAE encoder (3→16ch)                     │              MLLM (llava-llama-3-8b)
        │                                  │               prompt + image
  clean latents [T,16,30,30]               ▼                      │
        │                          CLIP (ViT-L, prompt)           ▼
        │                                  │              text states [L,4096]
        ▼                                  ▼                      │
  ┌─────────────────────────────────────────────────────────────┐
  │  DiT (HYVideo-T/2, 13B, MMDiT) + LoRA (rank 64)             │
  │  input: [16, T+1, 30, 30]  (frames 0..T-1 clean via          │
  │  token-replace; frame T noisy → denoised)                    │
  │  temporal RoPE positions = rebased days × day_scale          │
  └─────────────────────────────────────────────────────────────┘
        │  predicted velocity of frame T
        ▼
  Euler sampling (t: 1→0) → latent x̂₀ [16,30,30]
        ▼
  VAE decoder (16→3ch images) + MaskHead (latent → mask)
        → [4,240,240] (3 modalities + mask)
```

Components:

| Component | Weights | Role |
|---|---|---|
| VAE (causal 3D, image mode) | `hunyuan-video-i2v-720p/vae/pytorch_model.pt`, fine-tuned | encode 3ch → 16ch latent; decode latent → 3ch images |
| MaskHead (conv net) | trained from scratch | decode 16ch latent → tumor mask |
| MLLM (llava-llama-3-8b) | `text_encoder_i2v/` | encodes prompt + most-recent history slice |
| CLIP ViT-L | `text_encoder_2/` | pooled 768-dim prompt embedding for modulation |
| DiT (HYVideo-T/2) | `hunyuan-video-i2v-720p/transformers/mp_rank_00_model_states.pt` + LoRA | denoises frame T |

Pretrained weights are referenced in place via `paths.model_base` — nothing is copied.

---

## 3. Shapes at every stage

| Stage | Tensor | Shape |
|---|---|---|
| Raw scan | NIfTI volume | `(240, 240, 155)` float32 |
| Slice (per timepoint) | image / mask | `[3, 240, 240]` / `[240, 240]` |
| VAE input | `x` | `[B, 3, 1, 240, 240]` |
| VAE latent | `z` (raw) | `[B, 16, 1, 30, 30]` |
| Stored latents | `latents.npy` per timepoint | `[155, 16, 30, 30]` float16 |
| DiT input | `x_t` | `[B, 16, T+1, 30, 30]` |
| DiT tokens | after patchify 2×2 | `(T+1)·15·15` image tokens + text tokens |
| Text states | MLLM / CLIP | `[B, L, 4096]` (L = 144 img + text) / `[B, 768]` |
| DiT output | velocity of frame T | `[B, 16, 30, 30]` |
| Final output | 4 NIfTI volumes | `(240, 240, 155)` per channel |

Latent scaling convention (same as the original repo): stored latents are **raw** `z`;
the DiT works on `z · s` with `s = 0.476986` (`vae.config.scaling_factor`), and latents
are divided by `s` before VAE decode.

---

## 4. Data pipeline

### 4.1 Preprocessing (`followupgen/data/mri_io.py`)

Per scan, per modality, brain-masked normalization:

```
mask_brain = {voxels ≠ 0}                    (~17% of voxels; data is 1mm³ float32)
p          = 99.5th percentile of brain voxels
x_norm     = clip(x, 0, p) / p · 2 − 1       → [-1, 1]
```

`p` is stored per (patient, timepoint, modality) in `scales.json` for exact inversion.
Tumor mask: `m_norm = label / 3 · 2 − 1` (labels {0,1,2,3} → [-1,1]); inverted by
nearest-label rounding.

### 4.2 Sequence enumeration (`scripts/prepare_dataset.py`)

For a patient with sorted complete timepoints `[tp_0, …, tp_{N-1}]`, **every contiguous
window** is a training sequence (`data.sequence_mode: all_windows`):

```
for start i in 0..N-2:
    for target t in i+1..N-1:
        sequence = frames i..t-1 (history) → frame t (target)
```

Days are rebased **per sequence**: the sequence's first frame is day 0.

Current dataset: 203 patients, 594 complete timepoints (2 timepoints lack a mask and
are skipped, 1 patient lacks MRI day offsets), 154 sequence-capable patients →
**726 train / 116 test sequences** after holding out **20 test patients**
(`splits.json`, seed 42). Patients with a single timepoint (48) are VAE-training-only.

### 4.3 Prompts (`followupgen/data/prompts.py` + `clinical.py`)

The Excel row is parsed with the codings from the `Data Dictionary` sheet (e.g. MGMT:
1=methylated, 2=indeterminate, 3=unable to assess, 4=unknown) and injected into one of
3 paraphrase templates, e.g.:

> "A 57-year-old Female patient (White) diagnosed with GBM, WHO grade 4. Genomic
> profile: IDH1: negative; MGMT methylation: methylated; 1p/19q: no co-deletion; …
> Treatment history: surgical resection on day -5 after diagnosis; chemotherapy
> (Temozolomide) on days 26 to 65 after diagnosis; radiation therapy 60 Gy in 30
> fractions on days 17 to 65 after diagnosis; … Predict the follow-up brain MRI at
> day 56 after the first scan in the sequence."

Each manifest entry carries `n_variants` template paraphrases (genomic field order
shuffled, fixed seed). `scripts/build_prompts.py` optionally adds LLM paraphrases
offline (needs `OPENAI_API_KEY`); both fine-tuning and GRPO read the same manifest so
prompt diversity is consistent between stages.

---

## 5. VAE fine-tuning + mask head (`scripts/train_vae.py`)

Design: the pretrained causal 3D VAE handles only the 3 image modalities in
**image mode** (T=1 — no temporal compression; 1 timepoint = 1 latent frame),
and a separate small **MaskHead** (conv net on the 30×30 latent grid) predicts
the tumor mask from the latent. The mask loss is detached from the encoder
(`vae.train.mask_encoder_grad: false`), so mask training can never corrupt the
image latent — this decouples reconstruction (deterministic) from segmentation
(non-deterministic).

```
encode: [B,3,1,240,240] → z ~ q(z|x), z ∈ [B,16,1,30,30]
decode: z → [B,3,1,240,240]                    (image reconstruction)
mask:   MaskHead(z.detach()) → [B,1,1,240,240] (normalized to [-1,1])
```

Losses (weights in `cfg['vae']['train']`):

```
L_img  = L1(r_img, x_img) + λ_lpips·LPIPS + λ_kl·KL
L_mask = λ_mask · weighted L1(r_mask, x_mask)   # ×10 inside tumor voxels
       + λ_dice · SoftDice(p_mask, 1{tumor})
L_VAE  = L_img + L_mask
```

A combined `{'vae','mask_head'}` checkpoint is saved as `vae_mask_step<N>.pt`;
set `vae.ckpt` to it. TensorBoard logs scalars per loss term, a
**tumor-slices-only Dice** scalar, and a **fixed reference slice** panel (same
slice every time) so reconstruction progress is comparable across steps.

After training, run latent extraction
(`scripts/extract_latents.py`): per (patient, timepoint) it writes
`latents.npy [155,16,30,30]` (fp16, mode of the posterior), `masks.npy` (uint8 labels),
`imgs.npy` (uint8 RGB = t1c/t1n/t2f for the MLLM), `scales.json`.

---

## 6. DiT fine-tuning (`scripts/train_dit_lora.py`)

### 6.1 Multi-frame token-replace conditioning

Per sample, the DiT input is history clean latents + noisy target latent:

```
x = concat([ z₀·s, z₁·s, …, z_{T-1}·s, x_t(T) ], dim=frames)   ∈ [1,16,T+1,30,30]
```

Inside every DiT block, frames 0..T-1 are modulated with the **t = 0** embedding
(`n_history_frames·15·15` leading tokens — generalization of the original
first-frame-only token replace) and never denoised; only frame T's tokens carry the
sampled timestep. The flow-matching loss is computed on frame T only.

### 6.2 Day-offset temporal RoPE (`followupgen/rope.py`)

RoPE is separable over (time, h, w) with dims `[16, 56, 56]` (head_dim 128, θ = 256).
Spatial axes keep integer meshgrids. The temporal axis uses **real rebased days**:

```
pos_t = d_t · day_scale          (day_scale = 0.05, e.g. 56 days → 2.8)
freqs_j = pos_t · θ^(−2j/dim)    (standard 1-D RoPE with float positions)
```

`dit.rope_time_mode: frame_index` restores integer positions 0..T (ablation 2).

### 6.3 Text conditioning (`followupgen/textenc.py`)

- MLLM (mode `mllm`): prompt + the **most recent** history slice (as RGB) go through
  llava-llama-3-8b with a neuroradiology system template. The template preserves the
  structural invariants the encoder's cropping logic needs (`<image>` right after the
  system header → image tokens at 5..581 after in-model expansion, downsampled ×4 to
  144 tokens; `crop_start` computed with the tokenizer at init — validated to reproduce
  the original template's 103). Hidden states from layer −3 (`hidden_state_skip_layer=2`).
- CLIP: pooled 768-dim prompt embedding (used in `mllm` and `clip` modes).
- `text_encoder.mode: clip|none` zeroes the MLLM (or both) states — ablation 1.

### 6.4 Flow matching + anti-copy losses (`followupgen/losses.py`)

Timestep `t ~ shifted logit-normal` (SD3 shift = `flow_shift` 7.0); linear path with
t=1 := noise:

```
x_t = (1−t)·x₁ + t·ε,     ε ~ N(0,I),     target velocity  v* = ε − x₁
x̂₀  = x_t − t·v̂_θ                       (predicted clean latent)
L_flow = ‖v̂_θ − v*‖²                    (frame T tokens only)
```

Anti-copy bundle (each weight can be 0 → off):

```
L_copy = mean( ReLU( ‖x₁ − z_{T-1}‖ − ‖x̂₀ − z_{T-1}‖ ) )   # no closer than GT is
L_grad = L1(∇x̂₀, ∇x₁)                  # spatial finite differences (anti-blur)
L_dice = SoftDice( MaskHead(x̂₀), mask_gt )                 # latent -> mask head
L_vol  = mean( |ΔV̂ − ΔV_gt| / (V_gt + V_hist + 0.01) )     # volumes as slice-area
         ΔV = V_T − V_{T-1}                                  fractions
L      = w_flow·L_flow + w_copy·L_copy + w_grad·L_grad
       + w_traj_dice·L_dice + w_traj_vol·L_vol
```

The trajectory terms decode the predicted latent with the frozen MaskHead
(gradient flows to the latent, head weights frozen).

Training: LoRA rank 64 on attention/MLP projections of the frozen bf16 base (326.6M
trainable params, same target modules as the original repo), AdamW, cosine schedule with
warmup, grad checkpointing, grad clip 1.0. Checkpoints saved as kohya-format
`pytorch_lora_kohaya_weights.safetensors`.

---

## 7. GRPO post-training (`scripts/grpo_train.py`, `followupgen/grpo.py`)

Flow-GRPO/DDPO-style RL on top of the supervised LoRA. Per training case:

1. **Rollouts**: K stochastic sampling chains. Each step becomes an SDE:

   ```
   x' = x + (σ_{i+1} − σ_i)·v̂_θ(x, σ_i)  +  η·√|σ_{i+1} − σ_i|·ε,   ε ~ N(0,I)
   log π(a_i|s_i) = log N(x'; mean = x + Δσ·v̂, std = η√|Δσ|)
   ```

2. **Reward** (decoded prediction vs GT):

   ```
   r = −w₁·MAE(img) + w₂·SoftDice(mask) − w₃·ReLU(d_gt − d_pred) − w₄·|ΔV error|
   d_*  = mean |· − last_history_image|        (pixel space)
   ```

3. **Group-relative advantage**: `A_k = (r_k − mean(r)) / (std(r) + 1e−8)` over the K
   rollouts of the same case.

4. **PPO-clip update**: log-probs recomputed under grad with the stored rollout noises
   (states detached between steps, DDPO convention), surrogate
   `min(ρ·A, clip(ρ, 1±ε)·A)` with `ρ = exp(log π_new − log π_old)`.

Defaults: K=4 rollouts, 20 steps, η=0.3, lr 1e-5, clip 0.2, `kl_beta=0` (a reference-DiT
KL term would cost another 26 GB VRAM). Skip this stage entirely for the no-GRPO
ablation.

---

## 8. Inference & evaluation

`scripts/predict.py`: Euler sampling on frame T only (history re-concatenated clean
every step), σ schedule = SD3-shifted linspace(1→0), `x ← x + Δσ·v̂`; decode with
`decode_4ch` (VAE for images + MaskHead for the mask), inverse normalization,
4 NIfTI volumes per case.

`scripts/evaluate.py`: **TaDiff-Net-parity metrics** (`followupgen/metrics.py`) on the
**top-3 tumor slices** per case:

- SSIM (Gaussian win 11, σ 1.5, data_range 255, 3 image channels)
- MAE on [-1,1]-clamped images; PSNR (255 range)
- Dice @ 0.25/0.5/0.75; RAVD = (V̂_pred − V_gt)/V_gt (relative abs. volume difference)
- plus `copy_gap` = MAE(pred, last history) − MAE(gt, last history) — negative means
  the model copies the last frame more than the ground truth does
- per-case rows + mean±std summary in `results/eval_<tag>.csv`

---

## 9. Setup from scratch

Tested on Linux with a single NVIDIA A100-80GB (driver CUDA 13.2; anything ≥ 12.4
works since PyTorch wheels bundle their own CUDA runtime). GPU memory: ≥ 60 GB
recommended.

```bash
# 0. Miniconda (skip if you already have conda)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
conda init bash   # then reopen the shell

# 1. Environment
conda create -n HunyuanVideo-I2V python=3.11.9 -y
conda activate HunyuanVideo-I2V

# 2. PyTorch 2.4.0 (cu124 wheels bundle the CUDA runtime; no system CUDA needed)
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu124

# 3. Base pipeline dependencies (from the HunyuanVideo-I2V requirements)
git clone https://github.com/Tencent-Hunyuan/HunyuanVideo-I2V ../HunyuanVideo-I2V
pip install -r ../HunyuanVideo-I2V/requirements.txt
#    NOTE: the upstream requirements pin transformers==4.48.0, which breaks the
#    I2V LLaVA text encoder ("Image features and image tokens do not match",
#    upstream issue #7). Use the known-good combo instead:
pip install transformers==4.39.3 tokenizers==0.15.2

# 4. flash-attn 2.6.3 as a PREBUILT wheel (compiling from source takes ~1 h;
#    pick the wheel matching torch2.4 / cu12 / cp311 / cxx11abiFALSE):
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

# 5. CUDA 12.4 toolkit inside the env (DeepSpeed import needs nvcc / CUDA_HOME)
conda install -c nvidia cuda-toolkit=12.4 "cuda-version==12.4" -y
conda env config vars set CUDA_HOME=$CONDA_PREFIX
conda deactivate && conda activate HunyuanVideo-I2V   # re-activate to apply

# 6. This repo's extra packages
pip install -r requirements-add.txt
pip install "numpy==1.24.4" "scipy==1.11.4"   # keep numpy<2 (opencv compat)
# 7. Pretrained weights (~50 GB, into ../HunyuanVideo-I2V/ckpts)
cd ../HunyuanVideo-I2V
huggingface-cli download tencent/HunyuanVideo-I2V --local-dir ./ckpts
huggingface-cli download xtuner/llava-llama-3-8b-v1_1-transformers --local-dir ./ckpts/text_encoder_i2v
huggingface-cli download openai/clip-vit-large-patch14 --local-dir ./ckpts/text_encoder_2
cd ../Follow-up-Gen-Refined
```

If your weights live elsewhere, point `paths.model_base` in `configs/base.yaml` at the
`ckpts` directory. Data: place `MU-Glioma-Post/` and
`MU-Glioma-Post_ClinicalData-FINAL032025.xlsx` under `dataset/` (paths configurable via
`data.data_root` / `data.clinical_excel`).

Sanity check:

```bash
python -c "import torch, flash_attn, nibabel, openpyxl, torchmetrics, lpips; \
print(torch.__version__, torch.cuda.is_available(), flash_attn.__version__)"
```

## 10. Quickstart

```bash
python scripts/prepare_dataset.py        # manifests + 20-patient test split
python scripts/train_vae.py              # then set vae.ckpt in the config
python scripts/extract_latents.py        # latent dataset
python scripts/train_dit_lora.py         # supervised LoRA fine-tune
python scripts/grpo_train.py --override grpo.enabled=true \
    --override dit.lora_ckpt=<supervised lora ckpt>          # optional GRPO
python scripts/predict.py   --override dit.lora_ckpt=<ckpt>  # 4-channel NIfTI output
python scripts/evaluate.py  --override dit.lora_ckpt=<ckpt>  # metrics CSV
```

### TensorBoard logging

All three training stages log scalars **and decoded image panels**:

```bash
tensorboard --logdir checkpoints   # vae/tb, dit_lora/tb, grpo/tb
```

| Stage | Scalars | Images (frequency configurable) |
|---|---|---|
| VAE | `loss/{total,l1_img,l1_mask,dice_mask,dice_tumor,kl,lpips}`, `lr` | `recon/input_vs_recon_fixed`: fixed reference slice, input (t1c\|t1n\|t2f\|GT mask) over recon (`vae.train.log_images_every`) |
| DiT | `lr`, `loss/{flow,copy,grad,traj_dice,traj_vol,total}` | `sample/pred_vs_gt`: decoded prediction over GT, `sample/last_history` (`dit.train.log_images_every`) |
| GRPO | `reward/{mean,std}`, `loss`, `reward_parts/{mae,dice,anticopy,traj}` | `rollouts/pred_rows_gt_last`: one row per rollout + GT row (`grpo.log_images_every`) |

## 11. Ablations (`configs/ablations/*.yaml`)

Each preset inherits `base.yaml`; retrain from the same base checkpoint + seed, then
evaluate with the same config:

| Config | Disabled component |
|---|---|
| `no_mllm.yaml` | MLLM branch (`text_encoder.mode: clip`) |
| `frame_index_rope.yaml` | rebased-day temporal RoPE (`dit.rope_time_mode: frame_index`) |
| `drop_treatment.yaml` | treatment fields in prompts (re-run `prepare_dataset.py` with this config first — it writes separate manifests) |
| `no_anticopy.yaml` | all anti-copy/trajectory loss terms + GRPO |
| `no_grpo.yaml` | GRPO stage only |

Ad-hoc overrides work too: `--override losses.w_copy=0`. Suggested extra ablations:
`vae.ckpt: null` (VAE not fine-tuned), MLLM image = first frame vs most recent, single
modality input.

## 12. Data notes & caveats

- One 2.5D slice at a time; the same slice index is used across timepoints of a
  sequence (scans share the 240×240×155 grid).
- Incomplete timepoints are skipped and logged (`missing_report.json`); patients
  without MRI day offsets in the Excel are dropped from sequences (logged).
- `dataset/processed_data.tar.gz` is unrelated to this pipeline and unused.
- Smoke-test artifacts in `results/`/`dataset/latents/` come from an untrained model —
  they verify mechanics, not quality.
