"""Model builders: 4-channel VAE expansion, DiT construction, LoRA helpers."""
import torch
import torch.nn as nn

from hyvideo.vae import load_vae
from hyvideo.modules import load_model
from hyvideo.constants import PRECISION_TO_TYPE


def _inner_conv(conv: nn.Module) -> nn.Conv3d:
    """CausalConv3d wraps the real conv in `.conv`; plain Conv3d is returned as-is."""
    return conv.conv if hasattr(conv, "conv") else conv


def expand_conv3d_in_channels(conv: nn.Module, new_in: int) -> nn.Module:
    """Expand first conv (e.g. 3->4 in-channels); new channels init as mean of existing."""
    inner = _inner_conv(conv)
    old_in = inner.in_channels
    if new_in == old_in:
        return conv
    assert new_in > old_in
    new_inner = nn.Conv3d(
        new_in, inner.out_channels,
        kernel_size=inner.kernel_size, stride=inner.stride,
        padding=inner.padding, bias=inner.bias is not None,
    )
    with torch.no_grad():
        new_inner.weight[:, :old_in] = inner.weight
        mean_w = inner.weight.mean(dim=1, keepdim=True)
        for c in range(old_in, new_in):
            new_inner.weight[:, c:c + 1] = mean_w
        if inner.bias is not None:
            new_inner.bias.copy_(inner.bias)
    new_inner = new_inner.to(device=inner.weight.device, dtype=inner.weight.dtype)
    if hasattr(conv, "conv"):
        conv.conv = new_inner
        return conv
    return new_inner


def expand_conv3d_out_channels(conv: nn.Module, new_out: int) -> nn.Module:
    """Expand last conv (e.g. 3->4 out-channels); new channels copy channel 0 init, bias 0."""
    inner = _inner_conv(conv)
    old_out = inner.out_channels
    if new_out == old_out:
        return conv
    assert new_out > old_out
    new_inner = nn.Conv3d(
        inner.in_channels, new_out,
        kernel_size=inner.kernel_size, stride=inner.stride,
        padding=inner.padding, bias=inner.bias is not None,
    )
    with torch.no_grad():
        new_inner.weight[:old_out] = inner.weight
        # New (mask) channel starts as a small copy of channel 0 so recon starts sensible.
        for c in range(old_out, new_out):
            new_inner.weight[c] = inner.weight[0] * 0.1
        if inner.bias is not None:
            new_inner.bias[:old_out] = inner.bias
            new_inner.bias[old_out:] = 0.0
    new_inner = new_inner.to(device=inner.weight.device, dtype=inner.weight.dtype)
    if hasattr(conv, "conv"):
        conv.conv = new_inner
        return conv
    return new_inner


def build_4ch_vae(cfg: dict, device="cuda", trainable: bool = False):
    """Load the pretrained causal 3D VAE (3ch in, 3ch out — image channels only).

    Kept under the old name for backward compatibility; the mask output is
    produced by a separate MaskHead (see build_mask_head / decode_4ch).
    Loads cfg['vae']['ckpt'] (combined {'vae','mask_head'} file) if set.
    """
    vc = cfg["vae"]
    vae, vae_path, s_ratio, t_ratio = load_vae(
        vc["name"], vc["precision"], logger=None,
        vae_path=f"{cfg['paths']['model_base']}/hunyuan-video-i2v-720p/vae",
        device=device,
    )
    if vc.get("ckpt"):
        state = torch.load(vc["ckpt"], map_location=device)
        vae.load_state_dict(state["vae"] if "vae" in state else state)
    vae.requires_grad_(trainable)
    if trainable:
        vae.train()
    return vae, s_ratio, t_ratio


class MaskHead(nn.Module):
    """5-class segmentation head on the VAE latent grid.

    VAE latent z [B,16,1,30,30] -> logits [B,5,1,240,240] over labels {0,1,2,3,4}.
    Trained with class-weighted cross-entropy + multi-class soft-Dice (detached
    from the encoder by default). Softmax gives tumor probability for the DiT
    trajectory losses; argmax gives the label map for saving.
    """

    def __init__(self, in_ch: int = 16, hidden: int = 64, n_classes: int = 5):
        super().__init__()
        self.n_classes = n_classes
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden, hidden // 2, 4, stride=2, padding=1),   # 30->60
            nn.GroupNorm(4, hidden // 2),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden // 2, hidden // 4, 4, stride=2, padding=1),  # 60->120
            nn.GroupNorm(2, hidden // 4),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden // 4, hidden // 4, 4, stride=2, padding=1),   # 120->240
            nn.SiLU(),
            nn.Conv2d(hidden // 4, n_classes, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B,16,1,30,30] (raw, unscaled) -> logits [B,4,1,240,240]."""
        return self.body(z.squeeze(2).float()).unsqueeze(2)

    def probs(self, z: torch.Tensor) -> torch.Tensor:
        """Class probabilities [B,4,1,240,240]."""
        return torch.softmax(self.forward(z).float(), dim=1)

    def tumor_prob(self, z: torch.Tensor) -> torch.Tensor:
        """P(label > 0) [B,1,240,240] — used by DiT trajectory losses."""
        return self.probs(z)[:, 1:].sum(dim=1, keepdim=True)

    def continuous(self, z: torch.Tensor) -> torch.Tensor:
        """Expected normalized mask value in [-1,1] [B,1,1,240,240] — keeps the
        downstream 'continuous mask channel' interface (predict/evaluate/GRPO)."""
        labels = torch.arange(self.n_classes, device=z.device, dtype=torch.float32)
        exp = (self.probs(z) * labels.view(1, -1, 1, 1, 1)).sum(dim=1, keepdim=True)
        return (exp / (self.n_classes - 1) * 2 - 1).clamp(-1, 1)

    def labels(self, z: torch.Tensor) -> torch.Tensor:
        """Argmax label map [B,1,240,240]."""
        return self.forward(z).squeeze(2).argmax(dim=1, keepdim=True)


def build_mask_head(cfg: dict, device="cuda", trainable: bool = False):
    """Create the MaskHead; loads cfg['vae']['ckpt']['mask_head'] if set."""
    head = MaskHead(in_ch=cfg["vae"]["latent_channels"]).to(device)
    if cfg["vae"].get("ckpt"):
        state = torch.load(cfg["vae"]["ckpt"], map_location=device)
        if "mask_head" in state:
            head.load_state_dict(state["mask_head"])
    head.requires_grad_(trainable)
    if trainable:
        head.train()
    return head


def decode_4ch(vae, mask_head, latent_scaled, scaling_factor=0.476986):
    """Scaled DiT latent [B,16,30,30] -> [B,4,240,240] (3 image ch + mask, [-1,1]).

    The mask channel is the head's expected normalized label value; argmax
    labels are recovered downstream by nearest-label rounding (denormalize_mask).
    """
    z = (latent_scaled / scaling_factor).to(vae.dtype).unsqueeze(2)
    img = vae.decode(z, return_dict=False)[0].squeeze(2)          # [B,3,240,240]
    mask = mask_head.continuous(z).squeeze(2).to(img.dtype)       # [B,1,240,240]
    return torch.cat([img, mask], dim=1)


class _DotDict(dict):
    """Namespace mimic: hyvideo's load_model expects attribute access (args.xxx)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def build_dit(cfg: dict, device="cuda"):
    """Build the HYVideo-T/2 DiT from config; weights are loaded separately."""
    dc = cfg["dit"]
    args = _DotDict(
        model=dc["model"],
        latent_channels=16,
        precision=dc["precision"],
        rope_theta=256,
        gradient_checkpoint=dc["train"].get("gradient_checkpoint", True),
        gradient_checkpoint_layers=-1,
        i2v_condition_type="token_replace",
        text_states_dim=4096,
        text_states_dim_2=768,
        text_len=cfg["text_encoder"]["text_len"],
        text_len_2=77,
        text_projection="single_refiner",
        use_attention_mask=True,
        i2v_mode=True,
    )
    factor_kwargs = {"device": device, "dtype": PRECISION_TO_TYPE[dc["precision"]]}
    if dc.get("embedded_cfg_scale"):
        factor_kwargs["guidance_embed"] = True
    model = load_model(args, in_channels=16, out_channels=16, factor_kwargs=factor_kwargs)
    # FinalLayer is constructed without factory_kwargs in hyvideo (CPU/fp32);
    # the original pipeline relies on this .to(device) to move it.
    model = model.to(device)
    return model


def inject_lora(model: nn.Module, rank: int = 64):
    """Inject LoRA into the DiT via peft (same target modules as the original training script)."""
    from peft import LoraConfig, get_peft_model

    for param in model.parameters():
        param.requires_grad_(False)
    target_modules = [
        "linear", "fc1", "fc2",
        "img_attn_qkv", "img_attn_proj", "txt_attn_qkv", "txt_attn_proj",
        "linear1", "linear2",
    ]
    lora_config = LoraConfig(
        r=rank, lora_alpha=rank, init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    return get_peft_model(model, lora_config)


def save_lora_kohya(model: nn.Module, path: str, dtype=torch.float32):
    """Save LoRA weights in kohya format (prefix must match the loader's expectation:
    keys like 'Hunyuan_video_I2V_lora_double_blocks_...')."""
    from safetensors.torch import save_file
    from hyvideo.utils.train_utils import get_module_kohya_state_dict

    sd = get_module_kohya_state_dict(model, prefix="Hunyuan_video_I2V_lora", dtype=dtype)
    save_file(sd, path)


def load_lora_kohya(model: nn.Module, path: str, device="cuda"):
    """Load kohya-format LoRA. Tolerates both key formats:
    correct ('Hunyuan_video_I2V_lora_...') and the buggy format saved without
    '_lora' ('Hunyuan_video_I2V_...') used by early checkpoints."""
    from safetensors.torch import load_file
    from hyvideo.utils.train_utils import convert_kohya_to_peft_keys

    weights = load_file(path)
    fixed = {}
    for k, v in weights.items():
        if ".alpha" in k:
            continue
        if "_lora_" not in k:
            k = k.replace("Hunyuan_video_I2V_", "Hunyuan_video_I2V_lora_", 1)
        fixed[k] = v
    peft_weights = convert_kohya_to_peft_keys(fixed, kohya_prefix="Hunyuan_video_I2V", device=device)
    model.load_state_dict(peft_weights, strict=False)
    return model
