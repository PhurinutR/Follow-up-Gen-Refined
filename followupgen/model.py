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
    """Load the pretrained causal 3D VAE; encoder stays 3-channel (t1c,t1n,t2f),
    decoder head expands 3->4 channels (adds the tumor-mask output channel).

    If cfg['vae']['ckpt'] points to a fine-tuned checkpoint, load it instead.
    """
    vc = cfg["vae"]
    vae, vae_path, s_ratio, t_ratio = load_vae(
        vc["name"], vc["precision"], logger=None,
        vae_path=f"{cfg['paths']['model_base']}/hunyuan-video-i2v-720p/vae",
        device=device,
    )
    n_in, n_out = vc["in_channels"], vc["out_channels"]
    vae.encoder.conv_in = expand_conv3d_in_channels(vae.encoder.conv_in, n_in)
    vae.decoder.conv_out = expand_conv3d_out_channels(vae.decoder.conv_out, n_out)
    if vc.get("ckpt"):
        state = torch.load(vc["ckpt"], map_location=device)
        vae.load_state_dict(state if "state_dict" not in state else state["state_dict"])
    vae.config["in_channels"] = n_in
    vae.config["out_channels"] = n_out
    vae.requires_grad_(trainable)
    if trainable:
        vae.train()
    return vae, s_ratio, t_ratio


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
    """Save LoRA weights in kohya format (same as the original repo)."""
    from safetensors.torch import save_file
    from hyvideo.utils.train_utils import get_module_kohya_state_dict

    sd = get_module_kohya_state_dict(model, prefix="Hunyuan_video_I2V", dtype=dtype)
    save_file(sd, path)


def load_lora_kohya(model: nn.Module, path: str, device="cuda"):
    from hyvideo.utils.train_utils import load_lora

    return load_lora(model, path, device=device)
