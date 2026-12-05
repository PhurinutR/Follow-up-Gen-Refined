"""Text conditioning wrapper: MLLM (llava-llama-3-8b) + CLIP, with ablation modes.

Modes (cfg['text_encoder']['mode']):
  mllm - prompt + most-recent-history slice go through the MLLM; prompt through CLIP.
  clip - MLLM states are replaced by zeros (CLIP only).   [ablation 1]
  none - both text conditioners are zeros.

The MLLM template is a medical adaptation of the original I2V template. It keeps
the exact structural invariants the encoder's cropping logic relies on:
<image> right after the system header (image tokens at positions 5..581 after
expansion) and a trailing assistant header ending with the "\n\n" token (271).
crop_start is computed with the tokenizer at init (no hardcoding).
"""
import torch
from PIL import Image

from hyvideo.text_encoder import TextEncoder

MED_SYSTEM = (
    "You are a neuroradiology AI assistant. Given the reference brain MRI slice and the "
    "patient's clinical context, describe the patient's condition, treatment, genomic profile, "
    "and the expected tumor progression on future imaging:"
)

MED_TEMPLATE_VIDEO_I2V = (
    "<|start_header_id|>system<|end_header_id|>\n\n<image>\n"
    + MED_SYSTEM
    + "<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)


def compute_crop_start(tokenizer, template: str) -> int:
    """Token index where the user prompt content starts (image counted as 1 token)."""
    prefix = template.split("{}")[0]
    return len(tokenizer(prefix, add_special_tokens=True)["input_ids"])


class TextConditioner:
    def __init__(self, cfg: dict, device: str = "cuda"):
        tc = cfg["text_encoder"]
        self.cfg = cfg
        self.mode = tc["mode"]
        self.device = device
        self.text_len = tc["text_len"]
        mb = cfg["paths"]["model_base"]
        prec = tc["precision"]

        self.mllm = None
        if self.mode == "mllm":
            self.mllm = TextEncoder(
                text_encoder_type="llm-i2v",
                max_length=tc["text_len"],
                text_encoder_precision=prec,
                text_encoder_path=f"{mb}/text_encoder_i2v",
                tokenizer_type="llm-i2v",
                prompt_template={"template": MED_TEMPLATE_VIDEO_I2V},
                prompt_template_video={
                    "template": MED_TEMPLATE_VIDEO_I2V,
                    "crop_start": -1,  # filled below after tokenizer load
                    "image_emb_start": 5,
                    "image_emb_end": 581,
                    "image_emb_len": 576,
                    "double_return_token_id": 271,
                },
                hidden_state_skip_layer=tc["hidden_state_skip_layer"],
                i2v_mode=True,
                image_embed_interleave=4,
                use_attention_mask=True,
                device=device,
            )
            crop_start = compute_crop_start(self.mllm.tokenizer, MED_TEMPLATE_VIDEO_I2V)
            self.mllm.prompt_template_video["crop_start"] = crop_start
            self.mllm.prompt_template["crop_start"] = crop_start

        self.clip = None
        if self.mode in ("mllm", "clip"):
            self.clip = TextEncoder(
                text_encoder_type="clipL",
                max_length=77,
                text_encoder_precision=prec,
                text_encoder_path=f"{mb}/text_encoder_2",
                tokenizer_type="clipL",
                use_attention_mask=False,
                device=device,
            )

    @torch.no_grad()
    def encode(self, prompts: list, pil_images: list = None):
        """Returns dict(text_states, text_mask, text_states_2). Zeros when disabled."""
        b = len(prompts)
        out = {}
        if self.mllm is not None:
            batch = self.mllm.text2tokens(prompts, data_type="video")
            res = self.mllm.encode(batch, data_type="video", semantic_images=pil_images)
            out["text_states"] = res.hidden_state
            out["text_mask"] = res.attention_mask
        else:
            out["text_states"] = torch.zeros(
                b, self.text_len, 4096, device=self.device, dtype=torch.float16)
            out["text_mask"] = torch.ones(
                b, self.text_len, device=self.device, dtype=torch.long)

        if self.clip is not None:
            res2 = self.clip.encode(self.clip.text2tokens(prompts), data_type="image")
            out["text_states_2"] = res2.hidden_state
        else:
            out["text_states_2"] = torch.zeros(
                b, 768, device=self.device, dtype=torch.float16)
        return out
