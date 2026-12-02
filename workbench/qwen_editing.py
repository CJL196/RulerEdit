"""Qwen editing with ordered source and visual-cue roles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

ROLE_IDS = {"target": 0, "source": 1, "move": 2, "resize": 3}


def input_keys(row):
    roles = row["input_roles"]
    if roles not in (["source", "move"], ["source", "resize"],
                     ["source", "move", "resize"]):
        raise ValueError(f"Unsupported image roles: {roles}")
    return ["condition_" + role for role in roles]


def install_role_rope(transformer):
    """Reuse native frequency computation; change only the image/frame index."""
    import torch
    from torch import nn

    class FixedRoleRope(nn.Module):
        def __init__(self, native):
            super().__init__()
            self.native = native
            self.roles = None

        def forward(self, video_fhw, device=None, max_txt_seq_len=None):
            if not self.roles or max_txt_seq_len is None:
                raise ValueError("Explicit image roles and text length required")
            if isinstance(video_fhw, list):
                if any(item != video_fhw[0] for item in video_fhw):
                    raise ValueError("Heterogeneous shapes in RoPE batch")
                shapes = video_fhw[0]
            else:
                shapes = [video_fhw]
            if len(shapes) != len(self.roles) or self.roles[0] != 0:
                raise ValueError("RoPE role/latent block mismatch")
            frequencies = []
            maximum = 0
            for role, (frame, height, width) in zip(self.roles, shapes):
                if frame != 1:
                    raise ValueError("Only single-frame editing supported")
                frequencies.append(self.native._compute_video_freqs(
                    frame, height, width, role, device))
                maximum = max(maximum, height // 2 if self.native.scale_rope else height,
                              width // 2 if self.native.scale_rope else width)
            positive, _ = self.native._get_device_freqs(device)
            text = positive[maximum:maximum + int(max_txt_seq_len)]
            return torch.cat(frequencies, dim=0), text

    if transformer.pos_embed.__class__.__name__ != "QwenEmbedRope":
        raise ValueError("Expected the audited native QwenEmbedRope")
    transformer.pos_embed = FixedRoleRope(transformer.pos_embed)


def image_rgb(path):
    with Image.open(path) as image:
        value = image.convert("RGB")
    if value.size != (768, 512):
        raise ValueError("Frozen model image dimensions changed")
    return value


def explicit_prompt_mask(embeds, mask):
    # Native Qwen elides an all-valid mask; caches must retain it for later padding.
    if mask is None:
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    if mask.shape != embeds.shape[:2]:
        raise ValueError("Prompt embedding/mask shapes differ")
    return mask


class FrozenEncoder:
    """Encode the positive and negative prompts with their ordered condition images."""

    def __init__(self, model_root, device):
        self.model_root, self.device = Path(model_root), device
        self.text_pipe = None

    def load_text(self):
        from diffusers import QwenImageEditPlusPipeline
        self.text_pipe = QwenImageEditPlusPipeline.from_pretrained(
            self.model_root, transformer=None, vae=None, torch_dtype=torch.bfloat16
        ).to(self.device)

    @torch.inference_mode()
    def text(self, row, data_root):
        if self.text_pipe is None:
            raise RuntimeError("Text encoder not loaded")
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
            calculate_dimensions, CONDITION_IMAGE_SIZE,
        )
        images = [image_rgb(Path(data_root) / row[key])
                  for key in input_keys(row)]
        images = [
            self.text_pipe.image_processor.resize(image, height, width)
            for image in images
            for width, height in [calculate_dimensions(CONDITION_IMAGE_SIZE, image.width / image.height)]
        ]
        embeds, mask = self.text_pipe.encode_prompt(
            prompt=row["instruction"], image=images, device=self.device,
        )
        mask = explicit_prompt_mask(embeds, mask)
        result = {"prompt_embeds": embeds[0].cpu().contiguous(),
                  "prompt_mask": mask[0].cpu().contiguous()}
        negative, negative_mask = self.text_pipe.encode_prompt(
            prompt=" ", image=images, device=self.device,
        )
        negative_mask = explicit_prompt_mask(negative, negative_mask)
        result.update(negative_prompt_embeds=negative[0].cpu().contiguous(),
                      negative_prompt_mask=negative_mask[0].cpu().contiguous())
        return result


class FlowModel(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer
        install_role_rope(transformer)

    def velocity(self, batch, noisy, sigma):
        target = noisy
        references = batch["references"]
        from diffusers import QwenImageEditPlusPipeline as Pipeline
        b, c, _, h, w = target.shape
        packed = [Pipeline._pack_latents(value, b, c, h, w) for value in (noisy, *references)]
        roles = [0] + [ROLE_IDS[role] for role in batch["input_roles"]]
        if len(references) + 1 != len(roles):
            raise ValueError("Reference/role count mismatch")
        self.transformer.pos_embed.roles = roles
        shapes = [[(1, h // 2, w // 2)] * len(roles) for _ in range(b)]
        hidden = torch.cat(packed, dim=1)
        prediction = self.transformer(
            hidden_states=hidden, timestep=sigma, guidance=None,
            encoder_hidden_states=batch["prompt_embeds"],
            encoder_hidden_states_mask=batch["prompt_mask"],
            img_shapes=shapes, return_dict=False,
        )[0][:, :packed[0].shape[1]]
        return Pipeline._unpack_latents(prediction, h * 8, w * 8, 8)

    def forward(self, batch, noise, sigma):
        return self.velocity(batch, noise, sigma)


def load_flow_model(config):
    from peft import LoraConfig
    from diffusers import QwenImageTransformer2DModel
    transformer = QwenImageTransformer2DModel.from_pretrained(
        config["model"], subfolder="transformer", torch_dtype=torch.bfloat16
    )
    if not transformer.config.zero_cond_t:
        raise ValueError("Qwen 2511 requires zero_cond_t conditioning")
    targets = ["to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj",
               "to_out.0", "to_add_out"]
    transformer.requires_grad_(False)
    transformer.add_adapter(LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        init_lora_weights="gaussian", target_modules=targets,
    ))
    return FlowModel(transformer)


def _read_lora(directory):
    from diffusers import QwenImageEditPlusPipeline
    pipeline = QwenImageEditPlusPipeline
    state = pipeline.lora_state_dict(directory)
    if isinstance(state, tuple):
        state = state[0]
    state = {key.removeprefix("transformer."): value for key, value in state.items()
             if key.startswith("transformer.")}
    return state


def verify_lora(model, directory):
    from peft.utils import get_peft_model_state_dict
    state = _read_lora(directory)
    loaded = get_peft_model_state_dict(model.transformer)
    if set(loaded) != set(state):
        raise ValueError("Restored LoRA key set differs from saved adapter")
    for key, value in state.items():
        actual = loaded[key].detach().cpu()
        if not torch.equal(actual, value.to(dtype=actual.dtype).cpu()):
            raise ValueError(f"Restored LoRA tensor mismatch: {key}")


def restore_lora(model, directory):
    from peft import set_peft_model_state_dict
    state = _read_lora(directory)
    result = set_peft_model_state_dict(model.transformer, state, adapter_name="default")
    if result.unexpected_keys:
        raise ValueError(f"Unexpected LoRA keys: {result.unexpected_keys[:5]}")
    if any("lora_" in key for key in result.missing_keys):
        raise ValueError("Missing LoRA parameters while restoring checkpoint")
    verify_lora(model, directory)


def schedule(config, device, sequence_length, count):
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(config["model"], subfolder="scheduler")
    sigmas = np.linspace(1, 1/count, count)
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
    mu = calculate_shift(sequence_length,scheduler.config.base_image_seq_len,
                         scheduler.config.max_image_seq_len,
                         scheduler.config.base_shift,scheduler.config.max_shift)
    scheduler.set_timesteps(count,device=device,sigmas=sigmas,mu=mu)
    scheduler.set_begin_index(0)
    return scheduler


def decode(decoder, latent):
    mean = torch.tensor(decoder.config.latents_mean,device=latent.device,
                        dtype=latent.dtype).reshape(1,-1,1,1,1)
    std = torch.tensor(decoder.config.latents_std,device=latent.device,
                       dtype=latent.dtype).reshape(1,-1,1,1,1)
    pixels = decoder.decode((latent*std+mean).to(decoder.dtype),return_dict=False)[0][:,:,0]
    from diffusers.image_processor import VaeImageProcessor
    return VaeImageProcessor().postprocess(pixels,output_type="pil")


def qwen_cfg(conditional, negative, scale):
    from diffusers import QwenImageEditPlusPipeline as Pipeline
    b,c,_,h,w=conditional.shape
    combined=negative+scale*(conditional-negative)
    packed_cond=Pipeline._pack_latents(conditional,b,c,h,w)
    packed=Pipeline._pack_latents(combined,b,c,h,w)
    ratio=torch.linalg.vector_norm(packed_cond,dim=-1,keepdim=True)/torch.linalg.vector_norm(
        packed,dim=-1,keepdim=True
    ).clamp_min(1e-12)
    return Pipeline._unpack_latents(packed*ratio,h*8,w*8,8)
