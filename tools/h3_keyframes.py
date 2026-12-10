# managed-by: claude (keyframe conditioning for h3_generate.py; mirrors diffusers' MiniMax-H3 fl2va steps)
"""
h3_keyframes.py - first / last frame conditioning (MiniMax-H3 `fl2va`) for the h3-t6000 pipeline.

What the released model does with a keyframe, and what this file reproduces:

  1. Fit the image to the canvas.  The first keyframe given is STRETCHED onto (width, height) with LANCZOS;
     a second one is cover-cropped (MiniMaxH3ResizeStep).
  2. Encode it with the video VAE's spatial encoder: ImageNet-normalized pixels, posterior SAMPLED under a fixed
     seed (42), rounded to float16, then normalized with latents_mean / latents_std (encode_vae_condition).
  3. h3_t6000 does the rest: noises the latents to t = 0.999, packs them as conditioning rows at the first / last
     frame's rotary position, feeds them on every step and never updates them.

What is NOT reproduced yet: the released model also prepends '<Picture i>: ' plus a Qwen3-VL vision block for every
keyframe to the prompt. That needs the vision tower, which the packed text encoder does not carry. The keyframe
latents alone still anchor the frame; expect weaker adherence than the hosted model until the vision block exists.

Only the VAE encoder is loaded (encoder.* and quant_conv.* from the original shards in models/vae/); the 36-layer
decoder is never materialized.
"""
from __future__ import annotations

import json
import os

import numpy as np

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
ENCODE_SEED = 42


def fit_keyframes(first, last, width: int, height: int):
    """
    Put the keyframes onto the (width, height) canvas the way MiniMaxH3ResizeStep does.
    Returns (images, anchors): PIL RGB images in packed order and 'first' / 'last' per image.
    """
    from PIL import Image

    keyframes = [k for k in (first, last) if k is not None]
    anchors = [a for a, k in (("first", first), ("last", last)) if k is not None]
    prepared = []
    for index, keyframe in enumerate(keyframes):
        keyframe = keyframe.convert("RGB")
        if keyframe.size == (width, height):
            prepared.append(keyframe)
        elif index == 0:
            prepared.append(keyframe.resize((width, height), Image.Resampling.LANCZOS))
        else:
            scale = max(width / keyframe.size[0], height / keyframe.size[1])
            resized_size = (max(width, round(keyframe.size[0] * scale)), max(height, round(keyframe.size[1] * scale)))
            left = max(0, (resized_size[0] - width) // 2)
            top = max(0, (resized_size[1] - height) // 2)
            resized = keyframe.resize(resized_size, Image.Resampling.LANCZOS)
            prepared.append(resized.crop((left, top, left + width, top + height)))
    return prepared, anchors


def load_vae_encoder(vae_dir: str):
    """AutoencoderKLMiniMaxH3 with only its encoder and quant_conv loaded (float32, CPU)."""
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors import safe_open

    with open(os.path.join(vae_dir, "config.json")) as f:
        cfg = json.load(f)

    fast_enc = os.path.join(vae_dir, "encoder_fp32.safetensors")
    with init_empty_weights():  # no memory is allocated for the decoder we are about to drop
        vae = AutoencoderKLMiniMaxH3.from_config(cfg)
    vae.decoder = None
    vae.post_quant_conv = None
    state = {}
    if os.path.exists(fast_enc):
        with safe_open(fast_enc, framework="pt", device="cpu") as f:
            for k in f.keys():
                state[k] = f.get_tensor(k).to(torch.float32)
    else:
        with open(os.path.join(vae_dir, "diffusion_pytorch_model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        keys = [k for k in weight_map if k.startswith("encoder.") or k.startswith("quant_conv.")]
        if not keys:
            raise RuntimeError(f"{vae_dir} has no encoder weights; keyframes need encoder_fp32.safetensors or the original VAE shards")
        for shard in sorted({weight_map[k] for k in keys}):
            if not os.path.exists(os.path.join(vae_dir, shard)):
                raise RuntimeError(f"keyframes need encoder_fp32.safetensors or original VAE shard {shard} in {vae_dir}")
        for shard in sorted({weight_map[k] for k in keys}):
            with safe_open(os.path.join(vae_dir, shard), framework="pt", device="cpu") as f:
                for k in keys:
                    if weight_map[k] == shard:
                        state[k] = f.get_tensor(k).to(torch.float32)
    vae.load_state_dict(state, strict=False, assign=True)
    unloaded = [n for n, p in list(vae.encoder.named_parameters()) + list(vae.quant_conv.named_parameters()) if p.is_meta]
    if unloaded:
        raise RuntimeError(f"VAE encoder parameters missing from the shards: {unloaded[:5]} ...")
    return vae.eval()


def encode_keyframes(vae, images) -> np.ndarray:
    """
    Released-model recipe (diffusers encode_vae_condition) for each keyframe.
    Returns float32 [K, latent_channels, H / 16, W / 16], normalized conditioning latents.
    """
    import torch

    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    out = []
    with torch.no_grad():
        for image in images:
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None, :, None]  # [1, 3, 1, H, W] uint8
            pixels = (pixels.to(torch.float32).div(255.0) - pixel_mean) / pixel_std
            posterior = vae.encode(pixels, return_dict=False)[0]
            latents = posterior.sample(generator=torch.Generator().manual_seed(ENCODE_SEED))
            latents = latents.to(torch.float16).float().cpu()
            latents = (latents - latents_mean) / latents_std
            if latents.shape[2] != 1:
                raise RuntimeError(f"expected one latent frame per keyframe, got {tuple(latents.shape)}")
            out.append(latents[0, :, 0].numpy())
    return np.ascontiguousarray(np.stack(out), dtype=np.float32)


def prepare_keyframe_latents(vae_dir: str, first_path: str | None, last_path: str | None, width: int, height: int):
    """Load, fit and encode the keyframes. Returns (latents [K, 24, H/16, W/16] float32, anchors, fitted images)."""
    from PIL import Image

    if width % 32 or height % 32:
        raise ValueError(f"keyframes need a canvas that is a multiple of 32, got {width}x{height}")
    first = Image.open(first_path) if first_path else None
    last = Image.open(last_path) if last_path else None
    images, anchors = fit_keyframes(first, last, width, height)
    vae = load_vae_encoder(vae_dir)
    latents = encode_keyframes(vae, images)
    del vae
    expected = (len(images), latents.shape[1], height // 16, width // 16)
    if latents.shape != expected:
        raise RuntimeError(f"keyframe latents have shape {latents.shape}, expected {expected}")
    return latents, anchors, images
