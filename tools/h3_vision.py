# managed-by: opencode-agent
"""
h3_vision.py — Exact MiniMax-H3 FL2VA Qwen3-VL Vision Tower Conditioning (Stage 0.5).

Reproduces diffusers' `MiniMaxH3FL2VATextEncoderStep` + `Qwen3VLModel` verbatim without
materializing the 32B text transformer in PyTorch:
  1. Preprocesses fitted keyframe PIL images via `AutoImageProcessor` (`preprocessor_config.json`).
  2. Builds exact MiniMax-H3 presentation:
       "<Picture i>: " + <|vision_start|> + <|image_pad|> * N_i + <|vision_end|>  (per keyframe)
       + prompt verbatim (no chat template, no special tokens)
     and per-row modality tags (`0 = video` for vision block, `1 = text` for labels & prompt).
  3. Runs `Qwen3VLVisionModel` (~1.1 GiB FP16 on MPS, <1.5s) to emit:
       - `image_embeds` [N_vis, 5120] fp16
       - `deepstack_embeds` [3, N_vis, 5120] fp16 (injected after decoder layers 0, 1, 2)
  4. Computes exact 3D interleaved MRoPE `cos, sin` [seq_len, 64] fp32 via `Qwen3VLModel.get_rope_index`
     + `Qwen3VLTextRotaryEmbedding`, and writes a compact `vision_pack.bin` for `build/h3_qwen3_enc`.
"""
from __future__ import annotations

import os
import struct
import time
from types import SimpleNamespace

import numpy as np


H3VP_MAGIC = 0x50563348  # 'H3VP'


def encode_fl2va_vision_pack(
    vision_dir: str,
    tok_dir: str,
    prompt: str,
    images: list,
    tok_out: str,
    tags_out: str,
    pack_out: str,
) -> tuple[int, int]:
    """
    Build exact MiniMax-H3 FL2VA presentation tokens, per-row modality tags, and Qwen3-VL
    vision pack (`image_embeds` + 3x DeepStack + 3D interleaved mRoPE).
    Returns `(seq_len, num_vis_tokens)`.
    """
    import torch
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor, Qwen2TokenizerFast, Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLModel,
        Qwen3VLTextRotaryEmbedding,
        Qwen3VLVisionModel,
    )

    t0 = time.perf_counter()
    cfg = Qwen3VLConfig.from_pretrained(vision_dir)
    img_proc = AutoImageProcessor.from_pretrained(vision_dir)
    tokenizer = Qwen2TokenizerFast.from_pretrained(tok_dir)

    # 1. Preprocess keyframe images via exact Qwen3-VL image processor
    vision = img_proc(images=images, return_tensors="pt")
    pixel_values = vision["pixel_values"]          # [total_patches, C_patch]
    image_grid_thw = vision["image_grid_thw"]      # [K, 3]
    merge_size = img_proc.merge_size ** 2

    # 2. Build exact MiniMax-H3 FL2VA token sequence + per-row AdaLN tags (0=video, 1=text)
    vid_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    img_pad_id   = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vid_end_id   = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    if any(x is None or x < 0 for x in (vid_start_id, img_pad_id, vid_end_id)):
        raise RuntimeError("Tokenizer missing Qwen3-VL vision special tokens")

    token_ids: list[int] = []
    token_tags: list[int] = []
    for idx in range(len(images)):
        num_img_tok = int(image_grid_thw[idx].prod().item()) // merge_size
        label_ids = tokenizer(f"<Picture {idx + 1}>: ", add_special_tokens=False)["input_ids"]
        vision_ids = [vid_start_id] + [img_pad_id] * num_img_tok + [vid_end_id]
        token_ids += label_ids + vision_ids
        token_tags += [1] * len(label_ids) + [0] * len(vision_ids)

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not prompt_ids:
        raise ValueError("Empty prompt tokenization")
    token_ids += prompt_ids
    token_tags += [1] * len(prompt_ids)

    seq_len = len(token_ids)
    vis_indices = [i for i, tid in enumerate(token_ids) if tid == img_pad_id]
    num_vis = len(vis_indices)

    # 3. Compute exact 3D interleaved MRoPE cos/sin [seq_len, 64] on CPU FP32
    input_ids_t = torch.tensor([token_ids], dtype=torch.long)
    mm_types = np.zeros(seq_len, dtype=np.int64)
    mm_types[vis_indices] = 1  # image tokens = 1
    mm_token_type_ids = torch.tensor([mm_types.tolist()], dtype=torch.long)

    class _RopeHelper:
        config = cfg
        get_vision_position_ids = Qwen3VLModel.get_vision_position_ids

    position_ids, _ = Qwen3VLModel.get_rope_index(
        _RopeHelper(),
        input_ids=input_ids_t,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
    )
    rotary = Qwen3VLTextRotaryEmbedding(cfg.text_config)
    dummy_x = torch.empty((1, seq_len, 1), dtype=torch.float32)
    cos_full, sin_full = rotary(dummy_x, position_ids)  # [1, seq_len, 128]
    mrope_cos = cos_full[0, :, :64].contiguous().numpy().astype(np.float32)
    mrope_sin = sin_full[0, :, :64].contiguous().numpy().astype(np.float32)

    # 4. Run Qwen3VLVisionModel on Apple MPS FP16 (~1.1 GiB, <1.5s)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32
    st_path = os.path.join(vision_dir, "vision_fp16.safetensors")
    if not os.path.exists(st_path):
        raise FileNotFoundError(
            f"Missing Qwen3-VL vision weights: {st_path}. Run: python3 tools/extract_qwen3vl_vision.py"
        )

    vis_model = Qwen3VLVisionModel(cfg.vision_config)
    sd = load_file(st_path, device="cpu")
    missing, unexpected = vis_model.load_state_dict(sd, strict=False, assign=True)
    del sd
    if missing:
        raise RuntimeError(f"Qwen3VLVisionModel missing weights: {missing[:5]}")
    vis_model.to(device=device, dtype=dtype).eval()

    with torch.no_grad():
        out = vis_model(pixel_values.to(device=device, dtype=dtype), image_grid_thw.to(device=device))
        img_emb = out.pooler_output.to(device="cpu", dtype=torch.float16).contiguous()
        ds_list = [f.to(device="cpu", dtype=torch.float16).contiguous() for f in out.deepstack_features]

    del vis_model
    if device.type == "mps":
        torch.mps.empty_cache()

    if img_emb.shape[0] != num_vis or img_emb.shape[1] != 5120:
        raise RuntimeError(f"Vision embed shape mismatch: got {tuple(img_emb.shape)}, expected ({num_vis}, 5120)")
    ds_stack = torch.stack(ds_list, dim=0).contiguous()  # [3, num_vis, 5120] fp16

    if not torch.isfinite(img_emb).all() or not torch.isfinite(ds_stack).all():
        raise RuntimeError("Non-finite values in Qwen3-VL vision tower output!")

    # 5. Write tokens.bin, text_tags.bin, and vision_pack.bin
    np.asarray(token_ids, dtype=np.int32).tofile(tok_out)
    np.asarray(token_tags, dtype=np.uint8).tofile(tags_out)

    with open(pack_out, "wb") as pf:
        pf.write(struct.pack("<6I", H3VP_MAGIC, seq_len, num_vis, ds_stack.shape[0], 5120, 64))
        np.asarray(vis_indices, dtype=np.uint32).tofile(pf)
        img_emb.numpy().tofile(pf)
        ds_stack.numpy().tofile(pf)
        mrope_cos.tofile(pf)
        mrope_sin.tofile(pf)

    print(
        f"[Stage 0.5] Qwen3-VL Vision Tower: {len(images)} image(s) -> {num_vis} vis tokens "
        f"+ {len(prompt_ids)} prompt tokens = {seq_len} total (3x DeepStack + 3D mRoPE) in "
        f"{time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return seq_len, num_vis
