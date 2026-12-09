# managed-by: opencode-agent
"""
pack_qwen3vl.py — Streaming HuggingFace Qwen3-VL-32B (Layers 0..49 ONLY) -> .h3enc Packer.

Downloads only shards 00001..00011 of `MiniMaxAI/MiniMax-H3/text_encoder/` (dropping unused
layers 50..63, vision tower, final norm, and lm_head!), keeping at most 2 shards (~9 GiB)
on disk at once, packing layers 0..49 into our native W4 Lloyd-Max [N/32, K/32, 4, 32]
streaming layout + lazy-SSD FP16 embed_tokens -> models/qwen3vl_50l.h3enc (~14.2 GiB).
"""

import argparse
import json
import os
import struct
import subprocess
import numpy as np

from pack_h3m1 import (
    H3M1_PAGE_ALIGN,
    LLOYD_MAX_4BIT,
    LazySafetensors,
    align_up,
    download_file_curl,
    quantize_pack_w4_orbit,
)

H3ENC_MAGIC = 0x4E453348
H3ENC_VERSION = 1

QWEN3_HIDDEN = 5120
QWEN3_FFN = 25600
QWEN3_Q_HEADS = 64
QWEN3_KV_HEADS = 8
QWEN3_HEAD_DIM = 128
QWEN3_Q_DIM = 8192
QWEN3_KV_DIM = 1024
QWEN3_LAYERS = 50
QWEN3_VOCAB = 151936
QWEN3_ROPE_THETA = 5000000.0
QWEN3_RMS_EPS = 1e-6


def compute_layer_layout() -> tuple[dict, int]:
    cur = 0
    q_w4 = (QWEN3_HIDDEN * QWEN3_Q_DIM) // 2
    q_sc = (QWEN3_HIDDEN * QWEN3_Q_DIM // 32) * 2
    kv_w4 = (QWEN3_HIDDEN * QWEN3_KV_DIM) // 2
    kv_sc = (QWEN3_HIDDEN * QWEN3_KV_DIM // 32) * 2
    ffn_w4 = (QWEN3_HIDDEN * QWEN3_FFN) // 2
    ffn_sc = (QWEN3_HIDDEN * QWEN3_FFN // 32) * 2

    L = {}
    for name, w4s, scs in [
        ("q", q_w4, q_sc), ("k", kv_w4, kv_sc), ("v", kv_w4, kv_sc), ("o", q_w4, q_sc),
        ("gate", ffn_w4, ffn_sc), ("up", ffn_w4, ffn_sc), ("down", ffn_w4, ffn_sc),
    ]:
        L[f"{name}_w4"] = cur; cur = align_up(cur + w4s, 128)
        L[f"{name}_sc"] = cur; cur = align_up(cur + scs, 128)

    L["in_norm"] = cur; cur = align_up(cur + QWEN3_HIDDEN * 2, 128)
    L["post_norm"] = cur; cur = align_up(cur + QWEN3_HIDDEN * 2, 128)
    L["q_norm"] = cur; cur = align_up(cur + QWEN3_HEAD_DIM * 2, 128)
    L["k_norm"] = cur; cur = align_up(cur + QWEN3_HEAD_DIM * 2, 128)
    return L, align_up(cur, H3M1_PAGE_ALIGN)


def stream_pack_qwen3vl(repo: str, out_path: str, cache_dir: str) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    base_url = f"https://huggingface.co/{repo}/resolve/main/text_encoder"
    idx_path = os.path.join(cache_dir, "index.json")
    download_file_curl(f"{base_url}/model.safetensors.index.json", idx_path)
    with open(idx_path) as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    L, layer_bytes = compute_layer_layout()
    off_embed = H3M1_PAGE_ALIGN
    size_embed = align_up(QWEN3_VOCAB * QWEN3_HIDDEN * 2, H3M1_PAGE_ALIGN)
    off_layers = off_embed + size_embed
    total_file = off_layers + QWEN3_LAYERS * layer_bytes

    hdr = struct.pack(
        "<9I2fI5Q16f",
        H3ENC_MAGIC, H3ENC_VERSION, QWEN3_LAYERS,
        QWEN3_HIDDEN, QWEN3_FFN, QWEN3_Q_HEADS, QWEN3_KV_HEADS, QWEN3_HEAD_DIM, QWEN3_VOCAB,
        QWEN3_ROPE_THETA, QWEN3_RMS_EPS, 0,
        off_embed, size_embed, off_layers, layer_bytes, total_file,
        *LLOYD_MAX_4BIT.tolist(),
    )

    prog_path = out_path + ".progress.json"
    done_units = set()
    if os.path.exists(prog_path) and os.path.exists(out_path):
        with open(prog_path) as pf:
            done_units = set(json.load(pf).get("done", []))
        print(f"[pack_qwen3vl] Resuming {out_path} ({len(done_units)}/51 units packed)", flush=True)

    if not (os.path.exists(out_path) and done_units):
        with open(out_path, "wb") as f:
            f.seek(total_file - 1)
            f.write(b"\x00")
            f.seek(0)
            f.write(hdr)

    def save_progress(u: str):
        done_units.add(u)
        with open(prog_path, "w") as pf:
            json.dump({"done": sorted(done_units)}, pf)

    loaded_shards: dict[str, LazySafetensors] = {}
    shard_files: dict[str, str] = {}

    def get_tensor(key: str) -> np.ndarray:
        sh = weight_map[key]
        if sh not in loaded_shards:
            local = os.path.join(cache_dir, sh)
            download_file_curl(f"{base_url}/{sh}", local)
            shard_files[sh] = local
            loaded_shards[sh] = LazySafetensors(local)
        return loaded_shards[sh].get(key)

    def layer_keys(l: int) -> list[str]:
        p = f"model.language_model.layers.{l}"
        return [
            f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight", f"{p}.mlp.down_proj.weight",
            f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.k_norm.weight",
        ]

    all_unit_keys = {"embed": ["model.language_model.embed_tokens.weight"]}
    for l in range(QWEN3_LAYERS):
        all_unit_keys[f"layer_{l}"] = layer_keys(l)

    def release_unused(cur_u: str):
        needed = set()
        for u, ks in all_unit_keys.items():
            if u != cur_u and u not in done_units:
                for k in ks:
                    needed.add(weight_map[k])
        for sh in list(loaded_shards.keys()):
            if sh not in needed:
                loaded_shards.pop(sh).close()
                p = shard_files.pop(sh, None)
                if p and os.path.exists(p):
                    os.remove(p)
                    print(f"[cleanup] Removed consumed text_encoder shard {sh}", flush=True)

    with open(out_path, "r+b") as out_f:
        out_f.seek(0)
        out_f.write(hdr)

        if "embed" not in done_units:
            print("[pack_qwen3vl] Packing lazy-SSD FP16 embed_tokens [151936, 5120]...", flush=True)
            emb = get_tensor("model.language_model.embed_tokens.weight").astype(np.float16).tobytes()
            out_f.seek(off_embed)
            out_f.write(emb)
            out_f.flush()
            save_progress("embed")
            release_unused("embed")

        for l in range(QWEN3_LAYERS):
            unit = f"layer_{l}"
            if unit in done_units:
                continue
            print(f"[pack_qwen3vl] Packing Qwen3-VL layer {l:02d}/49 ...", flush=True)
            p = f"model.language_model.layers.{l}"
            buf = bytearray(layer_bytes)

            for tag, kname in [
                ("q", f"{p}.self_attn.q_proj.weight"),
                ("k", f"{p}.self_attn.k_proj.weight"),
                ("v", f"{p}.self_attn.v_proj.weight"),
                ("o", f"{p}.self_attn.o_proj.weight"),
                ("gate", f"{p}.mlp.gate_proj.weight"),
                ("up", f"{p}.mlp.up_proj.weight"),
                ("down", f"{p}.mlp.down_proj.weight"),
            ]:
                W_kn = get_tensor(kname).T  # [in, out]
                w4_b, sc_b = quantize_pack_w4_orbit(W_kn)
                buf[L[f"{tag}_w4"]:L[f"{tag}_w4"] + len(w4_b)] = w4_b
                buf[L[f"{tag}_sc"]:L[f"{tag}_sc"] + len(sc_b)] = sc_b

            for tag, kname in [
                ("in_norm", f"{p}.input_layernorm.weight"),
                ("post_norm", f"{p}.post_attention_layernorm.weight"),
                ("q_norm", f"{p}.self_attn.q_norm.weight"),
                ("k_norm", f"{p}.self_attn.k_norm.weight"),
            ]:
                b = get_tensor(kname).astype(np.float16).tobytes()
                buf[L[tag]:L[tag] + len(b)] = b

            out_f.seek(off_layers + l * layer_bytes)
            out_f.write(buf)
            out_f.flush()
            save_progress(unit)
            release_unused(unit)

    release_unused("")
    if os.path.exists(prog_path):
        os.remove(prog_path)
    print(f"[pack_qwen3vl] COMPLETE! 50-layer Qwen3-VL -> {out_path} ({total_file / (1024**3):.2f} GiB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Qwen3-VL-32B (L0..49) -> .h3enc streaming packer")
    ap.add_argument("--repo", type=str, default="MiniMaxAI/MiniMax-H3")
    ap.add_argument("--cache-dir", type=str, default="models/_tmp_enc")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    stream_pack_qwen3vl(args.repo, args.out, args.cache_dir)


if __name__ == "__main__":
    main()
