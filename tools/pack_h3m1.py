# managed-by: opencode-agent
"""
pack_h3m1.py — Streaming HuggingFace MiniMax-H3 -> .h3m1 (v2) Single-File Packer.

Supports `--stream-hf`: downloads at most 2 shards (~9.4 GiB peak) at a time from
`MiniMaxAI/MiniMax-H3/transformer/`, merges LightX2V Turbo LoRA (with exact alpha/rank
scaling!), collapses 13.01B AdaLN via 256-node Chebyshev-SVD (r=16), applies OrbitQuant
RPBH + Lloyd-Max W4 tile swizzling, packs globals + 2 refiner blocks + 50 DiT blocks
into a 10.76 GiB 16 KB page-aligned .h3m1 file, and deletes raw shards immediately!
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import urllib.request
import numpy as np

H3M1_MAGIC = 0x314D3348
H3M1_VERSION = 2
H3M1_PAGE_ALIGN = 16384
H3M1_QUANT_W4_ORBIT = 1
H3M1_QUANT_W8_SYM = 2

H3_HIDDEN = 5376
H3_HEADS = 56
H3_HEAD_DIM = 128
H3_ATTN_DIM = 7168
H3_FFN_DIM = 14336
H3_TIME_DIM = 2688
H3_MODS = 3
H3_ADALN_OUT = 6 * H3_HIDDEN * H3_MODS  # 96,768
H3_VIDEO_PATCH_DIM = 96
H3_AUDIO_CHANNELS = 32
H3_TEXT_DIM = 5120

LLOYD_MAX_4BIT = np.array([
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9423, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9423,
     1.2562,  1.6180,  2.0690,  2.7326,
], dtype=np.float32)
LLOYD_BOUNDS = 0.5 * (LLOYD_MAX_4BIT[:-1] + LLOYD_MAX_4BIT[1:])


def align_up(x: int, align: int) -> int:
    return (x + align - 1) & ~(align - 1)


def sylvester_hadamard_32() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(5):
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(32.0)


H32 = sylvester_hadamard_32()


class LazySafetensors:
    """Zero-RAM-bloat safetensors reader: keeps only JSON header in RAM, reads 1 tensor at a time."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        hdr_len = struct.unpack("<Q", self._f.read(8))[0]
        self.hdr = json.loads(self._f.read(hdr_len))
        self.meta = self.hdr.pop("__metadata__", {})
        self.data_start = 8 + hdr_len

    def get(self, key: str) -> np.ndarray:
        info = self.hdr[key]
        off0, off1 = info["data_offsets"]
        shape = tuple(info["shape"])
        dtype = info["dtype"]
        self._f.seek(self.data_start + off0)
        raw = self._f.read(off1 - off0)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        elif dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {key}")

    def close(self):
        if self._f:
            self._f.close()
            self._f = None


def apply_rpbh_32(W_kn: np.ndarray, sign_bits: np.ndarray) -> np.ndarray:
    K, N = W_kn.shape
    signs = np.ones(K, dtype=np.float32)
    for blk in range(K // 32):
        w = int(sign_bits[blk])
        for bit in range(32):
            if (w >> bit) & 1:
                signs[blk * 32 + bit] = -1.0
    W_s = W_kn * signs[:, None]
    W_r = np.einsum("ij,bjn->bin", H32, W_s.reshape(K // 32, 32, N), optimize=True)
    return W_r.reshape(K, N)


def quantize_pack_w4_orbit(W_kn: np.ndarray) -> tuple[bytes, bytes]:
    K, N = W_kn.shape
    num_kt = K // 32
    num_nt = N // 32
    tiles = W_kn.reshape(num_kt, 32, num_nt, 32).transpose(2, 0, 1, 3)  # [nt, kt, 32(kr), 32(lane)]
    std = np.sqrt(np.mean(tiles * tiles, axis=2) + 1e-12)
    scales_f16 = std.astype(np.float16)
    inv_scale = 1.0 / np.maximum(scales_f16.astype(np.float32), 1e-6)
    normed = tiles * inv_scale[:, :, None, :]
    codes = np.digitize(normed, LLOYD_BOUNDS).astype(np.uint32)
    codes_4x8 = codes.reshape(num_nt, num_kt, 4, 8, 32)
    packed = np.zeros((num_nt, num_kt, 4, 32), dtype=np.uint32)
    for b in range(8):
        packed |= (codes_4x8[:, :, :, b, :] << (b * 4))
    return packed.tobytes(), scales_f16.tobytes()


def quantize_pack_w8_sym(W_kn: np.ndarray) -> tuple[bytes, bytes]:
    """Symmetric group-32 INT8 packing -> [nt, kt, 8(word), 32(lane)] uint32 (4 int8 K-rows per word)."""
    K, N = W_kn.shape
    num_kt = K // 32
    num_nt = N // 32
    tiles = W_kn.reshape(num_kt, 32, num_nt, 32).transpose(2, 0, 1, 3)  # [nt, kt, 32(kr), 32(lane)]
    amax = np.max(np.abs(tiles), axis=2)  # [nt, kt, 32(lane)]
    scales_f16 = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float16)
    inv_scale = 1.0 / np.maximum(scales_f16.astype(np.float32), 1e-7)
    q = np.clip(np.rint(tiles * inv_scale[:, :, None, :]), -127, 127).astype(np.int8)
    # Pack 4 consecutive K-rows into uint32 little-endian bytes for coalesced char4 loads per lane!
    q_8x4 = q.reshape(num_nt, num_kt, 8, 4, 32).transpose(0, 1, 2, 4, 3).copy()  # [nt, kt, 8, 32, 4] int8
    packed_u32 = q_8x4.view(np.uint32).reshape(num_nt, num_kt, 8, 32)
    return packed_u32.tobytes(), scales_f16.tobytes()


def compute_globals_layout(adaln_rank: int) -> tuple[dict, int]:
    cur = 0
    G = {}
    def add(name: str, nbytes: int):
        nonlocal cur
        G[name] = cur
        cur = align_up(cur + nbytes, 128)

    add("te_w1", H3_HIDDEN * 256 * 4)
    add("te_b1", H3_HIDDEN * 4)
    add("te_w2", H3_TIME_DIM * H3_HIDDEN * 4)
    add("te_b2", H3_TIME_DIM * 4)
    add("adaln_vr", adaln_rank * H3_TIME_DIM * 4)
    add("proj_in_w", H3_HIDDEN * H3_VIDEO_PATCH_DIM * 4)
    add("proj_in_b", H3_HIDDEN * 4)
    add("audio_proj_in_w", H3_HIDDEN * H3_AUDIO_CHANNELS * 4)
    add("audio_proj_in_b", H3_HIDDEN * 4)
    add("ctx_emb_w", H3_HIDDEN * H3_TEXT_DIM * 2)
    add("ctx_emb_b", H3_HIDDEN * 2)
    add("refiner_final_norm", H3_HIDDEN * 2)
    add("norm_out_norm", H3_HIDDEN * 2)
    add("norm_out_lin_w", (2 * H3_HIDDEN) * H3_TIME_DIM * 2)
    add("norm_out_lin_b", (2 * H3_HIDDEN) * 2)
    add("proj_out_w", H3_VIDEO_PATCH_DIM * H3_HIDDEN * 4)
    add("proj_out_b", H3_VIDEO_PATCH_DIM * 4)
    add("audio_proj_out_w", H3_AUDIO_CHANNELS * H3_HIDDEN * 4)
    add("audio_proj_out_b", H3_AUDIO_CHANNELS * 4)
    return G, align_up(cur, H3M1_PAGE_ALIGN)


def compute_block_layout(adaln_rank: int, quant_mode: int = H3M1_QUANT_W4_ORBIT) -> tuple[dict, int]:
    cur = 0
    if quant_mode == H3M1_QUANT_W8_SYM:
        qkv_w4 = H3_HIDDEN * H3_ATTN_DIM
        ffn_w4 = H3_HIDDEN * H3_FFN_DIM
    else:
        qkv_w4 = (H3_HIDDEN * H3_ATTN_DIM) // 2
        ffn_w4 = (H3_HIDDEN * H3_FFN_DIM) // 2
    qkv_sc = (H3_HIDDEN * H3_ATTN_DIM // 32) * 2
    ffn_sc = (H3_HIDDEN * H3_FFN_DIM // 32) * 2
    L = {}
    for name, w4s, scs in [
        ("to_q", qkv_w4, qkv_sc), ("to_k", qkv_w4, qkv_sc),
        ("to_v", qkv_w4, qkv_sc), ("to_out", qkv_w4, qkv_sc),
        ("ff_gate", ffn_w4, ffn_sc), ("ff_up", ffn_w4, ffn_sc), ("ff_down", ffn_w4, ffn_sc),
    ]:
        L[f"{name}_w4"] = cur; cur = align_up(cur + w4s, 128)
        L[f"{name}_sc"] = cur; cur = align_up(cur + scs, 128)

    L["norm1_w"] = cur; cur = align_up(cur + H3_HIDDEN * 2, 128)
    L["norm2_w"] = cur; cur = align_up(cur + H3_HIDDEN * 2, 128)
    L["norm_q"]  = cur; cur = align_up(cur + H3_HEAD_DIM * 2, 128)
    L["norm_k"]  = cur; cur = align_up(cur + H3_HEAD_DIM * 2, 128)
    L["rpbh_signs"] = cur; cur = align_up(cur + (H3_HIDDEN // 32) * 4, 128)
    L["adaln_q8"]    = cur; cur = align_up(cur + H3_ADALN_OUT * adaln_rank, 128)
    L["adaln_scale"] = cur; cur = align_up(cur + H3_ADALN_OUT * 2, 128)
    L["adaln_bias"]  = cur; cur = align_up(cur + H3_ADALN_OUT * 2, 128)
    return L, align_up(cur, H3M1_PAGE_ALIGN)


def fit_chebyshev_svd(w1, b1, w2, b2, rank: int) -> tuple[np.ndarray, float]:
    half = 128
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float64) / half)
    ts = 0.5 * (1.0 - np.cos(math.pi * np.arange(256, dtype=np.float64) / 255.0))
    args = ts[:, None] * freqs[None, :]
    sin_emb = np.concatenate([np.cos(args), np.sin(args)], axis=1).astype(np.float32)
    h1 = sin_emb @ w1.T + b1
    h1 = h1 / (1.0 + np.exp(-h1))
    temb = h1 @ w2.T + b2
    gamma = temb / (1.0 + np.exp(-temb))
    _, svals, vt = np.linalg.svd(gamma.astype(np.float64), full_matrices=False)
    V_r = vt[:rank, :].astype(np.float32)
    trunc_err = math.sqrt(float(np.sum(svals[rank:] ** 2) / np.sum(svals ** 2)))
    return V_r, trunc_err


def download_hf_file(repo: str, filename: str, dst: str, hf_cache: str) -> None:
    """Download via HuggingFace's native Rust hf-xet multi-stream CAS downloader (fast + resilient!)."""
    if os.path.exists(dst):
        return
    import shutil, time
    from huggingface_hub import hf_hub_download

    os.makedirs(hf_cache, exist_ok=True)
    print(f"[download/xet] {filename} ...", flush=True)
    for attempt in range(1, 15):
        try:
            t0 = time.perf_counter()
            cached = hf_hub_download(
                repo_id=repo,
                filename=filename,
                cache_dir=hf_cache,
                local_dir=os.path.dirname(dst),
            )
            # hf_hub_download with local_dir writes to local_dir/filename; move to dst if subfolder differs
            expected = os.path.join(os.path.dirname(dst), filename)
            src = expected if os.path.exists(expected) else cached
            if os.path.abspath(src) != os.path.abspath(dst):
                os.replace(src, dst)
            # Immediately prune hf_cache blobs so zero duplicate copies accumulate on disk!
            shutil.rmtree(hf_cache, ignore_errors=True)
            dt = time.perf_counter() - t0
            mb = os.path.getsize(dst) / (1024.0 * 1024.0)
            print(f"[download/xet] Got {os.path.basename(dst)} ({mb:.0f} MiB in {dt:.1f}s = {mb/max(dt,0.1):.1f} MiB/s)", flush=True)
            return
        except Exception as e:
            wait_s = min(60, 5 * attempt)
            print(f"[download/xet] error on {filename} (attempt {attempt}/14): {e}; retrying in {wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {repo}/{filename}")


def download_file_curl(url: str, dst: str) -> None:
    """Legacy wrapper — routes HuggingFace resolve URLs automatically through hf-xet!"""
    if os.path.exists(dst):
        return
    # Parse https://huggingface.co/<org>/<repo>/resolve/main/<filename>
    prefix = "https://huggingface.co/"
    marker = "/resolve/main/"
    if url.startswith(prefix) and marker in url:
        rest = url[len(prefix):]
        repo, filename = rest.split(marker, 1)
        hf_cache = os.path.join(os.path.dirname(dst), "_hfcache")
        download_hf_file(repo, filename, dst, hf_cache)
        return
    subprocess.run(["curl", "-fL", "-C", "-", "-sS", url, "-o", dst + ".part"], check=True)
    os.replace(dst + ".part", dst)


def stream_pack_hf(repo: str, subfolder: str, out_path: str, turbo_lora: str | None,
                   cache_dir: str, adaln_rank: int = 16, quant_mode: int = H3M1_QUANT_W4_ORBIT,
                   lora_alpha_override: float | None = None) -> None:
    """
    Stream-downloads shards from HF (at most 2 raw shards on disk = ~9.4 GiB peak!),
    merges optional LightX2V Turbo LoRA (with per-layer alpha + AdaLN/norm_out support!),
    collapses 13B AdaLN via Chebyshev-SVD, packs globals + 2 refiner + 50 DiT blocks in
    W4 OrbitQuant or W8 symmetric INT8, and deletes each shard immediately once consumed.
    """
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    base_url = f"https://huggingface.co/{repo}/resolve/main/{subfolder}"
    idx_path = os.path.join(cache_dir, "index.json")
    download_file_curl(f"{base_url}/diffusion_pytorch_model.safetensors.index.json", idx_path)
    with open(idx_path) as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    lora_info = {}
    default_alpha = 8.0
    lora_path = turbo_lora
    if lora_path:
        with open(lora_path, "rb") as lf:
            n = struct.unpack("<Q", lf.read(8))[0]
            lhdr = json.loads(lf.read(n))
            lmeta = lhdr.pop("__metadata__", {})
            ldata_start = 8 + n
            default_alpha = float(lora_alpha_override if lora_alpha_override is not None else lmeta.get("alpha", "8"))
            per_layer_alphas = sum(1 for k in lhdr if k.endswith(".alpha"))
            lora_info = (lhdr, ldata_start)
            print(
                f"[pack_h3m1] Turbo LoRA ready: {os.path.basename(lora_path)} "
                f"(per_layer_alphas={per_layer_alphas}, default_alpha={default_alpha})",
                flush=True,
            )

    def load_lora_delta(base_key: str) -> np.ndarray | None:
        if not lora_path:
            return None
        lhdr, lstart = lora_info
        stem = base_key.replace(".weight", "")
        ak = f"{stem}.lora_A.default.weight"
        bk = f"{stem}.lora_B.default.weight"
        if ak not in lhdr or bk not in lhdr:
            return None
        with open(lora_path, "rb") as lf:
            def rd(k):
                info = lhdr[k]
                off0, off1 = info["data_offsets"]
                lf.seek(lstart + off0)
                raw = lf.read(off1 - off0)
                dt = info["dtype"]
                if dt == "BF16":
                    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])
                if dt == "F16":
                    return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(info["shape"])
                return np.frombuffer(raw, dtype=np.float32).reshape(info["shape"])
            A = rd(ak)
            B = rd(bk)
            alk = f"{stem}.alpha"
            if lora_alpha_override is not None:
                alpha_val = float(lora_alpha_override)
            elif alk in lhdr:
                alpha_val = float(rd(alk).reshape(-1)[0])
            else:
                alpha_val = default_alpha
        scale = alpha_val / float(A.shape[0])
        return (B @ A) * scale

    # Shard manager: downloads on demand, keeps at most 2 lazy file handles on disk (<1.5 GiB RAM!)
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

    def release_unused_shards(remaining_keys: set[str]) -> None:
        needed_shards = {weight_map[k] for k in remaining_keys if k in weight_map}
        for sh in list(loaded_shards.keys()):
            if sh not in needed_shards:
                loaded_shards.pop(sh).close()
                p = shard_files.pop(sh, None)
                if p and os.path.exists(p):
                    os.remove(p)
                    print(f"[cleanup] Removed consumed shard {sh}", flush=True)

    G, size_globals = compute_globals_layout(adaln_rank)
    L, blk_bytes = compute_block_layout(adaln_rank, quant_mode)
    num_layers = 50
    num_refiner = 2
    use_hadamard = 1 if quant_mode == H3M1_QUANT_W4_ORBIT else 0

    off_globals = H3M1_PAGE_ALIGN
    off_refiner = off_globals + size_globals
    off_blocks = off_refiner + num_refiner * blk_bytes
    total_file = off_blocks + num_layers * blk_bytes

    hdr = struct.pack(
        "<14I6Q16f",
        H3M1_MAGIC, H3M1_VERSION, num_layers, num_layers, num_refiner,
        H3_HIDDEN, H3_HEADS, H3_HEAD_DIM, H3_FFN_DIM,
        adaln_rank, quant_mode, use_hadamard, (0x1 if turbo_lora else 0x0), 0,
        off_globals, size_globals, off_refiner, off_blocks, blk_bytes, total_file,
        *LLOYD_MAX_4BIT.tolist(),
    )

    prog_path = out_path + ".progress.json"
    done_units = set()
    if os.path.exists(prog_path) and os.path.exists(out_path):
        with open(prog_path) as pf:
            done_units = set(json.load(pf).get("done", []))
        print(f"[pack_h3m1] Resuming {out_path} ({len(done_units)}/53 units already packed)", flush=True)

    mode = "r+b" if (os.path.exists(out_path) and done_units) else "wb"
    if mode == "wb":
        with open(out_path, "wb") as f:
            f.seek(total_file - 1)
            f.write(b"\x00")
            f.seek(0)
            f.write(hdr)

    def save_progress(unit: str):
        done_units.add(unit)
        with open(prog_path, "w") as pf:
            json.dump({"done": sorted(done_units)}, pf)

    # Helper to compute remaining keys for smart shard eviction
    def block_keys(prefix: str, has_adaln: bool) -> list[str]:
        ks = [
            f"{prefix}.norm1.weight", f"{prefix}.norm2.weight",
            f"{prefix}.attn.to_q.weight", f"{prefix}.attn.to_k.weight", f"{prefix}.attn.to_v.weight",
            f"{prefix}.attn.norm_q.weight", f"{prefix}.attn.norm_k.weight", f"{prefix}.attn.to_out.0.weight",
            f"{prefix}.ff.net.0.proj.weight", f"{prefix}.ff.net.2.weight",
        ]
        if has_adaln:
            ks += [f"{prefix}.adaln_proj.linear.weight", f"{prefix}.adaln_proj.linear.bias"]
        return ks

    all_unit_keys: dict[str, list[str]] = {
        "globals": [
            "time_embedder.linear_1.weight", "time_embedder.linear_1.bias",
            "time_embedder.linear_2.weight", "time_embedder.linear_2.bias",
            "proj_in.weight", "proj_in.bias", "audio_proj_in.weight", "audio_proj_in.bias",
            "context_embedder.weight", "context_embedder.bias", "token_refiner.final_norm.weight",
            "norm_out.norm.weight", "norm_out.linear.weight", "norm_out.linear.bias",
            "proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias",
        ],
        "refiner_0": block_keys("token_refiner.refiner_blocks.0", False),
        "refiner_1": block_keys("token_refiner.refiner_blocks.1", False),
    }
    for l in range(num_layers):
        all_unit_keys[f"block_{l}"] = block_keys(f"transformer_blocks.{l}", True)

    def remaining_keys_after(skip_unit: str) -> set[str]:
        rem = set()
        for u, ks in all_unit_keys.items():
            if u != skip_unit and u not in done_units:
                rem.update(ks)
        return rem

    with open(out_path, "r+b") as out_f:
        out_f.seek(0)
        out_f.write(hdr)

        # 1. Pack Globals (all live in shard 00001!) + save V_r for AdaLN collapsing
        vr_cache = os.path.join(cache_dir, "adaln_vr.npy")
        if "globals" not in done_units or not os.path.exists(vr_cache):
            print("[pack_h3m1] Packing globals (TimeEmbedder + Chebyshev-SVD V_r + Heads)...", flush=True)
            w1 = get_tensor("time_embedder.linear_1.weight")
            b1 = get_tensor("time_embedder.linear_1.bias")
            w2 = get_tensor("time_embedder.linear_2.weight")
            b2 = get_tensor("time_embedder.linear_2.bias")
            V_r, trunc_err = fit_chebyshev_svd(w1, b1, w2, b2, adaln_rank)
            np.save(vr_cache, V_r)
            print(f"[pack_h3m1] Chebyshev-SVD V_r (r={adaln_rank}): trunc_err={trunc_err:.2e}", flush=True)

            gbuf = bytearray(size_globals)
            def put_g(name: str, arr: np.ndarray, dt):
                b = arr.astype(dt).tobytes()
                gbuf[G[name]:G[name] + len(b)] = b

            put_g("te_w1", w1, np.float32); put_g("te_b1", b1, np.float32)
            put_g("te_w2", w2, np.float32); put_g("te_b2", b2, np.float32)
            put_g("adaln_vr", V_r, np.float32)
            put_g("proj_in_w", get_tensor("proj_in.weight"), np.float32)
            put_g("proj_in_b", get_tensor("proj_in.bias"), np.float32)
            put_g("audio_proj_in_w", get_tensor("audio_proj_in.weight"), np.float32)
            put_g("audio_proj_in_b", get_tensor("audio_proj_in.bias"), np.float32)
            put_g("ctx_emb_w", get_tensor("context_embedder.weight"), np.float16)
            put_g("ctx_emb_b", get_tensor("context_embedder.bias"), np.float16)
            put_g("refiner_final_norm", get_tensor("token_refiner.final_norm.weight"), np.float16)
            put_g("norm_out_norm", get_tensor("norm_out.norm.weight"), np.float16)
            norm_out_w = get_tensor("norm_out.linear.weight")
            norm_out_delta = load_lora_delta("norm_out.linear.weight")
            if norm_out_delta is not None:
                norm_out_w = norm_out_w + norm_out_delta
                print(f"[pack_h3m1] Merged LoRA into norm_out.linear (delta std={np.std(norm_out_delta):.5f})", flush=True)
            put_g("norm_out_lin_w", norm_out_w, np.float16)
            put_g("norm_out_lin_b", get_tensor("norm_out.linear.bias"), np.float16)
            put_g("proj_out_w", get_tensor("proj_out.weight"), np.float32)
            put_g("proj_out_b", get_tensor("proj_out.bias"), np.float32)
            put_g("audio_proj_out_w", get_tensor("audio_proj_out.weight"), np.float32)
            put_g("audio_proj_out_b", get_tensor("audio_proj_out.bias"), np.float32)

            out_f.seek(off_globals)
            out_f.write(gbuf)
            out_f.flush()
            save_progress("globals")
        else:
            V_r = np.load(vr_cache)

        def pack_one_block(unit: str, prefix: str, file_off: int, has_adaln: bool, seed: int):
            if unit in done_units:
                return
            print(f"[pack_h3m1] Packing {unit} ...", flush=True)
            blk_buf = bytearray(blk_bytes)
            lrng = np.random.default_rng(seed)
            signs = lrng.integers(0, 0xFFFFFFFF, size=H3_HIDDEN // 32, dtype=np.uint32)

            def get_w(kname: str) -> np.ndarray:
                W = get_tensor(kname)
                delta = load_lora_delta(kname)
                if delta is not None:
                    W = W + delta
                return W

            def pack_matrix(W_kn: np.ndarray, do_rpbh: bool) -> tuple[bytes, bytes]:
                if use_hadamard and do_rpbh:
                    W_kn = apply_rpbh_32(W_kn, signs)
                if quant_mode == H3M1_QUANT_W8_SYM:
                    return quantize_pack_w8_sym(W_kn)
                return quantize_pack_w4_orbit(W_kn)

            for tag, kname in [
                ("to_q", f"{prefix}.attn.to_q.weight"),
                ("to_k", f"{prefix}.attn.to_k.weight"),
                ("to_v", f"{prefix}.attn.to_v.weight"),
            ]:
                w4_b, sc_b = pack_matrix(get_w(kname).T, True)
                blk_buf[L[f"{tag}_w4"]:L[f"{tag}_w4"] + len(w4_b)] = w4_b
                blk_buf[L[f"{tag}_sc"]:L[f"{tag}_sc"] + len(sc_b)] = sc_b

            W_out = get_w(f"{prefix}.attn.to_out.0.weight").T
            w4_b, sc_b = pack_matrix(W_out, False)
            blk_buf[L["to_out_w4"]:L["to_out_w4"] + len(w4_b)] = w4_b
            blk_buf[L["to_out_sc"]:L["to_out_sc"] + len(sc_b)] = sc_b

            # diffusers SwiGLU: first half = hidden_states (up), second half = gate!
            W_gu = get_w(f"{prefix}.ff.net.0.proj.weight")
            W_up, W_gate = np.split(W_gu, 2, axis=0)
            for tag, W_m in [("ff_gate", W_gate.T), ("ff_up", W_up.T)]:
                w4_b, sc_b = pack_matrix(W_m, True)
                blk_buf[L[f"{tag}_w4"]:L[f"{tag}_w4"] + len(w4_b)] = w4_b
                blk_buf[L[f"{tag}_sc"]:L[f"{tag}_sc"] + len(sc_b)] = sc_b

            W_dn = get_w(f"{prefix}.ff.net.2.weight").T
            w4_b, sc_b = pack_matrix(W_dn, False)
            blk_buf[L["ff_down_w4"]:L["ff_down_w4"] + len(w4_b)] = w4_b
            blk_buf[L["ff_down_sc"]:L["ff_down_sc"] + len(sc_b)] = sc_b

            for tag, kname in [
                ("norm1_w", f"{prefix}.norm1.weight"), ("norm2_w", f"{prefix}.norm2.weight"),
                ("norm_q", f"{prefix}.attn.norm_q.weight"), ("norm_k", f"{prefix}.attn.norm_k.weight"),
            ]:
                arr = get_tensor(kname).astype(np.float16).tobytes()
                blk_buf[L[tag]:L[tag] + len(arr)] = arr
            sb = signs.tobytes()
            blk_buf[L["rpbh_signs"]:L["rpbh_signs"] + len(sb)] = sb

            if has_adaln:
                W_ada = get_w(f"{prefix}.adaln_proj.linear.weight")
                b_ada = get_tensor(f"{prefix}.adaln_proj.linear.bias")
                B_f32 = W_ada @ V_r.T
                amax = np.max(np.abs(B_f32), axis=1)
                sc = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float16)
                B_q8 = np.clip(np.rint(B_f32 / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
                b_q8 = B_q8.tobytes(); b_sc = sc.tobytes(); b_bi = b_ada.astype(np.float16).tobytes()
                blk_buf[L["adaln_q8"]:L["adaln_q8"] + len(b_q8)] = b_q8
                blk_buf[L["adaln_scale"]:L["adaln_scale"] + len(b_sc)] = b_sc
                blk_buf[L["adaln_bias"]:L["adaln_bias"] + len(b_bi)] = b_bi

            out_f.seek(file_off)
            out_f.write(blk_buf)
            out_f.flush()
            save_progress(unit)
            release_unused_shards(remaining_keys_after(unit))

        # 2. Pack Blocks 0..49 in exact shard order (00001 -> 00014) so peak disk <= 2 shards (~9.4 GiB)!
        for l in range(num_layers):
            pack_one_block(f"block_{l}", f"transformer_blocks.{l}", off_blocks + l * blk_bytes, True, 202600 + l)

        # 3. Pack Refiner blocks 0..1 (both live in shard 00014, still hot in memory from blocks 48..49!)
        for r in range(num_refiner):
            pack_one_block(f"refiner_{r}", f"token_refiner.refiner_blocks.{r}", off_refiner + r * blk_bytes, False, 209900 + r)

    # Final cleanup
    release_unused_shards(set())
    if os.path.exists(prog_path):
        os.remove(prog_path)
    print(f"[pack_h3m1] COMPLETE! Real MiniMax-H3 DiT -> {out_path} ({total_file / (1024**3):.2f} GiB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="MiniMax-H3 -> .h3m1 v2 streaming packer")
    ap.add_argument("--stream-hf", action="store_true", help="Stream-download shards from MiniMaxAI/MiniMax-H3")
    ap.add_argument("--repo", type=str, default="MiniMaxAI/MiniMax-H3")
    ap.add_argument("--subfolder", type=str, default="transformer")
    ap.add_argument("--turbo-lora", type=str, default=None)
    ap.add_argument("--cache-dir", type=str, default="models/_tmp_dit")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--quant", type=str, default="w4", choices=["w4", "w8"], help="Weight quantization: w4 (OrbitQuant) or w8 (Symmetric INT8)")
    ap.add_argument("--lora-alpha", type=float, default=None, help="Optional override for LoRA alpha")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    qmode = H3M1_QUANT_W8_SYM if args.quant == "w8" else H3M1_QUANT_W4_ORBIT
    if args.stream_hf:
        stream_pack_hf(args.repo, args.subfolder, args.out, args.turbo_lora, args.cache_dir, args.rank, qmode, args.lora_alpha)
    else:
        ap.error("Specify --stream-hf")


if __name__ == "__main__":
    main()
