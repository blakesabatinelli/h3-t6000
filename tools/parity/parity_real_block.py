#!/usr/bin/env python3
"""
parity_real_block.py - real-weight single-block parity test for h3-t6000.

Question it answers: for one real MiniMax-H3 transformer block, on the hidden states the
engine actually saw, how far is the engine's output from the reference model's output,
and which part of the engine is responsible?

The reference is the official diffusers block math (MiniMaxH3TransformerBlock) evaluated
in float32 on the ORIGINAL BF16 weights from MiniMaxAI/MiniMax-H3 with the exact, full-rank
AdaLN projection. The error is split into four parts:

    R1 vs R0   weight quantization alone (weights as stored in the .h3m1 container)
    R2 vs R1   AdaLN rank-r INT8 collapse alone (the modulation table the engine used)
    E  vs R2   kernel numerics alone (FP16 GPU / AMX / ANE paths, BFP, masking)
    E  vs R0   everything together

    R0  = reference math, original weights,  exact AdaLN
    R1  = reference math, container weights, exact AdaLN
    R2  = reference math, container weights, engine's AdaLN table
    E   = what h3_t6000 wrote

and for scale, two estimates of the rounding noise the reference model itself carries
because it runs its block stack in bfloat16:

    B1 vs R0   every intermediate inside the block rounded to bfloat16
    B2 vs R0   the same, plus the residual stream itself held in bfloat16 (what the
               released model does; large wherever the residual has huge channels)

Subcommands
    selftest   No model files needed. Runs the real packer at toy size on synthetic weights,
               checks this script's container reader against it and its block math against
               the diffusers class. Run this first.
    dump       Runs the encoder + h3_t6000 with the parity hook and writes block dumps.
    compare    Compares dumps against the reference (downloads the HF shard(s) it needs).
    diverge    Divergence between two dump directories, e.g. tri-silicon vs dual-silicon. No weights needed.
    all        dump (tri-silicon and dual-silicon) then compare.

See tools/parity/README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import pack_h3m1 as P  # noqa: E402  (the packer is the source of truth for the container layout)

HEADER_FMT = "<14I6Q16f"
NORM_EPS = 1e-5       # MiniMaxH3Transformer3DModel defaults: norm_eps = qk_norm_eps = 1e-5
ROPE_FREQ_DIM = 16    # 3 axes x 16 frequencies, duplicated -> 96 rotated channels per head
ROPE_THETA = 10000.0
DEFAULT_PROMPT = (
    "integrated_multimodal_description: [Shot 1] A cinematic medium-wide tracking shot of a golden retriever "
    "running joyfully along a sunlit sandy beach at golden hour, warm orange sunlight sparkling across gentle "
    "turquoise ocean waves rolling onto the wet shoreline, soft sea spray in the air, natural film grain, shallow "
    "depth of field. overall_soundscape: Rhythmic ocean waves breaking and washing over sand, soft coastal breeze, "
    "and light pawsteps on wet beach sand. non_diegetic_music: N/A"
)


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ======================================================================================
# .h3m1 container reader (inverse of tools/pack_h3m1.py)
# ======================================================================================
class Container:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            raw = f.read(struct.calcsize(HEADER_FMT))
        v = struct.unpack(HEADER_FMT, raw)
        (magic, version, self.num_layers, self.logical_layers, self.num_refiner, self.hidden, self.heads,
         self.head_dim, self.ffn_dim, self.adaln_rank, self.quant, self.hadamard, self.flags, _reserved) = v[:14]
        (self.off_globals, self.size_globals, self.off_refiner, self.off_blocks, self.stride, self.total) = v[14:20]
        self.codebook = np.array(v[20:36], dtype=np.float32)
        if magic != P.H3M1_MAGIC or version != P.H3M1_VERSION:
            raise SystemExit(f"{path}: not a .h3m1 v{P.H3M1_VERSION} container")
        if (self.hidden, self.heads, self.head_dim, self.ffn_dim) != (P.H3_HIDDEN, P.H3_HEADS, P.H3_HEAD_DIM, P.H3_FFN_DIM):
            raise SystemExit(f"{path}: container dims do not match tools/pack_h3m1.py constants")
        self.G, gsz = P.compute_globals_layout(self.adaln_rank)
        self.L, bsz = P.compute_block_layout(self.adaln_rank, self.quant)
        if gsz != self.size_globals or bsz != self.stride:
            raise SystemExit(f"{path}: layout sizes differ from tools/pack_h3m1.py (packer and container out of sync)")
        size = os.path.getsize(path)
        if size < self.total:
            raise SystemExit(f"{path}: file is {size} bytes, header says {self.total}")
        self.turbo_merged = bool(self.flags & 1)
        self.quant_name = "W8-SYM" if self.quant == P.H3M1_QUANT_W8_SYM else "W4-ORBIT"

    def _read(self, off: int, n: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(off)
            b = f.read(n)
        if len(b) != n:
            raise SystemExit(f"{self.path}: short read at {off}")
        return b

    def globals_arr(self, name: str, shape, dtype) -> np.ndarray:
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(self._read(self.off_globals + self.G[name], n), dtype=dtype).reshape(shape)

    def time_embedder(self) -> dict:
        H, T = P.H3_HIDDEN, P.H3_TIME_DIM
        return {
            "w1": self.globals_arr("te_w1", (H, 256), "<f4"), "b1": self.globals_arr("te_b1", (H,), "<f4"),
            "w2": self.globals_arr("te_w2", (T, H), "<f4"), "b2": self.globals_arr("te_b2", (T,), "<f4"),
        }

    def v_r(self) -> np.ndarray:
        return self.globals_arr("adaln_vr", (self.adaln_rank, P.H3_TIME_DIM), "<f4")

    def block_bytes(self, layer: int) -> bytes:
        if not 0 <= layer < self.num_layers:
            raise SystemExit(f"block {layer} out of range (container has {self.num_layers})")
        return self._read(self.off_blocks + layer * self.stride, self.stride)


def dequant_w4(w4: bytes, sc: bytes, K: int, N: int, codebook: np.ndarray) -> np.ndarray:
    """Inverse of pack_h3m1.quantize_pack_w4_orbit -> float32 [K, N] (in x out)."""
    nt, kt = N // 32, K // 32
    packed = np.frombuffer(w4, dtype="<u4").reshape(nt, kt, 4, 32)
    scales = np.frombuffer(sc, dtype="<f2").reshape(nt, kt, 32).astype(np.float32)
    out = np.empty((kt, 32, nt, 32), dtype=np.float32)  # [kt, k_row, nt, lane]
    for b in range(8):  # nibble b of word g holds k_row = g * 8 + b
        codes = ((packed >> np.uint32(4 * b)) & np.uint32(0xF)).astype(np.intp)
        vals = codebook[codes] * scales[:, :, None, :]          # [nt, kt, g, lane]
        out[:, b::8, :, :] = vals.transpose(1, 2, 0, 3)          # [kt, g, nt, lane]
    return out.reshape(K, N)


def dequant_w8(w8: bytes, sc: bytes, K: int, N: int) -> np.ndarray:
    """Inverse of pack_h3m1.quantize_pack_w8_sym -> float32 [K, N] (in x out)."""
    nt, kt = N // 32, K // 32
    q = np.frombuffer(w8, dtype=np.int8).reshape(nt, kt, 8, 32, 4)  # [nt, kt, word, lane, row-in-word]
    scales = np.frombuffer(sc, dtype="<f2").reshape(nt, kt, 32).astype(np.float32)
    tiles = q.transpose(0, 1, 2, 4, 3).reshape(nt, kt, 32, 32).astype(np.float32) * scales[:, :, None, :]
    return np.ascontiguousarray(tiles.transpose(1, 2, 0, 3)).reshape(K, N)


def inverse_rpbh_32(W_r: np.ndarray, sign_bits: np.ndarray) -> np.ndarray:
    """Inverse of pack_h3m1.apply_rpbh_32 (H32 is symmetric and orthonormal, so it is its own inverse)."""
    K, N = W_r.shape
    W_s = np.einsum("ij,bjn->bin", P.H32, W_r.reshape(K // 32, 32, N), optimize=True).reshape(K, N)
    bits = (sign_bits.astype(np.uint32)[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & np.uint32(1)
    signs = np.where(bits.reshape(-1) == 1, -1.0, 1.0).astype(np.float32)
    return W_s * signs[:, None]


MATRICES = [  # name, K (in), N (out), rotated-by-packer
    ("to_q", "H", "A", True), ("to_k", "H", "A", True), ("to_v", "H", "A", True), ("to_out", "A", "H", False),
    ("ff_gate", "H", "F", True), ("ff_up", "H", "F", True), ("ff_down", "F", "H", False),
]


def _dim(code: str) -> int:
    return {"H": P.H3_HIDDEN, "A": P.H3_ATTN_DIM, "F": P.H3_FFN_DIM}[code]


class ContBlock:
    """One packed block. Matrices are dequantized on demand, in the original (unrotated) basis, as in-x-out float32."""

    def __init__(self, C: Container, layer: int):
        self.C, self.layer = C, layer
        self.blk = C.block_bytes(layer)
        self.signs = np.frombuffer(self.blk, dtype="<u4", count=P.H3_HIDDEN // 32, offset=C.L["rpbh_signs"])

    def matrix(self, name: str) -> np.ndarray:
        C, L, blk = self.C, self.C.L, self.blk
        kc, nc, rotated = next((k, n, r) for m, k, n, r in MATRICES if m == name)
        K, N = _dim(kc), _dim(nc)
        sc = blk[L[f"{name}_sc"]: L[f"{name}_sc"] + (K * N // 32) * 2]
        if C.quant == P.H3M1_QUANT_W8_SYM:
            W = dequant_w8(blk[L[f"{name}_w4"]: L[f"{name}_w4"] + K * N], sc, K, N)
        else:
            W = dequant_w4(blk[L[f"{name}_w4"]: L[f"{name}_w4"] + K * N // 2], sc, K, N, C.codebook)
        if C.hadamard and rotated:
            W = inverse_rpbh_32(W, self.signs)
        return W

    def norms(self) -> dict:
        H, hd, L = P.H3_HIDDEN, P.H3_HEAD_DIM, self.C.L
        return {name.replace("_w", ""): np.frombuffer(self.blk, dtype="<f2", count=n, offset=L[name]).astype(np.float32)
                for name, n in (("norm1_w", H), ("norm2_w", H), ("norm_q", hd), ("norm_k", hd))}

    def adaln(self) -> dict:
        A, r, L = P.H3_ADALN_OUT, self.C.adaln_rank, self.C.L
        return {
            "adaln_q8": np.frombuffer(self.blk, dtype=np.int8, count=A * r, offset=L["adaln_q8"]).reshape(A, r),
            "adaln_scale": np.frombuffer(self.blk, dtype="<f2", count=A, offset=L["adaln_scale"]).astype(np.float32),
            "adaln_bias": np.frombuffer(self.blk, dtype="<f2", count=A, offset=L["adaln_bias"]).astype(np.float32),
        }

    def weights(self) -> dict:
        out = {name: self.matrix(name) for name, _, _, _ in MATRICES}
        out.update(self.norms())
        return out


# ======================================================================================
# Original weights (HF shards) + LoRA merge, same rules as the packer
# ======================================================================================
class SafeTensorsFile:
    """Minimal safetensors reader that upcasts BF16/F16 to float32 in chunks (4 bytes per element of peak memory)."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        self.hdr = json.loads(self._f.read(n))
        self.meta = self.hdr.pop("__metadata__", None) or {}
        self.data_start = 8 + n

    def get(self, key: str) -> np.ndarray:
        info = self.hdr[key]
        off0, off1 = info["data_offsets"]
        shape, dtype = tuple(info["shape"]), info["dtype"]
        count = int(np.prod(shape)) if shape else 1
        self._f.seek(self.data_start + off0)
        if dtype == "F32":
            out = np.fromfile(self._f, dtype="<f4", count=count)
        elif dtype in ("BF16", "F16"):
            if off1 - off0 != 2 * count:
                raise ValueError(f"{key}: byte range does not match shape")
            out = np.empty(count, dtype=np.uint32 if dtype == "BF16" else np.float32)
            step = 1 << 24
            for i in range(0, count, step):
                n = min(step, count - i)
                chunk = np.fromfile(self._f, dtype="<u2" if dtype == "BF16" else "<f2", count=n)
                if chunk.size != n:
                    raise ValueError(f"{key}: short read in {self.path}")
                out[i:i + n] = chunk
            if dtype == "BF16":
                out <<= 16
                out = out.view(np.float32)
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {key}")
        if out.size != count:
            raise ValueError(f"{key}: short read in {self.path}")
        return out.reshape(shape)

    def close(self) -> None:
        self._f.close()


class OrigSource:
    def __init__(self, repo: str, subfolder: str, cache_dir: str, shard_dirs: list[str], allow_download: bool = True):
        self.repo, self.subfolder, self.cache_dir = repo, subfolder, cache_dir
        self.dirs = [d for d in shard_dirs if d] + [cache_dir, os.path.join(cache_dir, subfolder)]
        self.allow_download = allow_download
        self._open: dict[str, SafeTensorsFile] = {}
        idx = self._locate("diffusion_pytorch_model.safetensors.index.json")
        with open(idx) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]

    def _locate(self, name: str) -> str:
        for d in self.dirs:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
        if not self.allow_download:
            raise SystemExit(f"{name} not found in {self.dirs} and downloads are disabled")
        from huggingface_hub import hf_hub_download
        os.makedirs(self.cache_dir, exist_ok=True)
        free_gib = shutil.disk_usage(self.cache_dir).free / 2**30
        if name.endswith(".safetensors") and free_gib < 7.0:
            raise SystemExit(f"only {free_gib:.1f} GiB free on the disk holding {self.cache_dir}; one original shard is "
                             f"about 5 GiB. Free some space or point --cache-dir at another disk.")
        log(f"[parity] downloading {self.repo}/{self.subfolder}/{name} -> {self.cache_dir}")
        t0 = time.perf_counter()
        p = hf_hub_download(repo_id=self.repo, filename=f"{self.subfolder}/{name}", local_dir=self.cache_dir)
        log(f"[parity] got {os.path.getsize(p) / 2**20:.0f} MiB in {time.perf_counter() - t0:.0f}s")
        return p

    def shards_for(self, keys: list[str]) -> list[str]:
        return sorted({self.weight_map[k] for k in keys})

    def get(self, key: str) -> np.ndarray:
        sh = self.weight_map[key]
        if sh not in self._open:
            self._open[sh] = SafeTensorsFile(self._locate(sh))
        return self._open[sh].get(key)

    def close(self) -> None:
        for s in self._open.values():
            s.close()
        self._open.clear()


class Lora:
    """Same merge rule as the packer's load_lora_delta: W += (B @ A) * alpha / rank."""

    def __init__(self, path: str, alpha_override: float | None = None):
        self.path = path
        self.st = SafeTensorsFile(path)
        self.alpha_override = alpha_override
        self.default_alpha = float(alpha_override if alpha_override is not None else self.st.meta.get("alpha", "8"))

    def has(self, base_key: str) -> bool:
        stem = base_key.replace(".weight", "")
        return f"{stem}.lora_A.default.weight" in self.st.hdr and f"{stem}.lora_B.default.weight" in self.st.hdr

    def add_into(self, base_key: str, W: np.ndarray, rows: slice | None = None) -> None:
        """W (or the given output-row slice of the full weight) += delta, in place."""
        stem = base_key.replace(".weight", "")
        A, B = self.st.get(f"{stem}.lora_A.default.weight"), self.st.get(f"{stem}.lora_B.default.weight")
        alk = f"{stem}.alpha"
        if self.alpha_override is not None:
            alpha = float(self.alpha_override)
        elif alk in self.st.hdr:
            alpha = float(self.st.get(alk).reshape(-1)[0])
        else:
            alpha = self.default_alpha
        if rows is not None:
            B = B[rows]
        W += (B @ A) * np.float32(alpha / float(A.shape[0]))


def block_keys(layer: int) -> dict:
    p = f"transformer_blocks.{layer}"
    return {
        "to_q": f"{p}.attn.to_q.weight", "to_k": f"{p}.attn.to_k.weight", "to_v": f"{p}.attn.to_v.weight",
        "to_out": f"{p}.attn.to_out.0.weight", "ff_proj": f"{p}.ff.net.0.proj.weight", "ff_down": f"{p}.ff.net.2.weight",
        "norm1": f"{p}.norm1.weight", "norm2": f"{p}.norm2.weight",
        "norm_q": f"{p}.attn.norm_q.weight", "norm_k": f"{p}.attn.norm_k.weight",
        "adaln_w": f"{p}.adaln_proj.linear.weight", "adaln_b": f"{p}.adaln_proj.linear.bias",
    }


def sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    num = float(np.sum(ref * ref, dtype=np.float64))
    diff = ref - test
    den = float(np.sum(diff * diff, dtype=np.float64))
    return 10.0 * math.log10(num / max(den, 1e-300))


def original_block(src: OrigSource, layer: int, lora: Lora | None, cb: ContBlock | None) -> tuple[dict, dict]:
    """
    Returns (weights, weight_sqnr). Weights are in-x-out float32 matrices plus the four norm vectors.
    weight_sqnr[name] = (SQNR of container vs original+LoRA, SQNR of container vs original without LoRA or nan).
    Only one container matrix is held at a time.
    """
    keys = block_keys(layer)
    out: dict = {}
    sq: dict = {}

    def load(key: str, parts: list) -> None:
        W = src.get(key)                                   # [out, in]
        has_lora = lora is not None and lora.has(key)
        for name, sl in parts:
            Wp = W if sl is None else W[sl]
            cm = cb.matrix(name) if cb is not None else None
            no_lora = sqnr_db(Wp.T, cm) if (cm is not None and has_lora) else float("nan")
            if has_lora:
                lora.add_into(key, Wp, sl)
            out[name] = np.ascontiguousarray(Wp.T)
            if cm is not None:
                sq[name] = (sqnr_db(out[name], cm), no_lora)
            del cm

    for name in ("to_q", "to_k", "to_v", "to_out", "ff_down"):
        load(keys[name], [(name, None)])
    F = P.H3_FFN_DIM                                       # diffusers SwiGLU: first half = values (up), second half = gate
    load(keys["ff_proj"], [("ff_up", slice(0, F)), ("ff_gate", slice(F, 2 * F))])
    for name in ("norm1", "norm2", "norm_q", "norm_k"):
        out[name] = src.get(keys[name]).astype(np.float32)
    return out, sq


def original_adaln(src: OrigSource, layer: int, lora: Lora | None) -> tuple[np.ndarray, np.ndarray]:
    keys = block_keys(layer)
    W = src.get(keys["adaln_w"])
    if lora is not None and lora.has(keys["adaln_w"]):
        lora.add_into(keys["adaln_w"], W)
    return W, src.get(keys["adaln_b"]).astype(np.float32)


# ======================================================================================
# Timestep embedding and AdaLN tables
# ======================================================================================
def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def temb_pre(te: dict, t: float) -> np.ndarray:
    """time_embedder(time_proj(t)) in float32, BEFORE the per-module SiLU. t is in [0, 1], unscaled."""
    half = 128
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)
    args = np.float32(t) * freqs
    emb = np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32)  # flip_sin_to_cos=True
    h1 = _silu(te["w1"] @ emb + te["b1"]).astype(np.float32)
    return (te["w2"] @ h1 + te["b2"]).astype(np.float32)


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    import torch
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16).to(torch.float32).numpy()


def slot_plan(meta: dict) -> list[tuple[float, int]]:
    """Per AdaLN slot (= row tag): (timestep, modality). Mirrors h3_adaln_eval_block_dual / _quad."""
    plan = [(meta["t_video"], 0), (meta["t_video"], 1), (meta["t_audio"], 2)]
    if meta["mod_slots"] == 4:
        plan.append((meta["t_bg"], 0))  # background video rows: video weights at their own timestep
    return plan


def exact_mod_table(adaln_w: np.ndarray, adaln_b: np.ndarray, te: dict, meta: dict, bf16: bool = False) -> np.ndarray:
    """[6, slots, H] float32: shift1, scale1, gate1, shift2, scale2, gate2 per slot, full-rank projection."""
    H, M = P.H3_HIDDEN, P.H3_MODS
    plan = slot_plan(meta)
    table = np.empty((6, len(plan), H), dtype=np.float32)
    cache: dict = {}
    for s, (t, mod) in enumerate(plan):
        if t not in cache:
            g = _silu(temb_pre(te, t)).astype(np.float32)
            if bf16:
                g = bf16_round_np(g)
            full = (adaln_w @ g + adaln_b).astype(np.float32)   # rows: modality-major, then param, then dim
            cache[t] = full.reshape(M, 6, H)
        table[:, s, :] = cache[t][mod]
    return bf16_round_np(table) if bf16 else table


def container_mod_table(cont: dict, v_r: np.ndarray, te: dict, meta: dict) -> np.ndarray:
    """What the rank-r INT8 AdaLN stored in the container evaluates to, in float32 (before the engine's FP16 cast)."""
    H, M = P.H3_HIDDEN, P.H3_MODS
    plan = slot_plan(meta)
    table = np.empty((6, len(plan), H), dtype=np.float32)
    cache: dict = {}
    for s, (t, mod) in enumerate(plan):
        if t not in cache:
            c = v_r @ _silu(temb_pre(te, t)).astype(np.float32)
            full = (cont["adaln_q8"].astype(np.float32) @ c) * cont["adaln_scale"] + cont["adaln_bias"]
            cache[t] = full.reshape(M, 6, H)
        table[:, s, :] = cache[t][mod]
    return table


# ======================================================================================
# Reference block math (follows diffusers MiniMaxH3TransformerBlock line by line)
# ======================================================================================
def _rms(x, w, eps):
    import torch
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _rope(x, cos, sin):
    import torch
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    x1, x2 = xr.chunk(2, dim=-1)
    xr = xr * cos[:, None, :] + torch.cat((-x2, x1), dim=-1) * sin[:, None, :]
    return torch.cat((xr, xp), dim=-1)


def _attention(q, k, v):
    """q, k, v: [heads, S, head_dim]. Dense softmax attention, chunked over queries to bound memory."""
    import torch
    heads, S, hd = q.shape
    scale = 1.0 / math.sqrt(hd)
    kt = k.transpose(1, 2).contiguous()
    out = torch.empty_like(v)
    chunk = max(16, min(S, int(2.0e8 // max(1, heads * S))))
    for s in range(0, S, chunk):
        e = min(S, s + chunk)
        p = torch.softmax(torch.matmul(q[:, s:e], kt) * scale, dim=-1)
        out[:, s:e] = torch.matmul(p, v)
    return out


def block_forward(h, W: dict, mod, idx, cos, sin, bf16: str | None = None):
    """
    h [S, H] float32, W in-x-out torch matrices, mod [6, slots, H], idx [S] long (row -> slot), cos/sin [S, 96].

    bf16=None      plain float32 (the reference).
    bf16="branch"  every intermediate inside the attention and feed-forward branches is rounded to bfloat16.
    bf16="full"    additionally the residual stream is held in bfloat16, as in the released model.
    Matmuls still accumulate in float32, so both are estimates of the reference's own rounding noise, not replicas.
    """
    import torch
    ident = lambda x: x  # noqa: E731
    rb = (lambda x: x.to(torch.bfloat16).to(torch.float32)) if bf16 else ident
    rr = rb if bf16 == "full" else ident
    S = h.shape[0]
    heads, hd = P.H3_HEADS, P.H3_HEAD_DIM
    shift1, scale1, gate1, shift2, scale2, gate2 = (mod[i].index_select(0, idx) for i in range(6))

    h = rr(h)
    x = rb(rb(_rms(h, W["norm1"], NORM_EPS)) * (1.0 + scale1) + shift1)
    q = rb(x @ W["to_q"]).view(S, heads, hd)
    k = rb(x @ W["to_k"]).view(S, heads, hd)
    v = rb(x @ W["to_v"]).view(S, heads, hd)
    q = rb(_rope(rb(_rms(q, W["norm_q"], NORM_EPS)), cos, sin))
    k = rb(_rope(rb(_rms(k, W["norm_k"], NORM_EPS)), cos, sin))
    o = _attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
    o = rb(o.transpose(0, 1).reshape(S, heads * hd))
    h = rr(h + rb(gate1 * rb(o @ W["to_out"])))

    x = rb(rb(_rms(h, W["norm2"], NORM_EPS)) * (1.0 + scale2) + shift2)
    up = rb(x @ W["ff_up"])
    gate = rb(x @ W["ff_gate"])
    ff = rb(rb(up * torch.nn.functional.silu(gate)) @ W["ff_down"])
    return rr(h + rb(gate2 * ff))


def to_torch(W: dict) -> dict:
    import torch
    keep = ("to_q", "to_k", "to_v", "to_out", "ff_gate", "ff_up", "ff_down", "norm1", "norm2", "norm_q", "norm_k")
    return {k: torch.from_numpy(np.ascontiguousarray(W[k], dtype=np.float32)) for k in keep}


def official_block_forward(h, W: dict, adaln_w: np.ndarray, adaln_b: np.ndarray, te: dict, meta: dict,
                           tags: np.ndarray, cos, sin):
    """Run the real diffusers MiniMaxH3TransformerBlock on the same inputs (float32, original weights)."""
    import torch
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    blk = MiniMaxH3TransformerBlock(
        hidden_size=P.H3_HIDDEN, num_attention_heads=P.H3_HEADS, attention_head_dim=P.H3_HEAD_DIM,
        ffn_dim=P.H3_FFN_DIM, time_embed_dim=P.H3_TIME_DIM, norm_eps=NORM_EPS, qk_norm_eps=NORM_EPS,
    )
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
    sd = {
        "norm1.weight": t(W["norm1"]), "norm2.weight": t(W["norm2"]),
        "attn.to_q.weight": t(W["to_q"].T), "attn.to_k.weight": t(W["to_k"].T), "attn.to_v.weight": t(W["to_v"].T),
        "attn.norm_q.weight": t(W["norm_q"]), "attn.norm_k.weight": t(W["norm_k"]),
        "attn.to_out.0.weight": t(W["to_out"].T),
        "ff.net.0.proj.weight": torch.cat([t(W["ff_up"].T), t(W["ff_gate"].T)], dim=0),
        "ff.net.2.weight": t(W["ff_down"].T),
        "adaln_proj.linear.weight": t(adaln_w), "adaln_proj.linear.bias": t(adaln_b),
    }
    blk.load_state_dict(sd, strict=True, assign=True)
    blk.eval()

    plan = slot_plan(meta)
    times = sorted({tt for tt, _ in plan})
    temb = torch.from_numpy(np.stack([temb_pre(te, tt) for tt in times]))        # [num_timesteps, time_dim]
    row_t = np.array([times.index(plan[int(s)][0]) for s in tags], dtype=np.int64)
    row_m = np.array([plan[int(s)][1] for s in tags], dtype=np.int64)
    adaln_indices = torch.from_numpy(row_t * P.H3_MODS + row_m)
    with torch.no_grad():
        return blk(h[None], temb, adaln_indices, (cos, sin))[0]


# ======================================================================================
# Rotary table check against the official layout (diffusers before_denoise.py)
# ======================================================================================
def official_rope_tables(meta: dict) -> dict | None:
    T = meta["num_text"]
    lat_h, lat_w = meta["height"] // 16, meta["width"] // 16
    hp, wp = lat_h // 2, lat_w // 2
    frames = meta["num_frames"]
    t_lat = ((frames - 5) // 17) * 5 + 2
    if hp * wp == 0 or meta["num_video"] != t_lat * hp * wp:
        return None  # coarse pyramid layout or unexpected geometry: nothing official to compare against
    sqrt_area = np.sqrt(lat_h * lat_w)

    def grid(dim: int) -> np.ndarray:
        ratio = dim / sqrt_area
        left = (1.0 - ratio) / 2.0
        return np.linspace(left, left + ratio, dim // 2, endpoint=False) * 32

    hg, wg = grid(lat_h), grid(lat_w)
    spans = np.array([(5.0 / 3.0) * (1, 4, 4, 4, 4)[i % 5] for i in range(t_lat)], dtype=np.float64)
    tg = T + np.concatenate([np.zeros(1), np.cumsum(spans[:-1])])
    vid = np.stack(np.meshgrid(tg, hg, wg, indexing="ij"), axis=-1).reshape(-1, 3)
    na = meta["num_audio"] // 2
    aud = np.zeros((2 * na, 3))
    aud[:, 0] = np.tile(T + np.arange(na, dtype=np.float64), 2)
    aud[:na, 2], aud[na:, 2] = wg[0], wg[-1]
    txt = np.zeros((T, 3))
    txt[:, 0] = np.arange(T)

    inv_freq = (1.0 / (ROPE_THETA ** (np.arange(0, 2 * ROPE_FREQ_DIM, 2, dtype=np.float32) / (2 * ROPE_FREQ_DIM)))).astype(np.float32)

    def tables(pos: np.ndarray):
        f = pos.astype(np.float32)[:, :, None] * inv_freq[None, None, :]
        f = np.concatenate([f[:, 0], f[:, 1], f[:, 2]], axis=-1)
        f = np.concatenate([f, f], axis=-1)
        return np.cos(f), np.sin(f)

    return {"video": tables(vid), "audio": tables(aud), "text": tables(txt)}


def check_rope(meta: dict, tags: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> dict:
    off = official_rope_tables(meta)
    if off is None:
        return {"status": "skipped (layout is not the plain full-resolution T2VA layout)"}
    res = {}
    rng = np.random.default_rng(0)
    key = rng.standard_normal(2 * cos.shape[1])
    for name, tag in (("video", 0), ("audio", 2), ("text", 1)):
        rows = np.where(tags == tag)[0]
        eng = np.concatenate([cos[rows], sin[rows]], axis=1).astype(np.float64)
        ref = np.concatenate(off[name], axis=1).astype(np.float64)
        if eng.shape != ref.shape:
            res[name] = float("inf")
            continue
        if name == "video":  # the engine stores video rows in Morton order: compare as sets
            eng = eng[np.argsort(eng @ key)]
            ref = ref[np.argsort(ref @ key)]
        res[name] = float(np.abs(eng - ref).max())
    res["status"] = "PASS" if max(res.values()) < 2e-3 else "MISMATCH"
    return res


# ======================================================================================
# Metrics and reporting
# ======================================================================================
def metrics(test, ref, h_in, groups: dict) -> dict:
    """Errors on the block output and on the block update (out - in), overall and per modality."""
    out = {}
    d = (test - ref).double()
    upd_ref = (ref - h_in).double()
    upd_test = (test - h_in).double()
    for name, rows in groups.items():
        if rows.numel() == 0:
            continue
        dd, ur, ut, rr = d[rows], upd_ref[rows], upd_test[rows], ref[rows].double()
        den_u, den_t = float(ur.norm()), float(ut.norm())
        out[name] = {
            "rel_l2_update": float(dd.norm()) / den_u if den_u > 0 else float("nan"),
            "cos_update": float((ur * ut).sum()) / (den_u * den_t) if den_u * den_t > 0 else float("nan"),
            "rel_l2_output": float(dd.norm()) / max(float(rr.norm()), 1e-300),
            "max_abs_err": float(dd.abs().max()),
        }
    return out


def fmt_row(label: str, m: dict) -> str:
    cells = []
    for g in ("all", "video", "audio", "text"):
        cells.append(f"{m[g]['rel_l2_update']:9.2e} {m[g]['cos_update']:9.6f}" if g in m else " " * 19)
    return f"  {label:<40}" + " | ".join(cells)


def load_dump(run_dir: str, step: int, block: int) -> dict:
    pre = os.path.join(run_dir, f"s{step}_b{block:02d}_")
    with open(pre + "meta.json") as f:
        meta = json.load(f)
    S, V, H = meta["seq_len"], meta["valid_seq"], meta["hidden"]
    if H != P.H3_HIDDEN:
        raise SystemExit(f"{pre}meta.json: hidden={H} but tools/pack_h3m1.py says {P.H3_HIDDEN}")

    def arr(suffix, dtype, shape):
        a = np.fromfile(pre + suffix, dtype=dtype)
        if a.size != int(np.prod(shape)):
            raise SystemExit(f"{pre}{suffix}: expected {shape}, got {a.size} values")
        return a.reshape(shape)

    return {
        "meta": meta,
        "h_in": arr("h_in.f32", "<f4", (S, H))[:V], "h_out": arr("h_out.f32", "<f4", (S, H))[:V],
        "mod": arr("mod.f16", "<f2", (6, meta["mod_slots"], H)).astype(np.float32),
        "tags": arr("tags.u8", np.uint8, (S,))[:V],
        "cos": arr("rope_cos.f32", "<f4", (S, 96))[:V], "sin": arr("rope_sin.f32", "<f4", (S, 96))[:V],
    }


def list_dumps(run_dir: str) -> list[tuple[int, int]]:
    found = []
    for name in sorted(os.listdir(run_dir)):
        if name.endswith("_meta.json") and name.startswith("s"):
            s, b = name[:-len("_meta.json")].split("_b")
            found.append((int(s[1:]), int(b)))
    return found


def compare_block(C: Container, src: OrigSource, lora: Lora | None, te: dict, v_r: np.ndarray,
                  run_dir: str, step: int, block: int, use_official: bool) -> dict:
    import torch
    d = load_dump(run_dir, step, block)
    meta = d["meta"]
    label = f"{os.path.basename(os.path.normpath(run_dir))}  step {step}  block {block}"
    log("=" * 110)
    log(f" {label}   ({'tri-silicon' if meta['ane_active'] else 'dual-silicon'}, {C.quant_name}, "
        f"S={meta['valid_seq']} = {meta['num_video']} video + {meta['num_audio']} audio + {meta['num_text']} text, "
        f"t_v={meta['t_video']:.4f} t_a={meta['t_audio']:.4f})")
    log("=" * 110)
    result: dict = {"run": run_dir, "step": step, "block": block, "meta": meta}
    if meta["quant_type"] != C.quant or meta["adaln_rank"] != C.adaln_rank:
        raise SystemExit("dump was produced from a different container than --dit (quant type or AdaLN rank differ)")
    if meta["sparse_topk"] != 0:
        log("  WARNING: this block ran SPARSE attention in the engine; the reference is dense, so E-vs-R rows "
            "include the sparsity error.")
    bad = int((~np.isfinite(d["h_out"])).sum())
    result["nonfinite_in_engine_output"] = bad
    if not np.isfinite(d["h_in"]).all():
        log("  The engine's INPUT to this block is already non-finite, so the fault is upstream. Dump an earlier "
            "block or step. Skipping this block.")
        result["skipped"] = "non-finite input"
        return result
    if bad:
        per = {n: int((~np.isfinite(d["h_out"][d["tags"] == t])).any(axis=1).sum()) for n, t in (("video", 0), ("audio", 2), ("text", 1))}
        log(f"  ENGINE OUTPUT HAS {bad} NON-FINITE VALUES while its input was finite: this block produces them. "
            f"Rows affected: {per}. Rows involving E below are meaningless; the reference rows are still valid.")
        result["nonfinite_rows"] = per

    rope = check_rope(meta, d["tags"], d["cos"], d["sin"])
    result["rope_check"] = rope
    log(f"  rotary tables vs official layout : {rope['status']}"
        + ("" if "video" not in rope else f"  (max abs diff video {rope['video']:.1e}, audio {rope['audio']:.1e}, text {rope['text']:.1e})"))

    cb = ContBlock(C, block)
    need = src.shards_for(list(block_keys(block).values()))
    log(f"  original weights for block {block} live in: {', '.join(need)}")

    # ---- AdaLN tables (the 1 GB original projection is loaded, used and dropped before anything else) ----
    t0 = time.perf_counter()
    adaln_w, adaln_b = original_adaln(src, block, lora)
    M_exact = exact_mod_table(adaln_w, adaln_b, te, meta)
    M_exact_bf = exact_mod_table(adaln_w, adaln_b, te, meta, bf16=True)
    if not use_official:
        del adaln_w
    M_cont = container_mod_table(cb.adaln(), v_r, te, meta)
    M_eng = d["mod"]
    names = ("shift1", "scale1", "gate1", "shift2", "scale2", "gate2")

    def mod_err(a, b):
        return [float(np.linalg.norm(a[i].astype(np.float64) - b[i]) / max(np.linalg.norm(b[i].astype(np.float64)), 1e-300)) for i in range(6)]

    e_eng, e_cont, e_bf, e_fp16 = mod_err(M_eng, M_exact), mod_err(M_cont, M_exact), mod_err(M_exact_bf, M_exact), mod_err(M_eng, M_cont)
    result["adaln_rel_l2"] = {n: {"engine_vs_exact": e_eng[i], "container_vs_exact": e_cont[i],
                                  "bf16_reference_vs_exact": e_bf[i], "engine_vs_container": e_fp16[i]} for i, n in enumerate(names)}
    log("")
    log("  AdaLN modulation table, relative L2 error against the exact full-rank projection:")
    log(f"    {'param':<8}{'engine table':>14}{'container spec':>16}{'bf16 reference':>16}{'engine vs spec':>16}")
    for i, n in enumerate(names):
        log(f"    {n:<8}{e_eng[i]:14.2e}{e_cont[i]:16.2e}{e_bf[i]:16.2e}{e_fp16[i]:16.2e}")

    # ---- original weights (container matrices streamed past them for the SQNR table) ----
    orig, wsq = original_block(src, block, lora, cb)
    result["weight_sqnr_db"] = {k: {"vs_orig_plus_lora" if lora else "vs_orig": v[0], "vs_orig_no_lora": v[1]} for k, v in wsq.items()}
    log("")
    log(f"  Weight SQNR of the container against the originals (dB, higher is better; loaded in {time.perf_counter() - t0:.0f}s):")
    hdr = "vs orig+LoRA   vs orig (no LoRA)" if lora else "vs orig"
    log(f"    {'matrix':<10}{hdr}")
    suspicious = False
    for name, (a, b) in wsq.items():
        log(f"    {name:<10}{a:8.2f}" + (f"      {b:8.2f}" if lora else ""))
        if lora and b == b and b > a + 0.5:
            suspicious = True
    if lora and suspicious:
        log("    WARNING: the container matches the originals better WITHOUT this LoRA. It was probably packed with a "
            "different LoRA (or none). Pass the right --turbo-lora, or 'none'.")
    if lora is None and C.turbo_merged:
        log("    NOTE: the container header says a LoRA was merged, but none was given to this script.")

    # ---- block forwards -----------------------------------------------------------------
    h_in = torch.from_numpy(np.ascontiguousarray(d["h_in"]))
    h_eng = torch.from_numpy(np.ascontiguousarray(d["h_out"]))
    cos, sin = torch.from_numpy(np.ascontiguousarray(d["cos"])), torch.from_numpy(np.ascontiguousarray(d["sin"]))
    idx = torch.from_numpy(d["tags"].astype(np.int64))
    if int(idx.max()) >= meta["mod_slots"]:
        raise SystemExit("a row tag exceeds the number of AdaLN slots in the dump")
    groups = {"all": torch.arange(h_in.shape[0])}
    for name, tag in (("video", 0), ("audio", 2), ("text", 1)):
        groups[name] = torch.nonzero(idx == tag).flatten()
    if meta["mod_slots"] == 4:
        groups["video"] = torch.nonzero((idx == 0) | (idx == 3)).flatten()

    t0 = time.perf_counter()
    with torch.no_grad():
        Wo = to_torch(orig)
        R0 = block_forward(h_in, Wo, torch.from_numpy(M_exact), idx, cos, sin)
        B1 = block_forward(h_in, Wo, torch.from_numpy(M_exact_bf), idx, cos, sin, bf16="branch")
        B2 = block_forward(h_in, Wo, torch.from_numpy(M_exact_bf), idx, cos, sin, bf16="full")
        off_note = "not run here (the selftest runs it; pass --official-check to repeat it at full size, needs ~6 GB more RAM)"
        if use_official:
            try:
                R0_off = official_block_forward(h_in, orig, adaln_w, adaln_b, te, meta, d["tags"], cos, sin)
                rel = float((R0 - R0_off).double().norm() / (R0_off - h_in).double().norm())
                off_note = f"rel_l2_update = {rel:.2e}  ({'PASS' if rel < 1e-4 else 'MISMATCH'})"
                result["official_block_check_rel_l2_update"] = rel
                del R0_off
            except ImportError as exc:
                off_note = f"skipped (diffusers block class not importable: {exc})"
            del adaln_w
        del Wo
        orig.clear()
        cont = cb.weights()
        Wc = to_torch(cont)
        R1 = block_forward(h_in, Wc, torch.from_numpy(M_exact), idx, cos, sin)
        R2 = block_forward(h_in, Wc, torch.from_numpy(M_eng), idx, cos, sin)
        del Wc
        cont.clear()
    log("")
    log(f"  this script's block math vs the diffusers MiniMaxH3TransformerBlock class: {off_note}")
    log(f"  reference forwards done in {time.perf_counter() - t0:.0f}s")

    upd = float((R0 - h_in).double().norm() / h_in.double().norm())
    result["update_to_input_norm_ratio"] = upd
    result["max_abs_input"] = float(h_in.abs().max())
    rows = [
        ("E_vs_R0", "E  vs R0   TOTAL engine error", metrics(h_eng, R0, h_in, groups)),
        ("R1_vs_R0", "R1 vs R0   weight quantization", metrics(R1, R0, h_in, groups)),
        ("R2_vs_R1", "R2 vs R1   AdaLN collapse", metrics(R2, R1, h_in, groups)),
        ("E_vs_R2", "E  vs R2   kernel numerics", metrics(h_eng, R2, h_in, groups)),
        ("B1_vs_R0", "B1 vs R0   bf16 reference, branch math", metrics(B1, R0, h_in, groups)),
        ("B2_vs_R0", "B2 vs R0   bf16 reference, + residual", metrics(B2, R0, h_in, groups)),
    ]
    result["comparisons"] = {key: m for key, _, m in rows}
    log("")
    log(f"  Block update / input norm = {upd:.3e}   max |h_in| = {result['max_abs_input']:.3g}")
    log("  Each cell: relative L2 error of the block UPDATE (h_out - h_in), then cosine of the two updates.")
    log(f"  {'':<40}" + " | ".join(f"{g:^19}" for g in ("all rows", "video", "audio", "text")))
    for _, label_, m in rows:
        log(fmt_row(label_, m))
    log("")
    return result


def run_to_run(a_dir: str, b_dir: str) -> list:
    """Divergence between two engine runs (e.g. tri-silicon vs dual-silicon) on the same (step, block). Needs no weights."""
    out = []
    common = sorted(set(list_dumps(a_dir)) & set(list_dumps(b_dir)))
    if not common:
        return out
    log("=" * 110)
    log(f" Run-to-run divergence: {a_dir}  vs  {b_dir}")
    log(" h_in differs once earlier layers or steps have diverged, so h_out is ACCUMULATED divergence up to that block.")
    log(" At step 0 both runs start from the same noise, so block 49's h_out there is the full 50-layer divergence.")
    log("=" * 110)
    log(f"  {'step':>4} {'block':>5} {'rows':>6} | {'h_in rel_l2':>12} {'h_in cos':>10} | {'h_out rel_l2':>12} {'h_out cos':>10}")
    for step, block in common:
        da, db = load_dump(a_dir, step, block), load_dump(b_dir, step, block)
        if da["h_out"].shape != db["h_out"].shape:
            log(f"  {step:>4} {block:>5}  shapes differ, skipped")
            continue
        for gname, tag in (("all", None), ("video", 0), ("audio", 2), ("text", 1)):
            rows = slice(None) if tag is None else np.where(da["tags"] == tag)[0]
            if tag is not None and len(rows) == 0:
                continue
            vals = []
            for key in ("h_in", "h_out"):
                x, y = da[key][rows].astype(np.float64), db[key][rows].astype(np.float64)
                nx, ny = np.linalg.norm(x), np.linalg.norm(y)
                vals += [float(np.linalg.norm(x - y) / ny) if ny > 0 else float("nan"),
                         float((x * y).sum() / (nx * ny)) if nx * ny > 0 else float("nan")]
            log(f"  {step:>4} {block:>5} {gname:>6} | {vals[0]:12.3e} {vals[1]:10.6f} | {vals[2]:12.3e} {vals[3]:10.6f}")
            out.append({"run_to_run": [a_dir, b_dir], "step": step, "block": block, "rows": gname,
                        "h_in_rel_l2": vals[0], "h_in_cos": vals[1], "h_out_rel_l2": vals[2], "h_out_cos": vals[3]})
    log("")
    return out


def cmd_diverge(args) -> int:
    res = run_to_run(args.runs[0], args.runs[1])
    if not res:
        raise SystemExit("the two directories have no (step, block) dump in common")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
    return 0


def cmd_compare(args) -> int:
    import torch
    torch.set_grad_enabled(False)
    C = Container(args.dit)
    te, v_r = C.time_embedder(), C.v_r()
    lora = None
    if args.turbo_lora and args.turbo_lora.lower() != "none":
        if not os.path.exists(args.turbo_lora):
            raise SystemExit(f"--turbo-lora {args.turbo_lora} not found (pass 'none' if the container was packed without one)")
        lora = Lora(args.turbo_lora, args.lora_alpha)
    log(f"[parity] container {args.dit}: {C.quant_name}, AdaLN rank {C.adaln_rank}, hadamard={C.hadamard}, "
        f"LoRA merged per header={C.turbo_merged}; reference LoRA = {lora.path if lora else 'none'}")
    src = OrigSource(args.repo, args.subfolder, args.cache_dir, args.shard_dir or [], allow_download=not args.no_download)

    results = []
    for run_dir in args.runs:
        dumps = list_dumps(run_dir)
        if not dumps:
            raise SystemExit(f"no dumps (s*_b*_meta.json) in {run_dir}")
        for step, block in dumps:
            if args.blocks and block not in args.blocks:
                continue
            results.append(compare_block(C, src, lora, te, v_r, run_dir, step, block, args.official_check))
    src.close()

    if len(args.runs) >= 2:
        results += run_to_run(args.runs[0], args.runs[1])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        log(f"[parity] wrote {args.json}")
    return 0


# ======================================================================================
# dump: drive the encoder and h3_t6000 with the parity hook
# ======================================================================================
def cmd_dump(args) -> int:
    models = os.path.join(ROOT, "models")
    bin_enc, bin_dit = os.path.join(ROOT, "build", "h3_qwen3_enc"), os.path.join(ROOT, "build", "h3_t6000")
    mlib = os.path.join(ROOT, "build", "h3_kernels.metallib")
    enc_path = os.path.join(models, "qwen3vl_50l.h3enc")
    for p in (args.dit, enc_path, bin_enc, bin_dit, mlib):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    with open(os.path.join(ROOT, "src", "h3_runner.mm")) as f:
        if "h3_parity_dump.h" not in f.read():
            raise SystemExit("src/h3_runner.mm does not have the parity hook. Run tools/parity/install_hook.py and "
                             "rebuild (tools/parity/run_parity.sh does both).")
    os.makedirs(args.out, exist_ok=True)
    emb_bin = os.path.join(args.out, "prompt_embeds.bin")
    if not os.path.exists(emb_bin):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(models, "tokenizer", "tokenizer.json"))
        ids = tok.encode(args.prompt, add_special_tokens=False).ids
        tok_bin = os.path.join(args.out, "tokens.bin")
        np.asarray(ids, dtype=np.int32).tofile(tok_bin)
        log(f"[parity] tokenized prompt -> {len(ids)} tokens; running the text encoder")
        subprocess.run([bin_enc, enc_path, mlib, tok_bin, emb_bin], check=True)

    for label in args.modes:
        run_dir = os.path.join(args.out, label)
        if os.path.isdir(run_dir):
            for name in os.listdir(run_dir):  # stale dumps would be compared silently otherwise
                if name.startswith("s") and name.split(".")[-1] in ("f32", "f16", "u8", "json"):
                    os.replace(os.path.join(run_dir, name), os.path.join(run_dir, name + ".old"))
        os.makedirs(run_dir, exist_ok=True)
        cmd = [
            bin_dit, args.dit, mlib, "--prompt-embeds", emb_bin,
            "--out-video", os.path.join(run_dir, "video_latents.bin"), "--out-audio", os.path.join(run_dir, "audio_latents.bin"),
            "--height", str(args.height), "--width", str(args.width), "--frames", str(args.frames),
            "--steps", str(args.steps), "--shift-v", str(args.shift_v), "--shift-a", str(args.shift_a),
            "--mode", "A", "--seed", str(args.seed), "--sparse-pct", "0", "--dense-attn",
            "--parity-dir", run_dir, "--parity-step", str(args.step),
            "--parity-blocks", ",".join(str(b) for b in args.blocks),
        ]
        if label == "dual":
            cmd.append("--no-ane")
        log(f"[parity] running h3_t6000 ({label}): step {args.step}, blocks {args.blocks}")
        subprocess.run(cmd, check=True)
        got = list_dumps(run_dir)
        if not got:
            raise SystemExit(f"h3_t6000 finished but wrote no dumps to {run_dir}")
        log(f"[parity] {label}: dumped {got}")
    return 0


# ======================================================================================
# selftest: toy-size synthetic model through the REAL packer, then through this script
# ======================================================================================
def _write_safetensors(path: str, tensors: dict, metadata: dict | None = None) -> None:
    hdr, blobs, off = {}, [], 0
    for name, (arr, dtype) in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "BF16":
            u = a.view(np.uint32).astype(np.uint64)
            raw = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()  # round to nearest even
        else:
            raw = a.tobytes()
        hdr[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if metadata:
        hdr["__metadata__"] = metadata
    js = json.dumps(hdr).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for b in blobs:
            f.write(b)


def cmd_selftest(args) -> int:
    import tempfile
    import torch
    torch.set_grad_enabled(False)
    saved = {k: getattr(P, k) for k in ("H3_HIDDEN", "H3_HEADS", "H3_HEAD_DIM", "H3_ATTN_DIM", "H3_FFN_DIM",
                                         "H3_TIME_DIM", "H3_ADALN_OUT", "H3_TEXT_DIM", "download_file_curl")}
    ok = True

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and bool(cond)
        log(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    tmp = tempfile.mkdtemp(prefix="h3_parity_selftest_")
    try:
        # Toy dimensions (every size the packer tiles must stay a multiple of 32; head_dim must stay 128 for RoPE)
        P.H3_HIDDEN, P.H3_HEADS, P.H3_HEAD_DIM, P.H3_ATTN_DIM, P.H3_FFN_DIM = 96, 2, 128, 256, 160
        P.H3_TIME_DIM, P.H3_TEXT_DIM = 64, 64
        P.H3_ADALN_OUT = 6 * P.H3_HIDDEN * P.H3_MODS
        H, A, F, T = P.H3_HIDDEN, P.H3_ATTN_DIM, P.H3_FFN_DIM, P.H3_TIME_DIM
        rng = np.random.default_rng(1234)
        g = lambda *s, sc=1.0: (rng.standard_normal(s) * sc).astype(np.float32)  # noqa: E731

        log("[selftest] 1. inverse RPBH and dequantizers against the packer's own functions")
        W = g(H, A, sc=0.05)
        signs = rng.integers(0, 0xFFFFFFFF, size=H // 32, dtype=np.uint32)
        back = inverse_rpbh_32(P.apply_rpbh_32(W, signs), signs)
        check("inverse_rpbh_32", np.abs(back - W).max() < 1e-5, f"max abs err {np.abs(back - W).max():.1e}")
        w4, sc = P.quantize_pack_w4_orbit(W)
        Wq = dequant_w4(w4, sc, H, A, P.LLOYD_MAX_4BIT)
        s4 = sqnr_db(W, Wq)
        check("dequant_w4 (Gaussian weights)", 19.0 < s4 < 21.0, f"SQNR {s4:.2f} dB (Lloyd-Max 4-bit should be ~20)")
        w8, sc8 = P.quantize_pack_w8_sym(W)
        s8 = sqnr_db(W, dequant_w8(w8, sc8, H, A))
        check("dequant_w8", s8 > 35.0, f"SQNR {s8:.2f} dB")

        log("[selftest] 1b. rotary-table port against the diffusers layout code")
        try:
            from diffusers.modular_pipelines.minimax_h3 import before_denoise as BD
            from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
            rope_mod = MiniMaxH3RotaryPosEmbed(ROPE_FREQ_DIM, ROPE_THETA)
            for (w_, h_, fr_, nt_) in ((384, 256, 39, 103), (640, 384, 124, 103), (64, 64, 22, 10)):
                tl = ((fr_ - 5) // 17) * 5 + 2
                na_ = int(round(fr_ / 24.0 * 40.0))
                mt = {"width": w_, "height": h_, "num_frames": fr_, "num_text": nt_,
                      "num_video": tl * (h_ // 32) * (w_ // 32), "num_audio": 2 * na_}
                mine = official_rope_tables(mt)
                fg, wg = BD._frame_position_grid(h_ // 16, w_ // 16, 2, 2)
                vp = torch.empty(tl, fg.shape[0], 3, dtype=torch.float64)
                vp[:, :, 0] = BD._temporal_position_grid(tl, float(nt_))[:, None]
                vp[:, :, 1:] = fg[None]
                ap_ = torch.zeros(2 * na_, 3, dtype=torch.float64)
                BD._fill_audio_positions(ap_, slice(0, 2 * na_), na_, float(nt_), wg, 2)
                tp = torch.zeros(nt_, 3, dtype=torch.float64)
                tp[:, 0] = torch.arange(nt_, dtype=torch.float64)
                worst = 0.0
                for nm, pos in (("video", vp.reshape(-1, 3)), ("audio", ap_), ("text", tp)):
                    c_, s_ = rope_mod(pos)
                    worst = max(worst, float(np.abs(c_.numpy() - mine[nm][0]).max()), float(np.abs(s_.numpy() - mine[nm][1]).max()))
                check(f"rotary port {w_}x{h_}, {fr_} frames", worst < 1e-5, f"max abs diff vs diffusers {worst:.1e}")
        except ImportError as exc:
            log(f"  [SKIP] diffusers layout code not importable here ({exc})")

        log("[selftest] 2. synthetic checkpoint -> the real packer (W4+RPBH+LoRA, then W8) -> this script's reader")
        repo_dir = os.path.join(tmp, "repo")
        os.makedirs(repo_dir)
        tens: dict = {
            "time_embedder.linear_1.weight": (g(H, 256, sc=0.05), "F32"), "time_embedder.linear_1.bias": (g(H, sc=0.05), "F32"),
            "time_embedder.linear_2.weight": (g(T, H, sc=0.1), "F32"), "time_embedder.linear_2.bias": (g(T, sc=0.05), "F32"),
            "proj_in.weight": (g(H, 96, sc=0.1), "F32"), "proj_in.bias": (g(H, sc=0.1), "F32"),
            "audio_proj_in.weight": (g(H, 32, sc=0.1), "F32"), "audio_proj_in.bias": (g(H, sc=0.1), "F32"),
            "context_embedder.weight": (g(H, P.H3_TEXT_DIM, sc=0.1), "BF16"), "context_embedder.bias": (g(H, sc=0.1), "BF16"),
            "token_refiner.final_norm.weight": (1 + g(H, sc=0.1), "BF16"), "norm_out.norm.weight": (1 + g(H, sc=0.1), "BF16"),
            "norm_out.linear.weight": (g(2 * H, T, sc=0.05), "BF16"), "norm_out.linear.bias": (g(2 * H, sc=0.05), "BF16"),
            "proj_out.weight": (g(96, H, sc=0.1), "F32"), "proj_out.bias": (g(96, sc=0.1), "F32"),
            "audio_proj_out.weight": (g(32, H, sc=0.1), "F32"), "audio_proj_out.bias": (g(32, sc=0.1), "F32"),
        }
        prefixes = [f"transformer_blocks.{i}" for i in range(50)] + [f"token_refiner.refiner_blocks.{i}" for i in range(2)]
        for p in prefixes:
            tens[f"{p}.norm1.weight"] = (1 + g(H, sc=0.1), "BF16")
            tens[f"{p}.norm2.weight"] = (1 + g(H, sc=0.1), "BF16")
            for n in ("to_q", "to_k", "to_v"):
                tens[f"{p}.attn.{n}.weight"] = (g(A, H, sc=1 / math.sqrt(H)), "BF16")
            tens[f"{p}.attn.norm_q.weight"] = (1 + g(P.H3_HEAD_DIM, sc=0.1), "BF16")
            tens[f"{p}.attn.norm_k.weight"] = (1 + g(P.H3_HEAD_DIM, sc=0.1), "BF16")
            tens[f"{p}.attn.to_out.0.weight"] = (g(H, A, sc=1 / math.sqrt(A)), "BF16")
            tens[f"{p}.ff.net.0.proj.weight"] = (g(2 * F, H, sc=1 / math.sqrt(H)), "BF16")
            tens[f"{p}.ff.net.2.weight"] = (g(H, F, sc=1 / math.sqrt(F)), "BF16")
            if p.startswith("transformer_blocks"):
                tens[f"{p}.adaln_proj.linear.weight"] = (g(P.H3_ADALN_OUT, T, sc=0.05), "BF16")
                tens[f"{p}.adaln_proj.linear.bias"] = (g(P.H3_ADALN_OUT, sc=0.05), "BF16")
        _write_safetensors(os.path.join(repo_dir, "shard-00001.safetensors"), tens)
        with open(os.path.join(repo_dir, "diffusion_pytorch_model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {k: "shard-00001.safetensors" for k in tens}}, f)
        lora_t: dict = {}
        for key in ("transformer_blocks.7.attn.to_q.weight", "transformer_blocks.7.ff.net.0.proj.weight",
                    "transformer_blocks.7.adaln_proj.linear.weight"):
            stem = key.replace(".weight", "")
            out_dim, in_dim = tens[key][0].shape
            lora_t[f"{stem}.lora_A.default.weight"] = (g(4, in_dim, sc=0.3), "F32")
            lora_t[f"{stem}.lora_B.default.weight"] = (g(out_dim, 4, sc=0.1), "F32")
        lora_path = os.path.join(tmp, "toy_lora.safetensors")
        _write_safetensors(lora_path, lora_t, {"alpha": "8"})

        def fake_download(url: str, dst: str) -> None:
            if not os.path.exists(dst):
                shutil.copyfile(os.path.join(repo_dir, url.rsplit("/", 1)[1]), dst)

        P.download_file_curl = fake_download
        devnull = open(os.devnull, "w")
        containers = {}
        for mode, qm, lp in (("w4", P.H3M1_QUANT_W4_ORBIT, lora_path), ("w8", P.H3M1_QUANT_W8_SYM, None)):
            out_path = os.path.join(tmp, f"toy_{mode}.h3m1")
            stdout, sys.stdout = sys.stdout, devnull
            try:
                P.stream_pack_hf("toy/repo", "transformer", out_path, lp, os.path.join(tmp, f"cache_{mode}"), 16, qm, None)
            finally:
                sys.stdout = stdout
            containers[mode] = out_path

        # Fabricated engine dump for block 7 (LoRA-touched) of the W4 container and block 3 of the W8 one
        meta = {"num_steps": 4, "mod_slots": 3, "apply_hadamard": 1, "sparse_topk": 0, "ane_active": 1,
                "width": 64, "height": 64, "num_frames": 22, "hidden": H, "num_text": 10,
                "t_video": 0.0526, "t_audio": 0.1, "t_bg": 0.0526, "sigma_v": 0.9474, "sigma_a": 0.9,
                "shift_v": 6.0, "shift_a": 3.0}
        t_lat = ((meta["num_frames"] - 5) // 17) * 5 + 2
        meta["num_video"] = t_lat * (meta["height"] // 32) * (meta["width"] // 32)
        meta["num_audio"] = 2 * int(round(meta["num_frames"] / 24.0 * 40.0))
        valid = meta["num_video"] + meta["num_audio"] + meta["num_text"]
        meta["valid_seq"], meta["seq_len"] = valid, ((valid + 63) // 64) * 64
        off = official_rope_tables(meta)
        perm = rng.permutation(meta["num_video"])  # stands in for the engine's Morton order
        cos = np.zeros((meta["seq_len"], 96), np.float32)
        sin = np.zeros((meta["seq_len"], 96), np.float32)
        tags = np.ones(meta["seq_len"], np.uint8)
        nv, na = meta["num_video"], meta["num_audio"]
        cos[:nv], sin[:nv], tags[:nv] = off["video"][0][perm], off["video"][1][perm], 0
        cos[nv:nv + na], sin[nv:nv + na], tags[nv:nv + na] = off["audio"][0], off["audio"][1], 2
        cos[nv + na:valid], sin[nv + na:valid] = off["text"][0], off["text"][1]
        h_in = np.zeros((meta["seq_len"], H), np.float32)
        h_in[:valid] = g(valid, H, sc=3.0)
        h_in[nv + na:valid, 5] += 4000.0  # one massive-activation channel on text rows, like the real model
        noise_level = 2e-3

        for mode, layer in (("w4", 7), ("w8", 3)):
            C = Container(containers[mode])
            src = OrigSource("toy/repo", "transformer", os.path.join(tmp, "unused"), [repo_dir], allow_download=False)
            lora = Lora(lora_path) if mode == "w4" else None
            te, v_r = C.time_embedder(), C.v_r()
            cbk = ContBlock(C, layer)
            cont = cbk.weights()
            m = dict(meta, step=1, block=layer, quant_type=C.quant, adaln_rank=C.adaln_rank)
            M_eng = container_mod_table(cbk.adaln(), v_r, te, m).astype(np.float16)
            idx = torch.from_numpy(tags[:valid].astype(np.int64))
            R2 = block_forward(torch.from_numpy(h_in[:valid]), to_torch(cont), torch.from_numpy(M_eng.astype(np.float32)),
                               idx, torch.from_numpy(cos[:valid]), torch.from_numpy(sin[:valid])).numpy()
            upd = R2 - h_in[:valid]
            h_out = np.zeros_like(h_in)
            h_out[:valid] = R2 + noise_level * np.sqrt((upd ** 2).mean()) * g(valid, H)
            run_dir = os.path.join(tmp, f"run_{mode}")
            os.makedirs(run_dir)
            pre = os.path.join(run_dir, f"s1_b{layer:02d}_")
            h_in.tofile(pre + "h_in.f32"); h_out.tofile(pre + "h_out.f32"); M_eng.tofile(pre + "mod.f16")
            tags.tofile(pre + "tags.u8"); cos.tofile(pre + "rope_cos.f32"); sin.tofile(pre + "rope_sin.f32")
            with open(pre + "meta.json", "w") as f:
                json.dump(m, f)

            log(f"[selftest] 3. compare on the {mode.upper()} toy container, block {layer}")
            res = compare_block(C, src, lora, te, v_r, run_dir, 1, layer, use_official=True)
            src.close()
            cmp = res["comparisons"]
            kn = cmp["E_vs_R2"]["all"]["rel_l2_update"]
            check(f"{mode}: kernel-numerics row recovers the injected noise", 0.5 * noise_level < kn < 2 * noise_level,
                  f"reported {kn:.2e}, injected {noise_level:.1e}")
            check(f"{mode}: rotary table check", res["rope_check"]["status"] == "PASS", str(res["rope_check"]))
            if "official_block_check_rel_l2_update" in res:
                v = res["official_block_check_rel_l2_update"]
                check(f"{mode}: block math equals the diffusers MiniMaxH3TransformerBlock", v < 1e-4, f"rel_l2_update {v:.1e}")
            else:
                log("  [SKIP] diffusers block class not available here; block math not cross-checked")
            wq = cmp["R1_vs_R0"]["all"]["rel_l2_update"]
            sq = min(v[next(iter(v))] for v in res["weight_sqnr_db"].values())
            if mode == "w4":
                check("w4: container weights sit ~20 dB from originals+LoRA", 18.5 < sq < 21.5, f"worst matrix {sq:.2f} dB")
                tq = res["weight_sqnr_db"]["to_q"]
                check("w4: LoRA merge detected on to_q", tq["vs_orig_plus_lora"] > tq["vs_orig_no_lora"] + 1.0,
                      f"{tq['vs_orig_plus_lora']:.1f} dB with LoRA vs {tq['vs_orig_no_lora']:.1f} dB without")
                check("w4: weight-quantization row is in the expected range", 0.02 < wq < 0.6, f"rel_l2_update {wq:.2e}")
            else:
                check("w8: container weights sit >35 dB from originals", sq > 35.0, f"worst matrix {sq:.2f} dB")
                check("w8: weight-quantization row is small", wq < 0.05, f"rel_l2_update {wq:.2e}")

        log("[selftest] 4. the compare command end to end (two runs, JSON output)")
        run_a, run_b = os.path.join(tmp, "run_w4"), os.path.join(tmp, "run_w4_b")
        shutil.copytree(run_a, run_b)
        hb = np.fromfile(os.path.join(run_b, "s1_b07_h_out.f32"), dtype=np.float32)
        (hb * np.float32(1.001)).tofile(os.path.join(run_b, "s1_b07_h_out.f32"))
        ns = argparse.Namespace(dit=containers["w4"], turbo_lora=lora_path, lora_alpha=None, repo="toy/repo",
                                subfolder="transformer", cache_dir=os.path.join(tmp, "unused"), shard_dir=[repo_dir],
                                no_download=True, official_check=False, json=os.path.join(tmp, "out.json"),
                                runs=[run_a, run_b], blocks=None)
        stdout, sys.stdout = sys.stdout, devnull
        try:
            rc = cmd_compare(ns)
        finally:
            sys.stdout = stdout
        with open(ns.json) as f:
            js = json.load(f)
        r2r = [e for e in js if "run_to_run" in e and e["rows"] == "all"]
        check("compare command", rc == 0 and len(js) == 6 and len(r2r) == 1 and abs(r2r[0]["h_out_rel_l2"] - 1e-3) < 2e-4,
              f"rc={rc}, {len(js)} result records, run-to-run h_out rel_l2 = {r2r[0]['h_out_rel_l2']:.2e} (expected 1.0e-03)")
    finally:
        for k, v in saved.items():
            setattr(P, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    log("")
    log("[selftest] " + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


# ======================================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_dit = os.path.join(ROOT, "models", "minimax_h3_dit.h3m1")
    default_out = os.path.join(ROOT, "models", "_parity")
    default_lora = os.path.join(ROOT, "models", "lora", "turbo_4step_v1.3_768p.safetensors")

    def add_compare_args(p, with_dit=True):
        if with_dit:
            p.add_argument("--dit", default=default_dit, help=".h3m1 container the dumps were produced from")
        p.add_argument("--turbo-lora", default=default_lora,
                       help="LoRA that was merged when the container was packed, or 'none'")
        p.add_argument("--lora-alpha", type=float, default=None)
        p.add_argument("--repo", default="MiniMaxAI/MiniMax-H3")
        p.add_argument("--subfolder", default="transformer")
        p.add_argument("--cache-dir", default=os.path.join(default_out, "hf_cache"), help="where original shards are kept")
        p.add_argument("--shard-dir", action="append", help="extra directory that already holds original shards + index.json")
        p.add_argument("--no-download", action="store_true")
        p.add_argument("--official-check", action="store_true",
                       help="also run the diffusers MiniMaxH3TransformerBlock class at full size (the selftest already does at toy size)")
        p.add_argument("--json", default=None, help="write all numbers to this JSON file")

    def add_dump_args(p):
        p.add_argument("--dit", default=default_dit)
        p.add_argument("--out", default=default_out)
        p.add_argument("--prompt", default=DEFAULT_PROMPT)
        p.add_argument("--height", type=int, default=256)
        p.add_argument("--width", type=int, default=384)
        p.add_argument("--frames", type=int, default=39)
        p.add_argument("--steps", type=int, default=4)
        p.add_argument("--shift-v", type=float, default=6.0)
        p.add_argument("--shift-a", type=float, default=3.0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--step", type=int, default=1, help="denoising step to dump (0-based)")
        p.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[0])
        p.add_argument("--modes", type=lambda s: s.split(","), default=["tri", "dual"], help="tri, dual or tri,dual")

    sub.add_parser("selftest", help="no model files needed")
    pd = sub.add_parser("dump", help="run the encoder + h3_t6000 with the parity hook")
    add_dump_args(pd)
    pc = sub.add_parser("compare", help="compare existing dumps against the reference")
    add_compare_args(pc)
    pc.add_argument("runs", nargs="+", help="dump directories (the first two are also compared against each other)")
    pc.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=None)
    pv = sub.add_parser("diverge", help="divergence between two dump directories (no weights needed)")
    pv.add_argument("runs", nargs=2)
    pv.add_argument("--json", default=None)
    pa = sub.add_parser("all", help="dump, then compare")
    add_dump_args(pa)
    add_compare_args(pa, with_dit=False)

    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest(args)
    if args.cmd == "dump":
        return cmd_dump(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "diverge":
        return cmd_diverge(args)
    rc = cmd_dump(args)
    if rc:
        return rc
    args.runs = [os.path.join(args.out, m) for m in args.modes]
    if args.json is None:
        args.json = os.path.join(args.out, "parity_results.json")
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
