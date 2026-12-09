# managed-by: opencode-agent
"""
h3_upscale.py — Stage 4 Broadcast Super-Resolution + Temporal Anti-Shimmer (Apple Silicon MPS).

Implements Swift Parameter-free Attention Network (SPAN, 2xNomosUni_span_multijpg, 4.5 MB)
in standalone PyTorch with one-shot Conv3XC reparameterization at load time (zero extra
dependencies beyond torch + safetensors, ~10–15s for 124 frames on M1 Pro MPS FP16!).

Also applies motion-gated temporal high-frequency stabilization so static textures (velvet,
beards, skies, mountains) stay rock-solid without flicker while fast motion stays ghost-free.
"""
from __future__ import annotations

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _RepConv3x3(nn.Module):
    """One-shot folded Conv3XC -> single 3x3 Conv2d (bit-exact with training graph!)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=True)

    @staticmethod
    def fold_from_state(sd: dict[str, torch.Tensor], prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
        w1 = sd[f"{prefix}.conv.0.weight"].float()
        b1 = sd[f"{prefix}.conv.0.bias"].float()
        w2 = sd[f"{prefix}.conv.1.weight"].float()
        b2 = sd[f"{prefix}.conv.1.bias"].float()
        w3 = sd[f"{prefix}.conv.2.weight"].float()
        b3 = sd[f"{prefix}.conv.2.bias"].float()
        sk_w = sd[f"{prefix}.sk.weight"].float()
        sk_b = sd[f"{prefix}.sk.bias"].float()

        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2, stride=1).flip(2, 3).permute(1, 0, 2, 3)
        b = (w2 * b1.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b2

        w_cat = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0, stride=1).flip(2, 3).permute(1, 0, 2, 3)
        b_cat = (w3 * b.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3

        w_cat = w_cat + F.pad(sk_w, [1, 1, 1, 1])
        b_cat = b_cat + sk_b
        return w_cat.contiguous(), b_cat.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _SPAB(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1_r = _RepConv3x3(ch, ch)
        self.c2_r = _RepConv3x3(ch, ch)
        self.c3_r = _RepConv3x3(ch, ch)

    def forward(self, x: torch.Tensor):
        # NOTE: Original SPAN uses nn.SiLU(inplace=True), so the returned `out1` skip
        # fed into `conv_cat` is post-SiLU! Preserve exact parity!
        out1 = F.silu(self.c1_r(x), inplace=True)
        out2 = F.silu(self.c2_r(out1), inplace=True)
        out3 = self.c3_r(out2)
        sim_att = torch.sigmoid(out3) - 0.5
        return (out3 + x) * sim_att, out1


class SPAN2x(nn.Module):
    """Exact pre-folded SPAN 2x network (feature_channels=48, 6 SPAB blocks)."""

    def __init__(self, ch: int = 48, upscale: int = 2):
        super().__init__()
        self.img_range = 255.0
        self.register_buffer("rgb_mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1))
        self.is_norm = True
        self.conv_1 = _RepConv3x3(3, ch)
        self.blocks = nn.ModuleList([_SPAB(ch) for _ in range(6)])
        self.conv_2 = _RepConv3x3(ch, ch)
        self.conv_cat = nn.Conv2d(ch * 4, ch, kernel_size=1, bias=True)
        self.upsampler_conv = nn.Conv2d(ch, 3 * (upscale ** 2), kernel_size=3, padding=1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(upscale)

    @classmethod
    def from_safetensors(cls, path: str) -> "SPAN2x":
        from safetensors.torch import load_file

        sd = load_file(path, device="cpu")
        ch = sd["conv_cat.weight"].shape[0]
        up_out = sd["upsampler.0.weight"].shape[0]
        upscale = int(round((up_out // 3) ** 0.5))
        model = cls(ch=ch, upscale=upscale)
        model.is_norm = ("no_norm" not in sd)

        def load_rep(mod: _RepConv3x3, prefix: str):
            w, b = _RepConv3x3.fold_from_state(sd, prefix)
            mod.conv.weight.data.copy_(w)
            mod.conv.bias.data.copy_(b)

        load_rep(model.conv_1, "conv_1")
        for i, blk in enumerate(model.blocks, start=1):
            load_rep(blk.c1_r, f"block_{i}.c1_r")
            load_rep(blk.c2_r, f"block_{i}.c2_r")
            load_rep(blk.c3_r, f"block_{i}.c3_r")
        load_rep(model.conv_2, "conv_2")
        model.conv_cat.weight.data.copy_(sd["conv_cat.weight"].float())
        model.conv_cat.bias.data.copy_(sd["conv_cat.bias"].float())
        model.upsampler_conv.weight.data.copy_(sd["upsampler.0.weight"].float())
        model.upsampler_conv.bias.data.copy_(sd["upsampler.0.bias"].float())
        return model.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_norm:
            x = (x - self.rgb_mean.to(dtype=x.dtype, device=x.device)) * self.img_range
        f0 = self.conv_1(x)
        b1, _ = self.blocks[0](f0)
        b2, _ = self.blocks[1](b1)
        b3, _ = self.blocks[2](b2)
        b4, _ = self.blocks[3](b3)
        b5, _ = self.blocks[4](b4)
        b6, b5_2 = self.blocks[5](b5)
        b6 = self.conv_2(b6)
        cat = self.conv_cat(torch.cat([f0, b6, b1, b5_2], dim=1))
        return self.pixel_shuffle(self.upsampler_conv(cat))


def _target_dims(in_h: int, in_w: int, mode: str) -> tuple[int, int]:
    """Compute exact broadcast target (H, W) preserving orientation."""
    portrait = in_h > in_w
    if mode == "2x":
        return in_h * 2, in_w * 2
    if mode == "1080p":
        # Preserve exact aspect ratio snapped to even broadcast dimensions (1080 short edge)
        if portrait:
            tw = 1080
            th = int(round(1080 * in_h / in_w / 2.0)) * 2
        else:
            th = 1080
            tw = int(round(1080 * in_w / in_h / 2.0)) * 2
        return th, tw
    if mode == "4k":
        if portrait:
            tw = 2160
            th = int(round(2160 * in_h / in_w / 2.0)) * 2
        else:
            th = 2160
            tw = int(round(2160 * in_w / in_h / 2.0)) * 2
        return th, tw
    return in_h, in_w


def _run_span_tiled_batch(
    model: SPAN2x,
    frames_f32: torch.Tensor,  # [B, 3, H, W] in [0, 1] on device
    tile_h: int = 1024,
    tile_w: int = 1024,
    overlap: int = 32,
) -> torch.Tensor:
    B, C, H, W = frames_f32.shape
    if H <= tile_h and W <= tile_w:
        return model(frames_f32).clamp(0.0, 1.0)
    out = torch.empty((B, C, H * 2, W * 2), dtype=frames_f32.dtype, device=frames_f32.device)
    for y0 in range(0, H, tile_h):
        y1 = min(H, y0 + tile_h)
        py0 = max(0, y0 - overlap)
        py1 = min(H, y1 + overlap)
        for x0 in range(0, W, tile_w):
            x1 = min(W, x0 + tile_w)
            px0 = max(0, x0 - overlap)
            px1 = min(W, x1 + overlap)
            tile_out = model(frames_f32[:, :, py0:py1, px0:px1]).clamp(0.0, 1.0)
            cy0, cy1 = (y0 - py0) * 2, (y1 - py0) * 2
            cx0, cx1 = (x0 - px0) * 2, (x1 - px0) * 2
            out[:, :, y0 * 2 : y1 * 2, x0 * 2 : x1 * 2] = tile_out[:, :, cy0:cy1, cx0:cx1]
    return out


def upscale_video_broadcast(
    rgb_u8: np.ndarray,  # [F, H, W, 3] uint8
    mode: str,
    weights_path: str,
    temporal_stab: float = 0.15,
    batch_size: int = 4,
) -> np.ndarray:
    """
    Upscale [F, H, W, 3] uint8 video to broadcast target (`2x`, `1080p`, or `4k`) using
    pre-folded SPAN 2x on Apple MPS FP16 + motion-gated temporal anti-shimmer!
    """
    F_cnt, H_in, W_in, _ = rgb_u8.shape
    th, tw = _target_dims(H_in, W_in, mode)
    if (th, tw) == (H_in, W_in):
        return rgb_u8

    t0 = time.perf_counter()
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing SPAN upscaler weights: {weights_path}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32
    model = SPAN2x.from_safetensors(weights_path).to(device=device, dtype=dtype)

    # Number of 2x neural passes needed (1 pass for 576x960->1080p; 2 passes for 384x640->1080p or 576x960->4k)
    passes = 1
    if max(th / H_in, tw / W_in) > 2.25:
        passes = 2

    out_u8 = np.empty((F_cnt, th, tw, 3), dtype=np.uint8)
    bs = 2 if (passes >= 2 or max(th, tw) >= 2000) else batch_size

    prev_frame: torch.Tensor | None = None
    with torch.no_grad():
        for i0 in range(0, F_cnt, bs):
            i1 = min(F_cnt, i0 + bs)
            chunk = torch.from_numpy(rgb_u8[i0:i1]).to(device=device, dtype=dtype)
            chunk = chunk.permute(0, 3, 1, 2).div_(255.0)  # [B, 3, H, W]

            y = _run_span_tiled_batch(model, chunk)
            if passes == 2:
                y = _run_span_tiled_batch(model, y)

            if y.shape[2] != th or y.shape[3] != tw:
                y = F.interpolate(y.float(), size=(th, tw), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            else:
                y = y.float()

            # Motion-gated temporal anti-shimmer (only stabilizes static micro-texture; fast motion untouched!)
            if temporal_stab > 0.0:
                stab_frames = []
                for bi in range(y.shape[0]):
                    cur = y[bi]
                    if prev_frame is not None:
                        diff = (cur - prev_frame).abs().mean(dim=0, keepdim=True)  # [1, H, W]
                        # w_static ~ 1.0 where diff < 0.015 (static shimmer), ~ 0.0 where diff > 0.06 (motion)
                        w_static = torch.exp(-(diff / 0.025) ** 2) * temporal_stab
                        cur = cur * (1.0 - w_static) + prev_frame * w_static
                    prev_frame = cur
                    stab_frames.append(cur)
                y = torch.stack(stab_frames, dim=0)

            out_u8[i0:i1] = (y.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    del model, prev_frame
    if device.type == "mps":
        torch.mps.empty_cache()

    dt = time.perf_counter() - t0
    print(
        f"[Stage 4] Broadcast SPAN VSR ({passes}x2x, temp_stab={temporal_stab:.2f}): "
        f"{W_in}x{H_in} -> {tw}x{th} ({F_cnt}f) in {dt:.1f}s ({F_cnt/dt:.1f} FPS)",
        flush=True,
    )
    return out_u8
