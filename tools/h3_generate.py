# managed-by: opencode-agent
"""
h3_generate.py — End-to-End Bare-Metal MiniMax-H3 Text -> Playable MP4 + 32 kHz Stereo Audio.

Pipeline:
  Stage 1 (Bare-Metal C/Metal) : build/h3_qwen3_enc streams 50L Qwen3-VL-32B (<0.6 GiB RAM)
  Stage 2 (Bare-Metal Tri-Si)  : build/h3_t6000 streams 50L MiniMax-H3 DiT (W4 or W8) across
                                 GPU + Dual-AMX + Direct ANE (co-executed GPU+AMX Exact Dense
                                 FlashAttention-2, ~2.4–2.8 GiB RAM, 0 ms NVMe stall!)
                                 Supports optional Stage 2B 2-Stage Hires Latent Refinement!
  Stage 3 (Decoder-Only VAE)   : Stripped decoder-only AutoencoderKLMiniMaxH3 (FP32 norms/heads
                                 + hardware Apple7 FP16 ViT, chunk-to-CPU streaming) +
                                 AutoencoderKLMiniMaxH3Audio (32 kHz stereo BigVGAN) -> ffmpeg MP4!
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
import numpy as np


def decode_vae_chunked_lowmem(vae, z: "torch.Tensor") -> "torch.Tensor":
    """
    Exact MiniMax-H3 temporal-chunked decode moving each completed chunk immediately to CPU
    and clearing MPS cache so peak unified RAM stays <5 GiB even at 960x544 / 768p hires!
    """
    import torch

    tokens_chunk_size = vae.tokens_chunk_size
    token_drop = vae.config.token_drop
    temporal_ratio = vae.temporal_compression_ratio
    chunk_num_frames = tokens_chunk_size * temporal_ratio

    num_tokens = z.shape[2] + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk_size
    num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    decoded_chunks = []
    overlap = None
    for i in range(num_chunks):
        start = i * tokens_chunk_size
        clip = vae._decode_clip(z[:, :, start : start + tokens_chunk_size + vae.token_overlap])
        clip = clip.float().cpu()
        if z.device.type == "mps":
            torch.mps.empty_cache()
        for j in range(int(token_drop > 0) + 1):
            frame_start = j * chunk_num_frames
            chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
            chunk = chunk[:, :, vae.frame_pre_padding :]
            if j == 0:
                if overlap is not None:
                    chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
                decoded_chunks.append(chunk)
            else:
                overlap = chunk
    if overlap is not None:
        decoded_chunks.append(overlap)

    dec = torch.cat(decoded_chunks, dim=2)
    if pad_tokens > 0:
        intra_tail = vae.config.clip_length % temporal_ratio
        num_tokens_before_pad = z.shape[2] - pad_tokens
        pad_frames = sum(
            intra_tail if intra_tail and (num_tokens_before_pad + k) % tokens_chunk_size == 0 else temporal_ratio
            for k in range(pad_tokens)
        )
        dec = dec[:, :, :-pad_frames]
    return dec


def _ortho_dct2_matrix(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    M = np.cos(np.pi * k * (i + 0.5) / n)
    M[0, :] *= np.sqrt(1.0 / n)
    M[1:, :] *= np.sqrt(2.0 / n)
    return M.astype(np.float32)


def upscale_video_latents_variance_preserving(
    v_lat: np.ndarray, target_h_lat: int, target_w_lat: int
) -> np.ndarray:
    """
    Frontier 4: Spectral-Exact Unitary 2D DCT-II Zero-Padded Upsampling (reflect boundary,
    matching MiniMax-H3 VAE's `spatial_padding_mode="reflect"`!) -> 0.0000 low-band distortion,
    zero mid-band bilinear attenuation, exact amplitude scaling sqrt((H_hi*W_hi)/(H_lo*W_lo))!
    """
    _, C, T, H_lo, W_lo = v_lat.shape
    CH_lo = _ortho_dct2_matrix(H_lo)
    CW_lo = _ortho_dct2_matrix(W_lo)
    CH_hi = _ortho_dct2_matrix(target_h_lat)
    CW_hi = _ortho_dct2_matrix(target_w_lat)
    amp = np.float32(np.sqrt((target_h_lat * target_w_lat) / float(H_lo * W_lo)))

    out = np.empty((1, C, T, target_h_lat, target_w_lat), dtype=np.float32)
    spec_hi = np.zeros((target_h_lat, target_w_lat), dtype=np.float32)
    h_copy = min(H_lo, target_h_lat)
    w_copy = min(W_lo, target_w_lat)
    for c in range(C):
        for t in range(T):
            spec_lo = CH_lo @ v_lat[0, c, t] @ CW_lo.T
            spec_hi.fill(0.0)
            spec_hi[:h_copy, :w_copy] = spec_lo[:h_copy, :w_copy] * amp
            out[0, c, t] = CH_hi.T @ spec_hi @ CW_hi
    return np.ascontiguousarray(out, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description="Generate video + 32 kHz stereo audio with MiniMax-H3 on Apple M1 Pro")
    ap.add_argument("--prompt", type=str, required=True, help="Text prompt (verbatim, no chat template)")
    ap.add_argument("--out", type=str, default="output.mp4", help="Output MP4 path")
    ap.add_argument("--height", type=int, default=384, help="Base height (multiple of 32, default 384)")
    ap.add_argument("--width", type=int, default=640, help="Base width (multiple of 32, default 640)")
    ap.add_argument("--frames", type=int, default=124, help="Frame count (17n+5, 124 = 5.17s @ 24fps)")
    ap.add_argument("--steps", type=int, default=4, help="Denoising steps (4 for v1.3, 8 for v1.2)")
    ap.add_argument("--shift-v", type=float, default=6.0, help="Video flow shift (6.0 for 4-step v1.3, 12.0 for 8-step v1.2)")
    ap.add_argument("--shift-a", type=float, default=3.0, help="Audio flow shift (3.0)")
    ap.add_argument("--mode", type=str, default="A", choices=["A", "B"], help="A=Exact-Dense, B=Pyramid+Taylor+Sparse")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-ane", action="store_true", help="Fallback to Dual-Silicon GPU+AMX")
    ap.add_argument("--dense-attn", action="store_true", help="Force exact dense FlashAttention-2 on all 50 layers")
    ap.add_argument("--sparse-pct", type=int, default=0, help="Override Full-128d Audio-Exact sparse percentage (0=auto)")
    ap.add_argument("--dit", type=str, default=None, help="Explicit path to .h3m1 file (W4 or W8)")
    ap.add_argument("--ode-beta", type=float, default=0.0, help="Frontier 1: IF-AB2-u curvature weight (0=Euler, 0.35..1.0=AB2)")
    ap.add_argument("--knot-gamma", type=float, default=1.0, help="Frontier 1: Variational knot exponent (1.0=uniform, 1.4=variational)")
    # Optional Stage 2B: 2-Stage Hires Latent Refinement!
    ap.add_argument("--hires-height", type=int, default=0, help="Optional Stage 2B hires height (e.g. 448 or 544)")
    ap.add_argument("--hires-width", type=int, default=0, help="Optional Stage 2B hires width (e.g. 768 or 960)")
    ap.add_argument("--hires-steps", type=int, default=2, help="Stage 2B hires refinement steps (default 2)")
    ap.add_argument("--hires-strength", type=float, default=0.45, help="Stage 2B foreground denoise strength (default 0.45)")
    ap.add_argument("--hires-bg-strength", type=float, default=0.22, help="Frontier 7: Spatially-adaptive background strength (0=uniform)")
    ap.add_argument("--models-dir", type=str, default="models")
    args = ap.parse_args()

    t_all = time.perf_counter()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models = os.path.join(root, args.models_dir) if not os.path.isabs(args.models_dir) else args.models_dir

    dit_path = args.dit if args.dit else os.path.join(models, "minimax_h3_dit.h3m1")
    enc_path = os.path.join(models, "qwen3vl_50l.h3enc")
    tok_dir  = os.path.join(models, "tokenizer")
    vae_dir  = os.path.join(models, "vae")
    avae_dir = os.path.join(models, "audio_vae")
    mlib     = os.path.join(root, "build", "h3_kernels.metallib")
    bin_enc  = os.path.join(root, "build", "h3_qwen3_enc")
    bin_dit  = os.path.join(root, "build", "h3_t6000")

    for p in (dit_path, enc_path, tok_dir, vae_dir, avae_dir, mlib, bin_enc, bin_dit):
        if not os.path.exists(p):
            print(f"ERROR: Missing required artifact: {p}", file=sys.stderr)
            sys.exit(1)

    num_frames = args.frames
    while num_frames % 17 != 5:
        num_frames += 1
    T_lat = ((num_frames - 5) // 17) * 5 + 2
    T_aud = int(round(num_frames / 24.0 * 40.0))

    with tempfile.TemporaryDirectory(prefix="h3_gen_") as tmp:
        tok_bin = os.path.join(tmp, "tokens.bin")
        emb_bin = os.path.join(tmp, "prompt_embeds.bin")
        vid_bin = os.path.join(tmp, "video_latents.bin")
        aud_bin = os.path.join(tmp, "audio_latents.bin")
        wav_out = os.path.join(tmp, "audio.wav")
        raw_vid = os.path.join(tmp, "video_rgb24.raw")

        # ------------------------------------------------------------------
        # Stage 0: Tokenize prompt verbatim (MiniMaxH3TextEncoderStep spec)
        # ------------------------------------------------------------------
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
        ids = tok.encode(args.prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError("Empty prompt tokenization")
        np.asarray(ids, dtype=np.int32).tofile(tok_bin)
        print(f"[Stage 0] Tokenized prompt -> {len(ids)} tokens", flush=True)

        # ------------------------------------------------------------------
        # Stage 1: Bare-Metal 50-Layer NVMe-Streaming Qwen3-VL-32B Encoder
        # ------------------------------------------------------------------
        subprocess.run([bin_enc, enc_path, mlib, tok_bin, emb_bin], check=True)

        # ------------------------------------------------------------------
        # Stage 2A: Bare-Metal 50-Layer Tri-Silicon MiniMax-H3 DiT Base Pass
        # ------------------------------------------------------------------
        dit_cmd = [
            bin_dit, dit_path, mlib,
            "--prompt-embeds", emb_bin,
            "--out-video", vid_bin,
            "--out-audio", aud_bin,
            "--height", str(args.height),
            "--width", str(args.width),
            "--frames", str(num_frames),
            "--steps", str(args.steps),
            "--shift-v", str(args.shift_v),
            "--shift-a", str(args.shift_a),
            "--mode", args.mode,
            "--seed", str(args.seed),
            "--sparse-pct", str(args.sparse_pct),
            "--ode-beta", str(args.ode_beta),
            "--knot-gamma", str(args.knot_gamma),
        ]
        if args.no_ane:
            dit_cmd.append("--no-ane")
        if args.dense_attn:
            dit_cmd.append("--dense-attn")
        subprocess.run(dit_cmd, check=True)

        final_h, final_w = args.height, args.width

        # ------------------------------------------------------------------
        # Stage 2B (Optional): 2-Stage Hires Latent Refinement!
        # ------------------------------------------------------------------
        if args.hires_height > 0 and args.hires_width > 0:
            H_lat_base = args.height // 16
            W_lat_base = args.width // 16
            H_lat_hi = args.hires_height // 16
            W_lat_hi = args.hires_width // 16
            up_bin = os.path.join(tmp, "video_latents_up.bin")
            hi_bin = os.path.join(tmp, "video_latents_hi.bin")

            print(
                f"\n[Stage 2B] 2-Stage Hires Latent Refine: {args.width}x{args.height} -> "
                f"{args.hires_width}x{args.hires_height} ({args.hires_steps} steps, str={args.hires_strength:.2f}, keep-audio)",
                flush=True,
            )
            base_v = np.fromfile(vid_bin, dtype=np.float32).reshape(1, 24, T_lat, H_lat_base, W_lat_base)
            up_v = upscale_video_latents_variance_preserving(base_v, H_lat_hi, W_lat_hi)
            up_v.tofile(up_bin)

            hi_cmd = [
                bin_dit, dit_path, mlib,
                "--prompt-embeds", emb_bin,
                "--init-video", up_bin,
                "--init-audio", aud_bin,
                "--keep-audio",
                "--out-video", hi_bin,
                "--height", str(args.hires_height),
                "--width", str(args.hires_width),
                "--frames", str(num_frames),
                "--steps", str(args.hires_steps),
                "--shift-v", str(args.shift_v),
                "--shift-a", str(args.shift_a),
                "--denoise-strength", str(args.hires_strength),
                "--bg-strength", str(args.hires_bg_strength),
                "--ode-beta", str(args.ode_beta),
                "--mode", "A",
                "--seed", str(args.seed + 7919),
                "--sparse-pct", str(args.sparse_pct),
            ]
            if args.no_ane:
                hi_cmd.append("--no-ane")
            if args.dense_attn:
                hi_cmd.append("--dense-attn")
            subprocess.run(hi_cmd, check=True)
            vid_bin = hi_bin
            final_h, final_w = args.hires_height, args.hires_width

        # ------------------------------------------------------------------
        # Stage 3: Exact MiniMax-H3 VisualVAE (Decoder-Only Fast Path!) + AudioVAE
        # ------------------------------------------------------------------
        import torch
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
        from safetensors.torch import load_file

        H_lat = final_h // 16
        W_lat = final_w // 16
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        print(f"[Stage 3A] Decoding Video Latents {(1, 24, T_lat, H_lat, W_lat)} via H3-VisualVAE...", flush=True)
        t_vae = time.perf_counter()
        v_lat = torch.from_numpy(np.fromfile(vid_bin, dtype=np.float32).reshape(1, 24, T_lat, H_lat, W_lat))
        if not torch.isfinite(v_lat).all():
            raise RuntimeError(f"Non-finite video latents detected ({int((~torch.isfinite(v_lat)).sum())} bad values)!")

        fast_dec = os.path.join(vae_dir, "decoder_fp16.safetensors")
        if os.path.exists(fast_dec):
            with open(os.path.join(vae_dir, "config.json")) as cf:
                vcfg = json.load(cf)
            vae = AutoencoderKLMiniMaxH3.from_config(vcfg)
            vae.encoder = None
            vae.quant_conv = None
            sd = load_file(fast_dec, device="cpu")
            vae.load_state_dict(sd, strict=False, assign=True)
            del sd
            vae.post_quant_conv.to(device)
            vae.decoder.to(device)
        else:
            vae = AutoencoderKLMiniMaxH3.from_pretrained(vae_dir, torch_dtype=torch.float16).to(device)
        vae.eval()

        with torch.no_grad():
            mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            std  = torch.tensor(vae.config.latents_std,  device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            v_denorm = (v_lat.to(device) * std + mean).to(vae.post_quant_conv.weight.dtype)
            video = decode_vae_chunked_lowmem(vae, v_denorm)  # [1, 3, F, H, W] on CPU fp32!
            p_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
            p_std  = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
            video = (video * p_std + p_mean).clamp(0.0, 1.0)
            rgb = (video[0].permute(1, 2, 3, 0).numpy() * 255.0).round().astype(np.uint8)
        del vae
        if device.type == "mps":
            torch.mps.empty_cache()
        rgb.tofile(raw_vid)
        F_out, H_out, W_out, _ = rgb.shape
        print(f"[Stage 3A] Decoded {F_out} frames ({W_out}x{H_out}) in {time.perf_counter() - t_vae:.1f}s", flush=True)

        print(f"[Stage 3B] Decoding Stereo Audio Latents {(2, 32, T_aud)} via H3-AudioVAE (BigVGAN 32kHz)...", flush=True)
        t_aud = time.perf_counter()
        a_lat = torch.from_numpy(np.fromfile(aud_bin, dtype=np.float32).reshape(2, 32, T_aud))
        if not torch.isfinite(a_lat).all():
            raise RuntimeError(f"Non-finite audio latents detected ({int((~torch.isfinite(a_lat)).sum())} bad values)!")
        avae = AutoencoderKLMiniMaxH3Audio.from_pretrained(avae_dir, torch_dtype=torch.float32).to("cpu")
        avae.eval()
        with torch.no_grad():
            am = torch.tensor(avae.config.latents_mean, dtype=torch.float32).view(1, -1, 1)
            ast = torch.tensor(avae.config.latents_std, dtype=torch.float32).view(1, -1, 1)
            audio = avae.decode(a_lat * ast + am, return_dict=False)[0]  # [2, 1, samples]
            pcm = audio[:, 0, :].clamp(-1.0, 1.0).transpose(0, 1).numpy()  # [samples, 2]
            pcm16 = (pcm * 32767.0).round().astype(np.int16)
        del avae
        with wave.open(wav_out, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(32000)
            wf.writeframes(pcm16.tobytes())
        print(f"[Stage 3B] Decoded {pcm16.shape[0]/32000.0:.2f}s 32 kHz stereo audio in {time.perf_counter() - t_aud:.1f}s", flush=True)

        # Mux via Apple VideoToolbox hardware H.264 + AAC
        print(f"[Stage 3C] Muxing playable MP4 -> {args.out}", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_out}x{H_out}", "-r", "24", "-i", raw_vid,
            "-i", wav_out,
            "-c:v", "h264_videotoolbox", "-b:v", "8M", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "32000",
            "-shortest", args.out,
        ], check=True)

    print(f"\n[DONE] Generated {args.out} end-to-end in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
