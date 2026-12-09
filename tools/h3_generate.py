# managed-by: opencode-agent
"""
h3_generate.py — End-to-End Bare-Metal MiniMax-H3 Text -> Playable MP4 + 32 kHz Stereo Audio.

Pipeline:
  Stage 1 (Bare-Metal C/Metal) : build/h3_qwen3_enc streams 50L Qwen3-VL-32B (<1.2 GiB RAM)
  Stage 2 (Bare-Metal Tri-Si)  : build/h3_t6000 streams 50L MiniMax-H3 DiT across
                                 GPU + Dual-AMX + Direct ANE (~2.4 GiB RAM, 0 ms NVMe stall!)
  Stage 3 (Official H3 VAEs)   : AutoencoderKLMiniMaxH3 (causal 17f ViT) +
                                 AutoencoderKLMiniMaxH3Audio (32 kHz stereo BigVGAN) -> ffmpeg MP4!
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import wave
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Generate video + 32 kHz stereo audio with MiniMax-H3 on Apple M1 Pro")
    ap.add_argument("--prompt", type=str, required=True, help="Text prompt (verbatim, no chat template)")
    ap.add_argument("--out", type=str, default="output.mp4", help="Output MP4 path")
    ap.add_argument("--height", type=int, default=384, help="Height (multiple of 32, default 384)")
    ap.add_argument("--width", type=int, default=640, help="Width (multiple of 32, default 640)")
    ap.add_argument("--frames", type=int, default=124, help="Frame count (17n+5, 124 = 5.17s @ 24fps)")
    ap.add_argument("--steps", type=int, default=4, help="Denoising steps (4 or 6 for LightX2V Turbo)")
    ap.add_argument("--shift-v", type=float, default=6.0, help="Video flow shift (6.0 for v1.3 768p Turbo, 12.0 base)")
    ap.add_argument("--shift-a", type=float, default=3.0, help="Audio flow shift (3.0)")
    ap.add_argument("--mode", type=str, default="A", choices=["A", "B"], help="A=Exact-Grid, B=Pyramid+Taylor")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-ane", action="store_true", help="Fallback to Dual-Silicon GPU+AMX")
    ap.add_argument("--dense-attn", action="store_true", help="Force exact dense FlashAttention-2 on all 50 layers")
    ap.add_argument("--sparse-pct", type=int, default=0, help="Override Full-128d Audio-Exact sparse percentage (0=auto: dense in Mode A, 50%% in Mode B)")
    ap.add_argument("--models-dir", type=str, default="models")
    args = ap.parse_args()

    t_all = time.perf_counter()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models = os.path.join(root, args.models_dir) if not os.path.isabs(args.models_dir) else args.models_dir

    dit_path = os.path.join(models, "minimax_h3_dit.h3m1")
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
        # Stage 2: Bare-Metal 50-Layer Tri-Silicon MiniMax-H3 DiT Denoiser
        # ------------------------------------------------------------------
        dit_cmd = [
            bin_dit, dit_path, mlib,
            "--prompt-embeds", emb_bin,
            "--out-video", vid_bin,
            "--out-audio", aud_bin,
            "--height", str(args.height),
            "--width", str(args.width),
            "--frames", str(args.frames),
            "--steps", str(args.steps),
            "--shift-v", str(args.shift_v),
            "--shift-a", str(args.shift_a),
            "--mode", args.mode,
            "--seed", str(args.seed),
            "--sparse-pct", str(args.sparse_pct),
        ]
        if args.no_ane:
            dit_cmd.append("--no-ane")
        if args.dense_attn:
            dit_cmd.append("--dense-attn")
        subprocess.run(dit_cmd, check=True)

        # ------------------------------------------------------------------
        # Stage 3: Exact MiniMax-H3 VisualVAE + AudioVAE Decode & MP4 Mux
        # ------------------------------------------------------------------
        import torch
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        num_frames = args.frames
        while num_frames % 17 != 5:
            num_frames += 1
        T_lat = ((num_frames - 5) // 17) * 5 + 2
        H_lat = args.height // 16
        W_lat = args.width // 16
        T_aud = int(round(num_frames / 24.0 * 40.0))

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        print(f"[Stage 3A] Decoding Video Latents {(1, 24, T_lat, H_lat, W_lat)} via H3-VisualVAE...", flush=True)
        t_vae = time.perf_counter()
        v_lat = torch.from_numpy(np.fromfile(vid_bin, dtype=np.float32).reshape(1, 24, T_lat, H_lat, W_lat))
        vae = AutoencoderKLMiniMaxH3.from_pretrained(vae_dir, torch_dtype=torch.float16).to(device)
        vae.eval()
        with torch.no_grad():
            mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            std  = torch.tensor(vae.config.latents_std,  device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            v_denorm = (v_lat.to(device) * std + mean).to(torch.float16)
            video = vae.decode(v_denorm, return_dict=False)[0].float()  # [1, 3, F, H, W]
            p_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1, 1)
            p_std  = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1, 1)
            video = (video * p_std + p_mean).clamp(0.0, 1.0)
            rgb = (video[0].permute(1, 2, 3, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        del vae
        if device.type == "mps":
            torch.mps.empty_cache()
        rgb.tofile(raw_vid)
        F_out, H_out, W_out, _ = rgb.shape
        print(f"[Stage 3A] Decoded {F_out} frames ({W_out}x{H_out}) in {time.perf_counter() - t_vae:.1f}s", flush=True)

        print(f"[Stage 3B] Decoding Stereo Audio Latents {(2, 32, T_aud)} via H3-AudioVAE (BigVGAN 32kHz)...", flush=True)
        t_aud = time.perf_counter()
        a_lat = torch.from_numpy(np.fromfile(aud_bin, dtype=np.float32).reshape(2, 32, T_aud))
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

        # Mux via Apple VideoToolbox hardware H.265/H.264 + AAC
        print(f"[Stage 3C] Muxing playable MP4 -> {args.out}", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_out}x{H_out}", "-r", "24", "-i", raw_vid,
            "-i", wav_out,
            "-c:v", "h264_videotoolbox", "-b:v", "6M", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "32000",
            "-shortest", args.out,
        ], check=True)

    print(f"\n[DONE] Generated {args.out} end-to-end in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
