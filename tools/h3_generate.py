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
    ap.add_argument("--sparse-pct", type=int, default=0, help="Override Tri-Silicon SVG-EAR sparse percentage (0=auto)")
    ap.add_argument("--coarse-steps", type=int, default=-1, help="2x2 spectral coarse steps before handoff (-1=auto: 0 in A, 1 in B)")
    ap.add_argument("--coarse-taper", type=float, default=1.0, help="Raised-cosine spectral handoff taper 0..1 (default 1.0)")
    ap.add_argument("--reuse-end", type=int, default=-1, help="Middle-layer reuse end block 8..N (-1=auto: 0 in A, 31 in B; 0/31/43)")
    ap.add_argument("--active-pct", type=int, default=0, help="Active-Set Token Flow: top-p%% drifting video tokens kept exact on reused layers (default 0)")
    ap.add_argument("--taylor-damping", type=float, default=0.0, help="Canonical-u 1st-order Taylor damping on reused residuals (default 0.0)")
    ap.add_argument("--dit", type=str, default=None, help="Explicit path to .h3m1 file (W4 or W8)")
    ap.add_argument("--holobit", type=str, default=None, help="Explicit path to .h3bt HOLO-BIT / Balanced-Ternary side-car (auto-detects <dit>.h3bt)")
    ap.add_argument("--no-holobit", action="store_true", help="Disable HOLO-BIT even if <dit>.h3bt exists alongside <dit>.h3m1")
    ap.add_argument("--merge-pct", type=int, default=0, help="Differential 3D-Morton V-Cycle Multigrid token compression pct (0=off, 1..75)")
    ap.add_argument("--ode-beta", type=float, default=0.0, help="Frontier 1: IF-AB2-u curvature weight (0=Euler, 0.35..1.0=AB2)")
    ap.add_argument("--knot-gamma", type=float, default=1.0, help="Frontier 1: Variational knot exponent (1.0=uniform, 1.4=variational)")
    ap.add_argument("--prompt-gain", type=float, default=0.25, help="Annealed prompt-key logit boost on video queries in Steps 1-3 (0=off, default 0.25)")
    ap.add_argument("--noise-corr", type=float, default=0.18, help="Variance-preserving AR(1) temporal noise correlation (0=i.i.d., default 0.18)")
    ap.add_argument("--riflex", action="store_true", default=True, help="Enable RIFLEx temporal RoPE scaling on >5.2s (>124f) clips (default on)")
    ap.add_argument("--no-riflex", dest="riflex", action="store_false", help="Disable RIFLEx temporal RoPE scaling")
    ap.add_argument("--ear", action="store_true", default=True, help="Use SVG-EAR error-aware routing + linear centroid compensation when sparse (default on)")
    ap.add_argument("--no-ear", dest="ear", action="store_false", help="Use legacy score-based hard-drop sparse routing")
    # Optional Stage 2B: 2-Stage Hires Latent Refinement (works for BOTH text-only & keyframe-anchored!)
    ap.add_argument("--hires-height", type=int, default=0, help="Optional Stage 2B hires height (e.g. 960 vertical or 576 landscape)")
    ap.add_argument("--hires-width", type=int, default=0, help="Optional Stage 2B hires width (e.g. 576 vertical or 960 landscape)")
    ap.add_argument("--hires-steps", type=int, default=2, help="Stage 2B hires refinement steps (default 2)")
    ap.add_argument("--hires-strength", type=float, default=0.40, help="Stage 2B foreground noise level sigma_0 (default 0.40)")
    ap.add_argument("--hires-bg-strength", type=float, default=0.18, help="Frontier 7: Spatially-adaptive background noise sigma_0 (0=uniform)")
    ap.add_argument("--hires-sparse-pct", type=int, default=-1, help="Stage 2B middle-layer sparse pct (-1=auto 40%% on S>=14k, 0=exact dense)")
    # Optional first / last frame conditioning (MiniMax-H3 fl2va). Mode A only. See tools/h3_keyframes.py.
    ap.add_argument("--first-frame", type=str, default=None, help="Image the video starts from (stretched onto the canvas)")
    ap.add_argument("--last-frame", type=str, default=None, help="Image the video ends on (cover-cropped when --first-frame is also given)")
    ap.add_argument("--keyframe-t", type=float, default=0.999, help="Level the keyframe rows are held at (released model: 0.999)")
    ap.add_argument("--no-vision", action="store_true", help="Skip Qwen3-VL vision tower even when keyframes are provided")
    # Optional reference pictures (MiniMax-H3 ref2va): character cards and places. Mode A only. See tools/h3_refs.py.
    ap.add_argument("--card", action="append", default=[], metavar="FOLDER", help="Character card made by tools/h3_refs.py (repeat for more characters)")
    ap.add_argument("--place", action="append", default=[], metavar="IMAGE", help="Picture of the place, with nobody recognizable in it")
    ap.add_argument("--card-pictures", type=int, default=2, help="Pictures to use from each card (default 2)")
    ap.add_argument("--ref-detail", type=float, default=1.0, help="Reference size, as a multiple of the canvas area (default 1.0; 2.0 costs twice the rows)")
    ap.add_argument("--graft", type=str, default=None, help="Add the Ref2VA tables from tools/h3_ref_graft.py (a file, or auto for <dit>.ref.h3rg). Off by default: faces held as well without them")
    ap.add_argument("--graft-blocks", type=str, default="25-49", help="Blocks that use them (default 25-49)")
    ap.add_argument("--graft-scope", type=str, default="all", choices=["all", "refs"], help="Every row, or only the conditioning rows")
    ap.add_argument("--no-graft", action="store_true", help="No Ref2VA tables (this is the default)")
    ap.add_argument("--fast", action="store_true", help="First 5 of 8 steps on a two-thirds picture grid. Only 704x384 without a first or last frame; "
                                                        "anything else is rendered at full size")
    # Stage 4: Broadcast Super-Resolution + Mastering
    ap.add_argument("--upscale", type=str, default="none", choices=["none", "2x", "1080p", "4k"],
                    help="Stage 4 Broadcast SPAN VSR upscaling (none, 2x, 1080p, 4k)")
    ap.add_argument("--vsr-temporal", type=float, default=0.15, help="Stage 4 motion-gated temporal anti-shimmer weight (0=off, default 0.15)")
    ap.add_argument("--master", type=str, default="mp4", choices=["mp4", "hevc10", "prores"],
                    help="Delivery master: mp4 (16M H.264), hevc10 (10-bit HEVC Main10), prores (10-bit 4:2:2 ProRes 422 HQ .mov)")
    ap.add_argument("--models-dir", type=str, default="models")
    ap.add_argument("--pytorch-vae", action="store_true", help="Force legacy PyTorch MPS VisualVAE instead of bare-metal Tri-Silicon h3_vae_dec")
    ap.add_argument("--debug", action="store_true", help="Print per-block max / non-finite counts from the DiT runner")
    args = ap.parse_args()

    t_all = time.perf_counter()
    fast_args = []
    if args.fast:
        small_map = os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_map_480x256.bin")
        why = ("only 704x384 has a size map" if (args.width, args.height) != (704, 384) else
               "a first or last frame needs the full grid" if args.first_frame or args.last_frame else
               "it is made for 8 steps in mode A" if args.steps != 8 or args.mode != "A" or args.coarse_steps > 0 or args.reuse_end > 0 else
               f"{small_map} is missing" if not os.path.exists(small_map) else "")
        if why:
            print(f"[fast] rendering at full size: {why}", flush=True)
        else:
            fast_args = ["--small-steps", "5", "--small-scale", "0.667", "--small-map", small_map]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models = os.path.join(root, args.models_dir) if not os.path.isabs(args.models_dir) else args.models_dir

    dit_path    = args.dit if args.dit else os.path.join(models, "minimax_h3_dit.h3m1")
    enc_path    = os.path.join(models, "qwen3vl_50l.h3enc")
    tok_dir     = os.path.join(models, "tokenizer")
    vis_dir     = os.path.join(models, "qwen3vl_vision")
    vae_dir     = os.path.join(models, "vae")
    avae_dir    = os.path.join(models, "audio_vae")
    span_path   = os.path.join(models, "upscaler", "2xNomosUni_span_multijpg.safetensors")
    mlib        = os.path.join(root, "build", "h3_kernels.metallib")
    bin_enc     = os.path.join(root, "build", "h3_qwen3_enc")
    bin_dit     = os.path.join(root, "build", "h3_t6000")
    bin_vae     = os.path.join(root, "build", "h3_vae_dec")
    bin_up      = os.path.join(root, "build", "h3_upscale")

    for p in (dit_path, enc_path, tok_dir, vae_dir, avae_dir, mlib, bin_enc, bin_dit):
        if not os.path.exists(p):
            print(f"ERROR: Missing required artifact: {p}", file=sys.stderr)
            sys.exit(1)

    # Character cards and places: check everything they need before any work starts
    ref_paths, graft_args = [], []
    if args.card or args.place:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import h3_refs
        eff_coarse = args.coarse_steps if args.coarse_steps >= 0 else (1 if args.mode == "B" else 0)
        if eff_coarse > 0:
            print("ERROR: --card / --place cannot use coarse pyramid steps (use --mode A or --coarse-steps 0)", file=sys.stderr)
            sys.exit(1)
        if args.no_vision or not os.path.exists(os.path.join(vis_dir, "vision_fp16.safetensors")):
            print("ERROR: --card / --place need the vision tower (models/qwen3vl_vision): the prompt names the pictures", file=sys.stderr)
            sys.exit(1)
        cards = [h3_refs.load_card(c, args.card_pictures) for c in args.card]
        ref_paths = [str(p) for c in cards for p in c["images"]] + list(args.place)
        if len(ref_paths) > h3_refs.MAX_REFS:
            print(f"ERROR: {len(ref_paths)} reference pictures; the model takes at most {h3_refs.MAX_REFS}. Use --card-pictures 1", file=sys.stderr)
            sys.exit(1)
        if args.graft and not args.no_graft:
            graft = os.path.splitext(dit_path)[0] + ".ref.h3rg" if args.graft == "auto" else args.graft
            if not os.path.exists(graft):
                print(f"ERROR: {graft} is missing. Make it once with: uv run --with numpy tools/h3_ref_graft.py --dit {dit_path}", file=sys.stderr)
                sys.exit(1)
            graft_args = ["--graft", graft, "--graft-blocks", args.graft_blocks, "--graft-scope", args.graft_scope]
        if "<Subject 1>" not in args.prompt:   # a plain prompt: put it into MiniMax's reference layout
            anchors = [a for a, f in (("first", args.first_frame), ("last", args.last_frame)) if f]
            args.prompt = h3_refs.compose(
                [{"id": c["id"], "name": c["name"] or c["id"].title(), "look": c["look"], "n": len(c["images"])} for c in cards],
                [""] * len(args.place), anchors, "", "", args.prompt, "")

    num_frames = args.frames
    while num_frames % 17 != 5:
        num_frames += 1
    T_lat = ((num_frames - 5) // 17) * 5 + 2
    T_aud = int(round(num_frames / 24.0 * 40.0))

    with tempfile.TemporaryDirectory(prefix="h3_gen_") as tmp:
        tok_bin   = os.path.join(tmp, "tokens.bin")
        tags_bin  = os.path.join(tmp, "text_tags.bin")
        vpack_bin = os.path.join(tmp, "vision_pack.bin")
        emb_bin   = os.path.join(tmp, "prompt_embeds.bin")
        vid_bin   = os.path.join(tmp, "video_latents.bin")
        aud_bin   = os.path.join(tmp, "audio_latents.bin")
        wav_out   = os.path.join(tmp, "audio.wav")
        raw_vid   = os.path.join(tmp, "video_rgb24.raw")

        # ------------------------------------------------------------------
        # Stage K (optional): encode first / last keyframes with the VAE encoder (fl2va conditioning latents)
        # ------------------------------------------------------------------
        kf_args = []
        kf_images = []
        kf_anchors = []
        if args.first_frame or args.last_frame:
            eff_coarse = args.coarse_steps if args.coarse_steps >= 0 else (1 if args.mode == "B" else 0)
            if eff_coarse > 0:
                print("ERROR: --first-frame / --last-frame cannot use coarse pyramid steps (use --mode A or --coarse-steps 0)", file=sys.stderr)
                sys.exit(1)
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from h3_keyframes import prepare_keyframe_latents
            t_kf = time.perf_counter()
            kf_lat, kf_anchors, kf_images = prepare_keyframe_latents(
                vae_dir, args.first_frame, args.last_frame, args.width, args.height
            )
            kf_bad = int((~np.isfinite(kf_lat)).sum())
            print(f"[Stage K] keyframe latents: min={np.nanmin(kf_lat):.3f} max={np.nanmax(kf_lat):.3f} "
                  f"mean={np.nanmean(kf_lat):.3f} std={np.nanstd(kf_lat):.3f} non-finite={kf_bad}", flush=True)
            if kf_bad or float(np.nanmax(np.abs(kf_lat))) > 50.0:
                print("ERROR: keyframe latents are non-finite or out of range; the VAE encode is broken, not the DiT",
                      file=sys.stderr)
                sys.exit(1)
            kf_bin = os.path.join(tmp, "keyframes.bin")
            kf_lat.tofile(kf_bin)
            kf_args = ["--keyframes", kf_bin, "--keyframe-anchors", ",".join(kf_anchors), "--keyframe-t", str(args.keyframe_t)]
            print(f"[Stage K] Encoded {len(kf_anchors)} keyframe(s) ({', '.join(kf_anchors)}) -> latents {kf_lat.shape} "
                  f"in {time.perf_counter() - t_kf:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # Stage R (optional): reference pictures, encoded once per picture and size, then read from models/_ref_cache
        # ------------------------------------------------------------------
        ref_args = []
        ref_images = []
        if ref_paths:
            t_ref = time.perf_counter()
            ref_images, ref_lat, fresh = h3_refs.prepare(
                vae_dir, ref_paths, args.width, args.height, args.ref_detail, os.path.join(models, "_ref_cache"))
            refs_bin = os.path.join(tmp, "refs.bin")
            h3_refs.write_refs(refs_bin, ref_lat)
            ref_args = ["--refs", refs_bin, "--keyframe-t", str(args.keyframe_t)] + graft_args
            print(f"[Stage R] {len(ref_images)} reference picture(s): {', '.join(f'{i.size[0]}x{i.size[1]}' for i in ref_images)} "
                  f"({fresh} encoded, {len(ref_images) - fresh} from cache) in {time.perf_counter() - t_ref:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # Stage 0 / 0.5: Tokenize prompt (+ Qwen3-VL Vision Tower when keyframes & vision weights exist!)
        # ------------------------------------------------------------------
        enc_extra = []
        text_tag_args = []
        vis_weights = os.path.join(vis_dir, "vision_fp16.safetensors")
        if (kf_images or ref_images) and not args.no_vision and os.path.exists(vis_weights):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from h3_vision import encode_fl2va_vision_pack
            encode_fl2va_vision_pack(vis_dir, tok_dir, args.prompt, kf_images + ref_images, tok_bin, tags_bin, vpack_bin)
            enc_extra = ["--vision-pack", vpack_bin]
            text_tag_args = ["--text-tags", tags_bin]
        else:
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
        subprocess.run([bin_enc, enc_path, mlib, tok_bin, emb_bin] + enc_extra, check=True)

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
            "--coarse-steps", str(args.coarse_steps),
            "--coarse-taper", str(args.coarse_taper),
            "--reuse-end", str(args.reuse_end),
            "--active-pct", str(args.active_pct),
            "--taylor-damping", str(args.taylor_damping),
            "--ode-beta", str(args.ode_beta),
            "--knot-gamma", str(args.knot_gamma),
            "--prompt-gain", str(args.prompt_gain),
            "--noise-corr", str(args.noise_corr),
        ]
        if args.riflex:
            dit_cmd.append("--riflex")
        if not args.ear:
            dit_cmd.append("--no-ear")
        dit_cmd += kf_args + ref_args + text_tag_args + fast_args
        if args.debug:
            dit_cmd.append("--debug")
        if args.no_ane:
            dit_cmd.append("--no-ane")
        if args.holobit:
            dit_cmd += ["--holobit", args.holobit]
        if args.no_holobit:
            dit_cmd.append("--no-holobit")
        if args.merge_pct > 0:
            dit_cmd += ["--merge-pct", str(args.merge_pct)]
        if args.dense_attn:
            dit_cmd.append("--dense-attn")
        subprocess.run(dit_cmd, check=True)

        final_h, final_w = args.height, args.width

        # ------------------------------------------------------------------
        # Stage 2B (Optional): 2-Stage Keyframe-Anchored DCT-II Adaptive Hires!
        # ------------------------------------------------------------------
        if args.hires_height > 0 and args.hires_width > 0:
            H_lat_base = args.height // 16
            W_lat_base = args.width // 16
            H_lat_hi = args.hires_height // 16
            W_lat_hi = args.hires_width // 16
            up_bin = os.path.join(tmp, "video_latents_up.bin")
            hi_bin = os.path.join(tmp, "video_latents_hi.bin")

            hi_kf_args = []
            if args.first_frame or args.last_frame:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from h3_keyframes import prepare_keyframe_latents
                t_kfh = time.perf_counter()
                kf_lat_hi, kf_anc_hi, _ = prepare_keyframe_latents(
                    vae_dir, args.first_frame, args.last_frame, args.hires_width, args.hires_height
                )
                kf_hi_bin = os.path.join(tmp, "keyframes_hi.bin")
                kf_lat_hi.tofile(kf_hi_bin)
                hi_kf_args = ["--keyframes", kf_hi_bin, "--keyframe-anchors", ",".join(kf_anc_hi), "--keyframe-t", str(args.keyframe_t)]
                print(f"[Stage 2B-K] Re-encoded {len(kf_anc_hi)} high-res keyframe(s) @ {args.hires_width}x{args.hires_height} in {time.perf_counter()-t_kfh:.1f}s", flush=True)

            hi_vid_tokens = T_lat * (H_lat_hi // 2) * (W_lat_hi // 2)
            hi_sparse = args.hires_sparse_pct
            if hi_sparse < 0:
                # Auto: 45% Full-128d Audio+Keyframe-Exact co-exec sparse on hires grids (edge/audio/text/kf stay 100% dense!)
                hi_sparse = 45 if (hi_vid_tokens >= 6000 and not args.dense_attn) else 0

            print(
                f"\n[Stage 2B] 2-Stage Hires Latent Refine: {args.width}x{args.height} -> "
                f"{args.hires_width}x{args.hires_height} ({args.hires_steps} steps, str={args.hires_strength:.2f}, "
                f"bg={args.hires_bg_strength:.2f}, sparse={hi_sparse}%, kf={len(hi_kf_args)>0}, keep-audio)",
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
                "--sparse-pct", str(hi_sparse),
            ]
            hi_cmd += hi_kf_args + ref_args + text_tag_args
            if args.debug:
                hi_cmd.append("--debug")
            if args.no_ane:
                hi_cmd.append("--no-ane")
            if args.holobit:
                hi_cmd += ["--holobit", args.holobit]
            if args.no_holobit:
                hi_cmd.append("--no-holobit")
            if args.dense_attn:
                hi_cmd.append("--dense-attn")
            subprocess.run(hi_cmd, check=True)
            vid_bin = hi_bin
            final_h, final_w = args.hires_height, args.hires_width

        # ------------------------------------------------------------------
        # Stage 3: Bare-Metal Tri-Silicon VisualVAE (h3_vae_dec) + Overlapped CPU AudioVAE!
        # ------------------------------------------------------------------
        import threading

        H_lat = final_h // 16
        W_lat = final_w // 16
        fast_dec = os.path.join(vae_dir, "decoder_fp16.safetensors")
        use_baremetal_vae = (not args.pytorch_vae) and os.path.exists(bin_vae) and os.path.exists(fast_dec)

        # Launch Stage 3B (BigVGAN 32 kHz Stereo AudioVAE) concurrently on background threads!
        # Uses 2 CPU threads so it runs on idle E-cores without starving h3_vae_dec's 8 P-core AMX pool!
        audio_err: list[BaseException] = []
        audio_info: list[str] = []

        def _decode_audio_bg():
            try:
                import torch
                from diffusers import AutoencoderKLMiniMaxH3Audio

                t_aud = time.perf_counter()
                torch.set_num_threads(2)
                # torch 2.16.0's oneDNN kernel generator fails on this decoder on Apple silicon
                # ("bad err=15 in Xbyak::Error" = illegal immediate). Turn oneDNN off before the first
                # attempt, so the decode succeeds while Stage 3A is still running instead of failing and
                # being retried after it (+8 s per render). The retry further down stays as a backstop.
                torch.backends.mkldnn.enabled = False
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
                audio_info.append(
                    f"[Stage 3B] Decoded {pcm16.shape[0]/32000.0:.2f}s 32 kHz stereo audio in "
                    f"{time.perf_counter() - t_aud:.1f}s (overlapped w/ Stage 3A!)"
                )
            except BaseException as exc:
                audio_err.append(exc)

        aud_thread = threading.Thread(target=_decode_audio_bg, daemon=True)
        aud_thread.start()

        t_vae = time.perf_counter()
        if use_baremetal_vae:
            print(f"[Stage 3A] Decoding Video Latents {(1, 24, T_lat, H_lat, W_lat)} via Bare-Metal Tri-Silicon h3_vae_dec...", flush=True)
            vae_cmd = [
                bin_vae, vae_dir, mlib,
                "--latents", vid_bin,
                "--t-lat", str(T_lat),
                "--h-lat", str(H_lat),
                "--w-lat", str(W_lat),
                "--out-rgb", raw_vid,
            ]
            if args.no_ane:
                vae_cmd.append("--no-ane")
            subprocess.run(vae_cmd, check=True)
            H_out, W_out = final_h, final_w
            F_out = os.path.getsize(raw_vid) // (H_out * W_out * 3)
            print(f"[Stage 3A] Decoded {F_out} frames ({W_out}x{H_out}) in {time.perf_counter() - t_vae:.1f}s", flush=True)

            if args.upscale != "none":
                if os.path.exists(bin_up) and os.path.exists(span_path):
                    up_raw = os.path.join(tmp, "video_up_rgb24.raw")
                    subprocess.run([
                        bin_up, span_path, mlib,
                        "--in-rgb", raw_vid, "--out-rgb", up_raw,
                        "--width", str(W_out), "--height", str(H_out), "--frames", str(F_out),
                        "--mode", args.upscale, "--temporal", str(args.vsr_temporal),
                    ], check=True)
                    os.replace(up_raw, raw_vid)
                    if args.upscale == "2x":
                        H_out, W_out = H_out * 2, W_out * 2
                    elif args.upscale == "1080p":
                        if H_out > W_out:
                            H_out, W_out = int(round(1080 * H_out / W_out / 2.0)) * 2, 1080
                        else:
                            H_out, W_out = 1080, int(round(1080 * W_out / H_out / 2.0)) * 2
                    elif args.upscale == "4k":
                        if H_out > W_out:
                            H_out, W_out = int(round(2160 * H_out / W_out / 2.0)) * 2, 2160
                        else:
                            H_out, W_out = 2160, int(round(2160 * W_out / H_out / 2.0)) * 2
                else:
                    rgb = np.fromfile(raw_vid, dtype=np.uint8).reshape(F_out, H_out, W_out, 3)
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                    from h3_upscale import upscale_video_broadcast
                    rgb = upscale_video_broadcast(rgb, args.upscale, span_path, temporal_stab=args.vsr_temporal)
                    F_out, H_out, W_out, _ = rgb.shape
                    rgb.tofile(raw_vid)
        else:
            import torch
            from diffusers import AutoencoderKLMiniMaxH3
            from safetensors.torch import load_file

            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            print(f"[Stage 3A] Decoding Video Latents {(1, 24, T_lat, H_lat, W_lat)} via PyTorch MPS H3-VisualVAE...", flush=True)
            v_lat = torch.from_numpy(np.fromfile(vid_bin, dtype=np.float32).reshape(1, 24, T_lat, H_lat, W_lat))
            if not torch.isfinite(v_lat).all():
                raise RuntimeError(f"Non-finite video latents detected ({int((~torch.isfinite(v_lat)).sum())} bad values)!")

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
            F_out, H_out, W_out, _ = rgb.shape
            print(f"[Stage 3A] Decoded {F_out} frames ({W_out}x{H_out}) in {time.perf_counter() - t_vae:.1f}s", flush=True)

            if args.upscale != "none":
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from h3_upscale import upscale_video_broadcast
                rgb = upscale_video_broadcast(rgb, args.upscale, span_path, temporal_stab=args.vsr_temporal)
                F_out, H_out, W_out, _ = rgb.shape
            rgb.tofile(raw_vid)

        aud_thread.join()
        if audio_err:
            # The picture is already decoded: never lose a finished render to an audio-decode failure.
            # 1) keep the audio latents beside the output so the sound can be re-decoded later,
            # 2) retry the decode with PyTorch's oneDNN/ACL CPU kernels turned off,
            # 3) failing that, master the shot with silence and say so.
            print(f"[Stage 3B] WARNING: audio decode failed: {audio_err[0]!r}", flush=True)
            import shutil
            keep = os.path.splitext(args.out)[0] + ".audio_latents.bin"
            try:
                shutil.copyfile(aud_bin, keep)
                print(f"[Stage 3B] Saved audio latents to {keep} (shape 2x32x{T_aud}, float32)", flush=True)
            except OSError as exc:
                print(f"[Stage 3B] Could not save audio latents: {exc!r}", flush=True)
            audio_err.clear()
            try:
                import torch
                torch.backends.mkldnn.enabled = False
                _decode_audio_bg()
            except BaseException as exc:
                audio_err.append(exc)
            if audio_err:
                print(f"[Stage 3B] WARNING: retry failed too ({audio_err[0]!r}); mastering with silence.", flush=True)
                n = int(round(F_out / 24.0 * 32000))
                with wave.open(wav_out, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(32000)
                    wf.writeframes(np.zeros((n, 2), dtype=np.int16).tobytes())
            else:
                print("[Stage 3B] Retry with oneDNN off succeeded.", flush=True)
        if audio_info:
            print(audio_info[0], flush=True)

        # Mux via Apple Silicon Hardware Media Engine (H.264 / 10-bit HEVC Main10 / 10-bit ProRes 422 HQ)
        out_path = args.out
        if args.master == "prores" and out_path.lower().endswith(".mp4"):
            out_path = out_path[:-4] + ".mov"

        af_chain = "aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11"
        if args.master == "prores":
            vid_enc = ["-c:v", "prores_videotoolbox", "-profile:v", "hq", "-pix_fmt", "p210le"]
            aud_enc = ["-af", af_chain, "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2"]
        elif args.master == "hevc10":
            vid_enc = ["-c:v", "hevc_videotoolbox", "-profile:v", "main10", "-pix_fmt", "p010le", "-tag:v", "hvc1", "-b:v", "24M"]
            aud_enc = ["-af", af_chain, "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
        else:
            vid_enc = ["-c:v", "h264_videotoolbox", "-b:v", "16M", "-pix_fmt", "yuv420p"]
            aud_enc = ["-af", af_chain, "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2"]

        print(f"[Stage 3C] Mastering {W_out}x{H_out} ({args.master}, 48 kHz broadcast stereo) -> {out_path}", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_out}x{H_out}", "-r", "24", "-i", raw_vid,
            "-i", wav_out,
            *vid_enc, *aud_enc,
            "-shortest", out_path,
        ], check=True)

    print(f"\n[DONE] Generated {out_path} ({W_out}x{H_out}, {args.master}) end-to-end in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
