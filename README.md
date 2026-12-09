# `h3-t6000`: Bare-Metal Single-Model, Single-Chip MiniMax-H3 Engine for Apple M1 Pro

Zero-framework C11 / Objective-C++ / Metal 3.2 / inline AMX / Direct ANE (`_ANEInMemoryModel`) inference engine built specifically for **MiniMax-H3** (33.12B Omni-Transformer + 50-layer Qwen3-VL-32B conditioner + H3-VisualVAE + H3-AudioVAE) on an **Apple M1 Pro (16 GB unified RAM)**.

## Measured Real-Weight Performance (`MacBookPro18,1`, M1 Pro 10-CPU / 16-GPU / 16-ANE, 16 GB)

- **Tri-Silicon Simultaneous Co-Execution (`GPU 64×64 + Dual-AMX K-Chunk + Direct ANE`)**: **`11.29 TFLOPS`** (**3.48×** Apple `MPSMatrixMultiplication` FP16 ceiling of `3.24 TFLOPS`).
- **Live Co-Executed GPU + Dual-AMX Exact Dense FlashAttention-2**: Splits all 56 heads online across GPU + 8-thread bare-metal AMX (`G = 51.7 s / A = 51.6 s` on 50 real layers at `S = 9,408` — **99.8% overlap, 1.83× zero-loss attention speedup**).
- **Numerical Parity (Per-Token `2^{-e_i}` BFP + Direct Per-Slab FP32 Residual Accumulation)**:
  - Single-block end-to-end vs independent FP64 reference: **`rel_l2 = 4.77e-5`** (`max_err = 1.14e-4`, 2.5× tighter than global scaling).
  - Tri-Silicon (`GPU+AMX+ANE`) vs Dual-Silicon (`GPU+AMX`) across **50.9M scalars**: **`rel_l2 = 1.38e-4`** (`max_diff = 4.80e-4`, **40× tighter**, `NaN/Inf = 0`).
  - Full 50-layer real MiniMax-H3 Tri-Silicon vs Dual-Silicon (`S = 5,504`): Video **`cos = 0.999986`**, Audio **`cos = 0.999906`**.
  - Native **W8 Symmetric INT8** (`H3M1_QUANT_W8_SYM`): `0.00e+00` dual-slab dequant error, `2.09e-4` GEMM `rel_l2` vs FP64.
- **Stage 1 Conditioner (`build/h3_qwen3_enc`, 50L Qwen3-VL-32B NVMe-streamed)**: 103 tokens in **`4.69 s`** (`22.0 tok/s`, **`0.54 GiB` peak RSS**).
- **Stage 2 Denoiser (`build/h3_t6000`, 50L MiniMax-H3 DiT + 2L Token Refiner)**:
  - **5.17 s `640×384`, 124f + 32 kHz stereo (`S = 9,408`, 4-step W4 Exact Dense)**: **`450.9 s` (`7.51 min`, `83.5 tok/s`, `100.2 s` / `93.9 tok/s` peak step, `Lin: G=36.7s/A=37.0s/N=37.3s`, `DMA = 0 ms`, `2.63 GiB` RSS)**; **`601.6 s` (`10.0 min`) end-to-end MP4** (with stripped `4.6 GiB` decoder-only FP16 VisualVAE in `130.8 s` + AudioVAE in `9.2 s`).
  - **W8 + 8-Step v1.2 + 2-Stage Spatially-Adaptive DCT-II Hires (`384×256` 8-step → `640×384` 2-step adaptive, `39f`)**: **`280.1 s` (`4.67 min`) end-to-end**, **`107.1 tok/s`** hires refine (`29.3 s/step`), **`191.6 GiB`** W8 weights streamed at **`0 ms` NVMe stall**, **`1.81 GiB` peak RSS** (`demo_h3_w8_8step.mp4`).

## Key Bare-Metal & Mathematical Techniques

1. **SLC-Locked Tri-Silicon Broadcast + Zero-Redundant ANE Packing**: Unpacks W4 OrbitQuant or zero-LUT W8 (`char4`) weights into FP16 slabs and executes GPU (`64×64` SLC-swizzled MMA), Dual-AMX (`AMX_FMA16` 512-step K-chunked FP16→FP32 NEON flush), and Direct ANE (weight-free dynamic MIL `4×1344` K-chunked `IOSurface↔MTLBuffer`, `seq=3840` on `S≥8192`, reusing packed `X` across Q/K/V and all 16 gate/up slabs — eliminating 850 dispatches/step) concurrently with online adaptive load balancing.
2. **Co-Executed GPU + Dual-AMX Exact Dense FlashAttention-2**: `11 KB`-TG zero-copy Apple7 GPU kernel (`exp2` SFU + `-1e20f` sentinel) runs concurrently with an L2-resident 8-thread bare-metal `AMX_FMA16` FlashAttention-2 kernel (`BQ=32, BK=64`, pre-scaled `Q/sqrt(128)`, degree-5 NEON `exp2` `<2e-7` err, FP32 output accumulator) with live online head-split balancing (`~28/28`).
3. **Per-Token Power-of-Two BFP (`2^{-e_i}`) + Direct Per-Slab FP32 Residual Stream**: Places every token's SwiGLU peak cleanly in `[2.0, 4.0)` via exact exponent shift (0 ULP mantissa loss, overflow-proof clamped `silu` under `-ffast-math`) and accumulates each `ff_down` slab directly into the FP32 residual stream (`40×` tighter Tri-Silicon parity, zero quiet-audio subnormals, `NaN/Inf = 0` on `~2.1M` real BF16-trained activations).
4. **Chebyshev-SVD 1-D Analytic Manifold Collapse**: Compresses 13.01B AdaLN weights (`26.02 GB` BF16) to **`92.3 MB`** INT8 (`trunc_err = 2.53e-7`, continuous $\forall t \in [0, 1]$) and collapses `norm_out.linear` (`57.8 MB → 672 KB` FP32, `168×` faster, `1.22e-9` error).
5. **Coupled Dual-Clock `IF-AB2-u` + Orthonormal 2D DCT-II Spectral Bridge + Spatially-Adaptive 4-Slot Per-Patch Hires**: Closed-form singularity-free canonical-$u$ 2nd-order ODE solver (`--ode-beta`, `--knot-gamma`), reflect-boundary unitary 2D DCT-II + Wiener HF covariance-matched multi-scale bridge, and native per-row 4-slot AdaLN hires (`--hires-bg-strength`) refining foreground detail patches strongly while locking smooth background patches & stereo audio (`t_a = 1.0`).
6. **Zero-Stall QD8 NVMe Ping-Pong Ring (`MTLIOCommandQueue`)**: Streams 16 KB page-aligned `.h3m1` (`10.76 GiB` W4 / `20.09 GiB` W8) and `.h3enc` (`14.22 GiB`) layers concurrently with **`0 ms`** steady-state I/O stall and lazy `pread()` vocabulary lookup (`0 MiB` table RAM).

## Build & Run

```bash
# Build all binaries + Metal shader library
make all

# Run hardware microbenchmarks & FP64/W8 parity suites
make run-m1    # Silicon gate, W4 simd_shuffle LUT, Dual-AMX, QD8 NVMe ring
make run-m2    # Chebyshev-SVD AdaLN, FP64 block parity, Co-Exec Dense Attn & W8 parity
make run-ane   # Direct ANE dynamic MIL sweep & 11.3 TFLOPS Tri-Silicon benchmark

# Stream-pack W8 + 8-step v1.2 Turbo (recommended highest quality, 20.09 GiB on disk)
uv run --with numpy --with huggingface_hub --with hf-xet tools/pack_h3m1.py --stream-hf \
  --quant w8 \
  --turbo-lora models/lora/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --out models/minimax_h3_dit_w8_8step.h3m1

# Pre-pack stripped decoder-only FP16 VisualVAE (9.7 GiB -> 4.6 GiB)
uv run --with torch --with diffusers --with safetensors --with numpy tools/pack_vae_decoder.py

# Highest-Quality 2-Stage W8 + 8-Step v1.2 + Spatially-Adaptive DCT-II Hires Render
caffeinate -i uv run --with torch --with diffusers --with accelerate --with tokenizers --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --prompt "integrated_multimodal_description: [Shot 1] A cinematic medium-wide tracking shot of a golden retriever running joyfully along a sunlit sandy beach at golden hour, warm orange sunlight sparkling across gentle turquoise ocean waves rolling onto the wet shoreline, soft sea spray in the air, natural film grain, shallow depth of field. overall_soundscape: Rhythmic ocean waves breaking and washing over sand, soft coastal breeze, and light pawsteps on wet beach sand. non_diegetic_music: N/A" \
  --height 256 --width 384 --frames 124 --steps 8 --shift-v 12.0 --shift-a 3.0 --mode A --seed 42 \
  --hires-height 384 --hires-width 640 --hires-steps 2 --hires-strength 0.45 --hires-bg-strength 0.22 \
  --out clip_w8_hires.mp4

# Standard 4-Step W4 Exact Dense Full-Clip Render (640x384, 5.17s + 32 kHz stereo, ~10 min end-to-end)
caffeinate -i uv run --with torch --with diffusers --with accelerate --with tokenizers --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: N/A" \
  --height 384 --width 640 --frames 124 --steps 4 --shift-v 6.0 --shift-a 3.0 --mode A --seed 42 \
  --out clip_w4.mp4
```

## First / Last Frame Conditioning (`fl2va`) + Broadcast Mastering

Start a clip from an image, end it on one, or both. `h3-t6000` runs MiniMax-H3's full `fl2va` conditioning stack:
1. **Stage 0.5 Qwen3-VL Vision Tower** (`tools/extract_qwen3vl_vision.py`, `tools/h3_vision.py`): Prepends `<Picture i>: ` + vision block tokens with exact **3× DeepStack** injection after layers `0..2`, **3D interleaved mRoPE**, and per-row `--text-tags`.
2. **Stage 2A + 2B Keyframe-Anchored 5-Slot Adaptive Hires**: Encodes keyframes into VAE latents held at `t = 0.999` and supports 2-stage DCT-II hires refinement (`384×640 → 576×960`) with GPU+Dual-AMX co-executed Audio/Keyframe-Exact Sparse FlashAttention-2 and dynamic ANE slice balancing.
3. **Stage 4 Broadcast Super-Resolution & 10-Bit Mastering** (`tools/h3_upscale.py`): Pre-folded PyTorch MPS `SPAN2x` (`2xNomosUni_span_multijpg`, 4.3 MB) with motion-gated temporal anti-shimmer (`--upscale 1080p|4k`) + hardware Apple Silicon **10-bit HEVC Main10** (`--master hevc10`) or **10-bit 4:2:2 ProRes 422 HQ** (`--master prores`) + 48 kHz EBU R128 broadcast stereo.

```bash
# One-time extraction of Qwen3-VL vision weights (~1.1 GB FP16; shard cache auto-purged)
uv run --with torch --with numpy --with safetensors --with huggingface_hub python3 tools/extract_qwen3vl_vision.py

# Full on-device 1080p 10-bit broadcast render from a starting keyframe
caffeinate -i uv run \
  --with torch --with diffusers --with transformers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: N/A" \
  --first-frame keyframes/start.png \
  --dit models/minimax_h3_dit_w8_8step.h3m1 --steps 8 --shift-v 12.0 --sparse-pct 50 \
  --height 640 --width 384 --frames 124 \
  --hires-height 960 --hires-width 576 --hires-steps 2 --hires-strength 0.24 --hires-bg-strength 0.10 \
  --upscale 1080p --master hevc10 --mode A --out shot_1080p.mp4
```

- `--first-frame` is stretched onto the canvas; `--last-frame` given together with it is cover-cropped (the released rule).
- Needs the original VAE shards in `models/vae/` (the encoder lives there; the decoder-only pack is not enough).
- See `PROMPTING_TEMPLATE.md` for ready-to-run templates covering T2VA, I2VA, FL2VA, dialogue, and ProRes mastering.

Layout, rotary positions, row packing and noise mixing are checked against the diffusers implementation by
`tools/parity/check_keyframe_layout.py`; fitting and encoding live in `tools/h3_keyframes.py`.
