# `h3-t6000`: Bare-Metal Single-Model, Single-Chip MiniMax-H3 Engine for Apple M1 Pro

Zero-framework C11 / Objective-C++ / Metal 3.2 / inline AMX / Direct ANE (`_ANEInMemoryModel`) inference engine built specifically for **MiniMax-H3** (33.12B joint video+audio Omni-Transformer + 50-layer Qwen3-VL-32B multimodal conditioner + H3-VisualVAE + H3-AudioVAE) on a **16 GB Apple M1 Pro laptop**.

---

## Performance & Why It Matters

Running the full MiniMax-H3 multimodal stack (`~65B+` combined parameters, **~140 GB in BF16**) normally requires an 80 GB+ data-center GPU (H100/A100) and fails immediately with OOM on a 16 GB laptop. `h3-t6000` executes all four models natively on a single 2021 **Apple M1 Pro (`MacBookPro18,1`, 10-CPU / 16-GPU / 16-ANE, 16 GB unified RAM)** in **`~2.0–2.7 GiB` peak DiT RAM** with **`0 ms` NVMe stall**—delivering **3.48×** the FP16 compute ceiling of Apple's own Metal Performance Shaders (`MPS`).

### 1. Laptop Footprint vs. Naive PyTorch / Diffusers

| Resource / Capability | Naive PyTorch / Diffusers (BF16) | `h3-t6000` on 16 GB M1 Pro | Improvement |
|---|---|---|---|
| **Active Peak RAM (50L DiT)** | `> 70 GiB` (OOM on 16 GB Mac) | **`1.98 – 2.73 GiB`** (zero swap) | **~30× lower RAM** |
| **Active Peak RAM (50L Qwen3-VL-32B)** | `~64 GiB` | **`0.54 – 0.66 GiB`** | **~100× lower RAM** |
| **13.01B AdaLN Parameter Table** | `26.02 GB` (BF16) | **`92.3 MB`** (Chebyshev-SVD INT8) | **282× smaller** |
| **VisualVAE On-Disk Footprint** | `9.7 GB` (3 FP32 shards) | **`5.2 GB`** (`decoder_fp16` + `encoder_fp32`) | **1.86× smaller** |
| **NVMe Weight Streaming Stall** | Blocking / swap thrash | **`0 ms`** (`160–191 GiB` streamed, QD8 ring) | **100% hidden I/O** |

### 2. Tri-Silicon Compute Throughput (`MacBookPro18,1`, M1 Pro)

Instead of leaving the CPU coprocessors and Neural Engine idle while the GPU runs, `h3-t6000` executes **GPU + Dual-AMX + Direct ANE simultaneously** on every linear slab and **GPU + Dual-AMX simultaneously** on FlashAttention-2 with live online load balancing:

| Compute Backend / Kernel | Measured Throughput / Latency | Speedup vs. Baseline |
|---|---|---|
| Apple `MPSMatrixMultiplication` (FP16 ceiling, GPU only) | `3.24 TFLOPS` | `1.00×` (baseline) |
| Bare-metal `64×64` SLC-Swizzled Metal GPU GEMM | `4.00 TFLOPS` | `1.23×` |
| Bare-metal 8-Thread `AMX_FMA16` K-Chunked (FP16→FP32) | `4.57 – 5.13 TFLOPS` | `1.41 – 1.58×` |
| Dual-Silicon (`GPU + Dual-AMX` concurrent) | `7.72 TFLOPS` | `2.38×` |
| **Tri-Silicon (`GPU + Dual-AMX + Direct ANE` concurrent)** | **`11.29 TFLOPS`** | **`3.48×` Apple MPS** |
| **Co-Executed Dense FlashAttention-2 (`S = 9,472`, 56 heads)** | `1,890 → 1,025 ms/blk` (`G=51.7s / A=51.6s`) | **`1.84×`** (0% quality loss) |
| **Co-Executed `SVG-EAR` Sparse FlashAttn (`S = 9,472`, 25%)** | `1,144 → 205 ms/blk` (**`55.4 s/step`**, `170.9 tok/s`) | **`5.57×`** attn (`cos = 0.9951` real 124f) |

### 3. End-to-End Real-Weight Pipeline Timings (M1 Pro 16 GB)

| Stage / Workload | Real-Weight Measured Time | Peak RSS | Notes |
|---|---|---|---|
| **Stage K** — Keyframe VAE Encode (`encoder_fp32.safetensors`) | `12.1 s` (1 img) / `17.3 s` (2 imgs) | `< 1.0 GiB` | Bit-exact (`0.00e+00`) vs FP32 shards |
| **Stage 0.5** — Qwen3-VL Vision Tower (`3× DeepStack + 3D mRoPE`) | `11.3 s` (1 img) / `12.5 s` (2 imgs) | `~1.2 GiB` | `240` / `480` exact visual tokens |
| **Stage 1** — 50L Qwen3-VL-32B Conditioner (`h3_qwen3_enc`, FP32 res) | `4.69 s` (103 tok) / `13.1 s` (544 vis+txt) | **`0.54 – 0.66 GiB`** | `41.6 tok/s`, lazy `pread()` vocab |
| **Stage 2** — W4 4-Step Exact Dense (`640×384`, 124f / 5.17 s) | **`450.9 s` (`7.51 min`)** (`100.2 s` peak step) | **`2.63 GiB`** | `G=36.7 / A=37.0 / N=37.3 s`, `DMA=0 ms` |
| **Stage 2** — W8 8-Step FL2VA (`384×640`, 39f, 2 KFs, Step-Adaptive Sparse) | **`335.4 s` (`5.59 min`)** (`102.3 tok/s`) | **`2.03 GiB`** | Steps 1–2 dense, Steps 3–8 co-exec sparse |
| **Stage 3A** — Stripped FP16 VisualVAE (`decoder_fp16.safetensors`) | `130.8 s` (`124f` `640×384`) | `< 5.0 GiB` | Chunk-to-CPU streaming, zero swap |
| **Stage 3B** — BigVGAN Stereo AudioVAE (`32 kHz` stereo) | `5.7 – 9.2 s` | `< 0.8 GiB` | Synchronized stereo foley + music |
| **Stage 4** — Folded `SPAN2x` Broadcast VSR (`→ 1080×1800`) + 10-Bit Master | **`15.0 s`** (`39f`) / `~45 s` (`124f`) + `< 1 s` mux | `< 1.0 GiB` | Hardware 10-bit HEVC Main10 / ProRes 422 HQ |
| **Full End-to-End 5.17 s Clip (`640×384`, 4-Step W4 + Stereo MP4)** | **`601.6 s` (`10.0 min`)** | **`2.63 GiB` DiT** | Complete prompt → playable MP4 |

### 4. Verified Numerical Fidelity (Zero Silent Precision Collapse)

| Check | Measured Accuracy | Status |
|---|---|---|
| Single Transformer Block vs. Independent FP64 Reference (`S = 128`) | `rel_l2 = 5.01e-5`, `max_err = 1.34e-4` | **PASS** |
| Native W8 Symmetric INT8 Kernels vs. FP64 Reference | Dequant `0.00e+00`, GEMM `rel_l2 = 2.09e-4` | **PASS** |
| Tri-Silicon (`GPU+AMX+ANE`) vs. Dual-Silicon (`50.9M` scalars) | `rel_l2 = 1.38e-4`, `max_diff = 4.80e-4` (`NaN/Inf = 0`) | **PASS** |
| Full 50-Layer Real MiniMax-H3 Tri-Silicon vs. Dual-Silicon (`S = 5,504`) | Video **`cos = 0.999986`**, Audio **`cos = 0.999906`** | **PASS** |
| GPU vs. Dual-AMX Co-Exec `SVG-EAR` FlashAttn-2 + High-Cube Scout (`K=160/347`) | `rel_l2 = 8.37e-4` (EAR), `322×` tighter MSE vs drop | **PASS** |
| Real-Weight 124f `SVG-EAR 25%` (Steps 1–2 Dense, 3–4 EAR) vs. 100% Dense | Video **`cos = 0.9951`**, Audio **`cos = 0.9986`** (`25.2 dB`) | **PASS** |
| Chebyshev-SVD AdaLN Basis (`r = 16`, continuous $\forall t \in [0,1]$) | `SVD trunc_err = 3.28e-7`, `2.58 ms / block` | **PASS** |
| Pre-Folded `SPAN2x` VSR & Stripped `encoder_fp32.safetensors` vs. Reference | **`0.00e+00`** (bit-exact FP32) | **PASS** |

---

## Key Bare-Metal & Mathematical Techniques

1. **SLC-Locked Tri-Silicon Broadcast + Zero-Redundant ANE Packing**: Unpacks W4 OrbitQuant or zero-LUT W8 (`char4`) weights into FP16 slabs and executes GPU (`64×64` SLC-swizzled MMA), Dual-AMX (`AMX_FMA16` 512-step K-chunked FP16→FP32 NEON flush), and Direct ANE (weight-free dynamic MIL `4×1344` K-chunked `IOSurface↔MTLBuffer`, dynamically sized to ~38–40% of `maxSeqLen`, reusing packed `X` across Q/K/V and all 16 gate/up slabs — eliminating 850 dispatches/step) concurrently with online adaptive load balancing.
2. **Co-Executed GPU + Dual-AMX Dense & Sparse FlashAttention-2**: `11 KB`-TG zero-copy Apple7 GPU kernels (`exp2` SFU + `-1e20f` sentinel) run concurrently with L2-resident 8-thread bare-metal `AMX_FMA16` FlashAttention-2 kernels (`BQ=32, BK=64`, pre-scaled `Q/sqrt(128)`, degree-5 NEON `exp2` `<2e-7` err, FP32 output accumulator) with live online head-split balancing (`~28/28`) and step-adaptive sparsity (Steps 1–2 100% dense; audio, text, vision, and keyframe tokens always 100% dense).
3. **Full BF16→FP16 Overflow Protection (FP32 Residual + Per-Token `2^{-e_i}` BFP SwiGLU + `2^{-6}` `to_out` Scaling)**: Keeps both the DiT and 50L Qwen3-VL-32B residual streams in FP32 with max-scaled overflow-proof RMSNorm, places every SwiGLU token peak in `[2.0, 4.0)` via exact exponent shift (0 ULP mantissa loss, clamped `silu` under `-ffast-math`), and folds `1/64 → ×64` scaling into FlashAttention/`to_out` (raising `to_out`'s FP16 ceiling 64× to `4.19M` with zero extra FLOPs).
4. **Chebyshev-SVD 1-D Analytic Manifold Collapse**: Compresses 13.01B AdaLN weights (`26.02 GB` BF16) to **`92.3 MB`** INT8 (`trunc_err = 3.28e-7`, continuous $\forall t \in [0, 1]$) and collapses `norm_out.linear` (`57.8 MB → 672 KB` FP32, `168×` faster, `1.22e-9` error).
5. **Coupled Dual-Clock `IF-AB2-u` + Multimodal Keyframe/Vision Stack**: Closed-form singularity-free canonical-$u$ 2nd-order ODE solver (`--ode-beta`, `--knot-gamma`), full Qwen3-VL Vision Tower (`3× DeepStack` + 3D interleaved mRoPE), and 10-bit Apple Silicon Media Engine mastering (`hevc_videotoolbox` Main10 / `prores_videotoolbox` 422 HQ).
6. **Zero-Stall QD8 NVMe Ping-Pong Ring (`MTLIOCommandQueue`)**: Streams 16 KB page-aligned `.h3m1` (`10.76 GiB` W4 / `20.09 GiB` W8) and `.h3enc` (`14.22 GiB`) layers concurrently with **`0 ms`** steady-state I/O stall and lazy `pread()` vocabulary lookup (`0 MiB` table RAM).

## Build & Run

```bash
# Build all binaries + Metal shader library
make all

# Run hardware microbenchmarks & FP64/W8/Sparse parity suites
make run-m1    # Silicon gate, W4 simd_shuffle LUT, Dual-AMX, QD8 NVMe ring
make run-m2    # Chebyshev-SVD AdaLN, FP64 block parity, Co-Exec Dense/Sparse Attn & W8 parity
make run-ane   # Direct ANE dynamic MIL sweep & 11.3 TFLOPS Tri-Silicon benchmark

# Stream-pack W8 + 8-step v1.2 Turbo (recommended highest quality, 20.09 GiB on disk)
uv run --with numpy --with huggingface_hub --with hf-xet tools/pack_h3m1.py --stream-hf \
  --quant w8 \
  --turbo-lora models/lora/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --out models/minimax_h3_dit_w8_8step.h3m1

# Pre-pack stripped decoder-only FP16 VisualVAE (9.7 GiB -> 4.5 GiB)
uv run --with torch --with diffusers --with safetensors --with numpy tools/pack_vae_decoder.py

# Recommended W8 8-Step Broadcast 1080p Render (clean single-stage -> SPAN 1080p -> 10-bit HEVC)
caffeinate -i uv run --with torch --with diffusers --with transformers --with accelerate --with tokenizers --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --prompt "integrated_multimodal_description: [Shot 1] A cinematic medium-wide tracking shot of a golden retriever running joyfully along a sunlit sandy beach at golden hour, warm orange sunlight sparkling across gentle turquoise ocean waves rolling onto the wet shoreline, soft sea spray in the air, natural film grain, shallow depth of field. overall_soundscape: Rhythmic ocean waves breaking and washing over sand, soft coastal breeze, and light pawsteps on wet beach sand. non_diegetic_music: N/A" \
  --height 384 --width 640 --frames 124 --steps 8 --shift-v 12.0 --shift-a 3.0 --sparse-pct 25 --mode A --seed 42 \
  --upscale 1080p --master hevc10 \
  --out clip_w8_1080p.mp4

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
2. **Stage 2 Native Single-Stage W8 8-Step DiT**: Encodes keyframes into VAE latents held at `t = 0.999` with Steps 1–2 running 100% exact dense attention and Steps 3–8 running GPU+Dual-AMX co-executed Audio/Keyframe-Exact Sparse FlashAttention-2.
3. **Stage 4 Broadcast Super-Resolution & 10-Bit Mastering** (`tools/h3_upscale.py`): Pre-folded PyTorch MPS `SPAN2x` (`2xNomosUni_span_multijpg`, 4.3 MB, bit-exact `0.00e+00` vs `spandrel`) with motion-gated temporal anti-shimmer (`--upscale 1080p|4k`) + hardware Apple Silicon **10-bit HEVC Main10** (`--master hevc10`) or **10-bit 4:2:2 ProRes 422 HQ** (`--master prores`) + 48 kHz EBU R128 broadcast stereo.

```bash
# One-time extraction of Qwen3-VL vision weights (~1.1 GB FP16; shard cache auto-purged)
uv run --with torch --with numpy --with safetensors --with huggingface_hub python3 tools/extract_qwen3vl_vision.py

# Full on-device 1080p 10-bit broadcast render from a starting keyframe (clean single-stage -> SPAN 1080p)
caffeinate -i uv run \
  --with torch --with diffusers --with transformers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: N/A" \
  --first-frame keyframes/start.png \
  --dit models/minimax_h3_dit_w8_8step.h3m1 --steps 8 --shift-v 12.0 --sparse-pct 25 \
  --height 640 --width 384 --frames 124 \
  --upscale 1080p --master hevc10 --mode A --out shot_1080p.mp4
```

- `--first-frame` is stretched onto the canvas; `--last-frame` given together with it is cover-cropped (the released rule).
- Keyframe encoding loads `models/vae/encoder_fp32.safetensors` (`721 MB` stripped encoder-only pack) or falls back to the original VAE shards.
- See `PROMPTING_TEMPLATE.md` for ready-to-run templates covering T2VA, I2VA, FL2VA, dialogue, and ProRes mastering.

Layout, rotary positions, row packing and noise mixing are checked against the diffusers implementation by
`tools/parity/check_keyframe_layout.py`; fitting and encoding live in `tools/h3_keyframes.py`.
