# `h3-t6000`: Bare-Metal Single-Model, Single-Chip MiniMax-H3 Engine for Apple M1 Pro

Zero-framework C11 / Objective-C++ / Metal 3.2 / inline AMX / Direct ANE (`_ANEInMemoryModel`) inference engine built specifically for **MiniMax-H3** (33.12B Omni-Transformer + 50-layer Qwen3-VL-32B conditioner + H3-VisualVAE + H3-AudioVAE) on an **Apple M1 Pro (16 GB unified RAM)**.

## Measured Real-Weight Performance (`MacBookPro18,1`, M1 Pro 10-CPU / 16-GPU / 16-ANE, 16 GB)

- **Tri-Silicon Simultaneous Co-Execution (`GPU 64×64 + Dual-AMX K-Chunk + Direct ANE`)**: **`11.29 TFLOPS`** (**3.48×** Apple `MPSMatrixMultiplication` FP16 ceiling of `3.24 TFLOPS`).
- **Real 50-Layer Parity**:
  - Single-block end-to-end vs independent FP64 reference: `max_err = 3.03e-4`, combined `rel_l2 = 1.17e-4`.
  - Full 50-layer real MiniMax-H3 Tri-Silicon (`GPU+AMX+ANE`) vs Dual-Silicon (`GPU+AMX`): Video **`cos = 0.999986`** (`rel_l2 = 0.0054`), Audio **`cos = 0.999906`** (`rel_l2 = 0.0145`), `NaN/Inf = 0`.
- **Stage 1 Conditioner (`build/h3_qwen3_enc`, 50L Qwen3-VL-32B NVMe-streamed)**: 103 tokens in **`4.80 s`** (`21.5 tok/s`, **`0.54 GiB` peak RSS**).
- **Stage 2 Denoiser (`build/h3_t6000`, 50L MiniMax-H3 DiT + 2L Token Refiner)**:
  - **Peak Real macOS `phys_footprint`**: **`2.39 GiB`** (out of 16 GiB RAM) streaming **`40.74 GiB`** from NVMe with **`0 ms`** steady-state I/O stall.
  - **`640×384`, 124 frames (5.17 s @ 24 fps) + 32 kHz stereo audio (`S = 9,408`)**:
    - **Mode A (100% Exact Dense Tri-Silicon, 4 steps)**: **`598.1 s`** (`9.97 min`, `62.9 tok/s`, `2.39 GiB` RSS) -> photorealistic `demo_h3_m1pro.mp4`.
    - **Mode A (`384×256`, 39 frames = 1.62 s, 4 steps)**: **`52.3 s`** (`107.6 tok/s`, `0.91 GiB` RSS).
    - **Full-128d Audio-Exact Sparse (`--sparse-pct 50`)**: **`110–122 tok/s`** (`cos = 0.985` video, `cos = 0.947` audio on 50 real layers).

## Key Bare-Metal Techniques

1. **SLC-Locked Tri-Silicon Broadcast**: Unpacks 4-bit OrbitQuant weights into 18.4 MiB FP16 slabs and executes GPU (`64×64` SLC-swizzled MMA), Dual-AMX (`AMX_FMA16` 512-step K-chunked FP16→FP32 NEON flush), and Direct ANE (weight-free dynamic MIL `4×1344` K-chunked `IOSurface` zero-copy bridged to Metal) concurrently.
2. **FP32 Residual Stream + Power-of-Two (`2^-8`) SwiGLU Scaling**: Real BF16-trained MiniMax-H3 activations reach `~1.48M` in deep blocks (overflowing FP16's `65,504` cap). Keeping the residual stream in FP32 with max-scaled overflow-proof RMSNorm and applying exact exponent shifts (`1/256` before `ff_down`, `*256` at FP32 residual add) preserves 100% FP16 Tri-Silicon speed with zero mantissa loss and `NaN/Inf = 0`.
3. **Chebyshev-SVD 1-D Manifold Collapse**: Compresses all 50 blocks' 13.01B AdaLN weights (`26.02 GB` BF16) to **`92.3 MB`** INT8 (282× smaller, `trunc_err = 2.53e-7` on real `time_embedder`).
4. **`11 KB`-TG Zero-Copy Head-Major FlashAttention-2 + Full-128d Audio-Exact Block Scout**: Keeps Apple7 GPU occupancy maximized at `BQ=8, BK=32` (`11 KB` TG SRAM, `exp2()` hardware SFU with `-1e20f` sentinel); in sparse mode, pins local 3D Morton neighbors + all audio/text cubes, runs 100% exact dense attention on all audio/text queries and critical edge blocks (`0..5`, `44..49`), and scouts middle video cubes with full 128-dim AMX dot products.
5. **Column-Slab Fused SwiGLU Reduction (`8 × 1792`)**: Cuts peak SwiGLU scratch 11.5× (~97 MB vs 1.12 GB) while unpacking each weight tile only once.
6. **Zero-Stall QD8 NVMe Ping-Pong Ring (`MTLIOCommandQueue`)**: Streams page-aligned (16 KB) `.h3m1` (`10.76 GiB`) and `.h3enc` (`14.22 GiB`) layers concurrently into a 2-slot ring (`417 MiB` DiT / `523 MiB` Qwen3-VL) with lazy `pread()` vocabulary lookup (`0 MiB` embedding table RAM).

## Build & Run

```bash
# Build all binaries + Metal shader library
make all

# Run hardware microbenchmarks & parity suites
make run-m1    # Silicon gate, W4 simd_shuffle LUT, Dual-AMX, QD8 NVMe ring
make run-m2    # Chebyshev-SVD AdaLN, full single-block FP64 parity & Tri-Silicon speed
make run-ane   # Direct ANE dynamic MIL sweep & 11.3 TFLOPS Tri-Silicon benchmark

# Stream-download & pack real MiniMax-H3 weights (<= 2 raw shards on disk at once)
uv run --with numpy --with huggingface_hub --with hf-xet tools/pack_h3m1.py --stream-hf \
  --turbo-lora models/lora/turbo_4step_v1.3_768p.safetensors \
  --out models/minimax_h3_dit.h3m1
uv run --with numpy --with huggingface_hub --with hf-xet tools/pack_qwen3vl.py \
  --out models/qwen3vl_50l.h3enc

# Generate playable MP4 + 32 kHz stereo audio end-to-end (Mode A = 100% exact dense attention)
uv run --with torch --with diffusers --with accelerate --with tokenizers --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] A cinematic medium-wide tracking shot of a golden retriever running joyfully along a sunlit sandy beach at golden hour, warm orange sunlight sparkling across gentle turquoise ocean waves rolling onto the wet shoreline, soft sea spray in the air, natural film grain, shallow depth of field. overall_soundscape: Rhythmic ocean waves breaking and washing over sand, soft coastal breeze, and light pawsteps on wet beach sand. non_diegetic_music: N/A" \
  --height 384 --width 640 --frames 124 --steps 4 --shift-v 6.0 --shift-a 3.0 --mode A --seed 42 \
  --out demo_h3_m1pro.mp4
```
