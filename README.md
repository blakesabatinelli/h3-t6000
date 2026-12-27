# `h3-t6000`

**Generate synchronized video + stereo audio from text or keyframes right on a 16 GB Apple M1 Pro laptop.**

Running **MiniMax-H3** (a 65B+ parameter multimodal video+audio stack) normally requires an 80 GB+ data-center GPU like an H100 and crashes immediately out of memory on a laptop. `h3-t6000` is a custom, from-scratch inference engine built directly for Apple Silicon so the entire pipeline—language understanding, video+audio generation, video decoding, upscaling, and mastering—runs locally on a 2021 16 GB MacBook Pro using **under 3 GB of active memory**.

---

## What It Does

- **Text to Video + Synchronized Stereo Sound:** Describe a scene, its ambient soundscape, foley, or dialogue, and render a ready-to-play MP4 with matched stereo audio.
- **Animate From First & Last Frames (`fl2va`):** Pass a starting image, an ending image, or both, and generate smooth motion bridging them.
- **Built-In Broadcast Upscaling & Mastering:** Upscale clips to crisp **1080p or 4K** using pre-folded `SPAN2x` super-resolution with temporal anti-shimmer, then master straight to **10-bit HEVC Main10** or **10-bit 4:2:2 ProRes 422 HQ** with 48 kHz broadcast stereo audio.
- **The Same Characters in Every Shot (`--card`, `--place`):** Make a card from one or two stills of an invented character and pass it to every render. The model sees the pictures next to the prompt, so face, hair and clothes stay the same from shot to shot. A picture of the place does that for the set.
- **Films, Not Just Clips (`tools/film/film.py`):** One text file holds the scenes, shots, voices and cues of a film. The tool renders what is missing, checks every face against its card, puts one voice per character onto the lips, and cuts and mixes the movie.
- **Uses the Whole Chip at Once:** Instead of leaving half your Mac idle while the GPU grinds, `h3-t6000` splits every layer simultaneously across the **GPU, CPU matrix coprocessors (Dual-AMX), and Apple Neural Engine (ANE)** while streaming weights cleanly from the SSD with zero stall.

---

## How Fast Is It?

Measured end-to-end (prompt → finished playable stereo MP4) on a **16 GB Apple M1 Pro (`MacBookPro18,1`)** for a full **5.17-second clip (`640×384`, 124 frames @ 24 fps + stereo audio)**:

| Render Mode | Total Time | Time per Second of Video | Notes |
|---|---:|---:|---|
| **Exact Quality (4-Step W4, 100% Dense + HOLO-BIT)** | **~6.0 min (`296 s` DiT + `60 s` VAE)** | **`69.9 s / sec`** | Bit-faithful dense attention on all 4 steps (`71.8 s` steady step; down from `10.0 min`) |
| **Fast High-Quality (4-Step W4 + `SVG-EAR 25%` + HOLO-BIT, Full Grid)** | **~4.5 min (`214.3 s` DiT + `49.2 s` VAE)** | **`51.9 s / sec`** | Steps 1–2 exact dense (`58.2 s`), Steps 3–4 3-way sparse (**`47.3 s`**, **`198.8 tok/s`**, audio `cos = 0.9983`) |
| **V-Cycle Multigrid 65% (`Mode A --merge-pct 65` + HOLO-BIT)** | **~3.0 min (`127.8 s` DiT + `49.2 s` VAE)** | **`35.1 s / sec`** | All 50 layers on all 4 steps, differential residual highway (**`29.7 s`** Step 4, **`294.5 eff tok/s`**) |
| **Turbo Stack (`Mode B --merge-pct 65` + HOLO-BIT)** | **~2.8 min (`114.5 s` DiT + `49.2 s` VAE)** | **`32.5 s / sec`** | `19.0 s` coarse Step 1 + Multigrid + HOLO-BIT (**`328.7 eff tok/s`**, `28.6 s` Step 4) |
| **Visual Decoding Alone (124 frames)** | **49.15 s** | **`9.5 s / sec`** | 1-chunk `2048×1` Zero-XP ANE (`S=4992`) + Diag-Ghost `D=64` + `.S` AMX (`2.66×` faster than PyTorch MPS's `130.8 s`, `61.61 dB` PSNR, `100.00% ≤ 1/255`) |
| **1080p Broadcast Upscale (`build/h3_upscale` Metal `SPAN2x`)** | **Bare-Metal Metal (`61.1 dB` PSNR)** | — | Zero-PyTorch `64×48` implicit-GEMM `simdgroup_matrix` `SPAN2x` (`1.23×` faster than PyTorch MPS, `100% ≤ 1/255`) |

---

## Going Beyond the Hardware Speed Limit (In Plain English)

A 2021 Apple M1 Pro GPU has a published floating-point ceiling of **5.0 trillion decimal operations per second (TFLOPS)**. Normally, once hand-tuned code reaches ~4 TFLOPS on the GPU (~11 TFLOPS across the whole chip), physics says you've hit the wall. We found **three ways past that wall** on the exact same laptop—all now **live inside `h3_t6000`**:

1. **Zero-Transpose Neural Engine (`+22%` faster ANE, live in `h3_t6000` & `h3_vae_dec`):** Previously, the Apple Neural Engine had to flip matrices sideways 5 times on every chunk just to match its memory layout. Computing `W^T @ X` directly in hardware deletes all 5 flips, jumping ANE speed from **5.11 → 6.25 TFLOPS** with **2.5× cleaner math**, **3.3× faster startup**, and pushing live Tri-Silicon FP16 throughput to **11.60 TFLOPS (`3.58×` Apple MPS)** and VisualVAE decoding down to **60.1 s** (`100.00%` of pixels within `1/255`).
2. **Diag-Ghost Attention (`1.5×–1.9×` faster GPU attention, live in `h3_t6000`):** Standard FlashAttention pauses **294 times per head** to copy its running answer out to scratch memory, rescale it, and copy it back. Diag-Ghost keeps the answer permanently locked in GPU registers (`0` bytes of output scratch memory) and tricks the matrix-multiply unit into doing the rescaling for us via a tiny diagonal matrix. Each frame also checks its own neighborhood *first*, so it locks onto the strongest match on step 1 and safely skips chunks contributing less than `0.05%` (`cos = 0.999998`). Paired with 3-way ANE sparse attention (`G = 12`), attention drops to **`30–31 s`** dense and **`13.9 s`** sparse per 50-layer step.
3. **HOLO-BIT & Base-3 Balanced-Ternary (`13.5–25.3 eff TFLOPS`, live in `h3_t6000` via `.h3bt` side-cars!):** Hidden inside the same M1 Pro GPU is a 1-bit logic counter (`XOR + popcount`) running at **40.2 trillion bit-ops/sec — 8× faster than floating-point**. Splitting every `K = 5376` matrix multiply (70% of linear FLOPs) into a tiny razor-sharp FP16 sketch (`4×`-strided online RSVD, `r = 128`, amortized across 12 QKV and 16 Gate/Up slabs) plus a scrambled `FWHT-256` leftover texture multiplied purely in **1-bit / Base-3 Balanced Ternary (`BT-1` on early layers `0..7`, `HBPG-4` or 9-level `BT-4` on layers `8..49`)** shrinks GPU weights to **2–3 bits** and writes the sketch in-place so the entire working set snaps inside the **24 MB on-die cache**. Packed in **14.5 seconds** on the GPU (`build/h3_pack_holobit`, `3.43 GiB` side-car, auto-detected by `h3_t6000`), it drops live 50-layer linear time from **`36.7 s → 28.5–29.4 s`** (**`13.5–14.0 eff TFLOPS`** sustained on `K=5376` slabs even on battery, **`14.4–25.3 eff TFLOPS`** peak unthrottled) and cuts a 4-step clip down to **`251.5 s` Mode A sparse (`53.7 s` sparse step, `175.2 tok/s`)** or **`183.0 s` (`3.05 min`) Mode B (`205.7 tok/s`)**, at **`0.993–0.997` 1-step video / `0.999` audio cosine parity** (`0.965–0.975` 4-step video / `0.998` 4-step audio)!
4. **Pure AArch64 + Apple AMX v2 `.S` Assembly (`src/amx_kernels.S`, live in `h3_t6000` & `h3_vae_dec`):** Replaced C inline-asm barriers with hand-scheduled double-buffered `Y0..1/X0..3` ↔ `Y2..3/X4..7` `AMX_FMA16` + fused 4×-unrolled NEON accumulation (`4.14 → 4.39 TF`, bit-exact `2.30e-3`), and cracked Apple M1's undocumented **native signed `int8 × int8 → int16` `AMX_MATINT` (`op = 20`, `0x8004_0000_0C00_0000`)** executing **2,048 MACs per single instruction** (2× `AMX_FMA16` at half the memory traffic: **`5.28 TOPS`**, `rel_l2 = 2.09e-4`) plus hand-written AArch64 NEON Balanced-Ternary (`eor+and+cnt+uaddlv`).
5. **Differential 3D-Morton V-Cycle Multigrid (`--merge-pct`, live in `h3_t6000`) & Bare-Metal Metal `SPAN2x` (`build/h3_upscale`):** Smooth 3D Morton spatiotemporal patches restrict cleanly for middle layers `4..45` with exact residual preservation ($\delta_m = x_m - \bar{x}_g$), exact unit-norm circular-mean RoPE, and dedicated lockstep ANE slots (`123–159 s` 4-step DiT, **`236–306 eff tok/s`**), while `build/h3_upscale` replaces PyTorch MPS `SPAN2x` with zero-im2col `64×48` `simdgroup_matrix` Metal shaders (**`61.09 dB` PSNR**, `100.00% ≤ 1/255`, faster than Apple MPS).
6. **Caught a Silent macOS Metal 4 Bug (live fix in `bench_gate.metal` & `h3_w4_orbit_mma.metal`):** On Metal 4 (`toolchain 32023`), `simdgroup_barrier` after `simdgroup_store` can silently zero scattered output elements (`rel_l2 = 5.2e-3`). Switching to `threadgroup_barrier` makes every FP16 GEMM **25× cleaner** (`2.08e-4`).

---

## Quick Start

### 1. Build the Engine

```bash
make all
```

This builds the bare-metal binaries (`build/h3_qwen3_enc`, `build/h3_t6000`, `build/h3_vae_dec`, `build/h3_pack_holobit`) and compiles the Metal shader library (`build/h3_kernels.metallib`).

### 2. One-Time Model Setup

```bash
# Stream-pack W8 + 8-step v1.2 Turbo (recommended highest quality, 20.09 GiB on disk)
uv run --with numpy --with huggingface_hub --with hf-xet tools/pack_h3m1.py --stream-hf \
  --quant w8 \
  --turbo-lora models/lora/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --out models/minimax_h3_dit_w8_8step.h3m1

# Optional (15-second GPU pack!): build a HOLO-BIT / Balanced-Ternary .h3bt side-car
# Auto-detected by h3_t6000 whenever <model>.h3bt sits next to <model>.h3m1 (pass --no-holobit to force exact FP16)
./build/h3_pack_holobit models/minimax_h3_dit.h3m1 models/minimax_h3_dit.h3bt build/h3_kernels.metallib
# Or use 9-level Balanced Ternary (--deep bt4, 6.58 GiB, 0.9965 1-step / 0.9749 4-step video cos):
# ./build/h3_pack_holobit models/minimax_h3_dit.h3m1 models/minimax_h3_dit.h3bt build/h3_kernels.metallib --deep bt4

# Pre-pack the decoder-only FP16 VisualVAE (9.7 GiB -> 4.5 GiB, streamed directly by h3_vae_dec)
uv run --with torch --with diffusers --with safetensors --with numpy tools/pack_vae_decoder.py

# Optional (for first/last keyframe conditioning): extract Qwen3-VL vision weights (~1.1 GB FP16)
uv run --with torch --with numpy --with safetensors --with huggingface_hub python3 tools/extract_qwen3vl_vision.py
```

### 3. Render a Clip

**Fast 5.17 s Clip (4-Step W4 + Stereo MP4, ~6.4–6.8 min end-to-end):**
```bash
caffeinate -i uv run --with torch --with diffusers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] A cinematic medium-wide tracking shot of a golden retriever running joyfully along a sunlit sandy beach at golden hour, warm orange sunlight sparkling across gentle turquoise ocean waves rolling onto the wet shoreline, soft sea spray in the air, natural film grain, shallow depth of field. overall_soundscape: Rhythmic ocean waves breaking and washing over sand, soft coastal breeze, and light pawsteps on wet beach sand. non_diegetic_music: N/A" \
  --height 384 --width 640 --frames 124 --steps 4 --shift-v 6.0 --shift-a 3.0 --sparse-pct 25 --mode A --seed 42 \
  --out clip_w4.mp4
```
*(Omit `--sparse-pct 25` to force 100% exact dense attention on all 4 steps.)*

**Highest-Quality 1080p 10-Bit Broadcast Render (W8 8-Step + `SPAN2x` + HEVC Main10):**
```bash
caffeinate -i uv run --with torch --with diffusers --with transformers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: N/A" \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --height 384 --width 640 --frames 124 --steps 8 --shift-v 12.0 --shift-a 3.0 --sparse-pct 25 --mode A --seed 42 \
  --upscale 1080p --master hevc10 \
  --out clip_w8_1080p.mp4
```

**Animate From a Starting (and/or Ending) Image (`fl2va`):**
```bash
caffeinate -i uv run --with torch --with diffusers --with transformers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --prompt "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: N/A" \
  --first-frame keyframes/start.png \
  --dit models/minimax_h3_dit_w8_8step.h3m1 --steps 8 --shift-v 12.0 --sparse-pct 25 \
  --height 640 --width 384 --frames 124 \
  --upscale 1080p --master hevc10 --mode A \
  --out shot_1080p.mp4
```
- Pass `--last-frame keyframes/end.png` as well to bridge two keyframes (`--first-frame` is stretched to the canvas; `--last-frame` given together with it is cover-cropped, matching the released model rule).
- Pass `--master prores` for 10-bit 4:2:2 ProRes 422 HQ `.mov` delivery, or `--pytorch-vae` to fall back to the legacy PyTorch MPS VisualVAE decoder.
- See `PROMPTING_TEMPLATE.md` for ready-to-use prompt templates covering T2VA, I2VA, FL2VA, dialogue, and ProRes mastering.

### 4. Keep a Character the Same From Shot to Shot

```bash
# Once: a card from one or two stills. A box after the @ cuts the character out (left,top,right,bottom as fractions)
uv run --with pillow tools/h3_refs.py card films/demo ANNA --name Anna --look "a woman in her thirties, short dark hair, grey wool coat" \
  --face keyframes/closeup.png@.15,0,.53,.62 --body keyframes/wide.png@.38,0,.97,1

# Every render with her in it
caffeinate -i uv run --with torch --with diffusers --with transformers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow \
  tools/h3_generate.py --prompt "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: N/A" \
  --card films/demo/cards/ANNA --dit models/minimax_h3_dit_w8_8step.h3m1 --steps 8 --shift-v 12.0 --sparse-pct 25 --mode A \
  --width 704 --height 384 --frames 73 --fast --out shot.mp4
```
- `--card` can be repeated for more characters, `--place FILE` adds a picture of the set. Up to nine pictures in all, and they work together with `--first-frame` and `--last-frame`.
- Cards are for invented characters. The card command only takes stills from the film's own folder, and a place picture with a recognizable face in it is refused.
- `--fast` computes the first 5 of 8 steps on a grid two thirds as wide and high, and the rest at full size: 382 s instead of 508 s for the 8 steps of a 3-second shot with two characters. It works at 704x384 with 8 steps, without a first or last frame; anything else is rendered at full size.

### 5. Make a Whole Film

`uv run tools/film/film.py films/demo/demo.toml status` shows what a film still needs. `render` makes the missing shots, `check` compares every face with its card, `tts` and `sync` give each character one voice and put it onto the lips, and `assemble` cuts and mixes the movie. All commands are at the top of `tools/film/film.py`.

---

## Under the Hood (Technical Details)

`h3-t6000` is a zero-framework C11 / Objective-C++ / Metal 3.2 / inline AMX / Direct ANE (`_ANEInMemoryModel`) engine targeting **MiniMax-H3** (33.12B joint video+audio Omni-Transformer + 50-layer Qwen3-VL-32B multimodal conditioner + 36-layer ViT H3-VisualVAE + BigVGAN H3-AudioVAE) on a single **Apple M1 Pro (`MacBookPro18,1`, 10-CPU / 16-GPU / 16-ANE, 16 GB unified RAM)**.

### 1. Memory & Storage Footprint vs. Naive PyTorch / Diffusers

| Resource / Capability | Naive PyTorch / Diffusers (BF16) | `h3-t6000` on 16 GB M1 Pro | Improvement |
|---|---|---|---|
| **Active Peak RAM (50L DiT)** | `> 70 GiB` (OOM on 16 GB Mac) | **`2.03 – 3.03 GiB`** (zero swap) | **~25–30× lower RAM** |
| **Active Peak RAM (50L Qwen3-VL-32B)** | `~64 GiB` | **`0.54 – 0.66 GiB`** | **~100× lower RAM** |
| **Active Peak RAM (36L ViT VisualVAE)** | `~10+ GiB` (swap thrash) | **`1.54 – 2.91 GiB`** (`h3_vae_dec`) | **~4× lower RAM** |
| **13.01B AdaLN Parameter Table** | `26.02 GB` (BF16) | **`92.3 MB`** (Chebyshev-SVD INT8) | **282× smaller** |
| **VisualVAE On-Disk Footprint** | `9.7 GB` (3 FP32 shards) | **`5.2 GB`** (`decoder_fp16` + `encoder_fp32`) | **1.86× smaller** |
| **NVMe Weight Streaming Stall** | Blocking / swap thrash | **`0 ms`** (`QD8` ping-pong ring) | **100% hidden I/O** |

### 2. Tri-Silicon Compute Throughput (`MacBookPro18,1`, M1 Pro)

Every linear projection and exact dense attention pass executes across **GPU + Dual-AMX + Direct ANE simultaneously** with live online load balancing:

| Compute Backend / Kernel | Measured Throughput / Latency | Speedup vs. Baseline |
|---|---|---|
| Apple `MPSMatrixMultiplication` (FP16 ceiling, GPU only) | `3.24 TFLOPS` | `1.00×` (baseline) |
| Bare-metal `64×64` SLC-Swizzled Metal GPU GEMM | `4.00 TFLOPS` | `1.23×` |
| Bare-metal 8-Thread `AMX_FMA16` K-Chunked (FP16→FP32) | `4.40 – 5.13 TFLOPS` | `1.36 – 1.58×` |
| Dual-Silicon (`GPU + Dual-AMX` concurrent) | `7.72 TFLOPS` | `2.38×` |
| **Tri-Silicon (`GPU + Dual-AMX + Direct ANE` FP16 peak)** | **`11.60 TFLOPS`** (`Zero-Transpose 6.25 TF ANE`) | **`3.58×` Apple MPS** |
| **Whole-Chip Dual-Algebra (`GPU HOLO-BIT BT-4/HBPG-4 + Zero-XP ANE + AMX`)** | **`14.33 – 14.44 eff TFLOPS`** (all-layer) / **`25.32 eff TFLOPS`** (early-layer `BT-1`) | **`4.46× – 7.81×` Apple MPS** |
| **Tri-Silicon `Diag-Ghost` Dense FlashAttn-2 (`S = 9,472`, 56 heads)** | `1,890 → 610.6 ms/blk` (**`~30.5 s/step`**, `128.6 tok/s`) | **`3.10×`** (`cos = 0.999998–1.000000`) |
| **3-Way `Diag-Ghost` + `G=12` ANE `SVG-EAR` Sparse FlashAttn (`S = 9,472`, 25%)** | `1,144 → 239.2 ms/blk` (**`~12.0 s/step`**, **`56.8 s/step` total**, `166.7 tok/s`) | **`~7.9×` vs GPU dense** (`cos = 0.9951`) |
| **Bare-Metal Tri-Silicon 36L ViT VisualVAE (`h3_vae_dec`, 124f)** | `130.8 s → 60.14 s` (`G=33.1/A=33.6/N=29.4 s`, `Attn=14.7 s`) | **`2.18×`** (`61.63 dB` PSNR, `100.00% ≤ 1/255`) |

**What the second and the third processor bring.** One block of the real W8 model with full attention. The four sets of processors take turns in random order within one render, each with its better schedule, so heat and other programs hit all of them alike (`tools/parity/run_processors.sh`):

| Clip | GPU alone | GPU + AMX | GPU + ANE | All three |
|---|---:|---:|---:|---:|
| 1.6 s | 1,055 ms | 1.73× | 1.56× | **2.57×** (411 ms) |
| 3.0 s | 1,958 ms | 1.86× | 1.73× | **2.56×** (764 ms) |
| 5.2 s | 3,639 ms | 1.94× | 1.53× | **2.45×** (1,484 ms) |

What a block adds differs by less than 1% from the GPU's own result.

### 3. End-to-End Real-Weight Pipeline Timings (M1 Pro 16 GB)

| Stage / Workload | Real-Weight Measured Time | Peak RSS | Notes |
|---|---:|---:|---|
| **Stage K** — Keyframe VAE Encode (`encoder_fp32.safetensors`) | `12.1 s` (1 img) / `17.3 s` (2 imgs) | `< 1.0 GiB` | Bit-exact (`0.00e+00`) vs FP32 shards |
| **Stage 0.5** — Qwen3-VL Vision Tower (`3× DeepStack + 3D mRoPE`) | `11.3 s` (1 img) / `12.5 s` (2 imgs) | `~1.2 GiB` | `240` / `480` exact visual tokens |
| **Stage 1** — 50L Qwen3-VL-32B Conditioner (`h3_qwen3_enc`, FP32 res) | `4.67 s` (103 tok) / `13.1 s` (544 vis+txt) | **`0.54 – 0.66 GiB`** | `22–41 tok/s`, lazy `pread()` vocab |
| **Stage 2** — W4 4-Step Exact Dense + HOLO-BIT (`640×384`, 124f) | **`296.4 s` (`4.94 min`)** (`71.8 s` steady step) | **`3.07 GiB`** | `Attn=31.6 s`, `Lin=29.0/29.8/28.9 s`, `DMA=0 ms` |
| **Stage 2** — W4 4-Step + `SVG-EAR 25%` + HOLO-BIT (Full Grid, 124f) | **`214.3 s` (`3.57 min`)** (`47.3 s` EAR step) | **`3.11 GiB`** | `198.8 tok/s` sparse, `58.2 s` dense, `Lin=24.8/25.5/26.8 s` |
| **Stage 2** — W4 4-Step Mode B + V-Cycle MG 65% + HOLO-BIT (124f) | **`114.5 s` (`1.91 min`)** (`28.6 s` Step 4) | **`4.14 GiB`** | **`328.7 eff tok/s`**, `DMA=0 ms` |
| **Stage 3A** — Bare-Metal Tri-Silicon 36L VisualVAE (`h3_vae_dec`) | **`49.15 s`** (`124f` `640×384`) | **`2.90 GiB`** | 1-chunk ANE `S=4992` + Diag-Ghost `D=64` + `.S` AMX, `61.61 dB` PSNR |
| **Stage 3B** — BigVGAN Stereo AudioVAE (`32 kHz` stereo) | **`0.0 s` critical path** (`17 s` on E-cores) | `< 0.8 GiB` | 100% overlapped with Stage 3A |
| **Stage 4** — Bare-Metal Metal `SPAN2x` VSR (`build/h3_upscale`) | **`~1.64 s / 4f`** (`1.23×` faster than MPS) | `< 0.3 GiB` | `61.09 dB` PSNR (`100% ≤ 1/255`), zero PyTorch |
| **Full End-to-End 5.17 s Clip (Full-Grid W4 + `SVG-EAR 25%` + HOLO-BIT)** | **`~268 s` (`4.47 min`)** | **`3.11 GiB`** | Complete prompt → playable MP4 (`51.9 s/s`) |
| **Full End-to-End 5.17 s Clip (Mode B + MG 65% + HOLO-BIT)** | **`~168 s` (`2.80 min`)** | **`4.14 GiB`** | Complete prompt → playable MP4 (`32.5 s/s`) |

### 4. Verified Numerical Fidelity

| Check | Measured Accuracy | Status |
|---|---|---|
| Single Transformer Block vs. Independent FP64 Reference (`S = 128`) | `rel_l2 = 5.07e-5`, `max_err = 1.34e-4` | **PASS** |
| Native W8 Symmetric INT8 Kernels vs. FP64 Reference | Dequant `0.00e+00`, GEMM `rel_l2 = 2.09e-4` | **PASS** |
| Tri-Silicon (`GPU+AMX+ANE`) vs. Dual-Silicon (`50.9M` scalars) | `rel_l2 = 2.24e-3`, `NaN/Inf = 0` | **PASS** |
| Real 50-Layer DiT Tri-Silicon ANE Attn vs. Dual-Silicon Attn (`S = 9,408`) | Video **`cos = 0.999925`**, Audio **`cos = 0.999849`** | **PASS** |
| Bare-Metal `h3_vae_dec` vs. PyTorch FP16 MPS Reference (`640×384`) | Clip FP32 **`cos = 0.999984`**, 39f RGB **`56.74 dB` PSNR** (`99.84% ≤ 1/255`) | **PASS** |
| GPU vs. Dual-AMX Co-Exec `SVG-EAR` FlashAttn-2 + High-Cube Scout (`K=160/347`) | `rel_l2 = 1.11e-3`, `322.3×` tighter MSE vs hard-drop | **PASS** |
| Real-Weight 124f `SVG-EAR 25%` (Steps 1–2 Dense, 3–4 EAR) vs. 100% Dense | Video **`cos = 0.9951`**, Audio **`cos = 0.9986`** (`25.2 dB`) | **PASS** |
| Real 50-Layer HOLO-BIT SBDR (`BT-1` 0..7 + `HBPG-4` / `BT-4` 8..49, `r=128`) vs. Exact Dense FP16 | 1-step Video **`0.9933` (`HBPG-4`) / `0.9965` (`BT-4`)**, Audio **`0.9993`**; 4-step Video **`0.965–0.975`**, Audio **`0.9983`**, `NaN=0` | **PASS** |
| Chebyshev-SVD AdaLN Basis (`r = 16`, continuous $\forall t \in [0,1]$) | `SVD trunc_err = 3.28e-7`, `2.59 ms / block` | **PASS** |
| Pre-Folded `SPAN2x` VSR & Stripped `encoder_fp32.safetensors` vs. Reference | **`0.00e+00`** (bit-exact FP32) | **PASS** |

### 5. Key Bare-Metal & Mathematical Techniques

1. **Async Double-Buffered Tri-Silicon Linear Pipeline (`src/h3_block.mm`, `src/ane_worker.mm`, `src/amx_worker.c`):** Persistent `USER_INTERACTIVE` spin+condvar P-core AMX and ANE worker pools eliminate ~160k per-clip `pthread_create` calls. Ping-pong `IOSurface` request pairs (`ioIn[2]/ioOut[2]`), fused tri-layout dequant (`h3_w4_dequant_slab_tri` / `h3_w8_dequant_slab_tri`), coalesced `32×32` TG-tiled `IOSurface` transposes, continuous 12-slab QKV streams, and widened `4×3584` SwiGLU column slabs overlap `GEMM(cur) + UnpackY(prev) + Dequant(next)` in a single Metal command buffer per slab.
2. **Tri-Silicon Exact Dense & `SVG-EAR` Sparse FlashAttention-2 (`src/kernels/h3_nope32_flash_attn.metal`, `src/amx_worker.c`, `src/ane_worker.mm`):** Runs 11 KB-TG zero-copy Apple7 GPU kernels (`exp2` SFU + `-1e20f` sentinel), L2-resident 8-thread Dual-AMX FlashAttention-2 (NEON `8×8` FP16 block transposes, sequential `V_pack`, `BK = 128` double-K `P@V` accumulation), and Direct ANE dynamic MIL FlashAttention-2 (folding padding masks & video-only `--prompt-gain` into 2 extra Q/K dot-product coordinates with `(16·softmax)@(V/16)` FTZ/overflow-proof scaling) concurrently with live 3-way online head balancing.
3. **Bare-Metal Tri-Silicon 36-Layer ViT VisualVAE + Overlapped AudioVAE (`src/h3_vae_dec.mm`, `src/kernels/h3_vae_vit.metal`):** Streams `models/vae/decoder_fp16.safetensors` directly with batched spatial/temporal tiles across GPU + Dual-AMX + Direct ANE (`2048×2048` linears + Tri-Silicon `D=64` FlashAttention-2 with register-resident GPU `o_acc[8]`, `BK=128` AMX, and Direct ANE heads, plus GCD-parallelized tile stitching) while executing CPU BigVGAN AudioVAE concurrently on E-cores.
4. **Full BF16→FP16 Overflow Protection:** FP32 residual streams with single-pass prescaled overflow-proof RMSNorm, register-cached per-token power-of-two BFP (`2^{-e_i}`) SwiGLU (0 ULP mantissa loss), and folded `2^{-6} → ×64` scaling in FlashAttention/`to_out` (raising `to_out`'s FP16 ceiling 64× to `4.19M` at zero extra FLOPs).
5. **Chebyshev-SVD AdaLN Manifold Collapse & Zero-Stall QD8 NVMe Ring:** Compresses 13.01B AdaLN weights (`26.02 GB → 92.3 MB` INT8) and streams `.h3m1` / `.h3enc` layers over concurrent 8-way striped `MTLIOCommandQueue` with `0 ms` steady-state stall.
6. **Hardware Verification & Parity Suites:**
   ```bash
   make run-m1    # Silicon gate, W4 simd_shuffle LUT, Dual-AMX, QD8 NVMe ring
   make run-m2    # Chebyshev-SVD AdaLN, FP64 block parity, Tri-Si Dense/SVG-EAR & W8 parity
   make run-ane   # Direct ANE dynamic MIL matmul + exact dense attention spike & Tri-Silicon bench
   ```
   Layout, rotary positions, row packing, and noise mixing for `fl2va` keyframes are checked against diffusers by `tools/parity/check_keyframe_layout.py` (fitting and encoding live in `tools/h3_keyframes.py`).

---

## Trio: Any Model on All Three Engines

This engine was written by hand for one video model. [Trio](https://github.com/blakesabatinelli/trio) does the same for any model that is written down once: a small language that says what one attention head and one feed-forward unit do, and a compiler and runtime that share the work between the GPU, AMX and the Neural Engine. The first use is language models on a laptop. A 27B model with ternary weights reads prompts 2.9× as fast as in MLX on the same M1 Pro.

Trio is developed in the folder [`trio/`](trio/) of this repository and published on its own at the link above. `trio/run_trio.sh` compares it with this engine on real layers of the video model.
