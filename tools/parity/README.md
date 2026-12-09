# Real-weight block parity

Measures how far one real MiniMax-H3 transformer block, as `h3_t6000` runs it, is from the reference
model, and which part of the engine the gap comes from.

The existing suite (`make run-m2`) checks the kernels against an FP64 reference on **synthetic** weights
at 128 tokens. This test uses the **real** container, the **real** hidden states the engine saw, and the
**original BF16 weights** from `MiniMaxAI/MiniMax-H3` as the reference.

## Run it

```bash
tools/parity/run_parity.sh
```

That does three things:

1. `selftest` - no model files. Runs the real packer at toy size on synthetic weights and checks this
   tool's container reader, LoRA merge, rotary tables and block math against the packer and against the
   diffusers `MiniMaxH3TransformerBlock` class.
2. Installs the dump hook in `src/h3_runner.mm` (`install_hook.py`) and rebuilds.
3. Runs the encoder and `h3_t6000` twice (tri-silicon, then `--no-ane`) at 384x256, 39 frames, 4 steps,
   dumps block 0 at step 1, downloads the one original shard that holds block 0, and compares.

Cost: one ~5 GiB shard download per block (kept in `models/_parity/hf_cache/` so reruns are free),
about 4 GiB of RAM for the compare, a couple of minutes. Everything it writes is under `models/_parity/`,
which `.gitignore` already covers.

More blocks, or another step:

```bash
BLOCKS=0,24,49 STEP=1 tools/parity/run_parity.sh
```

Other containers: pass the container and the LoRA it was packed with, plus its sampling settings, e.g.

```bash
tools/parity/run_parity.sh --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --turbo-lora models/lora/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors --steps 8 --shift-v 12
```

If the LoRA is the wrong one, the weight SQNR table says so.

50-layer tri-silicon vs dual-silicon divergence on real weights, no download needed:

```bash
UV="uv run --with numpy --with tokenizers"
$UV tools/parity/parity_real_block.py dump --step 0 --blocks 49 --out models/_parity/tri_dual
$UV tools/parity/parity_real_block.py diverge models/_parity/tri_dual/tri models/_parity/tri_dual/dual
```

## Reading the output

Per dumped block:

- **Rotary tables vs official layout** - the engine's RoPE cos/sin rows against the diffusers layout
  code. Should say PASS.
- **Weight SQNR** - each matrix in the container against the original (with the LoRA merged the way the
  packer does it). 4-bit Lloyd-Max on Gaussian weights gives about 20.5 dB; 8-bit about 45 dB.
- **AdaLN table** - the modulation table the engine used against the exact full-rank projection, next
  to what the container's rank-r INT8 data should give and to the reference's own bfloat16 rounding.
- **The main table.** Each cell is the relative L2 error of the block *update* (`h_out - h_in`) and the
  cosine between the two updates. Errors are reported on the update because the residual stream is
  huge compared with one block's contribution; an error relative to `h_out` would look tiny no matter what.

| row | what it isolates |
| --- | --- |
| `E  vs R0` | everything: the engine against the reference |
| `R1 vs R0` | weight quantization alone |
| `R2 vs R1` | the AdaLN rank-r INT8 collapse alone |
| `E  vs R2` | kernel numerics alone: FP16 GPU / AMX / ANE paths, BFP scaling, masking |
| `B1 vs R0` | for scale: the reference with every intermediate inside the block rounded to bfloat16 |
| `B2 vs R0` | for scale: the same plus a bfloat16 residual stream, which is what the released model runs |

`R0` = reference math, original weights, exact AdaLN. `R1` = reference math, container weights, exact
AdaLN. `R2` = reference math, container weights, the engine's AdaLN table. `E` = what `h3_t6000` wrote.

With two runs, a last table gives the divergence between them at each dumped point.

## What this does not tell you

- It is one block, conditioned on the engine's own input to that block. It is not an end-to-end
  fidelity number for 50 layers times N steps, and not a perceptual metric.
- The reference is float32 arithmetic on the BF16 weights. The released model computes in bfloat16;
  `B1`/`B2` estimate that noise, they do not replicate it.
- `E` rows assume dense attention. The tool warns if the dumped block ran sparse.
- The text encoder and the VAEs are not covered.

## Removing the hook

```bash
uv run tools/parity/install_hook.py --uninstall && make build/h3_t6000
```

The hook is inert unless `h3_t6000` is started with `--parity-dir`.
