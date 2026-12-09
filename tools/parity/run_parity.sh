#!/usr/bin/env bash
# Real-weight block parity for h3-t6000, end to end. Run on the Mac that has the models.
#
#   tools/parity/run_parity.sh                   # block 0, step 1, tri-silicon and dual-silicon
#   BLOCKS=0,24,49 tools/parity/run_parity.sh    # more blocks; each needs its ~5 GiB original shard on disk
#   STEP=0 tools/parity/run_parity.sh            # a different denoising step (0-based)
#
# Anything after the script name is passed to `parity_real_block.py all`, e.g.
#   tools/parity/run_parity.sh --modes dual --json /tmp/parity.json
#
# See tools/parity/README.md for how to read the output.
set -euo pipefail
cd "$(dirname "$0")/../.."

BLOCKS="${BLOCKS:-0}"
STEP="${STEP:-1}"
UV=(uv run --with numpy --with torch --with diffusers --with transformers --with tokenizers --with huggingface_hub --with hf-xet)

echo "== 1/3  self-test (no model files; checks this tool against the packer and the diffusers block) =="
"${UV[@]}" tools/parity/parity_real_block.py selftest

echo "== 2/3  install the dump hook and rebuild =="
"${UV[@]}" tools/parity/install_hook.py
make build/h3_t6000 build/h3_qwen3_enc build/h3_kernels.metallib

echo "== 3/3  dump from the engine, then compare against the reference =="
"${UV[@]}" tools/parity/parity_real_block.py all --blocks "$BLOCKS" --step "$STEP" "$@"
