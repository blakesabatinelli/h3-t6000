#!/usr/bin/env bash
# Activation-spectrum test for h3-t6000: can the linear layers be run on fewer token rows?
# Run on the Mac that has the models, with no render going.
#
#   bash tools/parity/run_spectrum.sh                      # steps 0 and 3, blocks 2,24,46, full 640x384 124-frame clip
#   STEPS="3" BLOCKS=24 bash tools/parity/run_spectrum.sh  # quick look: one step, one block
#
# What it does:
#   1. Installs the parity dump hook in src/h3_runner.mm (inert unless --parity-dir is passed) and rebuilds.
#   2. For each step in STEPS, runs the encoder + h3_t6000 (4-step W4, exact dense) and dumps the chosen blocks.
#   3. Runs tools/parity/spectrum_probe.py on the dumps.
#   4. Removes the hook again and rebuilds, unless it was already installed before this script ran.
#
# Everything it writes is under models/_parity/spectrum/ (about 0.4 GB per dumped block). Report:
#   models/_parity/spectrum/report.txt   (and report.json)
set -euo pipefail
cd "$(dirname "$0")/../.."

BLOCKS="${BLOCKS:-2,24,46}"
STEPS="${STEPS:-0 3}"
OUT="${OUT:-models/_parity/spectrum}"
UV=(uv run --with numpy --with tokenizers)

HOOK_WAS_INSTALLED=0
if grep -q 'h3_parity_dump.h' src/h3_runner.mm; then HOOK_WAS_INSTALLED=1; fi
cleanup() {
    if [ "$HOOK_WAS_INSTALLED" = "0" ]; then
        echo "== removing the dump hook and rebuilding =="
        "${UV[@]}" tools/parity/install_hook.py --uninstall || true
        make build/h3_t6000 || true
    fi
}
trap cleanup EXIT

echo "== 1/3  install the dump hook and rebuild =="
"${UV[@]}" tools/parity/install_hook.py
make build/h3_t6000 build/h3_qwen3_enc build/h3_kernels.metallib

echo "== 2/3  dump blocks $BLOCKS at step(s) $STEPS (one full 4-step run per step) =="
RUNS=()
for s in $STEPS; do
    "${UV[@]}" tools/parity/parity_real_block.py dump \
        --height 384 --width 640 --frames 124 --steps 4 --shift-v 6.0 --shift-a 3.0 --seed 42 \
        --step "$s" --blocks "$BLOCKS" --modes tri --out "$OUT/step$s"
    RUNS+=("$OUT/step$s/tri")
done

echo "== 3/3  measure =="
"${UV[@]}" tools/parity/spectrum_probe.py "${RUNS[@]}" --report "$OUT/report.txt" --json "$OUT/report.json"
echo "== done: $OUT/report.txt =="
