#!/usr/bin/env bash
# Ternary weights on the GPU: look sums up, shuffle them, or multiply? One minute, made-up weights, nothing is downloaded.
#   ./run_ternary.sh
. "$(dirname "$0")/test/common.sh"; results ternary
alone; machine
py test/ternary.py 2>&1 | tee "$OUT/ternary.txt"
echo "== done =="
