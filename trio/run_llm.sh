#!/usr/bin/env bash
# Trio as an engine for language models: is it right on this chip, and how fast does it read?
#
#   1  how small a product may be before the Neural Engine loses it                 10 seconds
#   2  small made-up layers on every set of engines, against the exact answer       20 seconds
#   3  the layers of an 8B model reading 2,048 and 8,192 tokens, next to MLX         2 minutes
#
# Plugged in, other apps closed. Nothing is downloaded except mlx-lm if it is not there yet; the weights are made up.
#   ./run_llm.sh
. "$(dirname "$0")/test/common.sh"; results llm; T=test/on_mac.py
alone; library; machine
echo "== 1/3 how the Neural Engine treats small numbers =="; py $T numbers 2>&1 | tee "$OUT/numbers.txt"
echo "== 2/3 made-up layers on every set of engines =="; py $T small 2>&1 | tee "$OUT/small.txt"
echo "== 3/3 the layers of an 8B model, next to MLX =="; py $T llm 2048 8192 2>&1 | tee "$OUT/llm.txt"
echo
py $T report | tee "$OUT/report.txt"
echo "== done =="
