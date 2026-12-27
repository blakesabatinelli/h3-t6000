#!/usr/bin/env bash
# How often is the small layer right that guesses the next words, and how long does the first word take after reading? 4 minutes.
# The first time it downloads the layer: mlx-community/Qwen3.8-27B-MTP-4bit from Hugging Face, 239 MB.
#   ./run_guess.sh                      LoyalAI's 27B model for the Mac
#   ./run_guess.sh MODEL
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}; [ $# -gt 0 ] && shift
results "$(basename "$MODEL")"; alone; library; machine
py test/guess.py "$MODEL" "$@" 2>&1 | calm | tee "$OUT/guess.txt"
echo "== done =="
