#!/usr/bin/env bash
# A real language model on all three engines of this Mac: is what Trio reads right, and how fast is it next to MLX?
#
#   1  small made-up layers on every set of engines, against the exact answer        20 seconds
#   2  the model as it is and with five weights in a byte, read on every set of
#      engines, 2,048 tokens, shorter ones, and writing                             4 minutes
#
# Plugged in, other apps closed: the model below needs most of 16 GB. It is downloaded the first time, 8.3 GB.
#   ./run_model.sh                      LoyalAI's 27B model for the Mac
#   ./run_model.sh MODEL                another one
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}; [ $# -gt 0 ] && shift
results "$(basename "$MODEL")"; alone; library; machine
echo "== 1/2 made-up layers on every set of engines =="; py test/on_mac.py small 2>&1 | tee "$OUT/small.txt"
echo "== 2/2 $MODEL =="; py test/model.py "$MODEL" "$@" 2>&1 | calm | tee "$OUT/model.txt"
echo "== done =="
