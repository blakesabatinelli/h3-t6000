#!/usr/bin/env bash
# Faster writing: a step of the model in few GPU programs, and the processor computes a part of every product while the GPU computes the rest. This finds
# out how to do that best on this Mac, keeps it in build/ways.json, and compares with before. About 5 minutes; nothing is downloaded.
#
#   1  no model yet: the fastest way to look back in a long talk                                                                       half a minute, only once
#   2  with the model: how much of a product should be the processor's? Are the words the same as before, and how fast do they come?    4 minutes
#
# Close the chat and OpenCode before, or they share the chip.
#   ./run_fast.sh                       LoyalAI's 27B model for the Mac
#   ./run_fast.sh MODEL
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}; [ $# -gt 0 ] && shift
results fast; alone; machine
knows() { grep -qs "\"$1\"" build/ways.json; }
knows recall || { echo "== 1/2 how to look back =="; py test/search.py --keep recall 2>&1 | calm | tee "$OUT/search.txt"; }
echo "== 2/2 $MODEL =="; py test/fast.py "$MODEL" "$@" 2>&1 | calm | tee "$OUT/fast.txt"
echo "== done =="
