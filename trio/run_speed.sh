#!/usr/bin/env bash
# What could make writing faster still? Two tests, about 6 minutes. Nothing is changed or downloaded. Close the chat and OpenCode before.
#
#   1  products with half the tables, against what the models use now: made-up weights                     3 minutes
#   2  how much work should wait in the GPU's queue: the real model, started four times                    3 minutes
#
#   ./run_speed.sh                      LoyalAI's 27B model for the Mac
#   ./run_speed.sh MODEL
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}
results "$(basename "$MODEL")"; alone; machine
echo "== 1/2 half the tables =="; py test/search.py signed 2>&1 | tee "$OUT/signed.txt"
echo "== 2/2 the queue =="; : > "$OUT/queue.txt"
for ops in 50 200 100 400; do MLX_MAX_OPS_PER_BUFFER=$ops MLX_MAX_MB_PER_BUFFER=1000 py test/queue_.py "$MODEL" 2>&1 | calm | tee -a "$OUT/queue.txt"; done
echo "== done =="
