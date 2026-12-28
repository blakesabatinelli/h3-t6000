#!/usr/bin/env bash
# What people ask a model on their own Mac: 24 questions of seven kinds, from new code to letters. How long until the first word, and how fast do the others
# come? About 4 minutes. Close the chat and OpenCode before, or they share the chip.
#   ./run_answers.sh                      LoyalAI's 27B model for the Mac
#   ./run_answers.sh MODEL [--questions 24] [--words 300] [--likeliest]
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}; [ $# -gt 0 ] && shift
results answers; alone; machine
py test/answers.py "$MODEL" "$@" 2>&1 | calm | tee "$OUT/answers.txt"
echo "== done =="
