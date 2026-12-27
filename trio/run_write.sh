#!/usr/bin/env bash
# Writing with guesses: the model checks up to four words in one step. Are they still its own words, and how fast is it? About 6 minutes.
#
#   1  the fastest way to choose among all words of the model for several places at once; the result is kept in build/ways.json           1 minute
#   2  the same scores and words as one at a time? How long do the parts of a step take? Six questions, and a text that repeats itself    5 minutes
#
# Close the chat before. The guesses come from a small layer that ./run_guess.sh downloads; without it only from the text itself.
#   ./run_write.sh                      LoyalAI's 27B model for the Mac
#   ./run_write.sh MODEL
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}; [ $# -gt 0 ] && shift
results "$(basename "$MODEL")"; alone; machine
echo "== 1/2 choosing among all words =="; py test/search.py once --keep 2>&1 | tee "$OUT/once.txt" || { echo "== not right =="; exit 1; }
echo "== 2/2 writing with $MODEL =="; py test/write.py "$MODEL" "$@" 2>&1 | calm | tee "$OUT/write.txt"
echo "== done =="
