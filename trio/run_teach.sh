#!/usr/bin/env bash
# Teaches the small layer that guesses words what this very model would say (teach.py): better guesses, more words a step, and the same answers as before,
# because the model still checks every one. Something for a night: first the model answers many questions, then the small layer learns from that. Last, in
# a few seconds: which words are frequent (few.py)? 0 0: only that.
#
#   ./run_teach.sh MINUTES_TO_WRITE MINUTES_TO_LEARN [MODEL]        for example 180 300
#
# Nothing is downloaded. The answers need 10 KB a word (build/lessons/), 200,000 words are 2 GB; afterwards they can go. Started again, it goes on.
. "$(dirname "$0")/test/common.sh"
WRITE=${1:-180} LEARN=${2:-300} MODEL=${3:-netprojects/Loyal-6GB-MLX}
shift; shift; [ $# -gt 0 ] && shift
results teach; alone; machine
[ "$WRITE" -gt 0 ] && { echo "== 1/3 the model writes, $WRITE minutes =="; py teach.py collect "$MODEL" --minutes "$WRITE" 2>&1 | calm | tee -a "$OUT/collect.txt"; }
[ "$LEARN" -gt 0 ] && { echo "== 2/3 the small layer learns, $LEARN minutes =="; py teach.py ask "$MODEL" 2>&1 | calm | tee -a "$OUT/collect.txt"; py teach.py learn "$MODEL" --minutes "$LEARN" "$@" 2>&1 | calm | tee -a "$OUT/learn.txt"; }
echo "== 3/3 which words are frequent? =="; py teach.py words "$MODEL" 2>&1 | calm | tee -a "$OUT/learn.txt"
echo "== done =="
