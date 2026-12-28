#!/usr/bin/env bash
# Two questions about this Mac that decided how Trio writes, about 3 minutes. No model is loaded, nothing is changed or downloaded; it takes
# at most 1 GB of memory. Close the chat and OpenCode before, or they share the chip.
#
#   products    multiplying with half the tables, for 1 to 64 words at once
#   flags       how fast the GPU and the CPU can hand something to each other in the middle of the work
#
#   ./run_speed.sh                      both
#   ./run_speed.sh flags                one of them
. "$(dirname "$0")/test/common.sh"
results speed; alone; machine
py test/speed.py "$@" 2>&1 | tee "$OUT/speed.txt"
echo "== done =="
