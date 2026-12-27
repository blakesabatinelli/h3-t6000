#!/usr/bin/env bash
# The Mac looks for its fastest way to multiply a few rows with a matrix, and keeps it: from then on the models use it. About 4 minutes,
# made-up weights, nothing is downloaded. The result is one small file, build/ways.json; without it the models use what was measured on
# an M1 Pro.
#   ./run_search.sh
. "$(dirname "$0")/test/common.sh"; results search
alone; machine
py test/search.py --keep 2>&1 | tee "$OUT/search.txt"
echo "== done =="
