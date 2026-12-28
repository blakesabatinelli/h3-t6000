#!/usr/bin/env bash
# The Mac looks for its fastest way to multiply a few rows with a matrix, and keeps it: from then on the models use it. About 6 minutes,
# made-up weights, nothing is downloaded. The result is one small file, build/ways.json; without it the models use what was measured on
# an M1 Pro.
#   ./run_search.sh
#   ./run_search.sh waits       what does the GPU wait for in such a product? And only 1, 2 and 4 rows. 3 minutes
. "$(dirname "$0")/test/common.sh"
if [ "$1" = waits ]; then results waits; alone; machine; py test/waits.py 2>&1 | calm | tee "$OUT/waits.txt"; py test/search.py --keep quick 2>&1 | calm | tee "$OUT/quick.txt"; echo "== done =="; exit; fi
results search; alone; machine
py test/search.py --keep 2>&1 | tee "$OUT/search.txt"
echo "== done =="
