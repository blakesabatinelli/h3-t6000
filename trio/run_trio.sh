#!/usr/bin/env bash
# Trio with the layers of a video model, shared freely between the GPU, the CPU's matrix unit and the Neural Engine. Is every answer
# right, and how fast is it next to the engine that was written for this model by hand?
#
#   1  small made-up layers on every set of engines, against the exact answer       1 minute
#   2  real layers with real states from a clip, against the exact answer           1 minute
#   3  time per layer for 5.2, 3 and 1.6 second clips, one and two shots at once    3 minutes
#   4  other settings, to find better ones                                          3 minutes
#   5  language model layers reading a prompt, next to MLX                          2 minutes
#
# Needs h3-t6000 with its models: https://github.com/blakesabatinelli/h3-t6000, the folder above this one or H3_T6000=its folder.
# Plugged in, other apps closed. Waits if a render is running. Finished parts are kept, so it can be stopped and started again.
#   ./run_trio.sh
#   REPORT=1 ./run_trio.sh      only print the results so far
#   AGAIN=1 ./run_trio.sh       forget earlier results first
. "$(dirname "$0")/test/common.sh"; results video; T=test/on_mac.py
export H3_T6000="${H3_T6000:-$(cd .. && pwd)}"
if [ "${REPORT:-0}" = "1" ]; then py $T report; exit; fi
for f in tools/parity/parity_real_block.py models/minimax_h3_dit_w8_8step.h3m1 models/_parity/spectrum/step0/tri/s0_b24_h_in.f32; do [ -s "$H3_T6000/$f" ] || { echo "Missing: $H3_T6000/$f. This test needs h3-t6000 with its models; the states of real layers come from its tools/parity/run_spectrum.sh"; exit 1; }; done
[ "${AGAIN:-0}" = "1" ] && for p in small real time tune llm; do [ -f "$OUT/$p.done" ] && mv "$OUT/$p.done" "$OUT/$p.before"; done
if ! free; then
    echo "== something else is running on all engines; this starts by itself when that is done. Leave this window open. =="
    until free; do until free; do sleep 15; done; sleep 20; done
fi
library; machine
trap 'echo; echo "== stopped; finished parts are kept, run it again to go on =="; exit 130' INT TERM

part() {   # part NAME command...    once; everything it says stays in NAME.txt
    local name=$1; shift
    [ -f "$OUT/$name.done" ] && { echo "  (done before)"; return 0; }
    "$@" 2>&1 | tee "$OUT/$name.txt"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" = 0 ]; then date > "$OUT/$name.done"; else echo "== $name: something is not right (exit $rc); going on =="; fi
}
echo "== 1/5 made-up layers on every set of engines =="; part small py $T small
echo "== 2/5 real layers against the exact answer =="; part real py $T real
echo "== 3/5 time per layer =="; part time py $T time 11072 6912 4160
echo "== 4/5 other settings =="; part tune py $T tune
echo "== 5/5 language model layers, next to MLX =="; part llm py $T llm 2048 8192
echo
py $T report | tee "$OUT/report.txt"
echo "== done =="
