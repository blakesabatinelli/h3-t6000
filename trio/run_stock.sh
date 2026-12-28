#!/usr/bin/env bash
# How much faster is Trio than mlx_lm as it is, on this Mac, right now? The same two questions, a short one and one about 6,000 tokens of text,
# in turns: MLX, Trio, Trio, MLX. About 8 minutes. Close the chat and OpenCode before, and other large programs. Not right after a start: then macOS
# needs the memory itself for some minutes. The first time it downloads the model, 8.4 GB for Loyal 6GB, and the small layer that guesses words, 0.2 GB.
#
#   ./run_stock.sh                      LoyalAI's 27B model for the Mac
#   ./run_stock.sh MODEL
#   ./run_stock.sh MODEL trio          only Trio, after something has changed; MLX's numbers are the last ones. 3 minutes
#   TOKENS=20000 ./run_stock.sh         a longer text, as in a long talk with OpenCode; about 20 minutes
. "$(dirname "$0")/test/common.sh"
MODEL=${1:-netprojects/Loyal-6GB-MLX}
results "$(basename "$MODEL")"; alone; library; machine; here "$MODEL"
[ "$2" = trio ] || rm -f "$OUT"/stock_*.json
: > "$OUT/stock.txt"
export PIECE=2048
turn() {   # WHO NUMBER
    local try
    for try in 1 2 3; do
        py test/stock.py "$1" "$MODEL" "$2" 2>&1 | calm | tee -a "$OUT/stock.txt"
        case ${PIPESTATUS[0]} in
            0)  return ;;
            75) echo "== stopped, so that this Mac can move again. Close some programs, then start it once more =="; exit 75 ;;
            76) [ "$1" = stock ] && [ $PIECE -gt 128 ] && PIECE=$((PIECE / 4)) || return ;;      # from now on MLX reads in smaller pieces
        esac
        [ $try = 3 ] || sleep 10
    done
}
[ "$2" = trio ] || turn stock 1
turn trio 2; turn trio 3
[ "$2" = trio ] || turn stock 4
echo; py test/stock.py report | tee -a "$OUT/stock.txt"
echo "== done =="
