#!/usr/bin/env bash
# A/B for the HOLO-BIT side-car: same prompt, same seed, same session, side-car off then on.
# The side-car replaces 70% of the linear math with a low-rank part plus a 1-bit / ternary residual.
# It is switched on automatically whenever <model>.h3bt sits next to <model>.h3m1, so this compares
#   exact    Mode A, exact dense attention, --no-holobit   (the engine as it was)
#   holobit  Mode A, exact dense attention, side-car on    (the new default)
# on two prompts: the dog shot used for every earlier test, and the people shot (faces).
# About 13 minutes per prompt, 26 in all. Run on the Mac that has the models, plugged in, low power
# mode off, with no other render going. The display is held awake during renders.
#
#   bash tools/parity/run_holobit_ab.sh
#   SETS="people" bash tools/parity/run_holobit_ab.sh          # one prompt only
#   DIT=models/minimax_h3_dit_w8_8step.h3m1 STEPS=8 SHIFT=12.0 OUT=models/_parity/holobit_w8 \
#       bash tools/parity/run_holobit_ab.sh                     # the W8 model, once its side-car is packed
#   FORCE=1 bash tools/parity/run_holobit_ab.sh                 # redo renders that already exist
#
# Writes models/_parity/holobit/<set>/{exact,holobit}/clip.mp4, pair.mp4 (exact left, side-car right),
# scores.txt (frame-by-frame against exact), compare.txt (sharpness, motion, detail by band) and
# models/_parity/holobit/report.txt. No source files are changed.
set -o pipefail
cd "$(dirname "$0")/../.."

OUT="${OUT:-models/_parity/holobit}"
SETS="${SETS:-dog people}"
DIT="${DIT:-models/minimax_h3_dit.h3m1}"
STEPS="${STEPS:-4}"; SHIFT="${SHIFT:-6.0}"
WIDTH="${WIDTH:-640}"; HEIGHT="${HEIGHT:-384}"; FRAMES="${FRAMES:-124}"; SEED="${SEED:-42}"
# tokenizers is held below 1.0: 1.0.0 (released 2026-12-15) removed Tokenizer.encode, which tools/h3_generate.py calls.
UV=(uv run --with torch --with diffusers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow)
UVN=(uv run --with numpy)

SIDE="${DIT%.h3m1}.h3bt"
if [ ! -s "$DIT" ]; then echo "Model not found: $DIT"; exit 1; fi
if [ ! -s "$SIDE" ]; then echo "No side-car at $SIDE, so there is nothing to compare. Pack it first (see the README)."; exit 1; fi

prompt_file() {
    case "$1" in
        dog)    echo "models/_parity/gates/prompt.txt" ;;
        people) echo "models/_parity/validate/p3/prompt.txt" ;;
        *)      echo "" ;;
    esac
}

if pgrep -f 'run_gates\.sh|run_validate\.sh|gates_render\.py|h3_generate\.py|build/h3_t6000|build/h3_vae_dec|build/h3_qwen3_enc' >/dev/null 2>&1; then
    echo "A render is still running. Wait for it to finish, then run this again."; exit 1
fi
trap 'echo; echo "== interrupted =="; exit 130' INT TERM

echo "== build =="
make build/h3_t6000 build/h3_qwen3_enc build/h3_vae_dec build/h3_kernels.metallib || { echo "build failed"; exit 1; }
mkdir -p "$OUT"
# Check the Python side before any render: a broken package should stop this in seconds, not 13 minutes in.
echo "== python environment =="
"${UV[@]}" python3 -c '
import sys
try:
    import numpy, tokenizers, torch, diffusers
    from tokenizers import Tokenizer
    from diffusers import AutoencoderKLMiniMaxH3Audio
    n = len(Tokenizer.from_file("models/tokenizer/tokenizer.json").encode("a short test prompt", add_special_tokens=False).ids)
    assert n > 0
except Exception as exc:
    print("environment check failed:", repr(exc)); sys.exit(1)
print("ok: tokenizers", tokenizers.__version__, "| torch", torch.__version__, "| diffusers", diffusers.__version__, "| numpy", numpy.__version__)
' || { echo "== the Python environment is not usable; nothing was rendered =="; exit 1; }
if command -v pmset >/dev/null 2>&1; then
    echo "== power: $(pmset -g batt 2>/dev/null | head -1 | sed "s/Now drawing from //") | low power mode: $(pmset -g 2>/dev/null | awk '/lowpowermode/ {print $2}') (0 = off) =="
fi

render() {  # render <dir> <prompt> <take>
    local d="$1/$3" prompt="$2" take="$3" extra=""
    mkdir -p "$d"
    if [ "${FORCE:-0}" != "1" ] && [ -s "$d/clip.mp4" ] && [ -s "$d/video_latents.bin" ] && [ -s "$d/video_rgb24.raw" ]; then
        echo "== $take: already rendered, kept (FORCE=1 to redo) =="; return 0
    fi
    rm -f "$d/clip.mp4"
    if [ "$take" = "exact" ]; then extra="--no-holobit"; fi
    echo "== $take: --mode A --dense-attn $extra =="
    # shellcheck disable=SC2086
    caffeinate -di "${UV[@]}" tools/parity/gates_render.py --keep "$d" --prompt "$prompt" --out "$d/clip.mp4" \
        --width "$WIDTH" --height "$HEIGHT" --frames "$FRAMES" --seed "$SEED" --dit "$DIT" --steps "$STEPS" --shift-v "$SHIFT" \
        --mode A --dense-attn $extra 2>&1 | tee "$d/log.txt"
    if [ ! -s "$d/clip.mp4" ]; then echo "== $take: FAILED (see $d/log.txt), continuing =="; return 0; fi
    # Check that the side-car was really off for 'exact' and really on for 'holobit'.
    local on=0
    if tr '\r' '\n' < "$d/log.txt" | grep -q "HOLO-BIT SBDR"; then on=1; fi
    if [ "$take" = "exact" ] && [ "$on" = "1" ]; then echo "== exact: WARNING: the log shows the side-car was ON. This render is not the exact baseline =="; fi
    if [ "$take" = "holobit" ] && [ "$on" = "0" ]; then echo "== holobit: WARNING: the log does not show the side-car loading. This render may be exact =="; fi
    # A dense full-size 4-step-model step is about 81 s on this machine when nothing else is going on.
    local slow
    slow=$(tr '\r' '\n' < "$d/log.txt" | awk -F'|' '/Step [0-9]+\/[0-9]+/ { s=$4; gsub(/[ s]/,"",s); if ($3 ~ /S= *9408 \(topk= *0\)/ && s+0 > 100) n++ } END { print n+0 }')
    if [ "${slow:-0}" -gt 0 ]; then
        echo "== $take: WARNING: $slow step(s) ran far slower than normal (machine throttled or busy). The clip is valid, the timing is not =="
    fi
}

for s in $SETS; do
    pf="$(prompt_file "$s")"
    if [ -z "$pf" ] || [ ! -s "$pf" ]; then echo "== $s: no prompt file ($pf), skipped =="; continue; fi
    d="$OUT/$s"
    mkdir -p "$d"
    prompt="$(cat "$pf")"
    printf '%s\n' "$prompt" > "$d/prompt.txt"
    echo "==== $s: ${prompt:0:110}... ===="
    render "$d" "$prompt" exact
    render "$d" "$prompt" holobit
    if [ -s "$d/exact/video_latents.bin" ] && [ -s "$d/holobit/video_latents.bin" ]; then
        "${UVN[@]}" tools/parity/score_gates.py "$d" --width "$WIDTH" --height "$HEIGHT" --ref exact --only exact,holobit \
            --report "$d/scores.txt" || true
        "${UVN[@]}" tools/parity/compare_takes.py "$d" --a exact --b holobit --width "$WIDTH" --height "$HEIGHT" \
            --label "$s (seed $SEED): side-car on vs off" --report "$d/compare.txt" || true
    fi
    if [ -s "$d/exact/clip.mp4" ] && [ -s "$d/holobit/clip.mp4" ]; then
        ffmpeg -y -loglevel error -i "$d/exact/clip.mp4" -i "$d/holobit/clip.mp4" -filter_complex \
            "[0:v]drawtext=text='exact':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6[a];[1:v]drawtext=text='side-car on':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6[b];[a][b]xstack=inputs=2:layout=0_0|${WIDTH}_0:fill=black[v]" \
            -map "[v]" -map 1:a? -c:v h264_videotoolbox -b:v 20M -pix_fmt yuv420p -c:a copy -shortest "$d/pair.mp4" 2>/dev/null \
        || ffmpeg -y -loglevel error -i "$d/exact/clip.mp4" -i "$d/holobit/clip.mp4" -filter_complex \
            "[0:v][1:v]xstack=inputs=2:layout=0_0|${WIDTH}_0:fill=black[v]" \
            -map "[v]" -map 1:a? -c:v h264_videotoolbox -b:v 20M -pix_fmt yuv420p -c:a copy -shortest "$d/pair.mp4" \
        || echo "could not build $d/pair.mp4; the clips are in $d/exact and $d/holobit"
        [ -s "$d/pair.mp4" ] && echo "pair: $d/pair.mp4  (exact left, side-car right; audio is the side-car take's)"
    fi
done

echo "==== all sets ===="
: > "$OUT/report.txt"
for s in $SETS; do
    for f in "$OUT/$s/scores.txt" "$OUT/$s/compare.txt"; do
        if [ -s "$f" ]; then cat "$f" >> "$OUT/report.txt"; echo >> "$OUT/report.txt"; fi
    done
done
cat "$OUT/report.txt"
echo "== done: $OUT/report.txt =="
