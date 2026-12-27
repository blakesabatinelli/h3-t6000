#!/usr/bin/env bash
# The comparison the paper needs: how much faster is a block of the real model on the GPU alone, on GPU + AMX, on GPU + Neural
# Engine, and on all three?
#
# One render of the real model per clip length. Its blocks take turns in random order through eight combinations: the four sets of
# processors, each with and without waiting for one another after every slab. So heat and other programs hit all eight alike, and
# GPU-only gets the better schedule too. In the first step every tenth block also runs in all four sets from the same input, to
# measure how far apart the results are. Full attention up to 5 seconds (same math in every set), the film's sparse attention at 10.
#
#   frames   124 = 5 s    73 = 3 s    39 = 1.6 s    243 = 10 s        about 9, 5, 2 and 15 minutes
#
# If a render, the overlap test or the shot queue is running, this waits for it. Plugged in, other apps closed. No video is made,
# and nothing in src/, build/ or the film is changed: the patch is built in a copy, build/processors. Finished lengths are kept.
#   bash tools/parity/run_processors.sh
#   FRAMES="124" bash tools/parity/run_processors.sh      only one length
#   REPORT=1 bash tools/parity/run_processors.sh          only print the results so far
set -o pipefail
cd "$(dirname "$0")/../.." || exit 1
FRAMES="${FRAMES:-124 73 39 243}"
DIT="${DIT:-models/minimax_h3_dit_w8_8step.h3m1}"; PATCH=tools/parity/processors.patch; W=build/processors; OUT=models/_parity/processors
IN="${IN:-models/_parity/render}"; MLIB=build/h3_kernels.metallib
report() { python3 tools/parity/processors_report.py "$OUT" | tee "$OUT/report.txt"; }
if [ "${REPORT:-0}" = "1" ]; then report; exit; fi
[ -s "$IN/keyframes.bin" ] || { cat <<EOF
Missing: the working files of a render with a first frame, 704x384, in $IN. Any picture and prompt will do:
  uv run --with 'torch<2.16' --with diffusers --with transformers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow \\
    tools/parity/gates_render.py --keep $IN --prompt "..." --first-frame FILE --width 704 --height 384 --frames 124 --dit $DIT --steps 8 --shift-v 12.0 --mode A --out clip.mp4
EOF
exit 1; }
for f in "$DIT" "$PATCH" tools/parity/processors_report.py "$IN/prompt_embeds.bin" "$IN/keyframes.bin" "$IN/text_tags.bin" Makefile; do [ -s "$f" ] || { echo "Missing: $f"; exit 1; }; done
for n in $FRAMES; do case "$n" in 39|56|73|90|107|124|141|158|175|192|209|226|243) ;; *) echo "The model cannot make $n frames (use 39 73 124 243)."; exit 1 ;; esac; done
busy() { pgrep -f 'h3_generate\.py|gates_render\.py|film/film\.py|build/h3_t6000|build/h3_vae_dec|build/h3_qwen3_enc|build/h3_upscale|parity/(render_film|render_fixed|redo_shots|run_overlap)\.sh' >/dev/null 2>&1; }
WATCH=""
trap 'kill "$WATCH" 2>/dev/null' EXIT
trap 'echo; echo "== stopped; finished lengths are kept, run it again to go on =="; exit 130' INT TERM
if busy; then
    echo "== something else is rendering; this starts by itself when that is done. Leave this window open. =="
    while busy; do while busy; do sleep 15; done; sleep 20; done   # clear twice in a row, 20 s apart
fi

echo "== build a patched copy in $W =="
mkdir -p "$W/build" "$OUT" && rm -rf "$W/src" && cp -R src "$W/src" && cp Makefile "$W/Makefile" || exit 1
patch -p1 -s -f --dry-run -d "$W" < "$PATCH" >/dev/null || { echo "The patch does not fit the current src/. Nothing was built or run."; exit 1; }
patch -p1 -s -f -d "$W" < "$PATCH" || exit 1
KEEP=(); GOALS="$MLIB"   # no GPU kernel changes, so Apple's Metal compiler is not needed
if [ -s "$MLIB" ] && [ -z "$(find src/kernels -name '*.metal' -newer "$MLIB")" ]; then
    cp "$MLIB" "$W/$MLIB" || exit 1; KEEP=(-o "$MLIB"); GOALS=""; echo "(using the GPU kernels already built)"
fi
rm -f "$W/build/h3_t6000"
make -C "$W" ${KEEP[@]+"${KEEP[@]}"} build/h3_t6000 $GOALS || { echo "== build failed; your files are untouched =="; exit 1; }
if command -v pmset >/dev/null 2>&1; then echo "== $(pmset -g batt 2>/dev/null | head -1) =="; fi
{ sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize hw.model; date; } > "$OUT/machine.txt" 2>/dev/null
# Once a minute: the busiest programs, and anything that may be using the Neural Engine.
( while :; do date '+%a %H:%M'; ps -Aceo pcpu,comm 2>/dev/null | sort -rn | awk 'NR <= 6 || (tolower($0) ~ /analysis|aned|anecompiler|inference|intelligence|photo|speech|siri/ && $1 > 0)'; sleep 60; done ) >> "$OUT/busy.txt" 2>/dev/null & WATCH=$!

for n in $FRAMES; do
    log="$OUT/frames_$n.txt"
    [ -s "$log" ] && { echo "== $n frames: already done (delete $log to redo it) =="; continue; }
    if [ "$n" -gt 124 ]; then steps=3; att="--sparse-pct 25 --dense-steps 0"; else steps=4; att="--dense-attn"; fi
    echo; echo "== $n frames, $steps steps, no video =="
    # shellcheck disable=SC2086
    H3_PROCESSORS=test caffeinate -di "$W/build/h3_t6000" "$DIT" "$W/$MLIB" \
        --prompt-embeds "$IN/prompt_embeds.bin" --out-video "$OUT/_video.bin" --out-audio "$OUT/_audio.bin" \
        --height 384 --width 704 --frames "$n" --steps "$steps" --shift-v 12.0 --shift-a 3.0 --mode A --seed 42 $att --riflex --no-holobit \
        --keyframes "$IN/keyframes.bin" --keyframe-anchors first --keyframe-t 0.999 --text-tags "$IN/text_tags.bin" 2>&1 | tee "$OUT/_log.txt" | grep -v "^PRC block"
    if grep -Eq "Latents OK|Finished $steps steps" "$OUT/_log.txt"; then mv "$OUT/_log.txt" "$log"; else mv "$OUT/_log.txt" "$OUT/failed_$n.txt"; echo "== $n frames: FAILED (see $OUT/failed_$n.txt), going on =="; fi
done
echo; report
echo; echo "== done. Tell Claude it is finished; the results are in $OUT =="
