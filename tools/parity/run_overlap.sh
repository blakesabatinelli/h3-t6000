#!/usr/bin/env bash
# Overlap test: can the GPU, the CPU matrix unit and the Neural Engine stop waiting for each other after every slab?
# One unattended run of the engine on a 5-second shot, 4 steps, about 6 minutes (plugged in, other apps closed):
#
#   step 1      every slab batch is computed twice, the engine's own way and the overlapped way, and compared bit for bit
#   steps 2-4   four ways take turns block by block (50 a step), so heat and other programs hit all four alike:
#                 now       the engine as it is
#                 overlap   no processor waits for the other two after a slab
#                 split     each matrix shape gets its own GPU/CPU share instead of one share for all
#                 both
#
# Nothing in src/, build/ or the film is changed: the patch is built in a copy, build/overlap. No video is made.
#   bash tools/parity/run_overlap.sh
#   REPORT=1 bash tools/parity/run_overlap.sh      only print the result of the last run again
set -o pipefail
cd "$(dirname "$0")/../.."
DIT="${DIT:-models/minimax_h3_dit_w8_8step.h3m1}"; PATCH=tools/parity/overlap.patch; W=build/overlap; OUT=models/_parity/overlap
IN="${IN:-models/_parity/render}"; MLIB=build/h3_kernels.metallib
report() { python3 tools/parity/overlap_report.py "$OUT/log.txt" | tee "$OUT/report.txt"; }
if [ "${REPORT:-0}" = "1" ]; then report; exit; fi
[ -s "$IN/keyframes.bin" ] || { cat <<EOF
Missing: the working files of a render with a first frame, 704x384, in $IN. Any picture and prompt will do:
  uv run --with 'torch<2.16' --with diffusers --with transformers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow \\
    tools/parity/gates_render.py --keep $IN --prompt "..." --first-frame FILE --width 704 --height 384 --frames 124 --dit $DIT --steps 8 --shift-v 12.0 --mode A --out clip.mp4
EOF
exit 1; }
for f in "$DIT" "$PATCH" tools/parity/overlap_report.py "$IN/prompt_embeds.bin" "$IN/keyframes.bin" "$IN/text_tags.bin" Makefile; do [ -s "$f" ] || { echo "Missing: $f"; exit 1; }; done
if pgrep -f 'h3_generate\.py|gates_render\.py|redo_shots\.sh|render_film\.sh|build/.*h3_t6000|build/h3_vae_dec|build/h3_qwen3_enc|build/h3_upscale' >/dev/null 2>&1; then
    echo "A render is still running. Wait for it to finish, then run this again."; exit 1
fi
trap 'echo; echo "== stopped; nothing was changed =="; exit 130' INT TERM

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

# Once a minute: the busiest programs, and anything that may be using the Neural Engine. On Tuesday to Thursday something held it for hours.
( while :; do date '+%a %H:%M'; ps -Aceo pcpu,comm 2>/dev/null | sort -rn | awk 'NR <= 6 || (tolower($0) ~ /analysis|aned|anecompiler|inference|intelligence|photo|speech|siri/ && $1 > 0)'; sleep 60; done ) >> "$OUT/busy.txt" 2>/dev/null & WATCH=$!
trap 'kill "$WATCH" 2>/dev/null' EXIT
echo "== 5-second shot, 4 steps, no video =="
H3_OVERLAP=test caffeinate -di "$W/build/h3_t6000" "$DIT" "$W/$MLIB" \
    --prompt-embeds "$IN/prompt_embeds.bin" --out-video "$OUT/video.bin" --out-audio "$OUT/audio.bin" \
    --height 384 --width 704 --frames 124 --steps 4 --shift-v 12.0 --shift-a 3.0 --mode A --seed 42 --sparse-pct 25 --riflex --no-holobit \
    --keyframes "$IN/keyframes.bin" --keyframe-anchors first --keyframe-t 0.999 --text-tags "$IN/text_tags.bin" 2>&1 | tee "$OUT/log.txt" | grep -v "^OVL block"
echo; report
echo; echo "== done. Tell Claude it is finished; the result is in $OUT/report.txt =="
