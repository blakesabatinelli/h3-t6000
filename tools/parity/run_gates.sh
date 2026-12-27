#!/usr/bin/env bash
# Gate test for h3-t6000: render the same prompt and seed six ways with switches the engine already has,
# then score every render against the dense reference and lay the clips out side by side.
# Run on the Mac that has the models, with no other render going. About 35 minutes.
#
#   bash tools/parity/run_gates.sh
#   PROMPT="your prompt text" bash tools/parity/run_gates.sh      # judge on your own content
#   GATES="ref modeB" bash tools/parity/run_gates.sh              # only some renders
#   FORCE=1 bash tools/parity/run_gates.sh                        # redo renders that already exist
#
#   ref       Mode A, exact dense attention, 4 steps            the reference (today's quality)
#   ear25     Mode A, SVG-EAR 25% on steps 3-4                  the setting already accepted
#   modeB     Mode B: 2 coarse steps + Taylor skip + 50% sparse gate: coarse-first
#   sparse12  Mode A, --sparse-pct 12 on steps 3-4              gate: sparser attention (engine floor is 28 of 147 cubes)
#   steps3    Mode A, exact dense, 3 steps                      gate: fewer steps
#   modeB12   Mode B with --sparse-pct 12                       all switches that can be combined
#
# Everything it writes is under models/_parity/gates/ (about 0.1 GB per render):
#   <gate>/clip.mp4, report.txt, side_by_side.mp4
# Source files are not touched.
set -o pipefail
cd "$(dirname "$0")/../.."

OUT="${OUT:-models/_parity/gates}"
GATES="${GATES:-ref ear25 modeB sparse12 steps3 modeB12}"
WIDTH="${WIDTH:-640}"; HEIGHT="${HEIGHT:-384}"; FRAMES="${FRAMES:-124}"; SEED="${SEED:-42}"
PROMPT="${PROMPT:-integrated_multimodal_description: [Shot 1] A cinematic medium-wide tracking shot of a golden retriever running joyfully along a sunlit sandy beach at golden hour, warm orange sunlight sparkling across gentle turquoise ocean waves rolling onto the wet shoreline, soft sea spray in the air, natural film grain, shallow depth of field. overall_soundscape: Rhythmic ocean waves breaking and washing over sand, soft coastal breeze, and light pawsteps on wet beach sand. non_diegetic_music: N/A}"
# tokenizers is held below 1.0: 1.0.0 (released 2026-12-15) removed Tokenizer.encode, which tools/h3_generate.py calls.
UV=(uv run --with torch --with diffusers --with accelerate --with 'tokenizers<1' --with safetensors --with numpy --with pillow)
UVN=(uv run --with numpy)

gate_args() {
    case "$1" in
        ref)      echo "--mode A --dense-attn" ;;
        ear25)    echo "--mode A --sparse-pct 25" ;;
        modeB)    echo "--mode B" ;;
        sparse12) echo "--mode A --sparse-pct 12" ;;
        steps3)   echo "--mode A --dense-attn --steps 3" ;;
        modeB12)  echo "--mode B --sparse-pct 12" ;;
        *)        echo "" ;;
    esac
}

score() {
    "${UVN[@]}" tools/parity/score_gates.py "$OUT" --width "$WIDTH" --height "$HEIGHT" --report "$OUT/report.txt"
}

echo "== build =="
make build/h3_t6000 build/h3_qwen3_enc build/h3_vae_dec build/h3_kernels.metallib || { echo "build failed"; exit 1; }
mkdir -p "$OUT"
printf '%s\n' "$PROMPT" > "$OUT/prompt.txt"

for g in $GATES; do
    args="$(gate_args "$g")"
    if [ -z "$args" ]; then echo "== $g: unknown gate, skipped =="; continue; fi
    d="$OUT/$g"
    mkdir -p "$d"
    if [ "${FORCE:-0}" != "1" ] && [ -s "$d/clip.mp4" ] && [ -s "$d/video_latents.bin" ] && [ -s "$d/video_rgb24.raw" ]; then
        echo "== $g: already rendered, kept (FORCE=1 to redo) =="
        continue
    fi
    rm -f "$d/clip.mp4"
    echo "== $g: $args =="
    # shellcheck disable=SC2086
    caffeinate -i "${UV[@]}" tools/parity/gates_render.py --keep "$d" --prompt "$PROMPT" --out "$d/clip.mp4" \
        --width "$WIDTH" --height "$HEIGHT" --frames "$FRAMES" --seed "$SEED" $args 2>&1 | tee "$d/log.txt"
    if [ ! -s "$d/clip.mp4" ]; then echo "== $g: FAILED (see $d/log.txt), continuing =="; fi
    echo "== scores so far =="
    score || true
done

echo "== side by side =="
inputs=(); labels=()
for g in ref ear25 modeB sparse12 steps3 modeB12; do
    if [ -s "$OUT/$g/clip.mp4" ]; then inputs+=("$OUT/$g/clip.mp4"); labels+=("$g"); fi
done
n=${#inputs[@]}
if [ "$n" -ge 2 ]; then
    cols=3; if [ "$n" -le 4 ]; then cols=2; fi
    ff=(); chain=""; layout=""; tagged=""; plain=""
    for i in "${!inputs[@]}"; do
        ff+=(-i "${inputs[$i]}")
        x=$(( (i % cols) * WIDTH )); y=$(( (i / cols) * HEIGHT ))
        chain+="[$i:v]drawtext=text='${labels[$i]}':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6[v$i];"
        tagged+="[v$i]"; plain+="[$i:v]"
        layout+="${x}_${y}"; if [ "$i" -lt $((n - 1)) ]; then layout+="|"; fi
    done
    grid="$OUT/side_by_side.mp4"
    ffmpeg -y -loglevel error "${ff[@]}" -filter_complex "${chain}${tagged}xstack=inputs=${n}:layout=${layout}:fill=black[v]" \
        -map "[v]" -map 0:a? -c:v h264_videotoolbox -b:v 30M -pix_fmt yuv420p -c:a copy -shortest "$grid" 2>/dev/null \
    || ffmpeg -y -loglevel error "${ff[@]}" -filter_complex "${plain}xstack=inputs=${n}:layout=${layout}:fill=black[v]" \
        -map "[v]" -map 0:a? -c:v h264_videotoolbox -b:v 30M -pix_fmt yuv420p -c:a copy -shortest "$grid" \
    || echo "could not build the side-by-side grid; the individual clips are in $OUT/<gate>/clip.mp4"
    [ -s "$grid" ] && echo "grid: $grid  (left to right, top to bottom: ${labels[*]}; audio is the reference's)"
fi

echo "== final scores =="
score
echo "== done: $OUT/report.txt =="
