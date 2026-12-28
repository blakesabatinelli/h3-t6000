# for the run_*.sh scripts: Trio's own folder, how Python is started, where results go, and whether the chip is free
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
command -v uv >/dev/null 2>&1 || { echo "Missing: uv, https://docs.astral.sh/uv"; exit 1; }

py() { uv run -q --no-project --python 3.12 --with numpy --with 'mlx==0.33.0' --with 'mlx-lm==0.32.2' python "$@"; }

export TRIO_CARE=1                                                       # if the Mac gets stuck because memory is short, a test ends by itself

results() { OUT=results/$1; mkdir -p "$OUT" build || exit 1; export TRIO_OUT="$PWD/$OUT"; }

OTHERS='h3_generate\.py|gates_render\.py|film/film\.py|build/h3_t6000|build/h3_vae_dec|build/h3_qwen3_enc|build/h3_upscale|build/llm/llm_split|llm\.py (chat|serve|ask|bench)|/opencode\.py|run_(trio|llm|model|guess|search|write|speed|fast|stock|ternary|teach)\.sh'
free() {   # nobody else needs the GPU, the matrix unit or the Neural Engine
    local p up
    for p in $(pgrep -f "$OTHERS" 2>/dev/null); do
        [ "$p" = "$$" ] || [ "$p" = "$PPID" ] && continue               # this script, or what started it (time, caffeinate)
        up=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
        [ -z "$up" ] || [ "$up" = "$$" ] || return 1                     # empty: it is gone; $$: a part of this script
    done
}
alone() { free || { echo "== a chat, OpenCode with a model, a render or another test is running; start this again when it is done =="; exit 1; }; }

library() { echo "== build =="; py -c 'import engine; print(engine.build())' 2>&1 | tee "$OUT/build.txt" || { echo "== build failed =="; exit 1; }; }

here() { echo "== $1 =="; py guesser.py "$1" || { echo "== the model could not be downloaded =="; exit 1; }; }      # the model and its guesser are on this Mac: no test should measure a download

machine() { { sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize; pmset -g batt | head -1; sysctl vm.swapusage; date; } > "$OUT/machine.txt" 2>/dev/null; caffeinate -di -w $$ 2>/dev/null & }

calm() { grep --line-buffered -v 'transformers\|Fetching\|HF_TOKEN'; }     # what libraries say on the way
