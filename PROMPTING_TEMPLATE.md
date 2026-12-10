# MiniMax-H3 (`h3-t6000`) Prompting & CLI Command Template

MiniMax-H3 is a **guidance-distilled, joint video + 32 kHz stereo audio** model conditioned verbatim on Qwen3-VL-32B (no chat template, no negative prompt). Always structure prompts with its native 3-section multimodal format:

```text
integrated_multimodal_description: [Shot 1] <Camera framing, lens, and movement>. <Subject appearance>. <Concrete physical motion over the clip>. <Environment & secondary motion>. <Lighting, color palette, film texture>. overall_soundscape: <Ambient bed / room tone>, <synchronized physical foley matching visible actions>. non_diegetic_music: <N/A — or instrumentation & mood>
```

---

## 1. Quickest Way: Run or Copy-Paste a Shot File

You can save a shot runner wrapped in `bash <<'RUN_H3' ... RUN_H3` so it works identically whether copy-pasted straight into interactive `zsh` or executed from the repository root (`h3-t6000/`):

```bash
cd h3-t6000
bash my_shot.md
```

---

## 2. Direct CLI Commands by Workflow

Run all commands from the repository root (`h3-t6000/`).

### A. Broadcast 1080p Master — First-Frame / Keyframe Guided (Recommended)

Runs the clean, fast on-device broadcast pipeline: **Stage 0.5 Qwen3-VL Vision Tower** (exact `<Picture i>` + 3× DeepStack + 3D mRoPE) → **Single-Stage Native W8 8-Step** (Steps 1–2 100% exact dense for prompt layout, Steps 3–8 GPU+AMX co-executed Audio/Keyframe-Exact Sparse) → **Stage 4 Folded SPAN Broadcast VSR (`1080p` + temporal anti-shimmer)** → **10-bit Apple Silicon Media Engine HEVC Main10** (or `--master prores` for 10-bit 4:2:2 ProRes 422 HQ `.mov`) + **48 kHz broadcast loudness-normalized stereo**.

```bash
caffeinate -i uv run \
  --with torch --with diffusers --with transformers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --first-frame keyframes/YOUR_START_IMAGE.png \
  --prompt "integrated_multimodal_description: [Shot 1] <3D camera move + articulated subject action matching FIRST image>. overall_soundscape: <Ambient bed + synchronized stereo foley>. non_diegetic_music: N/A" \
  --height 640 --width 384 --frames 124 \
  --steps 8 --shift-v 12.0 --shift-a 3.0 --sparse-pct 50 \
  --upscale 1080p --master hevc10 \
  --mode A --seed 42 \
  --out broadcast_1080p.mp4
```

*(For extra native spatial detail on hero shots, increase resolution directly to `--height 768 --width 448` or exact 9:16 `--height 800 --width 448` — avoid latent-upscale `--hires-*` with the 8-step distilled Turbo LoRA, which pushes it off its distilled sigma grid. For landscape 16:9, swap to `--height 384 --width 640` or `--height 448 --width 768`. For NLE broadcast ProRes 422 HQ `.mov` + 24-bit 48 kHz PCM, switch `--master prores`.)*

---

### B. Text-to-Video + Audio (W8 8-Step Broadcast 1080p)

```bash
caffeinate -i uv run \
  --with torch --with diffusers --with transformers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --prompt "integrated_multimodal_description: [Shot 1] <Camera framing & move> of <subject + features> <performing one clear physical action> in <location>. <Secondary background motion>. <Lighting direction, color palette, film grain>. overall_soundscape: <Ambient room tone>, <synchronized foley matching visible motion>. non_diegetic_music: N/A" \
  --height 384 --width 640 --frames 124 \
  --steps 8 --shift-v 12.0 --shift-a 3.0 --sparse-pct 50 \
  --upscale 1080p --master hevc10 \
  --mode A --seed 42 \
  --out t2va_broadcast.mp4
```

*(For faster 4-step W4 draft, switch to `--dit models/minimax_h3_dit.h3m1 --steps 4 --shift-v 6.0` and drop the `--hires-*` flags.)*

---

### C. First-to-Last Frame Transition (`--first-frame` + `--last-frame`)

Describe the exact physical bridge connecting Frame 0 to the final frame smoothly within the duration.

```bash
caffeinate -i uv run \
  --with torch --with diffusers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --first-frame keyframes/START.png \
  --last-frame keyframes/END.png \
  --prompt "integrated_multimodal_description: [Shot 1] Smooth continuous shot transitioning from <opening pose/framing in START> to <ending pose/framing in END>. The camera <glides forward / pans / tilts> as <subject completes the transition at steady natural speed>, with consistent lighting and surface texture throughout. overall_soundscape: <Steady ambient bed>, <continuous motion foley settling on the final frame>. non_diegetic_music: N/A" \
  --height 640 --width 384 --frames 124 \
  --steps 8 --shift-v 12.0 --shift-a 3.0 \
  --mode A --seed 42 \
  --out fl2va_clip.mp4
```

---

### D. 2-Stage W8 Spatially-Adaptive Hires (Best Quality-per-Minute for T2VA)

Runs fast 8-step W8 base pass at `256×384` (or `384×256` vertical), upscales via orthonormal 2D DCT-II, and runs 2-step spatially-adaptive hires refinement (`--hires-bg-strength 0.22` locks smooth background + stereo audio at `t=1.0`, while `--hires-strength 0.45` sharpens foreground detail).

```bash
caffeinate -i uv run \
  --with torch --with diffusers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit_w8_8step.h3m1 \
  --prompt "integrated_multimodal_description: [Shot 1] <Your scene>. overall_soundscape: <Your soundscape>. non_diegetic_music: N/A" \
  --height 256 --width 384 --frames 124 \
  --steps 8 --shift-v 12.0 --shift-a 3.0 \
  --hires-height 384 --hires-width 640 --hires-steps 2 \
  --hires-strength 0.45 --hires-bg-strength 0.22 \
  --mode A --seed 42 \
  --out hires_w8_clip.mp4
```

---

### E. Fast 1.6-Second Draft (Audition Motion, Seed & Framing in ~2–4 Min)

Use `--frames 39` (`1.62 s`) with W4 4-step (`~1.7 min` total) or W8 8-step (`~4 min` total) before committing to a full 124-frame render:

```bash
caffeinate -i uv run \
  --with torch --with diffusers --with accelerate --with tokenizers \
  --with safetensors --with numpy --with pillow \
  tools/h3_generate.py \
  --dit models/minimax_h3_dit.h3m1 \
  --first-frame keyframes/YOUR_IMAGE.png \
  --prompt "integrated_multimodal_description: [Shot 1] <Your scene>. overall_soundscape: <Your soundscape>. non_diegetic_music: N/A" \
  --height 384 --width 256 --frames 39 \
  --steps 4 --shift-v 6.0 --shift-a 3.0 \
  --mode A --seed 42 \
  --out draft_39f.mp4
```

---

### F. Spoken Dialogue & Two-Shot Cuts (Prompt Patterns)

- **Dialogue (use single quotes `'...'` inside bash double-quoted `--prompt`, best on 8-step W8):**
  ```text
  integrated_multimodal_description: [Shot 1] Eye-level medium close-up of <speaker> in <setting>. Looking slightly off-camera, they lean in and say in a warm, calm voice: '<6–12 word line fitting 5 seconds.>' Natural lip movement and eye blinks. overall_soundscape: Close natural voice, quiet room tone, soft clothing rustle. non_diegetic_music: N/A
  ```
- **Two-Shot Cut (best at `--frames 158` or `192`):**
  ```text
  integrated_multimodal_description: [Shot 1] <Opening establishing shot for ~3s>. [Shot 2] Cut to <close-up completing reaction/action for ~3-4s>, matching lighting and color grade. overall_soundscape: <Continuous shared ambience bridging the cut>, <Shot 1 sound>, then <closer Shot 2 foley>. non_diegetic_music: N/A
  ```

---

## 3. Essential Prompting & Flag Reference

- **Never contradict `FIRST` / `LAST` keyframes:** Briefly describe what is actually visible in the keyframe (direction of travel, wardrobe, lighting), then describe how it moves.
- **No negative prompts or quality-spam tags:** MiniMax-H3 has no CFG negative branch. State positive physical facts (`"burners remain unlit"`, `"no one speaks"`, `"steady handheld framing"`).
- **Always include `non_diegetic_music: N/A`** unless you explicitly want background music.
- **Frame counts must be `17n + 5` @ 24 fps:** `39` (`1.62 s`), `73` (`3.04 s`), `124` (`5.17 s`), `158` (`6.58 s`), `192` (`8.00 s`).
- **Dimensions must be multiples of 32:** Vertical `384×640` (`--height 640 --width 384`), Horizontal `640×384` (`--height 384 --width 640`).
- **Zero-cost prompt & motion quality controls (already enabled by default in `tools/h3_generate.py`):**
  - `--prompt-gain 0.25` (annealed prompt-key logit boost on video queries in Steps 1–3; try `0.35–0.45` if a shot needs stronger adherence to text actions over keyframes, or `0.0` to disable).
  - `--noise-corr 0.18` (on-manifold variance-preserving AR(1) temporal noise prior for cleaner background stability and pans; `0.0` for pure i.i.d. noise).
  - `--riflex` (enabled by default; automatically rescales the intrinsic temporal RoPE frequency on clips longer than `124` frames / `5.2 s` to prevent late-clip repetition/slowdown on `158–192f` clips; `--no-riflex` disables).
- **Useful debugging flags:** Add `--debug` for per-block activation/NaN logs, or `--no-ane` to force Dual-Silicon (`GPU+AMX`) fallback.
- **Rebuild after C/Metal edits:** Run `make all` inside `h3-t6000/` before invoking `tools/h3_generate.py`.
