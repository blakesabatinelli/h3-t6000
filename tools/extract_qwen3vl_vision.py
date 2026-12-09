# managed-by: opencode-agent
"""
extract_qwen3vl_vision.py — Stream-extract ONLY Qwen3-VL's vision tower (~1.1 GiB FP16)
from MiniMaxAI/MiniMax-H3 shard 14/14 into models/qwen3vl_vision/, then purge the 3.3 GB
cached shard immediately so SSD stays lean.
"""
import argparse
import os
import shutil
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="MiniMaxAI/MiniMax-H3")
    ap.add_argument("--out-dir", default="models/qwen3vl_vision")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_st = os.path.join(args.out_dir, "vision_fp16.safetensors")

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    for remote, local in [
        ("text_encoder/config.json", "config.json"),
        ("processor/preprocessor_config.json", "preprocessor_config.json"),
        ("processor/video_preprocessor_config.json", "video_preprocessor_config.json"),
    ]:
        p = hf_hub_download(args.repo, remote)
        shutil.copy2(p, os.path.join(args.out_dir, local))
        print(f"[vision-extract] Saved {local}", flush=True)

    if os.path.exists(out_st):
        print(f"[vision-extract] Already exists: {out_st} ({os.path.getsize(out_st)/1e9:.2f} GB)")
        return

    t0 = time.perf_counter()
    print(f"[vision-extract] Downloading text_encoder/model-00014-of-00014.safetensors (3.27 GB)...", flush=True)
    shard_path = hf_hub_download(args.repo, "text_encoder/model-00014-of-00014.safetensors")
    real_blob = os.path.realpath(shard_path)

    vis = {}
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if "visual." in k:
                # Strip prefix 'model.visual.' -> matches Qwen3VLVisionModel.state_dict() directly!
                short_k = k.split("visual.", 1)[1]
                t = f.get_tensor(k)
                # Keep norms/biases FP32? Qwen3VLVisionModel runs cleanly in FP16 on MPS (max abs < 100);
                # cast BF16 -> FP16 cleanly so MPS hardware executes full-speed FP16!
                vis[short_k] = t.to(torch.float16).contiguous()

    print(f"[vision-extract] Extracted {len(vis)} visual tensors -> {out_st}", flush=True)
    save_file(vis, out_st)
    sz = os.path.getsize(out_st)

    # Purge cached 3.27 GB blob & symlink to save disk!
    for p in (shard_path, real_blob):
        try:
            if os.path.exists(p) or os.path.islink(p):
                os.unlink(p)
        except OSError:
            pass

    print(f"[vision-extract] Done in {time.perf_counter()-t0:.1f}s | {sz/1e9:.2f} GB on disk (shard cache purged).", flush=True)


if __name__ == "__main__":
    main()
